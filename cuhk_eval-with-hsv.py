import argparse
import os
import sys
import json
import huepy as hue
from datasets.build import build_dataset
import pickle
import numpy as np
import torch
import time
import json
from PIL import Image, ImageDraw, ImageFont
import os.path as osp

import numpy as np
from scipy.io import loadmat
import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
from tqdm import tqdm

from torch.cuda.amp import autocast

from utils.eval_func import _compute_iou, eval_detection, evaluate_per_query, evaluate_per_query_cuhk_g100
from utils.ops import nms_person_boxes, compute_matching_score_advanced, normalize_caption, create_query_eval_plots, sanitize_filename, save_query_topk_visualizations, save_gt_positive_visualizations, save_query_log
from groundingdino.util.misc import nested_tensor_from_tensor_list as NestedTensor


# =====================================================================
# Grounding DINO 유틸리티 함수들
# =====================================================================

from groundingdino.util.misc import NestedTensor

import os
import warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

class SubsetGalleryDataset:
    def __init__(self, annos):
        self.annotations = annos

    def __len__(self):
        return len(self.annotations)

class GalleryDataset(torch.utils.data.Dataset):
    """갤러리 이미지를 GD 입력 포맷으로 변환하는 Dataset"""
    def __init__(self, annotations):
        self.annotations = annotations
        self.transform = T.Compose([
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        anno = self.annotations[idx]
        image_pil = Image.open(anno["img_path"]).convert("RGB")
        img_w, img_h = image_pil.size
        image_tensor, _ = self.transform(image_pil, None)
        return image_tensor, image_pil, anno["img_name"], img_w, img_h

def collate_fn(batch):
    """배치 내 이미지 크기가 다르므로 리스트로 반환"""
    images, image_pils, names, widths, heights = zip(*batch)
    return list(images), list(image_pils), list(names), list(widths), list(heights)



def build_text_dict_cache(model, caption, device="cuda"):
    normalized_caption = normalize_caption(caption)
    with torch.no_grad():
        text_dict_cache = model.encode_captions([normalized_caption], device)
    tokenized_caption = model.tokenizer(normalized_caption)
    return normalized_caption, tokenized_caption, text_dict_cache


def get_grounding_output_batch(
    model,
    images,
    caption,
    tokenized_caption,
    box_threshold,
    text_threshold,
    device="cuda",
    text_dict_cache=None,
):
    """
    배치 추론: 여러 이미지 + 동일 캡션 → 이미지별 결과

    Args:
        images: list of tensor (각각 3, H_i, W_i)
        text_dict_cache: query caption에 대해 미리 계산한 text_dict
    Returns:
        list of (boxes_filt, phrases, confs)
    """
    caption = normalize_caption(caption)
    batch_size = len(images)

    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)

    padded = torch.zeros(batch_size, 3, max_h, max_w, device=device)
    mask = torch.ones(batch_size, max_h, max_w, dtype=torch.bool, device=device)

    for i, img in enumerate(images):
        _, h, w = img.shape
        padded[i, :, :h, :w] = img.to(device)
        mask[i, :h, :w] = False

    tokenizer = model.tokenizer

    with torch.no_grad():
        with torch.amp.autocast("cuda"):
            if text_dict_cache is not None:
                outputs = model(NestedTensor(padded, mask), text_dict=text_dict_cache)
            else:
                captions = [caption] * batch_size
                outputs = model(NestedTensor(padded, mask), captions=captions)

    logits = outputs["pred_logits"].sigmoid()
    boxes = outputs["pred_boxes"]

    results = []
    for b in range(batch_size):
        logits_b = logits[b].cpu()
        boxes_b = boxes[b].cpu()

        filt_mask = logits_b.max(dim=1)[0] > box_threshold
        logits_filt = logits_b[filt_mask]
        boxes_filt = boxes_b[filt_mask]

        phrases = []
        confs = []
        for logit in logits_filt:
            phrase = get_phrases_from_posmap(logit > text_threshold, tokenized_caption, tokenizer)
            phrases.append(phrase)
            confs.append(logit.max().item())

        results.append((boxes_filt, phrases, np.array(confs)))

    return results

def load_image(image_path):
    image_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image, _ = transform(image_pil, None)
    return image_pil, image


def load_model(model_config_path, model_checkpoint_path, device="cuda"):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    model.eval()
    return model


def boxes_cxcywh_to_xyxy(boxes, img_w, img_h):
    """
    Grounding DINO 출력 (0~1 정규화 cxcywh) → 절대 좌표 xyxy 변환
    """
    boxes = boxes.clone()
    boxes = boxes * torch.Tensor([img_w, img_h, img_w, img_h])
    boxes[:, :2] -= boxes[:, 2:] / 2  # cx,cy → x1,y1
    boxes[:, 2:] += boxes[:, :2]       # w,h → x2,y2
    return boxes.numpy()

# def compute_matching_score(person_boxes, phrase_boxes, phrase_confs, phrase_labels, num_total_phrases):

#     def compute_iou(box1, box2):
#         ix1 = max(box1[0], box2[0])
#         iy1 = max(box1[1], box2[1])
#         ix2 = min(box1[2], box2[2])
#         iy2 = min(box1[3], box2[3])
#         inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
#         if inter == 0:
#             return 0.0
#         area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
#         area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
#         return inter / (area1 + area2 - inter)

#     # 각 phrase detection → 가장 IoU 높은 person에게 독점 할당
#     # person_assigned_confs[i] = person i에게 할당된 (phrase_label, conf) 리스트
#     person_assigned_confs = [[] for _ in range(len(person_boxes))]

#     for j, a_box in enumerate(phrase_boxes):
#         ious = [compute_iou(p_box, a_box) for p_box in person_boxes]
#         best_person = int(np.argmax(ious))
#         if ious[best_person] > 0:  # 아무도 안 겹치면 버림
#             person_assigned_confs[best_person].append((phrase_labels[j], phrase_confs[j]))

#     scores = np.zeros(len(person_boxes))
#     for i in range(len(person_boxes)):
#         # 같은 phrase 중복 할당 시 max conf만 사용
#         phrase_best = {}
#         for label, conf in person_assigned_confs[i]:
#             if label not in phrase_best or conf > phrase_best[label]:
#                 phrase_best[label] = conf
        
#         matched_conf_sum = sum(phrase_best.values())
#         scores[i] = matched_conf_sum / num_total_phrases if num_total_phrases > 0 else 0.0

#     return scores

def compute_matching_score(
    person_boxes, phrase_boxes, phrase_confs, phrase_labels,
    num_total_phrases,
    # CLIP 관련 인자
    image_pil=None,
    clip_model=None, clip_preprocess=None, clip_text_cache=None,
    color_gt=None, device="cuda"
):
    use_clip = (image_pil is not None and clip_model is not None
                and clip_text_cache is not None and color_gt is not None)

    def compute_iou(box1, box2):
        ix1 = max(box1[0], box2[0])
        iy1 = max(box1[1], box2[1])
        ix2 = min(box1[2], box2[2])
        iy2 = min(box1[3], box2[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter)

    # phrase detection → 가장 IoU 높은 person에게 독점 할당
    person_assigned = [[] for _ in range(len(person_boxes))]  # (label, conf, box)

    for j, a_box in enumerate(phrase_boxes):
        ious = [compute_iou(p_box, a_box) for p_box in person_boxes]
        best_person = int(np.argmax(ious))
        if ious[best_person] > 0:
            person_assigned[best_person].append((phrase_labels[j], phrase_confs[j], a_box))

    scores = np.zeros(len(person_boxes))

    for i in range(len(person_boxes)):
        # 같은 phrase 중복 시 max conf인 것만 유지
        phrase_best = {}  # label → (conf, box)
        for label, conf, box in person_assigned[i]:
            if label not in phrase_best or conf > phrase_best[label][0]:
                phrase_best[label] = (conf, box)

        matched_conf_sum = 0.0
        for label, (conf, box) in phrase_best.items():
            if use_clip:
                # bbox crop
                x1, y1, x2, y2 = map(int, [box[0], box[1], box[2], box[3]])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image_pil.width, x2), min(image_pil.height, y2)
                if x2 > x1 and y2 > y1:
                    crop = image_pil.crop((x1, y1, x2, y2))
                    # color_match_info = clip_color_match(
                    #     crop, label, clip_model, clip_preprocess,
                    #     clip_text_cache, color_gt, device
                    # )
                    color_match_info = hsv_color_match(crop, label, color_gt)  # HSV로 교체
                else:
                    color_match_info = {"color_match": 1}  # crop 불가 시 그냥 반영
            else:
                color_match_info = {"color_match": 1}  # CLIP 없으면 기존 동작 유지

            matched_conf_sum += conf * float(color_match_info.get("color_match", 1))

        scores[i] = matched_conf_sum / num_total_phrases if num_total_phrases > 0 else 0.0

    return scores


def separate_person_and_phrases(boxes_xyxy, phrases, confs, person_keywords=("person", "man", "woman")):
    """
    GD 출력에서 person bbox와 phrase(속성) bbox를 분리
    """
    person_mask = []
    for phrase in phrases:
        is_person = any(kw in phrase.lower() for kw in person_keywords)
        person_mask.append(is_person)
    person_mask = np.array(person_mask)
    
    person_boxes = boxes_xyxy[person_mask]
    person_confs = confs[person_mask]
    
    phrase_boxes = boxes_xyxy[~person_mask]
    phrase_confs = confs[~person_mask]
    phrase_labels = [p for p, m in zip(phrases, person_mask) if not m]
    
    return person_boxes, person_confs, phrase_boxes, phrase_confs, phrase_labels


def convert_gallery_results_to_dets(gallery_results):
    """
    gallery_results를 eval_detection 입력 포맷인
    list of ndarray (N, 5) [x1, y1, x2, y2, score] 로 변환
    """
    gallery_dets = []
    for result in gallery_results:
        if len(result["person_boxes"]) > 0:
            gallery_dets.append(np.asarray(result["person_boxes"], dtype=np.float32))
        else:
            gallery_dets.append(np.empty((0, 5), dtype=np.float32))
    return gallery_dets




import open_clip
from PIL import Image

COLORS = [
    "red", "blue", "black", "white", "gray", "brown",
    "green", "yellow", "pink", "purple", "orange",
    "beige", "navy", "khaki", "maroon"
]



def build_clip_text_cache(clip_model, tokenizer, color_gt, device):
    """
    쿼리별 1회 호출. color_gt가 있는 phrase에 대해서만 text feature pool 캐싱.
    Returns:
        clip_text_cache: { "t shirt": tensor(N_colors, 512), ... }
    """
    clip_text_cache = {}
    for phrase, gt_colors in color_gt.items():
        if len(gt_colors) == 0:
            continue  # 색상 없는 phrase는 스킵
        templates = [f"a photo of a {c} {phrase}" for c in COLORS]
        tokens = tokenizer(templates).to(device)
        with torch.no_grad():
            text_feats = clip_model.encode_text(tokens)      # (N_colors, 512)
            text_feats = text_feats #/ text_feats.norm(dim=-1, keepdim=True)
        clip_text_cache[phrase] = text_feats
    return clip_text_cache


# def clip_color_match(crop_pil, phrase_label, clip_model, clip_preprocess, clip_text_cache, color_gt, device):
#     phrase_label = str(phrase_label)
#     if phrase_label not in clip_text_cache:
#         return {
#             "has_color_gt": False,
#             "color_match": 1,
#             "pred_color": None,
#             "pred_prob": None,
#             "pred_sim": None,
#             "gt_colors": list(color_gt.get(phrase_label, [])),
#             "top3": [],
#         }

#     text_feats = clip_text_cache[phrase_label]
#     gt_colors = [str(c).lower().strip() for c in color_gt.get(phrase_label, [])]

#     image_input = clip_preprocess(crop_pil).unsqueeze(0).to(device)
#     with torch.no_grad():
#         img_feat = clip_model.encode_image(image_input)
#         sims = (img_feat @ text_feats.T).squeeze(0)
#         probs = sims.softmax(dim=0)

#     top_idx = int(probs.argmax().item())
#     top3_idx = torch.topk(probs, k=min(3, len(COLORS))).indices.tolist()
#     pred_color = COLORS[top_idx]

#     return {
#         "has_color_gt": True,
#         "color_match": 1 if pred_color in gt_colors else 0,
#         "pred_color": pred_color,
#         "pred_prob": float(probs[top_idx].item()),
#         "pred_sim": float(sims[top_idx].item()),
#         "gt_colors": gt_colors,
#         "top3": [
#             {
#                 "color": COLORS[idx],
#                 "prob": float(probs[idx].item()),
#                 "sim": float(sims[idx].item()),
#             }
#             for idx in top3_idx
#         ],
#     }

COLOR_NORMALIZE = {
    # → black
    "dark": "black", "charcoal": "black", "dark-colored": "black",
    # → green
    "dark green": "green", "olive": "green", "army green": "green",
    "military green": "green", "mint": "green", "teal": "green",
    "khaki": "green", "tan": "green", "sand": "green", "camel": "green",
    # → navy
    "dark blue": "navy",
    # → blue
    "light blue": "blue", "sky blue": "blue",
    # → white
    "cream": "white", "ivory": "white", "off-white": "white",
    # → maroon
    "burgundy": "maroon", "wine": "maroon", "dark red": "maroon",
    # → gray
    "dark gray": "gray",
    # → orange
    "coral": "orange", "salmon": "orange",
    # → purple
    "lavender": "purple", "violet": "purple",
}
'''
**결과:**
GT:   "dark green" → normalize → "green"
CLIP: "khaki"      → normalize → "green"
비교: "green" == "green" → color_match = 1 ✓
'''

def normalize_color(color: str) -> str:
    color = color.lower().strip()
    return COLOR_NORMALIZE.get(color, color)





import cv2
import numpy as np
from PIL import Image

# # HSV color ranges (H: 0-180, S: 0-255, V: 0-255 in OpenCV)
# HSV_COLOR_RANGES = {
#     "red":    [([0, 50, 50], [10, 255, 255]), ([170, 50, 50], [180, 255, 255])],
#     "orange": [([10, 50, 50], [25, 255, 255])],
#     "yellow": [([25, 50, 50], [35, 255, 255])],
#     "green":  [([35, 40, 40], [85, 255, 255])],
#     "blue":   [([100, 50, 50], [130, 255, 255])],
#     "navy":   [([100, 50, 20], [130, 255, 100])],  # blue + low V
#     "purple": [([130, 40, 40], [160, 255, 255])],
#     "maroon": [([0, 50, 20], [10, 255, 80])],      # red + low V
#     "pink":   [([0, 30, 150], [10, 120, 255]), ([160, 30, 150], [180, 120, 255])],
#     "white":  [([0, 0, 200], [180, 40, 255])],     # low S, high V
#     "gray":   [([0, 0, 80], [180, 40, 200])],      # low S, mid V
#     "black":  [([0, 0, 0], [180, 40, 80])],        # low S, low V
#     "brown":  [([10, 50, 30], [25, 180, 150])],
#     "beige":  [([15, 20, 150], [35, 80, 255])],
#     "khaki":  [([25, 30, 100], [40, 150, 220])],
# }

HSV_COLOR_RANGES = {
    # 기초 색상만 유지, 유사한 색은 병합

    "red":    [([0,  60, 60],  [10, 255, 255]),
               ([170, 60, 60], [180, 255, 255])],

    "orange": [([10, 60, 60],  [25, 255, 255])],

    "yellow": [([25, 100, 150], [35, 255, 255])],  # 선명한 노란색만

    "green":  [([35, 30, 30],  [85, 255, 255]),    # 순수 green
               ([25, 30, 30],  [45, 180, 180])],   # olive/khaki/army green 포함

    "blue":   [([100, 50, 80], [130, 255, 255])],  # navy 포함 (V 하한 낮춤)

    "purple": [([130, 40, 40], [160, 255, 255])],

    "pink":   [([0,  30, 150], [10, 100, 255]),
               ([160, 30, 150], [180, 100, 255])],

    "white":  [([0, 0, 200],  [180, 50, 255])],    # beige 포함 (S 상한 올림)

    "gray":   [([0, 0, 80],   [180, 50, 200])],

    "black":  [([0, 0, 0],    [180, 80, 100])],    # V 상한 올림

    "brown":  [([10, 50, 30], [25, 180, 150])],

    "maroon": [([0,  50, 20], [10, 255, 80]),
               ([170, 50, 20], [180, 255, 80])],   # dark red 포함
}


def classify_color_hsv(crop_pil: Image.Image) -> dict:
    """
    HSV dominant color classification.
    Returns predicted color and pixel ratio per color.
    """
    # PIL → OpenCV BGR → HSV
    crop_np = np.array(crop_pil.convert("RGB"))
    crop_bgr = cv2.cvtColor(crop_np, cv2.COLOR_RGB2BGR)
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    total_pixels = crop_hsv.shape[0] * crop_hsv.shape[1]
    color_pixel_counts = {}

    for color, ranges in HSV_COLOR_RANGES.items():
        mask = np.zeros(crop_hsv.shape[:2], dtype=np.uint8)
        for (lower, upper) in ranges:
            lower = np.array(lower, dtype=np.uint8)
            upper = np.array(upper, dtype=np.uint8)
            mask |= cv2.inRange(crop_hsv, lower, upper)
        color_pixel_counts[color] = int(mask.sum() / 255)

    # dominant color = 가장 많은 픽셀 차지한 색
    pred_color = max(color_pixel_counts, key=color_pixel_counts.get)
    pred_ratio = color_pixel_counts[pred_color] / total_pixels

    # 정렬된 top3
    sorted_colors = sorted(color_pixel_counts.items(), key=lambda x: x[1], reverse=True)

    return {
        "pred_color": pred_color,
        "pred_ratio": pred_ratio,
        "top3": [
            {"color": c, "ratio": cnt / total_pixels}
            for c, cnt in sorted_colors[:3]
        ],
        "all_counts": {c: cnt / total_pixels for c, cnt in sorted_colors},
    }


def hsv_color_match(crop_pil, phrase_label, color_gt):
    """
    HSV 기반 color_match. clip_color_match와 동일한 return 구조 유지.
    """
    gt_colors = [normalize_color(str(c)) for c in color_gt.get(str(phrase_label), [])]

    if not gt_colors:
        return {
            "has_color_gt": False,
            "color_match": 1,
            "pred_color": None,
            "pred_ratio": None,
            "gt_colors": gt_colors,
            "top3": [],
        }

    result = classify_color_hsv(crop_pil)
    pred_color = normalize_color(result["pred_color"])

    return {
        "has_color_gt": True,
        "color_match": 1 if pred_color in gt_colors else 0,
        "pred_color": pred_color,
        "pred_ratio": result["pred_ratio"],
        "gt_colors": gt_colors,
        "top3": result["top3"],
    }



def build_phrase_color_infos(image_pil, phrase_boxes, phrase_labels, clip_model, clip_preprocess, clip_text_cache, color_gt, device):
    infos = []
    for box, label in zip(phrase_boxes, phrase_labels):
        x1, y1, x2, y2 = map(int, [box[0], box[1], box[2], box[3]])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_pil.width, x2), min(image_pil.height, y2)
        if x2 > x1 and y2 > y1:
            crop = image_pil.crop((x1, y1, x2, y2))
            # info = clip_color_match(crop, label, clip_model, clip_preprocess, clip_text_cache, color_gt, device)
            info = hsv_color_match(crop, label, color_gt)  # HSV로 교체
        else:
            info = {
                "has_color_gt": False,
                "color_match": 1,
                "pred_color": None,
                "pred_prob": None,
                "pred_sim": None,
                "gt_colors": list(color_gt.get(str(label), [])),
                "top3": [],
            }
        infos.append(info)
    return infos



# =====================================================================
# 메인 실행
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser("TBPS Evaluation with Grounding DINO")
    parser.add_argument("--config_file", "-c", type=str, required=True)
    parser.add_argument("--checkpoint_path", "-p", type=str, required=True)
    parser.add_argument("--dataset_root", type=str, default="/root/workplace/dataset/prw")
    parser.add_argument("--dataset", type=str, default="PRW")
    
    
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--output_dir", "-o", type=str, default="outputs/tbps_results")
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_vis", action="store_true", help="시각화 결과 저장")
    parser.add_argument("--save_phrase_crops", action="store_true", help="phrase bbox crop 추가 저장")

    parser.add_argument("--phrase_json", type=str,default='cuhk_sysu_tbps_phrases.json',
                        help="path to phrase JSON (e.g. prw_tbps_phrases.json)")
    parser.add_argument("--num_queries", type=int, default=500,
                        help="number of queries to evaluate")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ===== 1. 모델 로드 =====
    print(hue.info(hue.bold('Loading Grounding DINO model... {}!!!'.format(args.checkpoint_path))))

    model = load_model(args.config_file, args.checkpoint_path, device=args.device)
    model = model.to(args.device)



    # ===== CLIP 초기화 (전체 1회) =====
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-16")
    clip_model = clip_model.to(args.device).eval()





    # ===== 2. PRW 갤러리 + 쿼리 데이터셋 로드 =====
    print(hue.info(hue.bold(hue.lightgreen('Loading {} dataset...'.format(args.dataset)))))
    gallery_set = build_dataset(root=args.dataset_root, dataset_name=args.dataset, split='gallery')
    query_set = build_dataset(root=args.dataset_root, dataset_name=args.dataset, split='query')

    gallery_annos = gallery_set.annotations
    gallery_anno_map = {anno["img_name"]: anno for anno in gallery_annos}
    print(f"  Gallery: {len(gallery_annos)} images")
    print(f"  Query:   {len(query_set.annotations)} queries")

    # ===== 3. DataLoader로 갤러리 배치 추론 =====
    print("\nRunning Grounding DINO on gallery...")


    gallery_loader = torch.utils.data.DataLoader(
        GalleryDataset(gallery_annos),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        # prefetch_factor=2,
        collate_fn=collate_fn,
    )


    # ===== 쿼리 phrase JSON 로드 =====
    phrase_json_path = args.phrase_json

    with open(phrase_json_path, "r") as f:
        all_queries = json.load(f)
    
    

    gallery_size = 100
    fname = "TestG{}".format(gallery_size)  # "TestG100"
    protoc = loadmat(osp.join(gallery_set.root, "annotation/test/train_test", fname + ".mat"))
    protoc = protoc[fname].squeeze()

    print(hue.info(hue.bold(hue.lightgreen('Loading query captions {}!!!'.format(phrase_json_path)))))

    num_eval_queries = min(args.num_queries, len(all_queries))
    eval_queries = all_queries[:num_eval_queries]
    print(f"\nEvaluating {num_eval_queries} queries on {len(gallery_annos)} gallery images")

    # ===== 전체 쿼리 루프 =====
    all_query_results = []  # 쿼리별 갤러리 결과 저장
    total_start = time.time()


    ##### 디버깅 코드 — 루프 시작 전에 추가
    print("=== JSON pic_paths (first 10) ===")
    for q in all_queries[:10]:
        print(f"  {q['pic_path']}")

    print("\n=== Protocol query names (first 10) ===")
    for q_idx in range(10):
        proto_img = protoc["Query"][q_idx]["imname"][0,0][0]
        print(f"  {proto_img}")

    # 매칭 확인
    json_pics = set(q["pic_path"] for q in all_queries)
    proto_pics = set(protoc["Query"][i]["imname"][0,0][0] for i in range(len(protoc["Query"])))
    overlap = json_pics & proto_pics
    print(f"\nJSON: {len(json_pics)}개, Protocol: {len(proto_pics)}개, 겹치는 것: {len(overlap)}개")


    # ===== 수정 코드 =====
    json_pic_map = {q["pic_path"]: q for q in all_queries}  # ← 추가
    print(f"\nEvaluating up to {len(json_pic_map)} queries on {len(gallery_annos)} gallery images")

    evaluated_count = 0

    for q_idx in range(len(protoc["Query"])):  # ← 프로토콜 전체 순회
        proto_query = protoc["Query"][q_idx]
        proto_img = proto_query["imname"][0,0][0]

        # JSON에 없으면 스킵 (빠름, GD 안 돌림)
        if proto_img not in json_pic_map:
            continue
        
        query = json_pic_map[proto_img]  # ← dict로 O(1) 검색
        evaluated_count += 1

        q_start = time.time()

        query_anno = next(
            q for q in query_set.annotations
            if q["img_name"] == proto_img
        )

        # if (q_idx+1)!=1984:
        #     continueㅇ

        # 수정: 없으면 스킵
        query_match = [q for q in all_queries if q["pic_path"] == proto_img]
        if not query_match:
            print(f"  [SKIP] {proto_img} not in phrase JSON")
            continue
        query = query_match[0]

        query_id = query["id"]
        query_prompt = query["grounding_prompt_desc1"]

        # query_prompt = query["grounding_prompt_desc1_no_color"]

        
        ######################## Load query color prompt ###########################################################
        query_color_map = query["color_gt_desc1"]

        

        # Step 1. 쿼리별 CLIP text feature 캐싱
        clip_text_cache = build_clip_text_cache(clip_model, clip_tokenizer, query_color_map, device=args.device)

        
        
        # query_prompt = query["descriptions"][0]  # desc1 기준
        print(f"\n[Query {q_idx+1}/{num_eval_queries}] ID={query_id}, prompt: {query_prompt[:]}...")

        text_encode_start = time.time()
        normalized_query_prompt, tokenized_caption, text_dict_cache = build_text_dict_cache(model, query_prompt, device=args.device)
        text_encode_time = time.time() - text_encode_start
        print(f"  Cached text features in {text_encode_time:.3f}s")


        # 🔥 G100 gallery subset 만들기
        gallery_list = protoc["Gallery"][q_idx].squeeze()
        gallery_img_names = [item[0][0] for item in gallery_list]

        # G100 순서 유지하면서 subset 만들기
        subset_annos = [gallery_anno_map[name] for name in gallery_img_names if name in gallery_anno_map]

        subset_dataset = SubsetGalleryDataset(subset_annos)

        # subset loader 생성
        subset_loader = torch.utils.data.DataLoader(
            GalleryDataset(subset_annos),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=collate_fn)

        gallery_results = []


        for batch_images, batch_image_pils, batch_names, batch_widths, batch_heights in tqdm(
            subset_loader, desc=f"Q{q_idx+1} gallery(G100)", leave=False
        ):
            batch_outputs = get_grounding_output_batch(
                model, batch_images,
                normalized_query_prompt,
                tokenized_caption,
                args.box_threshold,
                args.text_threshold,
                device=args.device,
                text_dict_cache=text_dict_cache,
            )

            for (boxes_filt, phrases, confs), image_pil, img_name, img_w, img_h in \
                zip(batch_outputs, batch_image_pils, batch_names, batch_widths, batch_heights):

                if len(boxes_filt) == 0:
                    gallery_results.append({
                        "img_name": img_name,
                        "person_boxes": np.array([]),
                        "person_scores": np.array([]),
                        "phrase_boxes": np.empty((0, 4), dtype=np.float32),
                        "phrase_confs": np.empty((0,), dtype=np.float32),
                        "phrase_labels": [],
                        "raw_phrase_boxes": np.empty((0, 4), dtype=np.float32),
                        "raw_phrase_confs": np.empty((0,), dtype=np.float32),
                        "raw_phrase_labels": [],
                    })
                    continue

                boxes_xyxy = boxes_cxcywh_to_xyxy(boxes_filt, img_w, img_h)

                person_boxes, person_confs, phrase_boxes, phrase_confs, phrase_labels = \
                    separate_person_and_phrases(boxes_xyxy, phrases, confs)
                
                # ★ NMS 추가
                if len(person_boxes) > 0:
                    person_boxes, person_confs, _ = nms_person_boxes(
                        person_boxes, person_confs, iou_threshold=0.5
                    )

                num_query_phrases = len([p for p in normalized_query_prompt.split(" . ") 
                         if p.strip().rstrip('.') and p.strip().rstrip('.') != "a person"])
                phrase_color_infos = build_phrase_color_infos(
                    image_pil=image_pil,
                    phrase_boxes=phrase_boxes,
                    phrase_labels=phrase_labels,
                    clip_model=clip_model,
                    clip_preprocess=clip_preprocess,
                    clip_text_cache=clip_text_cache,
                    color_gt=query_color_map,
                    device=args.device,
                ) if len(phrase_boxes) > 0 else []

                if len(person_boxes) > 0 and len(phrase_boxes) > 0:
                    # match_scores = compute_matching_score(
                    #     person_boxes, phrase_boxes,
                    #     phrase_confs, phrase_labels,
                    #     num_total_phrases=num_query_phrases
                
                    # )


                    match_scores = compute_matching_score(
                        person_boxes, phrase_boxes, phrase_confs, phrase_labels,
                        num_total_phrases=num_query_phrases,
                        image_pil=image_pil,
                        clip_model=clip_model,
                        clip_preprocess=clip_preprocess,
                        clip_text_cache=clip_text_cache,
                        color_gt=query_color_map,
                        device=args.device,
                    )
                    if (img_name == "s11532.jpg") or (img_name == "s5646.jpg"):
                        print("img_name == ",img_name)
                        print("phrase_labels == ",phrase_labels)
                        print("non-overlaped phrase_labels == ",set(phrase_labels))
                        print("phrase_confs == ",phrase_confs)

                        print("query_color_map == ",query_color_map)
                        print("clip_text_cache == ",clip_text_cache)
                        print("match_scores == ",match_scores)
                elif len(person_boxes) > 0:
                    match_scores = np.zeros(len(person_boxes))
                else:
                    match_scores = np.array([])
                    person_boxes = np.array([])

                if len(person_boxes) > 0:
                    person_boxes_with_score = np.concatenate(
                        [person_boxes, person_confs.reshape(-1, 1)], axis=1
                    )
                else:
                    person_boxes_with_score = np.array([])

                gallery_results.append({
                    "img_name": img_name,
                    "person_boxes": person_boxes_with_score,
                    "person_scores": match_scores,
                    "phrase_boxes": np.asarray(phrase_boxes, dtype=np.float32),
                    "phrase_confs": np.asarray(phrase_confs, dtype=np.float32),
                    "phrase_labels": list(phrase_labels),
                    "phrase_color_infos": phrase_color_infos,
                    "raw_phrase_boxes": np.asarray(boxes_xyxy, dtype=np.float32),
                    "raw_phrase_confs": np.asarray(confs, dtype=np.float32),
                    "raw_phrase_labels": list(phrases),
                })

        gallery_dets = convert_gallery_results_to_dets(gallery_results)
        det_rate, ap = eval_detection(subset_dataset, gallery_dets, det_thresh=0.01)



        n_detected = sum(1 for r in gallery_results if len(r["person_boxes"]) > 0)
        n_with_score = sum(1 for r in gallery_results if len(r["person_scores"]) > 0 and r["person_scores"].max() > 0)

        q_elapsed = time.time() - q_start
        total_elapsed = time.time() - total_start
        avg_per_query = total_elapsed / (q_idx + 1)
        remaining = avg_per_query * (num_eval_queries - q_idx - 1)

        print(f"  Detection eval: AP={ap:.2%}, Recall={det_rate:.2%}")
        print(f"  Gallery images with person detected: {n_detected}/{len(gallery_results)}")
        print(f"  Gallery images with score > 0:       {n_with_score}/{len(gallery_results)}")
        print(f"  Query time: {q_elapsed/60:.1f}min | " f"Avg: {avg_per_query/60:.1f}min/query | " f"ETA: {remaining/3600:.1f}h")
        
        
        ###### Evaluate Re-ID metric per query ######

        reid_ap, reid_accs, ranked_retrievals = evaluate_per_query_cuhk_g100(
            gallery_results,
            protoc,
            q_idx,
            return_details=True,
        )

        print(f"  Re-ID eval: mAP={reid_ap:.2%}, top1={reid_accs[0]:.2%}")

        if args.save_vis:
            query_output_dir = os.path.join(
                args.output_dir,
                f"query_{q_idx+1:04d}_{sanitize_filename(query_id)}",
            )
            save_query_topk_visualizations(
                query_anno,
                query_prompt,
                ranked_retrievals,
                gallery_anno_map,
                query_output_dir,
                topk=10,
                save_phrase_crops_flag=args.save_phrase_crops,
            )
            save_gt_positive_visualizations(
                gallery_results,
                gallery_list,
                gallery_anno_map,
                query_output_dir,
                save_phrase_crops_flag=args.save_phrase_crops,
            )
            save_query_log(
                query_anno,
                query_prompt,
                ranked_retrievals,
                gallery_list,
                gallery_results,
                query_output_dir,
            )



        all_query_results.append({
            "query_id": query_id,
            "query_prompt": query_prompt,
            "gallery_results": gallery_results,
            "eval": {
                "det_rate": float(det_rate),
                "ap": float(ap),
                "n_detected": int(n_detected),
                "n_with_score": int(n_with_score),
                "n_gallery": int(len(gallery_results)),
                "query_time_sec": float(q_elapsed),
                "text_encode_time_sec": float(text_encode_time),
                "reid_ap": float(reid_ap),
                "reid_top1": float(reid_accs[0]),
            },
        })

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Total: {num_eval_queries} queries in {total_time/3600:.1f}h")
    print(f"Average: {total_time/60/num_eval_queries:.1f}min/query")
    print(f"Full eval estimate ({len(all_queries)} queries): {total_time/num_eval_queries*len(all_queries)/3600:.1f}h")
    print(f"{'='*60}")

    print(f"\nSaving results to {args.output_dir}...")

    import pickle
    save_path = os.path.join(args.output_dir, f"all_query_results_{num_eval_queries}.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(all_query_results, f)
    print(f"Saved detailed per-query results to {save_path}")

    eval_summary = {
        "gallery_size": gallery_size,
        "num_queries": int(num_eval_queries),
        "det_rate_mean": float(np.mean([r["eval"]["det_rate"] for r in all_query_results])),
        "det_rate_std": float(np.std([r["eval"]["det_rate"] for r in all_query_results])),
        "ap_mean": float(np.mean([r["eval"]["ap"] for r in all_query_results])),
        "ap_std": float(np.std([r["eval"]["ap"] for r in all_query_results])),
        "n_detected_mean": float(np.mean([r["eval"]["n_detected"] for r in all_query_results])),
        "n_with_score_mean": float(np.mean([r["eval"]["n_with_score"] for r in all_query_results])),
        "reid_ap_mean": float(np.mean([r["eval"]["reid_ap"] for r in all_query_results])),
        "reid_ap_std": float(np.std([r["eval"]["reid_ap"] for r in all_query_results])),
        "reid_top1_mean": float(np.mean([r["eval"]["reid_top1"] for r in all_query_results])),
        "reid_top1_std": float(np.std([r["eval"]["reid_top1"] for r in all_query_results])),
        "queries": [
            {
                "query_id": r["query_id"],
                "query_prompt": r["query_prompt"],
                **r["eval"],
            }
            for r in all_query_results
        ],
    }
    summary_path = os.path.join(args.output_dir, f"query_eval_summary_{num_eval_queries}.json")
    with open(summary_path, "w") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"Saved per-query evaluation summary to {summary_path}")

    plot_path = os.path.join(args.output_dir, f"query_eval_distribution_{num_eval_queries}.png")
    create_query_eval_plots(eval_summary, plot_path)
    print(f"Saved per-query evaluation plot to {plot_path}")

    print("\nOverall mean detection performance across queries:")
    print(f"  Mean AP:                  {eval_summary['ap_mean']:.2%} +- {eval_summary['ap_std']:.2%}")
    print(f"  Mean Recall(det_rate):    {eval_summary['det_rate_mean']:.2%} +- {eval_summary['det_rate_std']:.2%}")
    print(f"  Mean detected images:     {eval_summary['n_detected_mean']:.1f}/{gallery_size}")
    print(f"  Mean positive-score imgs: {eval_summary['n_with_score_mean']:.1f}/{gallery_size}")

    print("\nOverall mean re-ID performance across queries:")
    print(f"  Mean re-ID mAP:           {eval_summary['reid_ap_mean']:.2%} +- {eval_summary['reid_ap_std']:.2%}")
    print(f"  Mean re-ID top1:          {eval_summary['reid_top1_mean']:.2%} +- {eval_summary['reid_top1_std']:.2%}")

    print("\nDone! Each query was evaluated independently, and the per-query detection distribution has been saved.")
