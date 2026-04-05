import argparse
import os
import sys
import json
import re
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
from utils.ops import nms_person_boxes, compute_matching_score_advanced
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
        return image_tensor, anno["img_name"], img_w, img_h

def collate_fn(batch):
    """배치 내 이미지 크기가 다르므로 리스트로 반환"""
    images, names, widths, heights = zip(*batch)
    return list(images), list(names), list(widths), list(heights)


def normalize_caption(caption):
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."
    return caption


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
#     scores = np.zeros(len(person_boxes))
    
#     for i, p_box in enumerate(person_boxes):
#         matched_conf_sum = 0.0
#         for j, a_box in enumerate(phrase_boxes):
#             cx = (a_box[0] + a_box[2]) / 2
#             cy = (a_box[1] + a_box[3]) / 2
#             if p_box[0] <= cx <= p_box[2] and p_box[1] <= cy <= p_box[3]:
#                 matched_conf_sum += phrase_confs[j]
        
#         # 전체 phrase 개수로 나눠서 정규화 (0~1 범위)
#         scores[i] = matched_conf_sum / num_total_phrases if num_total_phrases > 0 else 0.0
    
#     return scores

# def compute_matching_score_fixed(person_boxes, phrase_boxes, phrase_confs, phrase_labels, phrases):

#     scores = np.zeros(len(person_boxes))

#     for i, p_box in enumerate(person_boxes):
#         per_phrase_scores = []

#         for phrase in phrases:
#             max_conf = 0.0

#             for j, a_box in enumerate(phrase_boxes):
#                 if phrase_labels[j] != phrase:
#                     continue

#                 cx = (a_box[0] + a_box[2]) / 2
#                 cy = (a_box[1] + a_box[3]) / 2

#                 if p_box[0] <= cx <= p_box[2] and p_box[1] <= cy <= p_box[3]:
#                     max_conf = max(max_conf, phrase_confs[j])

#             per_phrase_scores.append(max_conf)

#         scores[i] = np.mean(per_phrase_scores) if len(per_phrase_scores) > 0 else 0.0

#     return scores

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

#     scores = np.zeros(len(person_boxes))

#     for i, p_box in enumerate(person_boxes):
#         matched_conf_sum = 0.0
#         for j, a_box in enumerate(phrase_boxes):
#             iou = compute_iou(p_box, a_box)
#             if iou > 0:
#                 matched_conf_sum += phrase_confs[j]

#         scores[i] = matched_conf_sum / num_total_phrases if num_total_phrases > 0 else 0.0

#     return scores


def compute_matching_score(person_boxes, phrase_boxes, phrase_confs, phrase_labels, num_total_phrases):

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

    # 각 phrase detection → 가장 IoU 높은 person에게 독점 할당
    # person_assigned_confs[i] = person i에게 할당된 (phrase_label, conf) 리스트
    person_assigned_confs = [[] for _ in range(len(person_boxes))]

    for j, a_box in enumerate(phrase_boxes):
        ious = [compute_iou(p_box, a_box) for p_box in person_boxes]
        best_person = int(np.argmax(ious))
        if ious[best_person] > 0:  # 아무도 안 겹치면 버림
            person_assigned_confs[best_person].append((phrase_labels[j], phrase_confs[j]))

    scores = np.zeros(len(person_boxes))
    for i in range(len(person_boxes)):
        # 같은 phrase 중복 할당 시 max conf만 사용
        phrase_best = {}
        for label, conf in person_assigned_confs[i]:
            if label not in phrase_best or conf > phrase_best[label]:
                phrase_best[label] = conf
        
        matched_conf_sum = sum(phrase_best.values())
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


def _draw_histogram(draw, values, panel_box, title, color, bins=10, value_range=(0.0, 1.0)):
    x0, y0, x1, y1 = panel_box
    pad = 28
    left = x0 + pad + 18
    right = x1 - pad
    top = y0 + pad + 22
    bottom = y1 - pad - 24

    draw.rounded_rectangle(panel_box, radius=18, fill=(248, 249, 251), outline=(210, 214, 220), width=2)
    draw.text((x0 + pad, y0 + pad - 2), title, fill=(25, 30, 36))
    draw.line((left, top, left, bottom), fill=(110, 118, 129), width=2)
    draw.line((left, bottom, right, bottom), fill=(110, 118, 129), width=2)

    if len(values) == 0:
        draw.text((left + 20, top + 20), "No data", fill=(120, 120, 120))
        return

    hist, edges = np.histogram(values, bins=bins, range=value_range)
    max_count = int(hist.max()) if hist.max() > 0 else 1
    bar_gap = 6
    width = right - left
    height = bottom - top
    bar_width = max(8, int((width - bar_gap * (bins - 1)) / bins))

    for i, count in enumerate(hist):
        bx0 = left + i * (bar_width + bar_gap)
        bx1 = bx0 + bar_width
        bar_h = 0 if max_count == 0 else (count / max_count) * (height - 10)
        by0 = bottom - bar_h
        draw.rectangle((bx0, by0, bx1, bottom), fill=color)
        draw.text((bx0, bottom + 6), f"{edges[i]:.1f}", fill=(90, 98, 108))
        if count > 0:
            draw.text((bx0 + 2, by0 - 14), str(int(count)), fill=(60, 66, 74))

    draw.text((left - 10, top - 8), str(max_count), fill=(90, 98, 108))
    draw.text((right - 28, bottom + 6), f"{value_range[1]:.1f}", fill=(90, 98, 108))


def _draw_scatter(draw, xs, ys, panel_box, title, color, x_label="Recall", y_label="AP"):
    x0, y0, x1, y1 = panel_box
    pad = 28
    left = x0 + pad + 18
    right = x1 - pad
    top = y0 + pad + 22
    bottom = y1 - pad - 24

    draw.rounded_rectangle(panel_box, radius=18, fill=(248, 249, 251), outline=(210, 214, 220), width=2)
    draw.text((x0 + pad, y0 + pad - 2), title, fill=(25, 30, 36))
    draw.line((left, top, left, bottom), fill=(110, 118, 129), width=2)
    draw.line((left, bottom, right, bottom), fill=(110, 118, 129), width=2)
    draw.text((right - 40, bottom + 6), x_label, fill=(90, 98, 108))
    draw.text((left - 4, top - 16), y_label, fill=(90, 98, 108))

    for tick in np.linspace(0.0, 1.0, 6):
        px = left + tick * (right - left)
        py = bottom - tick * (bottom - top)
        draw.line((px, bottom, px, bottom + 5), fill=(110, 118, 129), width=1)
        draw.line((left - 5, py, left, py), fill=(110, 118, 129), width=1)
        draw.text((px - 8, bottom + 8), f"{tick:.1f}", fill=(90, 98, 108))
        draw.text((left - 28, py - 6), f"{tick:.1f}", fill=(90, 98, 108))

    if len(xs) == 0:
        draw.text((left + 20, top + 20), "No data", fill=(120, 120, 120))
        return

    for x, y in zip(xs, ys):
        px = left + float(np.clip(x, 0.0, 1.0)) * (right - left)
        py = bottom - float(np.clip(y, 0.0, 1.0)) * (bottom - top)
        r = 4
        draw.ellipse((px - r, py - r, px + r, py + r), fill=color, outline=(255, 255, 255))


def create_query_eval_plots(eval_summary, output_path):
    queries = eval_summary.get("queries", [])
    aps = [q["ap"] for q in queries]
    recalls = [q["det_rate"] for q in queries]
    detected_ratios = [q["n_detected"] / max(q["n_gallery"], 1) for q in queries]
    score_ratios = [q["n_with_score"] / max(q["n_gallery"], 1) for q in queries]

    image = Image.new("RGB", (1600, 1200), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    draw.text((60, 40), f"Query-wise Detection Distribution ({eval_summary['num_queries']} queries)", fill=(22, 26, 31))
    draw.text(
        (60, 78),
        (
            f"AP mean={eval_summary['ap_mean']:.3f}  std={eval_summary['ap_std']:.3f}    "
            f"Recall mean={eval_summary['det_rate_mean']:.3f}  std={eval_summary['det_rate_std']:.3f}"
        ),
        fill=(92, 100, 112),
    )

    _draw_histogram(draw, aps, (60, 140, 780, 620), "AP Histogram", (58, 134, 255))
    _draw_histogram(draw, recalls, (820, 140, 1540, 620), "Recall Histogram", (38, 166, 91))
    _draw_scatter(draw, recalls, aps, (60, 660, 780, 1140), "AP vs Recall", (242, 99, 84))
    _draw_histogram(draw, detected_ratios, (820, 660, 1540, 1140), "Detected Image Ratio Histogram", (240, 173, 78))

    score_mean = float(np.mean(score_ratios)) if score_ratios else 0.0
    detect_mean = float(np.mean(detected_ratios)) if detected_ratios else 0.0
    draw.text((860, 1085), f"Detected image ratio mean: {detect_mean:.3f}", fill=(80, 88, 98))
    draw.text((860, 1110), f"Positive score image ratio mean: {score_mean:.3f}", fill=(80, 88, 98))

    image.save(output_path)


def sanitize_filename(name):
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))
    return sanitized.strip("._") or "query"


def clip_box_xyxy(box, image_size):
    width, height = image_size
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0, min(int(round(x1)), max(width - 1, 0)))
    y1 = max(0, min(int(round(y1)), max(height - 1, 0)))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return (x1, y1, x2, y2)


def draw_box_with_text(image, box, text, color, width=4):
    draw = ImageDraw.Draw(image)
    box = clip_box_xyxy(box, image.size)
    draw.rectangle(box, outline=color, width=width)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    if font is not None:
        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
    else:
        text_w = max(40, 7 * len(text))
        text_h = 14

    x1, y1, _, _ = box
    text_x = x1
    text_y = max(0, y1 - text_h - 6)
    bg_box = (text_x, text_y, text_x + text_w + 8, text_y + text_h + 6)
    draw.rectangle(bg_box, fill=color)
    draw.text((text_x + 4, text_y + 3), text, fill=(255, 255, 255), font=font)
    return image


def draw_phrase_boxes(image, phrase_boxes, phrase_confs, phrase_labels, color=(243, 156, 18)):
    if phrase_boxes is None or len(phrase_boxes) == 0:
        return image

    for box, conf, label in zip(phrase_boxes, phrase_confs, phrase_labels):
        phrase_label = str(label).strip() if label is not None else "phrase"
        if not phrase_label:
            phrase_label = "phrase"
        if len(phrase_label) > 36:
            phrase_label = phrase_label[:33] + "..."
        draw_box_with_text(image, box, f"{phrase_label} | {float(conf):.3f}", color, width=2)
    return image


def normalize_phrase_text(text):
    return " ".join(str(text).lower().strip().rstrip(".").split())


def extract_expected_phrases(query_prompt):
    normalized = normalize_caption(query_prompt)
    return [part.strip() for part in normalized.split(".") if part.strip()]


def get_raw_phrase_data(item_or_result):
    return (
        np.asarray(item_or_result.get("raw_phrase_boxes", item_or_result.get("phrase_boxes", np.empty((0, 4)))), dtype=np.float32),
        np.asarray(item_or_result.get("raw_phrase_confs", item_or_result.get("phrase_confs", np.empty((0,)))), dtype=np.float32),
        list(item_or_result.get("raw_phrase_labels", item_or_result.get("phrase_labels", []))),
    )


def collect_phrase_details(expected_phrases, phrase_boxes, phrase_confs, phrase_labels, gt_box=None):
    normalized_labels = [normalize_phrase_text(label) for label in phrase_labels]
    details = []

    for phrase in expected_phrases:
        normalized_phrase = normalize_phrase_text(phrase)
        matched_inds = [idx for idx, label in enumerate(normalized_labels) if label == normalized_phrase]

        if matched_inds:
            best_idx = max(matched_inds, key=lambda idx: float(phrase_confs[idx]))
            box = np.asarray(phrase_boxes[best_idx], dtype=np.float32)
            conf = float(phrase_confs[best_idx])
            gt_iou = 0.0 if gt_box is None else float(_compute_iou(box, gt_box))
            details.append({
                "phrase": phrase,
                "conf": conf,
                "box": box,
                "gt_iou": gt_iou,
            })
        else:
            details.append({
                "phrase": phrase,
                "conf": 0.0,
                "box": None,
                "gt_iou": 0.0,
            })

    return details


def build_phrase_conf_suffix(expected_phrases, phrase_details, max_len=120):
    parts = []
    for phrase, detail in zip(expected_phrases, phrase_details):
        phrase_name = sanitize_filename(normalize_phrase_text(phrase).replace(" ", "-"))[:12] or "phrase"
        parts.append(f"{phrase_name}-{detail['conf']:.3f}")

    if not parts:
        return "phr_none"

    suffix = "phr_" + "__".join(parts)
    return sanitize_filename(suffix)[:max_len]


def format_box(box):
    if box is None:
        return "None"
    return "[" + ", ".join(f"{float(v):.1f}" for v in box) + "]"


def build_rank_output_name(rank, is_tp, match_score, img_name, phrase_suffix):
    base_name = os.path.splitext(os.path.basename(img_name))[0]
    score_name = sanitize_filename(f"{match_score:.3f}")
    return (
        f"rank_{rank:03d}_{'tp' if is_tp else 'fp'}_score_{score_name}_"
        f"{sanitize_filename(base_name)}_{phrase_suffix}.jpg"
    )


def save_phrase_crops(image, item_stem, phrase_boxes, phrase_confs, phrase_labels, query_output_dir):
    if phrase_boxes is None or len(phrase_boxes) == 0:
        return

    crop_dir = os.path.join(query_output_dir, "phrase_crops")
    os.makedirs(crop_dir, exist_ok=True)
    prefix_match = re.match(r"^(.*?_score_[0-9.]+)", item_stem)
    item_prefix = prefix_match.group(1) if prefix_match is not None else item_stem

    for idx, (box, conf, label) in enumerate(zip(phrase_boxes, phrase_confs, phrase_labels), start=1):
        crop_box = clip_box_xyxy(box, image.size)
        if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
            continue

        phrase_label = sanitize_filename(normalize_phrase_text(label).replace(" ", "-"))[:20] or "phrase"
        conf_name = sanitize_filename(f"{float(conf):.3f}")
        crop = image.crop(crop_box)
        crop_name = f"{item_prefix}_{phrase_label}-{conf_name}.jpg"
        crop.save(os.path.join(crop_dir, crop_name))


def append_log_entry(log_lines, header, item_name, expected_phrases, phrase_details, det_box=None, gt_box=None):
    detected_count = sum(1 for detail in phrase_details if detail["conf"] > 0)
    total_count = len(expected_phrases)
    det_gt_iou = 0.0 if det_box is None or gt_box is None else float(_compute_iou(det_box, gt_box))

    log_lines.append(header)
    log_lines.append(f"item: {item_name}")
    log_lines.append(f"expected_phrases_detected: {detected_count}/{total_count}")
    log_lines.append(f"det_box: {format_box(det_box)}")
    log_lines.append(f"gt_box: {format_box(gt_box)}")
    log_lines.append(f"det_vs_gt_iou: {det_gt_iou:.3f}")

    for detail in phrase_details:
        phrase_box = detail["box"]
        phrase_det_iou = 0.0 if phrase_box is None or det_box is None else float(_compute_iou(phrase_box, det_box))
        log_lines.append(
            f"  phrase='{detail['phrase']}' conf={detail['conf']:.3f} phrase_box={format_box(phrase_box)} "
            f"phrase_vs_det_iou={phrase_det_iou:.3f} phrase_vs_gt_iou={detail['gt_iou']:.3f}"
        )

    log_lines.append("")


def save_query_log(query_anno, query_prompt, ranked_retrievals, gallery_list, gallery_results, query_output_dir):
    expected_phrases = extract_expected_phrases(query_prompt)
    name2res = {r["img_name"]: r for r in gallery_results}
    positive_gt_map = {}
    for item in gallery_list:
        img_name = item[0][0]
        gt = item[1][0]
        if gt.size == 0:
            continue
        gt = gt.astype(np.float32)
        gt[2:] += gt[:2]
        positive_gt_map[img_name] = gt

    log_lines = []
    log_lines.append(f"query_img: {query_anno.get('img_name', os.path.basename(query_anno['img_path']))}")
    log_lines.append(f"query_prompt: {query_prompt}")
    log_lines.append(f"expected_phrases ({len(expected_phrases)}): {expected_phrases}")
    log_lines.append(f"num_ranked_retrievals: {len(ranked_retrievals)}")
    log_lines.append(f"num_gt_positives: {len(positive_gt_map)}")
    log_lines.append("")
    log_lines.append("[Ranked Retrievals]")

    for rank, item in enumerate(ranked_retrievals, start=1):
        raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels = get_raw_phrase_data(item)
        phrase_details = collect_phrase_details(
            expected_phrases,
            raw_phrase_boxes,
            raw_phrase_confs,
            raw_phrase_labels,
            gt_box=item.get("gt_box"),
        )
        phrase_suffix = build_phrase_conf_suffix(expected_phrases, phrase_details)
        item_name = build_rank_output_name(rank, bool(item["label"]), item["match_score"], item["img_name"], phrase_suffix)
        header = (
            f"rank={rank:03d} status={'TP' if item['label'] else 'FP'} match_score={float(item['match_score']):.3f} "
            f"det_score={float(item.get('det_score', 0.0)):.3f} img={item['img_name']} gt_positive={item['gt_box'] is not None}"
        )
        append_log_entry(log_lines, header, item_name, expected_phrases, phrase_details, item.get("det_box"), item.get("gt_box"))

    log_lines.append("[GT Positives]")
    for pos_idx, item in enumerate(gallery_list, start=1):
        img_name = item[0][0]
        gt = item[1][0]
        if gt.size == 0:
            continue

        gt = gt.astype(np.float32)
        gt[2:] += gt[:2]
        result = name2res.get(img_name, None)
        det_box = None
        best_score = 0.0
        status = "no_det"

        raw_phrase_boxes = np.empty((0, 4), dtype=np.float32)
        raw_phrase_confs = np.empty((0,), dtype=np.float32)
        raw_phrase_labels = []
        if result is not None:
            raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels = get_raw_phrase_data(result)

            if len(result["person_boxes"]) > 0:
                det_boxes = np.asarray(result["person_boxes"][:, :4], dtype=np.float32)
                det_scores = np.asarray(result["person_scores"], dtype=np.float32)
                ious = np.asarray([_compute_iou(det_box_i, gt) for det_box_i in det_boxes], dtype=np.float32)
                matched_inds = np.where(ious >= 0.5)[0]

                if len(matched_inds) > 0:
                    best_idx = matched_inds[np.argmax(det_scores[matched_inds])]
                    status = "matched"
                else:
                    best_idx = int(np.argmax(det_scores))
                    status = "no_match"

                det_box = det_boxes[best_idx]
                best_score = float(det_scores[best_idx])

        phrase_details = collect_phrase_details(expected_phrases, raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels, gt_box=gt)
        item_name = f"positive_{pos_idx:03d}_{status}_score_{best_score:.3f}_{sanitize_filename(os.path.splitext(os.path.basename(img_name))[0])}.jpg"
        header = f"positive_idx={pos_idx:03d} status={status} match_score={best_score:.3f} img={img_name}"
        append_log_entry(log_lines, header, item_name, expected_phrases, phrase_details, det_box, gt)

    with open(os.path.join(query_output_dir, "log.txt"), "w") as f:
        f.write("\n".join(log_lines))


def save_query_topk_visualizations(query_anno, query_prompt, ranked_retrievals, gallery_anno_map, query_output_dir, topk=10, save_phrase_crops_flag=False):
    os.makedirs(query_output_dir, exist_ok=True)
    expected_phrases = extract_expected_phrases(query_prompt)

    query_image = Image.open(query_anno["img_path"]).convert("RGB")
    query_box = query_anno["boxes"][0]
    query_img_name = query_anno.get("img_name", os.path.basename(query_anno["img_path"]))

    query_scene = query_image.copy()
    draw_box_with_text(query_scene, query_box, f"query | {query_img_name}", (56, 132, 255))
    query_scene.save(
        os.path.join(
            query_output_dir,
            f"query_scene_{sanitize_filename(os.path.splitext(query_img_name)[0])}.jpg",
        )
    )

    crop_box = clip_box_xyxy(query_box, query_image.size)
    query_crop = query_image.crop(crop_box)
    query_crop.save(os.path.join(query_output_dir, "query_crop.jpg"))

    for rank, item in enumerate(ranked_retrievals[:topk], start=1):
        img_name = item["img_name"]
        gallery_anno = gallery_anno_map.get(img_name)
        if gallery_anno is None:
            continue

        gallery_image = Image.open(gallery_anno["img_path"]).convert("RGB")
        draw_phrase_boxes(
            gallery_image,
            *get_raw_phrase_data(item),
        )
        is_tp = bool(item["label"])
        pred_color = (46, 184, 92) if is_tp else (231, 76, 60)
        pred_text = f"rank {rank} | {'TP' if is_tp else 'FP'} | score {item['match_score']:.3f}"
        draw_box_with_text(gallery_image, item["det_box"], pred_text, pred_color)

        if item["gt_box"] is not None:
            draw_box_with_text(gallery_image, item["gt_box"], "gt", (52, 73, 94), width=3)

        raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels = get_raw_phrase_data(item)
        phrase_details = collect_phrase_details(
            expected_phrases,
            raw_phrase_boxes,
            raw_phrase_confs,
            raw_phrase_labels,
            gt_box=item.get("gt_box"),
        )
        phrase_suffix = build_phrase_conf_suffix(expected_phrases, phrase_details)
        output_name = build_rank_output_name(rank, is_tp, item["match_score"], img_name, phrase_suffix)
        gallery_image.save(os.path.join(query_output_dir, output_name))

        if save_phrase_crops_flag:
            save_phrase_crops(
                Image.open(gallery_anno["img_path"]).convert("RGB"),
                os.path.splitext(output_name)[0],
                raw_phrase_boxes,
                raw_phrase_confs,
                raw_phrase_labels,
                query_output_dir,
            )


def save_gt_positive_visualizations(gallery_results, gallery_list, gallery_anno_map, query_output_dir, save_phrase_crops_flag=False):
    os.makedirs(query_output_dir, exist_ok=True)

    name2res = {r["img_name"]: r for r in gallery_results}

    for pos_idx, item in enumerate(gallery_list, start=1):
        img_name = item[0][0]
        gt = item[1][0]
        if gt.size == 0:
            continue

        gallery_anno = gallery_anno_map.get(img_name)
        if gallery_anno is None:
            continue

        gt = gt.astype(np.float32)
        gt[2:] += gt[:2]

        gallery_image = Image.open(gallery_anno["img_path"]).convert("RGB")
        draw_box_with_text(gallery_image, gt, "gt positive", (41, 128, 185), width=4)

        result = name2res.get(img_name)
        status = "no_det"
        best_score = None

        if result is not None:
            draw_phrase_boxes(
                gallery_image,
                *get_raw_phrase_data(result),
            )

        if result is not None and len(result["person_boxes"]) > 0:
            det_boxes = np.asarray(result["person_boxes"][:, :4], dtype=np.float32)
            det_scores = np.asarray(result["person_scores"], dtype=np.float32)

            ious = np.asarray([_compute_iou(det_box, gt) for det_box in det_boxes], dtype=np.float32)
            matched_inds = np.where(ious >= 0.5)[0]

            if len(matched_inds) > 0:
                best_match_idx = matched_inds[np.argmax(det_scores[matched_inds])]
                best_score = float(det_scores[best_match_idx])
                best_iou = float(ious[best_match_idx])
                status = "matched"
                draw_box_with_text(
                    gallery_image,
                    det_boxes[best_match_idx],
                    f"matched score {best_score:.3f} | IoU {best_iou:.2f}",
                    (46, 184, 92),
                    width=4,
                )
            else:
                best_idx = int(np.argmax(det_scores))
                best_score = float(det_scores[best_idx])
                best_iou = float(ious[best_idx])
                status = "no_match"
                draw_box_with_text(
                    gallery_image,
                    det_boxes[best_idx],
                    f"best pred {best_score:.3f} | IoU {best_iou:.2f}",
                    (231, 76, 60),
                    width=4,
                )

        base_name = os.path.splitext(os.path.basename(img_name))[0]
        score_text = "none" if best_score is None else f"{best_score:.3f}"
        output_name = (
            f"positive_{pos_idx:03d}_{status}_score_{sanitize_filename(score_text)}_"
            f"{sanitize_filename(base_name)}.jpg"
        )
        gallery_image.save(os.path.join(query_output_dir, output_name))

        if save_phrase_crops_flag and result is not None:
            raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels = get_raw_phrase_data(result)
            save_phrase_crops(
                Image.open(gallery_anno["img_path"]).convert("RGB"),
                os.path.splitext(output_name)[0],
                raw_phrase_boxes,
                raw_phrase_confs,
                raw_phrase_labels,
                query_output_dir,
            )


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
    # exit


    # for q_idx in range(num_eval_queries):

    #     # if q_idx%50!=0:
    #     #     continue
    #     # if q_idx!=80:
    #     #     continue
    #     q_start = time.time()
    #     proto_query = protoc["Query"][q_idx]
    #     proto_img = proto_query["imname"][0,0][0]

    #     # 🔥 query_set에서 matching 찾기
    #     query_anno = next(
    #         q for q in query_set.annotations
    #         if q["img_name"] == proto_img
    #     )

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
        #     continue

        # query = next(q for q in all_queries if q["pic_path"] == proto_img)


        # 수정: 없으면 스킵
        query_match = [q for q in all_queries if q["pic_path"] == proto_img]
        if not query_match:
            print(f"  [SKIP] {proto_img} not in phrase JSON")
            continue
        query = query_match[0]

        query_id = query["id"]
        # query_prompt = query["grounding_prompt"]

        query_prompt = query["grounding_prompt_desc1"]

        # query_prompt = query["grounding_prompt_desc1_no_color"]

        
        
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
            collate_fn=collate_fn,
        )

        gallery_results = []


        for batch_images, batch_names, batch_widths, batch_heights in tqdm(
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

            for (boxes_filt, phrases, confs), img_name, img_w, img_h in \
                zip(batch_outputs, batch_names, batch_widths, batch_heights):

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

                
                # num_query_phrases = len(query["phrases_per_desc"][0])

                # num_query_phrases = len(phrase_labels)
                # num_query_phrases = len(set(phrase_labels)) 

                num_query_phrases = len([p for p in normalized_query_prompt.split(" . ") 
                         if p.strip().rstrip('.') and p.strip().rstrip('.') != "a person"])
                if len(person_boxes) > 0 and len(phrase_boxes) > 0:
                    match_scores = compute_matching_score(
                        person_boxes, phrase_boxes,
                        phrase_confs, phrase_labels,
                        num_total_phrases=num_query_phrases
                
                    )
                    # if img_name == "s11605.jpg":
                    #     print("img_name == ",img_name)
                    #     print("phrase_labels == ",set(phrase_labels))
                    #     print("non-overlaped phrase_labels == ",set(phrase_labels))
                    #     print("phrase_confs == ",phrase_confs)

                    #     print("match_scores == ",match_scores)
                    #     a=10

                    # if (img_name == "s11532.jpg") or (img_name == "s5646.jpg"):
                    #     print("img_name == ",img_name)
                    #     print("phrase_labels == ",set(phrase_labels))
                    #     print("non-overlaped phrase_labels == ",set(phrase_labels))
                    #     print("phrase_confs == ",phrase_confs)

                    #     print("match_scores == ",match_scores)

                    # match_scores = compute_matching_score_fixed(person_boxes, phrase_boxes, phrase_confs, phrase_labels, phrases)

                    # match_scores = compute_matching_score_advanced(person_boxes, phrase_boxes, phrase_confs, phrase_labels, phrases)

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
                    "raw_phrase_boxes": np.asarray(boxes_xyxy, dtype=np.float32),
                    "raw_phrase_confs": np.asarray(confs, dtype=np.float32),
                    "raw_phrase_labels": list(phrases),
                })

        gallery_dets = convert_gallery_results_to_dets(gallery_results)
        # det_rate, ap = eval_detection(gallery_set, gallery_dets, det_thresh=0.01)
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
