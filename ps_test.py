import argparse
import os
import sys
import json
from datasets.build import build_dataset
import pickle
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
from tqdm import tqdm

from torch.cuda.amp import autocast

from utils.eval_func import eval_detection

# =====================================================================
# Grounding DINO 유틸리티 함수들
# =====================================================================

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


def get_grounding_output(model, image, caption, box_threshold, text_threshold, device="cuda"):
    """
    Grounding DINO inference: 이미지 + 캡션 → bbox + phrase + confidence
    
    Returns:
        boxes_xyxy: (N, 4) numpy array, 절대 좌표 [x1, y1, x2, y2]
        phrases: list of str, 각 bbox에 매칭된 phrase
        confs: (N,) numpy array, 각 bbox의 confidence
    """
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."

    image = image.to(device)
    with torch.no_grad():

        with autocast():
            outputs = model(image[None], captions=[caption])

    logits = outputs["pred_logits"].sigmoid()[0]  # (nq, 256)
    boxes = outputs["pred_boxes"][0]              # (nq, 4) — cxcywh, 0~1

    # threshold 필터링
    logits_filt = logits.cpu().clone()
    boxes_filt = boxes.cpu().clone()
    filt_mask = logits_filt.max(dim=1)[0] > box_threshold
    logits_filt = logits_filt[filt_mask]
    boxes_filt = boxes_filt[filt_mask]

    # phrase 추출
    tokenizer = model.tokenizer
    tokenized = tokenizer(caption)
    
    phrases = []
    confs = []
    for logit, box in zip(logits_filt, boxes_filt):
        phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer)
        conf = logit.max().item()
        phrases.append(phrase)
        confs.append(conf)

    return boxes_filt, phrases, np.array(confs)


def boxes_cxcywh_to_xyxy(boxes, img_w, img_h):
    """
    Grounding DINO 출력 (0~1 정규화 cxcywh) → 절대 좌표 xyxy 변환
    """
    boxes = boxes.clone()
    boxes = boxes * torch.Tensor([img_w, img_h, img_w, img_h])
    boxes[:, :2] -= boxes[:, 2:] / 2  # cx,cy → x1,y1
    boxes[:, 2:] += boxes[:, :2]       # w,h → x2,y2
    return boxes.numpy()


# =====================================================================
# 스코어링 함수
# =====================================================================

# def compute_matching_score(person_boxes, phrase_boxes, phrase_confs, phrase_labels):
#     """
#     각 person bbox에 대해, 겹치는 phrase bbox들의 confidence 평균을 스코어로 계산.
    
#     Args:
#         person_boxes: (M, 4) — person bbox들 [x1,y1,x2,y2]
#         phrase_boxes: (K, 4) — phrase(속성) bbox들 [x1,y1,x2,y2]
#         phrase_confs: (K,) — phrase bbox들의 confidence
#         phrase_labels: list of str — phrase bbox들의 라벨
        
#     Returns:
#         scores: (M,) — 각 person bbox의 매칭 스코어
#     """
#     scores = np.zeros(len(person_boxes))
    
#     for i, p_box in enumerate(person_boxes):
#         matched_confs = []
#         for j, a_box in enumerate(phrase_boxes):
#             # phrase bbox 중심점이 person bbox 안에 있으면 "겹침"
#             cx = (a_box[0] + a_box[2]) / 2
#             cy = (a_box[1] + a_box[3]) / 2
#             if p_box[0] <= cx <= p_box[2] and p_box[1] <= cy <= p_box[3]:
#                 matched_confs.append(phrase_confs[j])
        
#         # 평균 confidence (0~1 범위)
#         if len(matched_confs) > 0:
#             scores[i] = np.mean(matched_confs)
#         else:
#             scores[i] = 0.0
    
#     return scores


def compute_matching_score(person_boxes, phrase_boxes, phrase_confs, phrase_labels, num_total_phrases):
    scores = np.zeros(len(person_boxes))
    
    for i, p_box in enumerate(person_boxes):
        matched_conf_sum = 0.0
        for j, a_box in enumerate(phrase_boxes):
            cx = (a_box[0] + a_box[2]) / 2
            cy = (a_box[1] + a_box[3]) / 2
            if p_box[0] <= cx <= p_box[2] and p_box[1] <= cy <= p_box[3]:
                matched_conf_sum += phrase_confs[j]
        
        # 전체 phrase 개수로 나눠서 정규화 (0~1 범위)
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


def plot_boxes_to_image(image_pil, tgt):
    H, W = tgt["size"]
    boxes = tgt["boxes"]
    labels = tgt["labels"]
    assert len(boxes) == len(labels), "boxes and labels must have same length"

    draw = ImageDraw.Draw(image_pil)
    mask = Image.new("L", image_pil.size, 0)
    mask_draw = ImageDraw.Draw(mask)

    # draw boxes and masks
    for box, label in zip(boxes, labels):
        # from 0..1 to 0..W, 0..H
        box = box * torch.Tensor([W, H, W, H])
        # from xywh to xyxy
        box[:2] -= box[2:] / 2
        box[2:] += box[:2]
        # random color
        color = tuple(np.random.randint(0, 255, size=3).tolist())
        # draw
        x0, y0, x1, y1 = box
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)

        draw.rectangle([x0, y0, x1, y1], outline=color, width=6)
        # draw.text((x0, y0), str(label), fill=color)

        font = ImageFont.load_default()
        if hasattr(font, "getbbox"):
            bbox = draw.textbbox((x0, y0), str(label), font)
        else:
            w, h = draw.textsize(str(label), font)
            bbox = (x0, y0, w + x0, y0 + h)
        # bbox = draw.textbbox((x0, y0), str(label))
        draw.rectangle(bbox, fill=color)
        draw.text((x0, y0), str(label), fill="white")

        mask_draw.rectangle([x0, y0, x1, y1], fill=255, width=6)

    return image_pil, mask

# =====================================================================
# 메인 실행
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser("TBPS Evaluation with Grounding DINO")
    parser.add_argument("--config_file", "-c", type=str, required=True)
    parser.add_argument("--checkpoint_path", "-p", type=str, required=True)
    parser.add_argument("--text_prompt", "-t", type=str, required=True,
                        help="Grounding prompt, e.g. 'black pants . white shirt . a man'")
    parser.add_argument("--dataset_root", type=str, default="/root/workplace/dataset/prw")
    parser.add_argument("--dataset", type=str, default="PRW")


    parser.add_argument("--output_dir", "-o", type=str, default="outputs/tbps_results")
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_vis", action="store_true", help="시각화 결과 저장")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ===== 1. 모델 로드 =====
    print("Loading Grounding DINO model...")
    model = load_model(args.config_file, args.checkpoint_path, device=args.device)
    model = model.to(args.device)

    # ===== 2. PRW 갤러리 + 쿼리 데이터셋 로드 =====
    print("Loading {} dataset...".format(args.dataset))
    gallery_set = build_dataset(root=args.dataset_root, dataset_name=args.dataset, split='gallery')
    query_set = build_dataset(root=args.dataset_root, dataset_name=args.dataset, split='query')

    gallery_annos = gallery_set.annotations
    print(f"  Gallery: {len(gallery_annos)} images")
    print(f"  Query:   {len(query_set.annotations)} queries")
    print(f"  Text prompt: {args.text_prompt}")

    # ===== 3. 갤러리 순회: 각 이미지에 text_prompt로 GD 추론 =====
    print("\nRunning Grounding DINO on gallery...")
    
    gallery_results = []  # 이미지별 결과 저장
    # model = model.half() 
    for idx, anno in enumerate(tqdm(gallery_annos, desc="Gallery inference")):
        img_name = anno["img_name"]
        img_path = anno["img_path"]


        # if img_name!='c3s2_001921.jpg':
        #     continue

        # print("hello")

        # 이미지 로드
        image_pil, image_tensor = load_image(img_path)
        img_w, img_h = image_pil.size

        # Grounding DINO 추론
        boxes_filt, phrases, confs = get_grounding_output(
            model, image_tensor, args.text_prompt,
            args.box_threshold, args.text_threshold,
            device=args.device
        )

        # 검출 결과가 없으면 빈 결과 저장
        if len(boxes_filt) == 0:
            gallery_results.append({
                "img_name": img_name,
                "person_boxes": np.array([]),
                "person_scores": np.array([]),
            })
            continue

        # cxcywh(0~1) → xyxy(절대좌표) 변환
        boxes_xyxy = boxes_cxcywh_to_xyxy(boxes_filt, img_w, img_h)

        # person bbox와 phrase bbox 분리
        person_boxes, person_confs, phrase_boxes, phrase_confs, phrase_labels = \
            separate_person_and_phrases(boxes_xyxy, phrases, confs)

        # 스코어링: 각 person bbox에 겹치는 phrase의 conf 평균
        # print("phrase_labels == ",phrase_labels)
        if len(person_boxes) > 0 and len(phrase_boxes) > 0:
            match_scores = compute_matching_score(
                person_boxes, phrase_boxes, phrase_confs, phrase_labels, num_total_phrases=len(phrase_labels)
            )
        elif len(person_boxes) > 0:
            match_scores = np.zeros(len(person_boxes))
        else:
            match_scores = np.array([])
            person_boxes = np.array([])

        # person_boxes를 (M, 5)로 만들기: [x1, y1, x2, y2, det_conf]
        if len(person_boxes) > 0:
            person_boxes_with_score = np.concatenate(
                [person_boxes, person_confs.reshape(-1, 1)], axis=1
            )
        else:
            person_boxes_with_score = np.array([])

        gallery_results.append({
            "img_name": img_name,
            "person_boxes": person_boxes_with_score,  # (M, 5) — detection eval용
            "person_scores": match_scores,             # (M,) — person search eval용
        })

        # 시각화 (선택) — cv2 기반
        # if args.save_vis and idx < 20:
        if args.save_vis and idx%20==0:

            import cv2
            vis_img = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

            # phrase bbox (노랑)
            for box, label, conf in zip(phrase_boxes, phrase_labels, phrase_confs):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                text = f"{label}({conf:.2f})"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(vis_img, (x1, y1 - th - 10), (x1 + tw, y1), (0, 255, 255), -1)
                cv2.putText(vis_img, text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

            # ★★★ 여기부터 교체 ★★★
            # person bbox (초록/빨강) + person conf + 스코어
            for box, score, p_conf in zip(person_boxes, match_scores, person_confs):
                x1, y1, x2, y2 = map(int, box)
                color = (0, 200, 0) if score > 0 else (0, 0, 200)
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 4)
                
                # person confidence (상단)
                text_top = f"a person({p_conf:.2f})"
                (tw, th), _ = cv2.getTextSize(text_top, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(vis_img, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                cv2.putText(vis_img, text_top, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # matching score (하단)
                text_bot = f"SCORE={score:.2f}"
                (tw, th), _ = cv2.getTextSize(text_bot, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
                cv2.rectangle(vis_img, (x1, y2), (x1 + tw + 8, y2 + th + 16), color, -1)
                cv2.putText(vis_img, text_bot, (x1 + 4, y2 + th + 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            # ★★★ 여기까지 교체 ★★★

            cv2.imwrite(os.path.join(args.output_dir, f"vis_{img_name}"), vis_img)

    # ===== 4. 결과 저장 =====
    print(f"\nSaving results to {args.output_dir}...")
    
    # numpy 결과를 pickle로 저장 (evaluate.py에서 로드)
    import pickle
    save_path = os.path.join(args.output_dir, "gallery_results.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(gallery_results, f)
    print(f"  Saved {len(gallery_results)} gallery results to {save_path}")

    # 통계 출력
    n_detected = sum(1 for r in gallery_results if len(r["person_boxes"]) > 0)
    n_with_score = sum(1 for r in gallery_results if len(r["person_scores"]) > 0 and r["person_scores"].max() > 0)
    print(f"\n  Gallery images with person detected: {n_detected}/{len(gallery_results)}")
    print(f"  Gallery images with score > 0:       {n_with_score}/{len(gallery_results)}")
    print(f"\n  Done! Next step: run evaluate.py with these results.")



    # gallery_dets = gallery_results
    # precision, recall = eval_detection(gallery_set, gallery_dets, det_thresh=0.01)

    load_path = os.path.join(args.output_dir, "gallery_results.pkl")
    print(f"\nLoading results from {load_path}...")
    with open(load_path, "rb") as f:
        gallery_results = pickle.load(f)
    print(f"  Loaded {len(gallery_results)} gallery results")

    # gallery_results → eval_detection 포맷 변환
    # eval_detection은 list of ndarray (N, 5) [x1,y1,x2,y2,score] 를 기대
    gallery_dets = []
    for r in gallery_results:
        if len(r["person_boxes"]) > 0:
            gallery_dets.append(r["person_boxes"])  # 이미 (M, 5) 포맷
        else:
            gallery_dets.append([])

    det_rate, ap = eval_detection(gallery_set, gallery_dets, det_thresh=0.01)

