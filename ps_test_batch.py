import argparse
import os
import sys
import json
from datasets.build import build_dataset
import pickle
import numpy as np
import torch
import time
import json
from PIL import Image, ImageDraw, ImageFont

import groundingdino.datasets.transforms as T
from groundingdino.models import build_model
from groundingdino.util import box_ops
from groundingdino.util.slconfig import SLConfig
from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
from tqdm import tqdm

from torch.cuda.amp import autocast

from utils.eval_func import eval_detection
from groundingdino.util.misc import nested_tensor_from_tensor_list as NestedTensor
# =====================================================================
# Grounding DINO 유틸리티 함수들
# =====================================================================

from groundingdino.util.misc import NestedTensor

def get_grounding_output_batch(model, images, caption, box_threshold, text_threshold, device="cuda"):
    """
    배치 추론: 여러 이미지 + 동일 캡션 → 이미지별 결과
    
    Args:
        images: list of tensor (각각 3, H_i, W_i)
    Returns:
        list of (boxes_filt, phrases, confs)
    """
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."

    batch_size = len(images)
    
    # 배치 내 최대 크기로 패딩
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)
    
    padded = torch.zeros(batch_size, 3, max_h, max_w, device=device)
    mask = torch.ones(batch_size, max_h, max_w, dtype=torch.bool, device=device)
    
    for i, img in enumerate(images):
        _, h, w = img.shape
        padded[i, :, :h, :w] = img.to(device)
        mask[i, :h, :w] = False
    
    captions = [caption] * batch_size
    
    with torch.no_grad():
        with autocast():
            outputs = model(NestedTensor(padded, mask), captions=captions)
    
    logits = outputs["pred_logits"].sigmoid()  # (B, nq, 256)
    boxes = outputs["pred_boxes"]               # (B, nq, 4)
    
    tokenizer = model.tokenizer
    tokenized = tokenizer(caption)
    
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
            phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer)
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


# def get_grounding_output(model, image, caption, box_threshold, text_threshold, device="cuda"):
#     """
#     Grounding DINO inference: 이미지 + 캡션 → bbox + phrase + confidence
    
#     Returns:
#         boxes_xyxy: (N, 4) numpy array, 절대 좌표 [x1, y1, x2, y2]
#         phrases: list of str, 각 bbox에 매칭된 phrase
#         confs: (N,) numpy array, 각 bbox의 confidence
#     """
#     caption = caption.lower().strip()
#     if not caption.endswith("."):
#         caption = caption + "."

#     image = image.to(device)
#     with torch.no_grad():

#         with autocast():
#             outputs = model(image[None], captions=[caption])

#     logits = outputs["pred_logits"].sigmoid()[0]  # (nq, 256)
#     boxes = outputs["pred_boxes"][0]              # (nq, 4) — cxcywh, 0~1

#     # threshold 필터링
#     logits_filt = logits.cpu().clone()
#     boxes_filt = boxes.cpu().clone()
#     filt_mask = logits_filt.max(dim=1)[0] > box_threshold
#     logits_filt = logits_filt[filt_mask]
#     boxes_filt = boxes_filt[filt_mask]

#     # phrase 추출
#     tokenizer = model.tokenizer
#     tokenized = tokenizer(caption)
    
#     phrases = []
#     confs = []
#     for logit, box in zip(logits_filt, boxes_filt):
#         phrase = get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer)
#         conf = logit.max().item()
#         phrases.append(phrase)
#         confs.append(conf)

#     return boxes_filt, phrases, np.array(confs)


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
    
    
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--output_dir", "-o", type=str, default="outputs/tbps_results")
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_vis", action="store_true", help="시각화 결과 저장")

    parser.add_argument("--phrase_json", type=str, required=True,
                        help="path to phrase JSON (e.g. prw_tbps_phrases.json)")
    parser.add_argument("--num_queries", type=int, default=500,
                        help="number of queries to evaluate")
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

    # ===== 3. DataLoader로 갤러리 배치 추론 =====
    print("\nRunning Grounding DINO on gallery...")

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

    gallery_loader = torch.utils.data.DataLoader(
        GalleryDataset(gallery_annos),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=16,
        pin_memory=True,
        prefetch_factor=2,
        collate_fn=collate_fn,
    )

    import time
    import json

    # ===== 쿼리 phrase JSON 로드 =====
    # phrase_json_path = os.path.join(args.output_dir, "prw_tbps_phrases.json")  # 경로 맞게 수정
    phrase_json_path = "prw_tbps_phrases.json"  # 경로 맞게 수정

    with open(phrase_json_path, "r") as f:
        all_queries = json.load(f)
    
    num_eval_queries = min(args.num_queries, len(all_queries))
    eval_queries = all_queries[:num_eval_queries]
    print(f"\nEvaluating {num_eval_queries} queries on {len(gallery_annos)} gallery images")

    # ===== 전체 쿼리 루프 =====
    all_query_results = []  # 쿼리별 갤러리 결과 저장
    total_start = time.time()

    for q_idx, query in enumerate(eval_queries):
        q_start = time.time()
        query_id = query["id"]
        query_prompt = query["grounding_prompt"]
        
        print(f"\n[Query {q_idx+1}/{num_eval_queries}] ID={query_id}, prompt: {query_prompt[:60]}...")

        gallery_results = []

        for batch_images, batch_names, batch_widths, batch_heights in tqdm(
            gallery_loader, desc=f"Q{q_idx+1} gallery", leave=False
        ):
            batch_outputs = get_grounding_output_batch(
                model, batch_images, query_prompt,
                args.box_threshold, args.text_threshold,
                device=args.device
            )

            for (boxes_filt, phrases, confs), img_name, img_w, img_h in \
                zip(batch_outputs, batch_names, batch_widths, batch_heights):

                if len(boxes_filt) == 0:
                    gallery_results.append({
                        "img_name": img_name,
                        "person_boxes": np.array([]),
                        "person_scores": np.array([]),
                    })
                    continue

                boxes_xyxy = boxes_cxcywh_to_xyxy(boxes_filt, img_w, img_h)

                person_boxes, person_confs, phrase_boxes, phrase_confs, phrase_labels = \
                    separate_person_and_phrases(boxes_xyxy, phrases, confs)

                if len(person_boxes) > 0 and len(phrase_boxes) > 0:
                    match_scores = compute_matching_score(
                        person_boxes, phrase_boxes, phrase_confs, phrase_labels,
                        num_total_phrases=len(phrase_labels)
                    )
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
                })

        q_elapsed = time.time() - q_start
        total_elapsed = time.time() - total_start
        avg_per_query = total_elapsed / (q_idx + 1)
        remaining = avg_per_query * (num_eval_queries - q_idx - 1)

        print(f"  Query time: {q_elapsed/60:.1f}min | "
              f"Avg: {avg_per_query/60:.1f}min/query | "
              f"ETA: {remaining/3600:.1f}h")

        all_query_results.append({
            "query_id": query_id,
            "query_prompt": query_prompt,
            "gallery_results": gallery_results,
        })

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Total: {num_eval_queries} queries in {total_time/3600:.1f}h")
    print(f"Average: {total_time/60/num_eval_queries:.1f}min/query")
    print(f"Full eval estimate ({len(all_queries)} queries): {total_time/num_eval_queries*len(all_queries)/3600:.1f}h")
    print(f"{'='*60}")

    # 결과 저장
    import pickle
    save_path = os.path.join(args.output_dir, f"all_query_results_{num_eval_queries}.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(all_query_results, f)
    print(f"Saved to {save_path}")        

    # ===== 4. 결과 저장 =====
    print(f"\nSaving results to {args.output_dir}...")
    
    # # numpy 결과를 pickle로 저장 (evaluate.py에서 로드)
    # import pickle
    # save_path = os.path.join(args.output_dir, "gallery_results.pkl")
    # with open(save_path, "wb") as f:
    #     pickle.dump(gallery_results, f)
    # print(f"  Saved {len(gallery_results)} gallery results to {save_path}")

    # # 통계 출력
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

