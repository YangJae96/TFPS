import numpy as np


from utils.eval_func import _compute_iou

from PIL import Image, ImageDraw, ImageFont

import os
import re


# 간단한 사전 (필요시 확장)
COLOR_SET = {"white","black","blue","red","green","yellow","brown","gray","beige"}
TOP_WORDS = {"shirt","t-shirt","top","jacket","coat"}
BOTTOM_WORDS = {"pants","trousers","jeans","shorts","skirt"}
SHOE_WORDS = {"shoes","sneakers","sandals","boots"}
BAG_WORDS = {"bag","backpack","handbag"}

def parse_attr(phrase):
    toks = phrase.lower().split()
    color = next((t for t in toks if t in COLOR_SET), None)
    if any(w in toks for w in TOP_WORDS): typ = "top"
    elif any(w in toks for w in BOTTOM_WORDS): typ = "bottom"
    elif any(w in toks for w in SHOE_WORDS): typ = "shoe"
    elif any(w in toks for w in BAG_WORDS): typ = "bag"
    else: typ = "other"
    return color, typ

def center(box):
    return (0.5*(box[0]+box[2]), 0.5*(box[1]+box[3]))

def inside(box, p):
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]

def compute_matching_score_advanced(
    person_boxes,
    phrase_boxes,
    phrase_confs,
    phrase_labels,
    query_phrases,
    lambda_conflict=0.3,
    lambda_relation=0.3,
    lambda_cov=0.2
):
    N = len(person_boxes)
    K = len(query_phrases)
    scores = np.zeros(N)

    # phrase 파싱
    parsed = [parse_attr(p) for p in query_phrases]

    # phrase별 detection index 묶기
    phrase2inds = {}
    for j, lab in enumerate(phrase_labels):
        phrase2inds.setdefault(lab, []).append(j)

    for i, pb in enumerate(person_boxes):
        # --- 1) per-phrase max ---
        per_scores = []
        active = []  # (k, max_conf, best_box)
        for k, p in enumerate(query_phrases):
            max_conf, best_box = 0.0, None
            for j in phrase2inds.get(p, []):
                cx, cy = center(phrase_boxes[j])
                if inside(pb, (cx, cy)):
                    if phrase_confs[j] > max_conf:
                        max_conf = phrase_confs[j]
                        best_box = phrase_boxes[j]
            per_scores.append(max_conf)
            if max_conf > 0:
                active.append((k, max_conf, best_box))

        base = np.mean(per_scores) if K > 0 else 0.0

        # --- 2) coverage ---
        coverage = sum(1 for s in per_scores if s > 0) / max(K, 1)

        # --- 3) conflict (같은 type에 서로 다른 color 동시에 강함) ---
        # type별로 strongest 하나만 유지, 나머지는 패널티
        type_best = {}
        conflict = 0.0
        for k, conf, _ in active:
            color, typ = parsed[k]
            if typ not in type_best:
                type_best[typ] = (k, conf, color)
            else:
                _, prev_conf, prev_color = type_best[typ]
                # color 충돌이면 패널티 (둘 다 강하면 더 크게)
                if color and prev_color and color != prev_color:
                    conflict += min(conf, prev_conf)
                # 더 강한 걸로 갱신
                if conf > prev_conf:
                    type_best[typ] = (k, conf, color)

        # --- 4) relation (상/하/신발의 y-order, bag은 상체 근처) ---
        # 간단 규칙: top 위, bottom 중간, shoes 아래
        rel_score = 0.0
        # 평균 y 좌표 계산
        def mean_y(box): return 0.5*(box[1]+box[3])

        boxes_by_type = {}
        for k, conf, bb in active:
            _, typ = parsed[k]
            if bb is None: continue
            boxes_by_type.setdefault(typ, []).append((conf, bb))

        def strongest(typ):
            if typ not in boxes_by_type: return None
            return max(boxes_by_type[typ], key=lambda x: x[0])[1]

        top_b = strongest("top")
        bot_b = strongest("bottom")
        shoe_b = strongest("shoe")
        bag_b = strongest("bag")

        ok = 0; tot = 0
        if top_b is not None and bot_b is not None:
            tot += 1
            if mean_y(top_b) < mean_y(bot_b): ok += 1
        if bot_b is not None and shoe_b is not None:
            tot += 1
            if mean_y(bot_b) < mean_y(shoe_b): ok += 1
        if bag_b is not None and top_b is not None:
            tot += 1
            # bag은 보통 상체 근처 (y 차이가 크지 않음)
            if abs(mean_y(bag_b) - mean_y(top_b)) < 0.25*(pb[3]-pb[1]):
                ok += 1

        if tot > 0:
            rel_score = ok / tot

        # --- 최종 ---
        score = base + lambda_cov*coverage + lambda_relation*rel_score - lambda_conflict*conflict
        scores[i] = score

    return scores

def boxes_cxcywh_to_xyxy(boxes, img_w, img_h):
    """
    Grounding DINO 출력 (0~1 정규화 cxcywh) → 절대 좌표 xyxy 변환
    """
    boxes = boxes.clone()
    boxes = boxes * torch.Tensor([img_w, img_h, img_w, img_h])
    boxes[:, :2] -= boxes[:, 2:] / 2  # cx,cy → x1,y1
    boxes[:, 2:] += boxes[:, :2]       # w,h → x2,y2
    return boxes.numpy()

def nms_person_boxes(person_boxes, person_confs, iou_threshold=0.5):
    if len(person_boxes) == 0:
        return person_boxes, person_confs, np.array([], dtype=int)
    
    x1 = person_boxes[:, 0]
    y1 = person_boxes[:, 1]
    x2 = person_boxes[:, 2]
    y2 = person_boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    
    order = person_confs.argsort()[::-1]
    keep = []
    
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return person_boxes[keep], person_confs[keep], np.array(keep)




def sanitize_filename(name):
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name))
    return sanitized.strip("._") or "query"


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




def normalize_caption(caption):
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption = caption + "."
    return caption


def extract_expected_phrases(query_prompt):
    normalized = normalize_caption(query_prompt)
    return [part.strip() for part in normalized.split(".") if part.strip()]


def get_raw_phrase_data(item_or_result):
    return (
        np.asarray(item_or_result.get("raw_phrase_boxes", item_or_result.get("phrase_boxes", np.empty((0, 4)))), dtype=np.float32),
        np.asarray(item_or_result.get("raw_phrase_confs", item_or_result.get("phrase_confs", np.empty((0,)))), dtype=np.float32),
        list(item_or_result.get("raw_phrase_labels", item_or_result.get("phrase_labels", []))),
    )


def get_phrase_vis_data(item_or_result):
    return (
        np.asarray(item_or_result.get("phrase_boxes", np.empty((0, 4))), dtype=np.float32),
        np.asarray(item_or_result.get("phrase_confs", np.empty((0,))), dtype=np.float32),
        list(item_or_result.get("phrase_labels", [])),
        list(item_or_result.get("phrase_color_infos", [])),
    )


def collect_phrase_details(
    expected_phrases,
    phrase_boxes,
    phrase_confs,
    phrase_labels,
    gt_box=None,
    phrase_color_infos=None,
    person_box=None,
    person_conf=0.0,
):
    normalized_labels = [normalize_phrase_text(label) for label in phrase_labels]
    details = []
    phrase_color_infos = phrase_color_infos or []

    for phrase in expected_phrases:
        normalized_phrase = normalize_phrase_text(phrase)
        if normalized_phrase == "a person":
            person_gt_iou = 0.0 if gt_box is None or person_box is None else float(_compute_iou(person_box, gt_box))
            details.append({
                "phrase": phrase,
                "conf": float(person_conf),
                "box": None if person_box is None else np.asarray(person_box, dtype=np.float32),
                "gt_iou": person_gt_iou,
                "color_info": {},
            })
            continue

        matched_inds = [idx for idx, label in enumerate(normalized_labels) if label == normalized_phrase]

        if matched_inds:
            best_idx = max(matched_inds, key=lambda idx: float(phrase_confs[idx]))
            box = np.asarray(phrase_boxes[best_idx], dtype=np.float32)
            conf = float(phrase_confs[best_idx])
            gt_iou = 0.0 if gt_box is None else float(_compute_iou(box, gt_box))
            color_info = phrase_color_infos[best_idx] if best_idx < len(phrase_color_infos) else {}
            details.append({
                "phrase": phrase,
                "conf": conf,
                "box": box,
                "gt_iou": gt_iou,
                "color_info": color_info,
            })
        else:
            details.append({
                "phrase": phrase,
                "conf": 0.0,
                "box": None,
                "gt_iou": 0.0,
                "color_info": {},
            })

    return details


def draw_phrase_boxes(image, phrase_boxes, phrase_confs, phrase_labels, phrase_color_infos=None, color=(243, 156, 18)):
    if phrase_boxes is None or len(phrase_boxes) == 0:
        return image

    phrase_color_infos = phrase_color_infos or []

    for idx, (box, conf, label) in enumerate(zip(phrase_boxes, phrase_confs, phrase_labels)):
        phrase_label = str(label).strip() if label is not None else "phrase"
        if not phrase_label:
            phrase_label = "phrase"
        if len(phrase_label) > 36:
            phrase_label = phrase_label[:33] + "..."
        color_info = phrase_color_infos[idx] if idx < len(phrase_color_infos) else {}
        if color_info.get("has_color_gt"):
            draw_color = (52, 152, 219) if color_info.get("color_match") else (255, 105, 180)
            pred_color = color_info.get("pred_color", "none")
            pred_prob = color_info.get("pred_prob", 0.0)
            label_text = f"{phrase_label} | {float(conf):.3f} | {pred_color} {float(pred_prob):.3f}"
        else:
            draw_color = color
            label_text = f"{phrase_label} | {float(conf):.3f}"
        draw_box_with_text(image, box, label_text, draw_color, width=2)
    return image


def normalize_phrase_text(text):
    return " ".join(str(text).lower().strip().rstrip(".").split())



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
        phrase_boxes, phrase_confs, phrase_labels, phrase_color_infos = get_phrase_vis_data(item)
        draw_phrase_boxes(gallery_image, phrase_boxes, phrase_confs, phrase_labels, phrase_color_infos)
        is_tp = bool(item["label"])
        pred_color = (46, 184, 92) if is_tp else (231, 76, 60)
        pred_text = f"rank {rank} | {'TP' if is_tp else 'FP'} | score {item['match_score']:.3f}"
        draw_box_with_text(gallery_image, item["det_box"], pred_text, pred_color)

        if item["gt_box"] is not None:
            draw_box_with_text(gallery_image, item["gt_box"], "gt", (52, 73, 94), width=3)

        raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels, raw_phrase_color_infos = get_phrase_vis_data(item)
        phrase_details = collect_phrase_details(
            expected_phrases,
            raw_phrase_boxes,
            raw_phrase_confs,
            raw_phrase_labels,
            gt_box=item.get("gt_box"),
            phrase_color_infos=raw_phrase_color_infos,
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
            phrase_boxes, phrase_confs, phrase_labels, phrase_color_infos = get_phrase_vis_data(result)
            draw_phrase_boxes(gallery_image, phrase_boxes, phrase_confs, phrase_labels, phrase_color_infos)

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
            raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels, _ = get_phrase_vis_data(result)
            save_phrase_crops(
                Image.open(gallery_anno["img_path"]).convert("RGB"),
                os.path.splitext(output_name)[0],
                raw_phrase_boxes,
                raw_phrase_confs,
                raw_phrase_labels,
                query_output_dir,
            )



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
        color_info = detail.get("color_info", {})
        if color_info.get("has_color_gt"):
            def _format_topk_item(item):
                value = item.get("prob", item.get("ratio", item.get("score", None)))
                if value is None:
                    return f"{item.get('color', 'unknown')}:NA"
                return f"{item.get('color', 'unknown')}:{float(value):.3f}"

            top3_text = ", ".join(
                _format_topk_item(item)
                for item in color_info.get("top3", [])
            )
            primary_conf = color_info.get("pred_prob", color_info.get("pred_ratio", color_info.get("pred_score", None)))
            primary_conf_text = "NA" if primary_conf is None else f"{float(primary_conf):.3f}"
            primary_metric_name = "clip_prob" if color_info.get("pred_prob", None) is not None else (
                "clip_ratio" if color_info.get("pred_ratio", None) is not None else "clip_score"
            )
            sim_text = ""
            if color_info.get("pred_sim", None) is not None:
                sim_text = f" clip_sim={float(color_info.get('pred_sim')):.3f}"
            clip_text = (
                f" clip_pred={color_info.get('pred_color')} {primary_metric_name}={primary_conf_text}"
                f"{sim_text} gt_colors={color_info.get('gt_colors', [])}"
                f" color_match={int(color_info.get('color_match', 0))} top3=[{top3_text}]"
            )
        else:
            clip_text = " clip_pred=None gt_colors=[] color_match=NA"
        log_lines.append(
            f"  phrase='{detail['phrase']}' conf={detail['conf']:.3f} phrase_box={format_box(phrase_box)} "
            f"phrase_vs_det_iou={phrase_det_iou:.3f} phrase_vs_gt_iou={detail['gt_iou']:.3f}{clip_text}"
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
            raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels, raw_phrase_color_infos = get_phrase_vis_data(result)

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

        phrase_details = collect_phrase_details(
            expected_phrases,
            raw_phrase_boxes,
            raw_phrase_confs,
            raw_phrase_labels,
            gt_box=gt,
            phrase_color_infos=raw_phrase_color_infos,
            person_box=det_box,
            person_conf=best_score,
        )
        item_name = f"positive_{pos_idx:03d}_{status}_score_{best_score:.3f}_{sanitize_filename(os.path.splitext(os.path.basename(img_name))[0])}.jpg"
        header = f"positive_idx={pos_idx:03d} status={status} match_score={best_score:.3f} img={img_name}"
        append_log_entry(log_lines, header, item_name, expected_phrases, phrase_details, det_box, gt)

    log_lines.append("[Ranked Retrievals]")

    for rank, item in enumerate(ranked_retrievals, start=1):
        raw_phrase_boxes, raw_phrase_confs, raw_phrase_labels, raw_phrase_color_infos = get_phrase_vis_data(item)
        phrase_details = collect_phrase_details(
            expected_phrases,
            raw_phrase_boxes,
            raw_phrase_confs,
            raw_phrase_labels,
            gt_box=item.get("gt_box"),
            phrase_color_infos=raw_phrase_color_infos,
            person_box=item.get("det_box"),
            person_conf=float(item.get("det_score", 0.0)),
        )
        phrase_suffix = build_phrase_conf_suffix(expected_phrases, phrase_details)
        item_name = build_rank_output_name(rank, bool(item["label"]), item["match_score"], item["img_name"], phrase_suffix)
        header = (
            f"rank={rank:03d} status={'TP' if item['label'] else 'FP'} match_score={float(item['match_score']):.3f} "
            f"det_score={float(item.get('det_score', 0.0)):.3f} img={item['img_name']} gt_positive={item['gt_box'] is not None}"
        )
        append_log_entry(log_lines, header, item_name, expected_phrases, phrase_details, item.get("det_box"), item.get("gt_box"))

    with open(os.path.join(query_output_dir, "log.txt"), "w") as f:
        f.write("\n".join(log_lines))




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
