import numpy as np

import numpy as np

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