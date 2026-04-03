


import os.path as osp

import numpy as np
# from scipy.io import loadmat
from sklearn.metrics import average_precision_score

# from lib.utils.km import run_kuhn_munkres
# from lib.utils.utils import write_json


def _compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter * 1.0 / union

def eval_detection(
    gallery_dataset, gallery_dets, det_thresh=0.5, iou_thresh=0.5, labeled_only=False
):
    """
    gallery_det (list of ndarray): n_det x [x1, y1, x2, y2, score] per image
    det_thresh (float): filter out gallery detections whose scores below this
    iou_thresh (float): treat as true positive if IoU is above this threshold
    labeled_only (bool): filter out unlabeled background people
    """
    assert len(gallery_dataset) == len(gallery_dets)
    annos = gallery_dataset.annotations

    y_true, y_score = [], []
    count_gt, count_tp = 0, 0
    for anno, det in zip(annos, gallery_dets):
        gt_boxes = anno["boxes"]
        if labeled_only:
            # exclude the unlabeled people (pid == 5555)
            inds = np.where(anno["pids"].ravel() != 5555)[0]
            if len(inds) == 0:
                continue
            gt_boxes = gt_boxes[inds]
        num_gt = gt_boxes.shape[0]

        # if det != []:
        if len(det) > 0:
            det = np.asarray(det)
            inds = np.where(det[:, 4].ravel() >= det_thresh)[0]
            det = det[inds]
            num_det = det.shape[0]
        else:
            num_det = 0
        if num_det == 0:
            count_gt += num_gt
            continue

        ious = np.zeros((num_gt, num_det), dtype=np.float32)
        for i in range(num_gt):
            for j in range(num_det):
                ious[i, j] = _compute_iou(gt_boxes[i], det[j, :4])
        tfmat = ious >= iou_thresh
        # for each det, keep only the largest iou of all the gt
        for j in range(num_det):
            largest_ind = np.argmax(ious[:, j])
            for i in range(num_gt):
                if i != largest_ind:
                    tfmat[i, j] = False
        # for each gt, keep only the largest iou of all the det
        for i in range(num_gt):
            largest_ind = np.argmax(ious[i, :])
            for j in range(num_det):
                if j != largest_ind:
                    tfmat[i, j] = False
        for j in range(num_det):
            y_score.append(det[j, -1])
            y_true.append(tfmat[:, j].any())
        count_tp += tfmat.sum()
        count_gt += num_gt

    # det_rate = count_tp * 1.0 / count_gt
    # ap = average_precision_score(y_true, y_score) * det_rate
    det_rate = count_tp * 1.0 / count_gt if count_gt > 0 else 0.0
    
    if len(y_true) == 0 or count_gt == 0:
        ap = 0.0
    else:
        ap = average_precision_score(y_true, y_score) * det_rate

    print("{} detection:".format("labeled only" if labeled_only else "all"))
    print(" ap = {:.2%} recall = {:.2%}".format(ap,det_rate))
    # if not labeled_only:
        # print("  ap = {:.2%}".format(ap))
    return det_rate, ap


def evaluate_per_query(gallery_results, gallery_set, query_dataset, query_idx):

    annos = gallery_set.annotations
    query_anno = query_dataset.annotations[query_idx]

    query_pid = query_anno["pids"]
    query_img = query_anno["img_name"]
    query_cam = query_anno["cam_id"]

    # 🔥 GT 생성 (SeqNet 방식)
    query_gts = {}
    for item in annos:
        if query_pid in item["pids"] and item["img_name"] != query_img:
            inds = item["pids"] == query_pid
            query_gts[item["img_name"]] = item["boxes"][inds]

    count_gt, count_tp = 0, 0
    y_true, y_score = [], []

    for result in gallery_results:
        img_name = result["img_name"]

        gt = query_gts.get(img_name, None)
        count_gt += gt is not None

        if len(result["person_boxes"]) == 0:
            continue

        det = result["person_boxes"][:, :4]
        det_score = result["person_boxes"][:, 4]
        match_score = result["person_scores"]

        # ✔ 핵심: 너의 similarity
        sim = match_score

        label = np.zeros(len(sim), dtype=np.int32)

        if gt is not None:
            gt = gt.reshape(-1)
            inds = np.argsort(sim)[::-1]
            sim = sim[inds]
            det = det[inds]

            for j, roi in enumerate(det):
                if _compute_iou(roi, gt) >= 0.5:
                    label[j] = 1
                    count_tp += 1
                    break

        y_true.extend(label.tolist())
        y_score.extend(sim.tolist())

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    recall_rate = count_tp / max(count_gt, 1)
    ap = 0 if count_tp == 0 else average_precision_score(y_true, y_score) * recall_rate

    # top-k
    inds = np.argsort(y_score)[::-1]
    y_true = y_true[inds]

    topk = [1, 5, 10]
    accs = [min(1, sum(y_true[:k])) for k in topk]

    return ap, accs


def evaluate_per_query_cuhk_g100(gallery_results, protoc, q_idx, return_details=False):

    gallery_list = protoc["Gallery"][q_idx].squeeze()

    name2res = {r["img_name"]: r for r in gallery_results}

    count_gt, count_tp = 0, 0
    y_true, y_score = [], []
    retrievals = []

    for item in gallery_list:
        img_name = item[0][0]
        gt = item[1][0]

        if gt.size > 0:
            gt = gt.astype(np.float32)
            gt[2:] += gt[:2]
            count_gt += 1
        else:
            gt = None

        if img_name not in name2res:
            continue

        result = name2res[img_name]

        if len(result["person_boxes"]) == 0:
            continue

        det = np.asarray(result["person_boxes"][:, :4], dtype=np.float32)
        det_score = np.asarray(result["person_boxes"][:, 4], dtype=np.float32)
        match_score = np.asarray(result["person_scores"], dtype=np.float32)

        sim = match_score

        label = np.zeros(len(sim), dtype=np.int32)
        sort_inds = np.argsort(sim)[::-1]
        sim = sim[sort_inds]
        det = det[sort_inds]
        det_score = det_score[sort_inds]

        if gt is not None:
            for j, roi in enumerate(det):
                if _compute_iou(roi, gt) >= 0.5:
                    label[j] = 1
                    count_tp += 1
                    break

        y_true.extend(label.tolist())
        y_score.extend(sim.tolist())
        for j in range(len(sim)):
            retrievals.append(
                {
                    "img_name": img_name,
                    "det_box": det[j].copy(),
                    "det_score": float(det_score[j]),
                    "match_score": float(sim[j]),
                    "label": int(label[j]),
                    "gt_box": None if gt is None else gt.copy(),
                    "phrase_boxes": np.asarray(result.get("phrase_boxes", np.empty((0, 4))), dtype=np.float32).copy(),
                    "phrase_confs": np.asarray(result.get("phrase_confs", np.empty((0,))), dtype=np.float32).copy(),
                    "phrase_labels": list(result.get("phrase_labels", [])),
                    "phrase_color_infos": list(result.get("phrase_color_infos", [])),
                    "raw_phrase_boxes": np.asarray(result.get("raw_phrase_boxes", np.empty((0, 4))), dtype=np.float32).copy(),
                    "raw_phrase_confs": np.asarray(result.get("raw_phrase_confs", np.empty((0,))), dtype=np.float32).copy(),
                    "raw_phrase_labels": list(result.get("raw_phrase_labels", [])),
                }
            )

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    recall_rate = count_tp / max(count_gt, 1)
    # ap = 0 if count_tp == 0 else average_precision_score(y_true, y_score) * recall_rate
    if count_tp == 0 or len(y_true) == 0:
        ap = 0.0
    else:
        ap = average_precision_score(y_true, y_score) * recall_rate

    inds = np.argsort(y_score)[::-1]
    y_true = y_true[inds]
    retrievals = [retrievals[i] for i in inds]

    topk = [1, 5, 10]
    accs = [min(1, sum(y_true[:k])) for k in topk]

    if return_details:
        return ap, accs, retrievals
    return ap, accs
