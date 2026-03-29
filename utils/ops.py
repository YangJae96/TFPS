import numpy as np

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