import argparse
import os
from datasets.build import build_dataset
from utils.eval_func import eval_detection

import pickle

if __name__ == "__main__":
    parser = argparse.ArgumentParser("TBPS Evaluation with Grounding DINO")
    parser.add_argument("--config_file", "-c", type=str, required=True)
    parser.add_argument("--checkpoint_path", "-p", type=str, required=True)
    parser.add_argument("--text_prompt", "-t", type=str, required=True,
                        help="Grounding prompt, e.g. 'black pants . white shirt . a man'")
    parser.add_argument("--dataset_root", type=str, default="/root/workplace/dataset/prw")
    parser.add_argument("--output_dir", "-o", type=str, default="outputs/tbps_results")
    parser.add_argument("--box_threshold", type=float, default=0.3)
    parser.add_argument("--text_threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_vis", action="store_true", help="시각화 결과 저장")
    args = parser.parse_args()


    print("Loading PRW dataset...")
    gallery_set = build_dataset(root=args.dataset_root, split='gallery')

    load_path = os.path.join('./outputs/prw_results-all-gallery3', "gallery_results2.pkl")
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

