"""
CLIP zero-shot 색상 판별 스크립트.

설치:
    pip install open-clip-torch pillow

사용법:
    python clip_color.py -i crop.jpg
    python clip_color.py -i scene.jpg --bbox 100,200,300,500
    python clip_color.py -i crop.jpg --item shirt
"""

import argparse
import torch
import open_clip
from PIL import Image

COLORS = [
    "red", "blue", "black", "white", "gray", "brown",
    "green", "yellow", "pink", "purple", "orange",
    "beige", "navy", "khaki", "maroon"
]


# COLORS = ["black", "white", "gray", "red", "blue", "green", "yellow"]
# COLORS = ["shirt", "shoes", "pants", "hat", "watch", "bag"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", type=str, required=True)
    parser.add_argument("--bbox", type=str, default=None, help="x1,y1,x2,y2")
    parser.add_argument("--item", type=str, default=None, help="shirt, pants 등 (optional)")
    args = parser.parse_args()

    # 모델 로드
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP ViT-B-32 on {device}...")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    # 이미지 로드 + crop
    image = Image.open(args.image).convert("RGB")
    if args.bbox:
        x1, y1, x2, y2 = map(int, args.bbox.split(","))
        crop = image.crop((x1, y1, x2, y2))
        print(f"Cropped: [{x1},{y1},{x2},{y2}] → {crop.size[0]}x{crop.size[1]}")
    else:
        crop = image
        print(f"Image: {args.image} ({crop.size[0]}x{crop.size[1]})")

    # 텍스트 템플릿
    if args.item:
        templates = [f"a photo of a {c} {args.item}" for c in COLORS]
    else:
        templates = [f"A photo of a {c}" for c in COLORS]
    # templates = [f"this is {c} colored clothing" for c in COLORS]
    # templates = [f"A photo of a {c} shirt" for c in COLORS]

    # templates = []
    # for c in COLORS:
    #     templates += [
    #         f"a person wearing {c} clothes",
    #         f"a person in a {c} shirt",
    #         f"a {c} shirt"
    #     ]


    # CLIP 추론
    image_input = preprocess(crop).unsqueeze(0).to(device)

    text_tokens = tokenizer(templates).to(device)

    print("image_input == ",image_input.shape)

    with torch.no_grad():
        img_feat = model.encode_image(image_input)
        txt_feat = model.encode_text(text_tokens)
        sims = (img_feat @ txt_feat.T).squeeze(0)
        probs = sims.softmax(dim=0)

    # 결과 정렬
    results = sorted(
        zip(COLORS, sims.tolist(), probs.tolist()),
        key=lambda x: x[1], reverse=True
    )

    # 출력
    print(f"\n{'Rank':<6}{'Color':<12}{'Score':<10}{'Prob':<10}")
    print("-" * 38)
    for rank, (color, sim, prob) in enumerate(results[:], 1):
        bar = "█" * int(prob * 30)
        print(f"{rank:<6}{color:<12}{sim:<10.3f}{prob:<10.1%} {bar}")

    print(f"\n→ Predicted: {results[0][0]} ({results[0][2]:.1%})")


if __name__ == "__main__":
    main()