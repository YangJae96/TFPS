"""
Ollama 로컬 LLM을 사용하여 TBPS description에서 clothing/accessory phrase를 추출.

Usage:
    ollama serve
    python parse_with_ollama.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_ollama-gt-all3.json 
    python parse_with_ollama.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_ollama.json

    python parse_with_ollama.py -i .asset/PRW-TBPS_test -o prw_ollama-gt-all.json 


    # 기존 서버 종료
    pkill ollama

    # 특정 GPU 번호 지정해서 Ollama 서버 실행
    CUDA_VISIBLE_DEVICES=7 ollama serve &

    # 그 다음 스크립트 실행
    python parse_with_ollama.py -i .asset/PRW-TBPS_test -o prw_ollama-gt-all2.json
"""

import json
import argparse
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.1"

VALID_COLORS = [
    "red", "blue", "black", "white", "gray", "brown",
    "green", "yellow", "pink", "purple", "orange",
    "beige", "navy", "khaki", "maroon"
]

COLOR_NORMALIZE = {
    # gray 계열
    "grey": "gray", "dark gray": "gray", "dark grey": "gray",
    "charcoal": "black",
    # black 계열
    "dark": "black", "dark colored": "black", "dark-colored": "black",
    # white 계열
    "pale": "white", "cream": "white", "ivory": "white",
    "off-white": "white", "light colored": "white", "light-colored": "white",
    "bright colored": "white", "bright-colored": "white",
    # green 계열
    "olive": "green", "army": "green", "military": "green",
    "mint": "green", "teal": "green",
    "lime green": "green",   # ← 추가
    "lime": "green",    
    # blue 계열
    "sky": "blue", "light blue": "blue", "sky blue": "blue",
    "dark blue": "navy",
    # maroon 계열
    "burgundy": "maroon", "wine": "maroon", "dark red": "maroon",
    # khaki 계열
    "tan": "khaki", "sand": "khaki", "camel": "khaki",
    # orange 계열
    "coral": "orange", "salmon": "orange", "gold": "yellow",
    # purple 계열
    "lavender": "purple", "violet": "purple",
    # brown 계열
    "light brown": "brown", "dark brown": "brown",
}

# 패턴/텍스처 → color 아님 → 제거 대상
NON_COLORS = {
    "plaid", "checkered", "striped", "floral", "patterned",
    "printed", "print", "graphic", "denim", "camouflage", "camo",
    "multicolored", "multi-colored", "colorful", "light", "dark",
    "bright", "neon", "multicoloured"
}

PROMPT_TEMPLATE = """Extract clothing and accessory phrases from this person description.
For each item, separate the item name (without color) and its colors.

Rules:
- Remove ALL color words from item name (e.g., "black pants" → item="pants", colors=["black"])
- Multi-color items: list all colors (e.g., "blue and black shirt" → colors=["blue", "black"])
- Keep modifiers like "long", "short", "striped", "sleeveless", "collared" in item name
- Include accessories: bag, backpack, glasses, watch, hat, umbrella, etc.
- If no color mentioned, set colors to []
- Do NOT include hair, body shape, age, or actions
- Do NOT include patterns like "plaid", "checkered", "floral" as colors

IMPORTANT: Colors MUST be chosen ONLY from this exact list:
red, blue, black, white, gray, brown, green, yellow, pink, purple, orange, beige, navy, khaki, maroon

Color normalization (map ambiguous colors to the list above):
- dark, dark-colored, charcoal → black
- dark green, olive, army green, military green → green
- dark blue → navy
- light blue, sky blue → blue
- cream, ivory, off-white, pale, light-colored → white
- burgundy, wine, dark red → maroon
- dark gray, dark grey, grey → gray
- tan, sand, camel → khaki
- coral, salmon → orange
- gold → yellow
- lavender, violet → purple
- mint, teal → green
- light brown, dark brown → brown

Return ONLY a JSON list, nothing else. No markdown, no explanation.

Description: "{desc}"

Examples:
Input: "The man is wearing a dark green short sleeved shirt and black pants with white sneakers."
Output: [{{"item": "short sleeved shirt", "colors": ["green"]}}, {{"item": "pants", "colors": ["black"]}}, {{"item": "sneakers", "colors": ["white"]}}]

Input: "A woman in a dark long-sleeved shirt tucked into a long gray skirt carrying a backpack."
Output: [{{"item": "long-sleeved shirt", "colors": ["black"]}}, {{"item": "long skirt", "colors": ["gray"]}}, {{"item": "backpack", "colors": []}}]

Input: "A man is wearing a blue and black striped shirt with a white collar and white sneakers."
Output: [{{"item": "striped shirt", "colors": ["blue", "black"]}}, {{"item": "sneakers", "colors": ["white"]}}]

Input: "The girl is wearing an olive jacket with cream pants and carrying a burgundy bag."
Output: [{{"item": "jacket", "colors": ["green"]}}, {{"item": "pants", "colors": ["white"]}}, {{"item": "bag", "colors": ["maroon"]}}]"""


def normalize_colors(colors):
    """color 정규화 + 유효하지 않은 color 제거"""
    result = []
    for c in colors:
        c = c.lower().strip()
        if not c:
            continue
        # NON_COLORS (패턴/텍스처) 제거
        if c in NON_COLORS:
            continue
        # COLOR_NORMALIZE 적용
        c = COLOR_NORMALIZE.get(c, c)
        # VALID_COLORS 밖의 color 제거
        if c in VALID_COLORS:
            result.append(c)
        else:
            print(f"    [WARN] Dropping invalid color '{c}'")
    return result


# def extract_phrases(description, max_retries=3):
#     for attempt in range(max_retries):
#         try:
#             payload = {
#                 "model": OLLAMA_MODEL,
#                 "prompt": PROMPT_TEMPLATE.format(desc=description),
#                 "stream": False,
#                 "options": {
#                     "temperature": 0.0,
#                     "seed": 42,
#                     "num_predict": 1024,
#                 }
#             }
#             response = requests.post(OLLAMA_URL, json=payload, timeout=60)
#             text = response.json()["response"].strip()
#             text = text.replace("```json", "").replace("```", "").strip()
#             parsed = json.loads(text)
#             for entry in parsed:
#                 assert "item" in entry and "colors" in entry
#                 entry["colors"] = normalize_colors(entry["colors"])
#             return parsed
#         except (json.JSONDecodeError, AssertionError) as e:
#             print(f"    Parse error (attempt {attempt+1}): {e}")
#             if 'text' in locals():
#                 print(f"    Raw: {text[:200]}")
#         except Exception as e:
#             print(f"    Error (attempt {attempt+1}): {e}")
#             time.sleep(2)
#     return None

def extract_phrases(description, max_retries=3):
    for attempt in range(max_retries):
        try:
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": PROMPT_TEMPLATE.format(desc=description),
                "stream": False,
                "options": {
                    "temperature": 0.0,
                    "seed": 42,
                    "num_predict": 1024,  # ← 512 → 1024으로 증가
                }
            }
            response = requests.post(OLLAMA_URL, json=payload, timeout=60)
            text = response.json()["response"].strip()
            text = text.replace("```json", "").replace("```", "").strip()

            # JSON 잘린 경우 복구 시도
            if not text.endswith("]"):
                # 마지막 완전한 } 까지만 잘라서 ] 닫기
                last_brace = text.rfind("}")
                if last_brace != -1:
                    text = text[:last_brace + 1] + "]"

            parsed = json.loads(text)
            for entry in parsed:
                assert "item" in entry and "colors" in entry
                entry["colors"] = normalize_colors(entry["colors"])
            return parsed
        except (json.JSONDecodeError, AssertionError) as e:
            print(f"    Parse error (attempt {attempt+1}): {e}")
            if 'text' in locals():
                print(f"    Raw: {text[:200]}")
        except Exception as e:
            print(f"    Error (attempt {attempt+1}): {e}")
            time.sleep(2)
    return None


def build_fields_from_parsed(parsed):
    phrases = []
    items_with_color = []
    color_gt = {}

    for p in parsed:
        item = p["item"]
        colors = p["colors"]

        if colors:
            color_part = " and ".join(colors)
            item_with_color = f"{color_part} {item}"
        else:
            item_with_color = item

        phrases.append(item_with_color)
        items_with_color.append(item_with_color)
        color_gt[item_with_color] = colors  # ← key를 색상 포함 phrase로

    grounding_prompt = " . ".join(items_with_color) + " . a person" if items_with_color else "a person"

    return phrases, grounding_prompt, color_gt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--output", "-o", type=str, required=True)
    parser.add_argument("--num", "-n", type=int, default=-1)
    parser.add_argument("--model", type=str, default="llama3.1")
    args = parser.parse_args()

    global OLLAMA_MODEL
    OLLAMA_MODEL = args.model

    try:
        requests.get("http://localhost:11434", timeout=3)
        print(f"Ollama server OK, model={OLLAMA_MODEL}")
    except Exception:
        print("ERROR: Ollama server not running. Run 'ollama serve' first.")
        return

    with open(args.input, "r") as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} entries")

    if "desrciption" in raw_data[0]:
        desc_key = "desrciption"
    elif "descriptions" in raw_data[0]:
        desc_key = "descriptions"
    else:
        desc_key = "description"
    print(f"Description key: '{desc_key}'")

    if args.num == -1:
        indices = list(range(len(raw_data)))
        step = 1
    else:
        step = max(1, len(raw_data) // args.num)
        indices = list(range(0, len(raw_data), step))[:args.num]

    print(f"Processing {len(indices)}/{len(raw_data)} entries (step={step})\n")

    output_data = []
    success_count = 0
    fail_count = 0
    total_start = time.time()

    for idx_count, i in enumerate(indices):
        entry = raw_data[i]
        descriptions = entry[desc_key]

        new_entry = {
            "id": entry["id"],
            "pic_path": entry["pic_path"],
            "descriptions": descriptions,
            "phrases_per_desc": [[], []],
            "grounding_prompt_desc1": "a person",
            "grounding_prompt_desc2": "a person",
            "color_gt_desc1": {},
            "color_gt_desc2": {},
        }

        for d_idx in range(2):
            desc = descriptions[d_idx]
            parsed = extract_phrases(desc)

            # if parsed is not None:
            #     phrases, grounding_prompt, grounding_prompt_nc, color_gt = build_fields_from_parsed(parsed)
            #     new_entry["phrases_per_desc"][d_idx] = phrases
            #     new_entry[f"grounding_prompt_desc{d_idx+1}"] = grounding_prompt
            #     new_entry[f"grounding_prompt_desc{d_idx+1}_no_color"] = grounding_prompt_nc
            #     new_entry[f"color_gt_desc{d_idx+1}"] = color_gt
            #     success_count += 1
            if parsed is not None:
                phrases, grounding_prompt, color_gt = build_fields_from_parsed(parsed)
                new_entry["phrases_per_desc"][d_idx] = phrases
                new_entry[f"grounding_prompt_desc{d_idx+1}"] = grounding_prompt
                new_entry[f"color_gt_desc{d_idx+1}"] = color_gt
                success_count += 1
            else:
                print(f"  FAILED [{i}] desc{d_idx+1}: {desc[:]}...")
                fail_count += 1

        output_data.append(new_entry)

        if (idx_count + 1) % 100 == 0 or idx_count == 0:
            elapsed = time.time() - total_start
            avg = elapsed / (idx_count + 1)
            eta = avg * (len(indices) - idx_count - 1)
            print(f"[{idx_count+1}/{len(indices)}] ID={entry['id']} | "
                  f"Elapsed={elapsed/60:.1f}min | ETA={eta/60:.1f}min")
            print(f"  D1: {descriptions[0][:60]}...")
            print(f"    → with color:    {new_entry['grounding_prompt_desc1']}")
            print(f"    → color_gt:      {new_entry['color_gt_desc1']}")

        if (idx_count + 1) % 50 == 0:
            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            print(f"  [중간 저장] {len(output_data)} entries")

    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    total_time = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"Done! {len(indices)} entries in {total_time/60:.1f}min")
    print(f"  Success: {success_count}, Failed: {fail_count}")
    print(f"  Saved: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()