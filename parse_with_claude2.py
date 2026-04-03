"""
Claude API를 사용하여 TBPS description에서 clothing/accessory phrase를 추출하는 스크립트.
색상은 CLIP GT로 분리 저장, GD 입력용 no-color prompt 생성.

Usage:
    python parse_with_claude2.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_phrases_llm-color-seperate100.json -n 100
    python parse_with_claude.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_phrases_llm.json
"""

import json
import argparse
import time
import anthropic

VALID_COLORS = [
    "red", "blue", "black", "white", "gray", "brown",
    "green", "yellow", "pink", "purple", "orange",
    "beige", "navy", "khaki", "maroon"
]

PROMPT_TEMPLATE = """Extract clothing and accessory phrases from this person description.
For each item, separate the item name (without color) and its colors.

Rules:
- Remove ALL color words from item name (e.g., "black pants" → item="pants", colors=["black"])
- Multi-color items: list all colors (e.g., "blue and black shirt" → colors=["blue", "black"])
- Keep modifiers like "long", "short", "striped", "sleeveless", "collared" in item name
- Include accessories: bag, backpack, glasses, watch, hat, umbrella, etc.
- If no color mentioned, set colors to []
- Do NOT include hair, body shape, age, or actions

IMPORTANT: Colors MUST be chosen ONLY from this exact list:
red, blue, black, white, gray, brown, green, yellow, pink, purple, orange, beige, navy, khaki, maroon

Color normalization (map ambiguous colors to the list above):
- dark, dark-colored, charcoal → black
- dark green, olive, army green, military green → green
- dark blue → navy
- light blue, sky blue → blue
- cream, ivory, off-white → white
- burgundy, wine, dark red → maroon
- dark gray → gray
- tan, sand, camel → khaki
- coral, salmon → orange
- lavender, violet → purple
- mint, teal → green

- Return ONLY a JSON list, nothing else. No markdown, no explanation.

Description: "{desc}"

Examples:
Input: "The man is wearing a dark green short sleeved shirt and black pants with white sneakers."
Output: [
  {{"item": "short sleeved shirt", "colors": ["green"]}},
  {{"item": "pants", "colors": ["black"]}},
  {{"item": "sneakers", "colors": ["white"]}}
]

Input: "A woman in a dark long-sleeved shirt tucked into a long gray skirt carrying a backpack."
Output: [
  {{"item": "long-sleeved shirt", "colors": ["black"]}},
  {{"item": "long skirt", "colors": ["gray"]}},
  {{"item": "backpack", "colors": []}}
]

Input: "A man is wearing a blue and black striped shirt with a white collar and white sneakers."
Output: [
  {{"item": "striped shirt", "colors": ["blue", "black"]}},
  {{"item": "sneakers", "colors": ["white"]}}
]

Input: "The girl is wearing an olive jacket with cream pants and carrying a burgundy bag."
Output: [
  {{"item": "jacket", "colors": ["green"]}},
  {{"item": "pants", "colors": ["white"]}},
  {{"item": "bag", "colors": ["maroon"]}}
]"""


def extract_phrases(client, description, max_retries=3):
    """Claude API로 description에서 item/color 분리 추출"""
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=300,
                messages=[{
                    "role": "user",
                    "content": PROMPT_TEMPLATE.format(desc=description)
                }]
            )
            text = response.content[0].text.strip()
            text = text.replace("```json", "").replace("```", "").strip()
            parsed = json.loads(text)
            # validate structure
            for entry in parsed:
                assert "item" in entry and "colors" in entry
                # color가 VALID_COLORS 안에 있는지 검증
                for c in entry["colors"]:
                    if c not in VALID_COLORS:
                        print(f"    [WARN] Invalid color '{c}' in item '{entry['item']}'")
            return parsed
        except (json.JSONDecodeError, AssertionError, KeyError) as e:
            print(f"    Parse error (attempt {attempt+1}): {e}")
            if 'text' in locals():
                print(f"    Raw response: {text[:150]}")
        except Exception as e:
            print(f"    API error (attempt {attempt+1}): {e}")
            time.sleep(2)
    return None


def build_fields_from_parsed(parsed):
    """
    parsed: [{"item": "pants", "colors": ["black"]}, ...]
    Returns:
        no_color_prompt: "pants . sneakers . a person"
        color_gt: {"pants": ["black"], "sneakers": ["white"]}
    """
    items = [p["item"] for p in parsed]
    color_gt = {p["item"]: p["colors"] for p in parsed}
    no_color_prompt = " . ".join(items) + " . a person" if items else "a person"
    return no_color_prompt, color_gt


def main():
    parser = argparse.ArgumentParser(description="LLM-based phrase extraction for TBPS")
    parser.add_argument("--input", "-i", type=str, required=True)
    parser.add_argument("--output", "-o", type=str, required=True)
    parser.add_argument("--num", "-n", type=int, default=-1)
    parser.add_argument("--api_key", type=str, default=None)
    args = parser.parse_args()

    client = anthropic.Anthropic(api_key=args.api_key) if args.api_key else anthropic.Anthropic()

    with open(args.input, "r") as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} entries from {args.input}")

    # description 키 자동 감지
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

    print(f"Processing {len(indices)}/{len(raw_data)} queries (step={step})")
    print(f"  Indices: [{indices[0]}, {indices[1]}, ..., {indices[-1]}]\n")

    output_data = []
    success_count = 0
    fail_count = 0
    invalid_color_count = 0  # VALID_COLORS 밖의 색상 등장 횟수 추적

    for idx_count, i in enumerate(indices):
        entry = raw_data[i]
        descriptions = entry[desc_key]

        new_entry = {
            "id": entry["id"],
            "pic_path": entry["pic_path"],
            "descriptions": descriptions,
            "phrases_per_desc": [[], []],
            "grounding_prompt_desc1_no_color": "a person",
            "grounding_prompt_desc2_no_color": "a person",
            "color_gt_desc1": {},
            "color_gt_desc2": {},
        }

        for d_idx in range(2):
            desc = descriptions[d_idx]
            parsed = extract_phrases(client, desc)

            if parsed is not None:
                # VALID_COLORS 밖의 색상 카운트
                for p in parsed:
                    for c in p["colors"]:
                        if c not in VALID_COLORS:
                            invalid_color_count += 1

                new_entry["phrases_per_desc"][d_idx] = [
                    (" ".join(p["colors"] + [p["item"]]) if p["colors"] else p["item"])
                    for p in parsed
                ]
                no_color_prompt, color_gt = build_fields_from_parsed(parsed)
                new_entry[f"grounding_prompt_desc{d_idx+1}_no_color"] = no_color_prompt
                new_entry[f"color_gt_desc{d_idx+1}"] = color_gt
                success_count += 1
            else:
                print(f"  FAILED [{i}] desc{d_idx+1}: {desc[:60]}...")
                fail_count += 1

        output_data.append(new_entry)

        if (idx_count + 1) % 10 == 0 or idx_count == 0:
            print(f"[{idx_count+1}/{len(indices)}] ID={entry['id']}, pic={entry['pic_path']}")
            print(f"  D1: {descriptions[0][:70]}...")
            print(f"    → no_color: {new_entry['grounding_prompt_desc1_no_color']}")
            print(f"    → color_gt: {new_entry['color_gt_desc1']}")
            print(f"  D2: {descriptions[1][:70]}...")
            print(f"    → no_color: {new_entry['grounding_prompt_desc2_no_color']}")
            print(f"    → color_gt: {new_entry['color_gt_desc2']}")

        time.sleep(0.05)

    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Done! {len(indices)} queries processed")
    print(f"  Success: {success_count}, Failed: {fail_count}")
    print(f"  Invalid colors (outside VALID_COLORS): {invalid_color_count}")
    print(f"  Saved to: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()