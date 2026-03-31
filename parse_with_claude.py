"""
Claude API를 사용하여 TBPS description에서 clothing/accessory phrase를 추출하는 스크립트.
원본 TBPS 라벨 파일(CUHK-SYSU-TBPS_test, PRW-TBPS_test)을 직접 입력으로 받습니다.

Usage:
    # 먼저 50개만 테스트 (~2분)
    python extract_phrases_llm.py -i CUHK-SYSU-TBPS_test -o cuhk_phrases_llm.json -n 50

    # 전체 실행 (~1.5시간)
    python extract_phrases_llm.py -i CUHK-SYSU-TBPS_test -o cuhk_phrases_llm.json

    # PRW도 동일
    python extract_phrases_llm.py -i PRW-TBPS_test -o prw_phrases_llm.json
"""

import json
import argparse
import time
import anthropic

PROMPT_TEMPLATE = """Extract clothing and accessory phrases from this person description.

Rules:
- Each phrase MUST include color if mentioned (e.g., "white long-sleeved shirt", NOT "sleeved shirt")
- Keep modifiers like "long", "short", "striped", "sleeveless" attached to the item
- Include accessories: bag, backpack, glasses, watch, hat, umbrella, etc.
- Do NOT include hair, body shape, age, or actions
- Return ONLY a JSON list, nothing else. No markdown, no explanation.

Description: "{desc}"

Example:
Input: "The woman is wearing a collared, white long-sleeved shirt tucked into a long gray skirt."
Output: ["white long-sleeved shirt", "long gray skirt"]

Input: "A man is wearing a blue and black striped shirt with white sneakers and carrying a backpack"
Output: ["blue and black striped shirt", "white sneakers", "backpack"]

Input: "The girl is wearing a blue skirt and striped shirt and work boots. She has long hair and carries a large blue bag."
Output: ["striped shirt", "blue skirt", "work boots", "large blue bag"]"""


def extract_phrases(client, description, max_retries=3):
    """Claude API로 description에서 phrase 추출"""
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=200,
                messages=[{
                    "role": "user",
                    "content": PROMPT_TEMPLATE.format(desc=description)
                }]
            )
            text = response.content[0].text.strip()
            text = text.replace("```json", "").replace("```", "").strip()
            phrases = json.loads(text)
            return phrases
        except json.JSONDecodeError as e:
            print(f"    JSON parse error (attempt {attempt+1}): {e}")
            print(f"    Raw response: {text[:100]}")
        except Exception as e:
            print(f"    API error (attempt {attempt+1}): {e}")
            time.sleep(2)
    return None



# python parse_with_claude.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_phrases_llm.json -n 50

### python parse_with_claude.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_phrases_llm-all.json


#### python parse_with_claude.py -i .asset/CUHK-SYSU-TBPS_test -o cuhk_phrases_llm_sampled.json -n 100

# 출력:
# Processing 50/2900 queries (step=58)
# Indices: [0, 58, 116, ..., 2842]

def main():
    parser = argparse.ArgumentParser(description="LLM-based phrase extraction for TBPS")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input TBPS label file")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output JSON file")
    parser.add_argument("--num", "-n", type=int, default=-1, help="Number of queries (-1 for all)")
    parser.add_argument("--api_key", type=str, default=None, help="Anthropic API key (or set ANTHROPIC_API_KEY env)")
    args = parser.parse_args()

    # API 클라이언트
    if args.api_key:
        client = anthropic.Anthropic(api_key=args.api_key)
    else:
        client = anthropic.Anthropic()

    # 원본 파일 로드
    with open(args.input, "r") as f:
        raw_data = json.load(f)

    print(f"Loaded {len(raw_data)} entries from {args.input}")

    # description 키 자동 감지 ("desrciption" 오타 대응)
    if "desrciption" in raw_data[0]:
        desc_key = "desrciption"
    elif "descriptions" in raw_data[0]:
        desc_key = "descriptions"
    else:
        desc_key = "description"
    print(f"Description key: '{desc_key}'")

    # num_to_process = len(raw_data) if args.num == -1 else min(args.num, len(raw_data))
    # print(f"Processing {num_to_process}/{len(raw_data)} queries...\n")

    output_data = []
    success_count = 0
    fail_count = 0

    # for i in range(num_to_process):
    #     entry = raw_data[i]

    # 수정: interval 방식
    if args.num == -1:
        indices = list(range(len(raw_data)))
    else:
        step = max(1, len(raw_data) // args.num)
        indices = list(range(0, len(raw_data), step))[:args.num]
    
    print(f"Processing {len(indices)}/{len(raw_data)} queries (step={step if args.num != -1 else 1})")
    print(f"  Indices: [{indices[0]}, {indices[1]}, ..., {indices[-1]}]\n")

    for idx_count, i in enumerate(indices):
        entry = raw_data[i]
        descriptions = entry[desc_key]

        new_entry = {
            "id": entry["id"],
            "pic_path": entry["pic_path"],
            "descriptions": descriptions,
            "phrases_per_desc": [[], []],
        }

        for d_idx in range(2):
            desc = descriptions[d_idx]
            phrases = extract_phrases(client, desc)

            if phrases is not None:
                new_entry["phrases_per_desc"][d_idx] = phrases
                success_count += 1
            else:
                print(f"  FAILED [{i}] desc{d_idx+1}: {desc[:60]}...")
                fail_count += 1

        # desc별 grounding prompt
        for d_idx in range(2):
            phrases = new_entry["phrases_per_desc"][d_idx]
            if phrases:
                new_entry[f"grounding_prompt_desc{d_idx+1}"] = " . ".join(phrases) + " . a person"
            else:
                new_entry[f"grounding_prompt_desc{d_idx+1}"] = "a person"

        # merged prompt
        all_phrases = []
        for d_idx in range(2):
            for p in new_entry["phrases_per_desc"][d_idx]:
                if p not in all_phrases:
                    all_phrases.append(p)
        new_entry["merged_phrases"] = all_phrases
        new_entry["grounding_prompt"] = " . ".join(all_phrases) + " . a person"

        output_data.append(new_entry)

        # 진행상황
        # if (i + 1) % 10 == 0 or i == 0:
        #     print(f"[{i+1}/{num_to_process}] ID={entry['id']}, pic={entry['pic_path']}")
        if (idx_count + 1) % 10 == 0 or idx_count == 0:
            print(f"[{idx_count+1}/{len(indices)}] ID={entry['id']}, pic={entry['pic_path']}")
            print(f"  D1: {descriptions[0][:70]}...")
            print(f"    → {new_entry['phrases_per_desc'][0]}")
            print(f"    → {new_entry['grounding_prompt_desc1']}")
            print(f"  D2: {descriptions[1][:70]}...")
            print(f"    → {new_entry['phrases_per_desc'][1]}")
            print(f"    → {new_entry['grounding_prompt_desc2']}")

        # # 50개마다 중간 저장
        # if (i + 1) % 50 == 0:
        #     with open(args.output, "w") as f:
        #         json.dump(output_data, f, indent=2, ensure_ascii=False)
        #     print(f"\n  [중간 저장] {args.output} ({len(output_data)} entries)\n")

        time.sleep(0.05)

    # 최종 저장
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"Done! {len(indices)} queries processed")
    print(f"  Success: {success_count}, Failed: {fail_count}")
    print(f"  Saved to: {args.output}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
