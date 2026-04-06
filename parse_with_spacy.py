import json
import argparse
import spacy

nlp = spacy.load("en_core_web_sm")

VALID_COLORS = {
    "red", "blue", "black", "white", "gray", "brown",
    "green", "yellow", "pink", "purple", "orange",
    "beige", "navy", "khaki", "maroon"
}

COLOR_MAP = {
    "dark": "black", "charcoal": "black",
    "olive": "green", "army": "green", "military": "green",
    "sky": "blue", "light": "blue",
    "cream": "white", "ivory": "white", "off-white": "white",
    "burgundy": "maroon", "wine": "maroon",
    "tan": "khaki", "sand": "khaki", "camel": "khaki",
    "coral": "orange", "salmon": "orange",
    "lavender": "purple", "violet": "purple",
    "mint": "green", "teal": "green",
}
CLOTHING = {
    "shirt", "pants", "jacket", "coat", "skirt", "dress",
    "sneakers", "shoes", "boots", "sandals", "heels",
    "hat", "cap", "bag", "backpack", "watch", "glasses",
    "hoodie", "sweater", "cardigan", "vest", "blouse",
    "jeans", "shorts", "trousers", "leggings", "suit", "scarf",
    "top", "tee", "pullover", "tracksuit",
    # "short" 제거 → "shorts"만 유지
    # "collar" 제거 → clothing 아님
}

NORMALIZE_ITEM = {
    "trousers": "pants",
    "trouser": "pants",
    "jean": "jeans",
    "shoe": "shoes",
    "sneaker": "sneakers",
    "boot": "boots",
    "sandal": "sandals",
    "heel": "heels",
    "legging": "leggings",
    # "short" 제거
}

def extract_items(desc):
    doc = nlp(desc.lower())
    results = []
    visited = set()

    for i, token in enumerate(doc):
        if token.lemma_ not in CLOTHING or i in visited:
            continue

        colors = []
        modifiers = []

        # left context 탐색
        j = i - 1
        while j >= 0:
            t = doc[j]
            if t.pos_ == "CCONJ":  # "and" 건너뜀
                j -= 1
                continue
            if t.pos_ not in ["ADJ", "NOUN"]:
                # 하이픈 compound 처리 (ex. "long-sleeved")
                if "-" in t.text:
                    modifiers.append(t.text)
                    j -= 1
                    continue
                break
            c = normalize_color(t.text)
            if c:
                colors.append(c)
            else:
                modifiers.append(t.text)
            j -= 1

        item_base = NORMALIZE_ITEM.get(token.lemma_, token.lemma_)
        item_name = " ".join(list(reversed(modifiers)) + [item_base]).strip()
        colors = list(dict.fromkeys(colors))

        results.append({"item": item_name, "colors": colors})
        visited.add(i)

    return results

def normalize_color(w):
    w = w.lower().strip()
    if w in VALID_COLORS:
        return w
    if w in COLOR_MAP:
        return COLOR_MAP[w]
    return None



def build_output(parsed):
    phrases = []
    color_gt = {}
    items = []

    seen_items = set()
    for p in parsed:
        item = p["item"]
        if item in seen_items:
            continue
        seen_items.add(item)

        colors = p["colors"]
        if colors:
            phrases.append(" ".join(colors + [item]))
        else:
            phrases.append(item)

        color_gt[item] = colors
        items.append(item)

    grounding_prompt = " . ".join(items) + " . a person" if items else "a person"

    return phrases, grounding_prompt, color_gt


def process(input_path, output_path):
    with open(input_path, "r") as f:
        data = json.load(f)

    # description key 자동 감지
    if "desrciption" in data[0]:
        desc_key = "desrciption"
    elif "descriptions" in data[0]:
        desc_key = "descriptions"
    else:
        desc_key = "description"
    print(f"Description key: '{desc_key}'")

    output = []
    for entry in data:
        descriptions = entry[desc_key]
        new_entry = {
            "id": entry["id"],
            "pic_path": entry["pic_path"],
            "descriptions": descriptions,
            "phrases_per_desc": [],
            "grounding_prompt_desc1_no_color": "a person",
            "grounding_prompt_desc2_no_color": "a person",
            "color_gt_desc1": {},
            "color_gt_desc2": {}
        }

        for i, desc in enumerate(descriptions):
            parsed = extract_items(desc)
            phrases, prompt, color_gt = build_output(parsed)

            new_entry["phrases_per_desc"].append(phrases)

            if i == 0:
                new_entry["grounding_prompt_desc1_no_color"] = prompt
                new_entry["color_gt_desc1"] = color_gt
            else:
                new_entry["grounding_prompt_desc2_no_color"] = prompt
                new_entry["color_gt_desc2"] = color_gt

        output.append(new_entry)

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"Saved → {output_path} ({len(output)} entries)")


def test_cases():
    cases = [
        "The man is wearing a blue and black short sleeved shirt and black pants with white sneakers.",
        "A woman in a dark long-sleeved shirt tucked into a long gray skirt carrying a backpack.",
        "A woman wearing a black, white and green shirt, a pair of black pants and a pair of gray shoes.",
        "The woman has on glasses and is carrying a bag. She has a pale shirt and grey pants on with dark shoes.",
        "The man is wearing a light blue polo shirt. He has a black watch on his left writs. He is wearing khaki shorts and white sneakers with a black design on them."
        # "He wears a striped shirt with white collar and navy trousers.",
        # "A man is wearing a blue and black striped shirt with a white collar, white sneakers and a backpack.",
        # "The girl is wearing an olive jacket with cream pants and carrying a burgundy bag.",
    ]
    for desc in cases:
        result = extract_items(desc)
        _, prompt, color_gt = build_output(result)
        print(f"Input:  {desc}")
        print(f"Items:  {result}")
        print(f"Prompt: {prompt}")
        print(f"Colors: {color_gt}")
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=False)
    parser.add_argument("-o", "--output", required=False)
    parser.add_argument("--test", action="store_true", help="Run test cases")
    args = parser.parse_args()

    if args.test:
        test_cases()
    else:
        if not args.input or not args.output:
            parser.error("-i and -o are required unless --test is used")
        process(args.input, args.output)