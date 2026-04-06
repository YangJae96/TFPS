import json

with open("cuhk_ollama-gt-all2.json") as f:
    data = json.load(f)

failed = []
for entry in data:
    for d_idx in range(2):
        phrases = entry["phrases_per_desc"][d_idx]
        prompt = entry[f"grounding_prompt_desc{d_idx+1}"]
        if prompt == "a person" and entry["descriptions"][d_idx]:
            failed.append({
                "id": entry["id"],
                "d_idx": d_idx+1,
                "desc": entry["descriptions"][d_idx][:80]
            })

print(f"Failed: {len(failed)}")
for f in failed:
    print(f"  ID={f['id']} desc{f['d_idx']}: {f['desc']}")