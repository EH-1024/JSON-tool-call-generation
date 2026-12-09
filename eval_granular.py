import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

def value_similarity(pred, ref):
    if type(pred) is bool or type(ref) is bool:
        return 1.0 if pred is ref else 0.0
    if isinstance(pred, (int, float)) and isinstance(ref, (int, float)):
        return 1.0 if abs(pred - ref) < 1e-6 else 0.0
    if isinstance(pred, str) and isinstance(ref, str):
        p, r = pred.strip().lower(), ref.strip().lower()
        return SequenceMatcher(None, p, r).ratio()
    if isinstance(pred, list) and isinstance(ref, list):
        if not pred and not ref:
            return 1.0
        if len(pred) != len(ref):
            return 0.0
        return sum(value_similarity(x, y) for x, y in zip(pred, ref)) / len(ref)
    if isinstance(pred, dict) and isinstance(ref, dict):
        keys = set(pred.keys()) | set(ref.keys())
        if not keys:
            return 1.0
        return sum(
            value_similarity(pred[k], ref[k]) if (k in pred and k in ref) else 0.0
            for k in keys
        ) / len(keys)
    return 1.0 if pred == ref else 0.0

def score_granular(pred_raw, ref_calls):
    try:
        parsed = json.loads(pred_raw)
    except Exception:
        return 0.0, 0.0, 0.0
    if not isinstance(parsed, list) or not all(isinstance(c, dict) for c in parsed):
        return 0.0, 0.0, 0.0

    pred_names = Counter(c.get("name") for c in parsed if isinstance(c.get("name"), str))
    ref_names = Counter(c.get("name") for c in ref_calls if isinstance(c.get("name"), str))
    tp = sum((pred_names & ref_names).values())
    prec = tp / sum(pred_names.values()) if pred_names else 0.0
    rec = tp / sum(ref_names.values()) if ref_names else 0.0
    tool_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    def flatten_fields(calls):
        fields = {}
        for idx, c in enumerate(calls):
            name = c.get("name", "")
            args = c.get("arguments")
            if isinstance(args, dict) and args:
                for k, v in args.items():
                    fields[(idx, name, k)] = v
            else:
                fields[(idx, name, "__no_args__")] = None
        return fields

    pred_fields = flatten_fields(parsed)
    ref_fields = flatten_fields(ref_calls)
    all_keys = set(pred_fields.keys()) | set(ref_fields.keys())
    if not all_keys:
        return tool_f1, 1.0, 1.0

    exact_hits = sum(
        1.0 for k in all_keys
        if k in pred_fields and k in ref_fields and pred_fields[k] == ref_fields[k]
    )
    soft_hits = sum(
        value_similarity(pred_fields[k], ref_fields[k])
        for k in all_keys if k in pred_fields and k in ref_fields
    )
    return tool_f1, exact_hits / len(all_keys), soft_hits / len(all_keys)

needed_ids = {json.loads(line)["id"] for line in Path("results/val_eval_A.jsonl").open()}
with open("data/xlam-function-calling-60k/xlam_function_calling_60k.json") as f:
    raw_data = json.load(f)

ref_by_id = {
    row["id"]: (json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"])
    for row in raw_data if row["id"] in needed_ids
}
del raw_data

print(f"{'Condition':<22} | {'Tool_F1':<8} | {'Field_Exact':<11} | {'Field_Soft':<10}")
print("-" * 60)
for label, fname in [
    ("Base", "results/val_eval_base.jsonl"),
    ("A_generation_only", "results/val_eval_A.jsonl"),
    ("B_generation_repair", "results/val_eval_B.jsonl"),
]:
    records = [json.loads(line) for line in Path(fname).open()]
    scores = [score_granular(r["output"], ref_by_id[r["id"]]) for r in records]
    f1 = sum(s[0] for s in scores) / len(scores)
    fe = sum(s[1] for s in scores) / len(scores)
    fs = sum(s[2] for s in scores) / len(scores)
    print(f"{label:<22} | {f1:<8.4f} | {fe:<11.4f} | {fs:<10.4f}")
