"""Rule-based accuracy on the MathVista testmini GPS subset.

Multiple choice: the option letter is extracted with the same patterns as
the GeoQA scorer (extended to A-E, since some GPS items have 5 options); if no
letter is found, an "Answer: <option text>" line matching one option is
accepted. Free form (5 integer questions): the number after the last
"Answer:" (else the last number in the response) is compared with the answer.

No LLM-based answer extraction is used (MathVista's official scorer extracts
answers with GPT), so a response that never states its option can score
differently from the official pipeline; "nones" counts such responses.

Usage:
    python scripts/mathvista_gps_score.py \
        --ground_truth_file playground/data/mathvista_gps/test_answers.jsonl \
        --predictions_file results/mathvista_gps/<run>_merged.jsonl
"""
import argparse
import json
import re
from collections import defaultdict

L = "A-E"
NUM = r"-?\d+(?:\.\d+)?"


def extract_letter(answer):
    # phrases are case-insensitive, the option letter itself must be upper case
    patterns = [
        rf"(?i:Answer:)\s*\(?([{L}])\b",
        rf"(?i:the correct answer is option) ([{L}])\b",
        rf"(?i:the answer is option) ([{L}])\b",
        rf"(?i:the answer is) \(?([{L}])\)?(?![a-zA-Z])",
        rf"(?i:option) ([{L}]) (?i:is selected)",
    ]
    for p in patterns:
        m = re.search(p, answer)
        if m:
            return m.group(1)
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    for s in sentences[-2:]:
        m = re.search(rf"(?i:is) ([{L}])\b", s)
        if m:
            return m.group(1)
    return None


def norm(s):
    return re.sub(r"\s+", "", str(s)).rstrip(".").lower()


def final_segment(answer):
    """Text after the last "Answer:", else the last non-empty line."""
    if "Answer:" in answer:
        return answer.rsplit("Answer:", 1)[-1]
    lines = [l for l in answer.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def extract_choice(answer, choices):
    letter = extract_letter(answer)
    if letter is not None:
        return letter
    tail = norm(final_segment(answer))
    hits = [i for i, c in enumerate(choices) if norm(c) == tail]
    return "ABCDE"[hits[0]] if len(hits) == 1 else None


def extract_number(answer):
    answer = answer.replace(",", "")
    if "Answer:" in answer:
        nums = re.findall(NUM, answer.rsplit("Answer:", 1)[-1])
        if nums:
            return nums[0]
    nums = re.findall(NUM, answer)
    return nums[-1] if nums else None


def is_correct(pred_text, gt):
    if gt["question_type"] == "multi_choice":
        pred = extract_choice(pred_text, gt["choices"])
        return pred, pred == gt["answer_letter"]
    pred = extract_number(pred_text)
    try:
        return pred, pred is not None and abs(float(pred) - float(gt["answer"])) < 1e-6
    except ValueError:
        return pred, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground_truth_file", default="playground/data/mathvista_gps/test_answers.jsonl")
    parser.add_argument("--predictions_file", required=True)
    parser.add_argument("--save_scored", action="store_true",
                        help="write <pred>_scored.jsonl with the extracted answer per question")
    args = parser.parse_args()

    gts = {str(g["question_id"]): g for g in map(json.loads, open(args.ground_truth_file))}
    preds = [json.loads(l) for l in open(args.predictions_file)]
    assert len(preds) == len(gts), f"{len(preds)} predictions vs {len(gts)} GPS questions"

    total = correct = none = 0
    by_group = defaultdict(lambda: [0, 0])
    scored = []
    for p in preds:
        gt = gts[str(p["question_id"])]
        pred, ok = is_correct(p["text"], gt)
        total += 1
        correct += ok
        none += pred is None
        for key in (gt["question_type"], gt["language"]):
            by_group[key][0] += ok
            by_group[key][1] += 1
        scored.append({"question_id": p["question_id"], "pred": pred, "gt": gt["answer_letter"] or gt["answer"],
                       "correct": bool(ok)})

    print(f"nones : {none}")
    for key, (c, n) in sorted(by_group.items()):
        print(f"  {key:14s} {c}/{n} = {100 * c / n:.2f}%")
    print(f"Accuracy: {100 * correct / total:.2f}%")

    if args.save_scored:
        out = args.predictions_file.rsplit(".jsonl", 1)[0] + "_scored.jsonl"
        with open(out, "w") as f:
            for s in scored:
                f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
