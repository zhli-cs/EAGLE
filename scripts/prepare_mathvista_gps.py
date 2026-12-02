"""Build the MathVista testmini geometry-problem-solving (GPS) subset in the
GeoQA question format, so it runs through the same gllava/eval/model_vqa.py.

GPS = testmini rows with metadata.task == "geometry problem solving"
(208 questions: 203 multiple choice with 4-5 options, 5 integer free-form).

Prompts follow the GeoQA test file exactly, so the model sees the format it
was trained on ("... in the following format: Answer: xxx.", options "A:...").

Output (in --out_dir):
    test_questions.jsonl   {"question_id", "image", "text"}       -> model_vqa.py
    test_answers.jsonl     {"question_id", "question_type", "answer",
                            "answer_letter", "choices", ...}      -> mathvista_gps_score.py
    images/<pid>.<ext>

Usage:
    python scripts/prepare_mathvista_gps.py --out_dir playground/data/mathvista_gps
    # offline, from a local copy of the HF parquet:
    python scripts/prepare_mathvista_gps.py --parquet /path/to/testmini-*.parquet \
        --out_dir playground/data/mathvista_gps
"""
import argparse
import json
import os

GPS_TASK = "geometry problem solving"
LETTERS = "ABCDEFGH"

MC_PROMPT = ("\nFirst perform reasoning, then finally select the question from the choices "
             "in the following format: Answer: xxx.\nQuestion:{question}\nChoices:\n{choices}")
FREE_PROMPT = ("\nFirst perform reasoning, then finally answer the question "
               "in the following format: Answer: xxx.\nQuestion:{question}")


def load_rows(parquet):
    import pyarrow.parquet as pq
    if not parquet:
        # Download the testmini parquet with huggingface_hub (already a transformers
        # dependency) rather than `datasets`, whose current releases need a newer
        # huggingface_hub than transformers 4.34 allows.
        from huggingface_hub import HfApi, hf_hub_download
        repo = "AI4Math/MathVista"
        files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset")
                 if f.startswith("data/testmini") and f.endswith(".parquet")]
        assert len(files) == 1, files
        parquet = hf_hub_download(repo, files[0], repo_type="dataset")
    return pq.read_table(parquet).to_pylist()


def image_bytes(row):
    return row["decoded_image"]["bytes"]            # parquet struct {bytes, path}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=None,
                        help="local MathVista testmini parquet; default: download it from AI4Math/MathVista")
    parser.add_argument("--out_dir", default="playground/data/mathvista_gps")
    args = parser.parse_args()

    rows = [r for r in load_rows(args.parquet) if r["metadata"]["task"] == GPS_TASK]
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)

    with open(os.path.join(args.out_dir, "test_questions.jsonl"), "w") as fq, \
         open(os.path.join(args.out_dir, "test_answers.jsonl"), "w") as fa:
        for r in rows:
            pid = str(r["pid"])
            ext = os.path.splitext(r["image"])[1] or ".png"
            rel_img = f"images/{pid}{ext}"
            with open(os.path.join(args.out_dir, rel_img), "wb") as f:
                f.write(image_bytes(r))

            choices = list(r["choices"] or [])
            if r["question_type"] == "multi_choice":
                assert len(choices) <= len(LETTERS) and r["answer"] in choices, pid
                text = MC_PROMPT.format(
                    question=r["question"],
                    choices="\n".join(f"{LETTERS[i]}:{c}" for i, c in enumerate(choices)))
                letter = LETTERS[choices.index(r["answer"])]
            else:
                text = FREE_PROMPT.format(question=r["question"])
                letter = None

            fq.write(json.dumps({"question_id": pid, "image": rel_img, "text": text},
                                ensure_ascii=False) + "\n")
            fa.write(json.dumps({"question_id": pid,
                                 "question_type": r["question_type"],
                                 "answer_type": r["answer_type"],
                                 "answer": r["answer"],
                                 "answer_letter": letter,
                                 "choices": choices,
                                 "precision": r.get("precision"),
                                 "language": r["metadata"]["language"],
                                 "source": r["metadata"]["source"]},
                                ensure_ascii=False) + "\n")

    n_mc = sum(r["question_type"] == "multi_choice" for r in rows)
    print(f"wrote {len(rows)} GPS questions ({n_mc} multiple choice, "
          f"{len(rows) - n_mc} free form) to {args.out_dir}")


if __name__ == "__main__":
    main()
