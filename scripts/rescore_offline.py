import argparse
import json
import pandas as pd
from pathlib import Path
from src.evaluation.scorer import extract_answer_from_text, check_answer_correctness

def main():
    parser = argparse.ArgumentParser(description="Offline rescore predictions")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions.jsonl")
    parser.add_argument("--manifest", type=str, default="data/vqa_full_audit.csv", help="Path to manifest csv")
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    rescored_path = pred_path.parent / "predictions_rescored.jsonl"
    changes_path = pred_path.parent / "parser_changed_samples.csv"

    # Load manifest mapping
    print(f"Loading manifest from {args.manifest}...")
    manifest_df = pd.read_csv(args.manifest)
    mq_map = dict(zip(manifest_df['ID'], manifest_df['multiple_question'].fillna(False)))

    records = []
    changed_samples = []

    old_correct_count = 0
    new_correct_count = 0
    total = 0

    print(f"Rescoring predictions from {pred_path}...")
    with open(pred_path, "r", encoding="utf-8") as f, \
         open(rescored_path, "w", encoding="utf-8") as out_f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            total += 1
            
            sample_id = record.get("sample_id") or record.get("id")
            raw_output = record.get("raw_output", "")
            ground_truth = str(record.get("ground_truth", ""))
            
            is_mq = bool(mq_map.get(sample_id, False))
            
            # Old values
            old_parsed = record.get("parsed_answer")
            old_correct = bool(record.get("is_correct", False))
            
            if old_correct:
                old_correct_count += 1
            
            # New extraction
            new_parsed = extract_answer_from_text(raw_output)
            
            # New correctness
            new_correct = check_answer_correctness(new_parsed, ground_truth, is_multiple_choice=is_mq)
            
            if new_correct:
                new_correct_count += 1
            
            # Track changes
            if old_correct != new_correct:
                changed_samples.append({
                    "sample_id": sample_id,
                    "subject": record.get("subject", ""),
                    "multiple_question": is_mq,
                    "ground_truth": ground_truth,
                    "old_parsed": old_parsed,
                    "new_parsed": new_parsed,
                    "old_correct": old_correct,
                    "new_correct": new_correct
                })
            
            # Update record
            record["parsed_answer"] = new_parsed
            record["is_correct"] = new_correct
            record["correct"] = new_correct
            record["has_extraction"] = new_parsed is not None
            
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)

    # Save changes
    if changed_samples:
        changes_df = pd.DataFrame(changed_samples)
        changes_df.to_csv(changes_path, index=False)
        print(f"Found {len(changed_samples)} samples that changed. Saved to {changes_path}")
    else:
        print("No samples changed result.")

    print("\n--- RESCORING SUMMARY ---")
    print(f"Total Samples  : {total}")
    print(f"Old Accuracy   : {old_correct_count / total:.2%}")
    print(f"New Accuracy   : {new_correct_count / total:.2%}")
    print(f"Rescored predictions saved to: {rescored_path}")

if __name__ == "__main__":
    main()
