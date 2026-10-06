"""Build diagnosis/annotations_v2/review_data.js for reviewer.html (plain-language review of Claude's prelabels).

Per item: Claude's prelabel (from claude/prelabels_full100_for_review.csv) and the model's full reasoning trace
used for labelling: the C0' rerun (runs/E1/thinking/C0) for set H, the annotation rerun (runs/ANN/thinking/C0)
for set F. Run again after new traces or labels arrive.

Run: python scripts/build_review_data.py
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

ANN = paths.BASE_DIR / "diagnosis" / "annotations_v2"


def main() -> None:
    labels = {r["sample_id"]: r for r in csv.DictReader(open(ANN / "claude" / "prelabels_full100_for_review.csv", encoding="utf-8-sig"))}
    traces = {}
    for run in ("E1/thinking/C0", "ANN/thinking/C0"):
        p = paths.RUNS_DIR / run / "predictions.jsonl"
        if p.exists():
            for sid, r in data.load_predictions(p).items():
                traces.setdefault(sid, {"run": run, "answer": r.get("parsed_answer"), "correct": bool(r.get("is_correct")),
                                        "tokens": r.get("completion_tokens"), "reasoning": r.get("reasoning_content") or "",
                                        "final": r.get("raw_output") or ""})
    audit_dir = paths.RESULTS_DIR / "tables" / "benchmark_audit"
    confirmed = {r["sample_id"] for r in csv.DictReader(open(audit_dir / "human_verify_high_confidence.csv", encoding="utf-8-sig"))
                 if r["human_agrees"].strip().upper() == "Y"}
    audit = {r["sample_id"]: r for r in csv.DictReader(open(audit_dir / "gt_audit_both_wrong_claude.csv", encoding="utf-8-sig"))}
    sealed = {json.loads(l)["sample_id"]: json.loads(l) for l in open(ANN / "claude" / "SEALED_labels_claude_all100.jsonl", encoding="utf-8")}

    def gt_status(sid: str, lab: dict) -> str:
        """confirmed_wrong | suspect | verified | unverified - so reviewers never have to re-check GT themselves."""
        if sid in confirmed:
            return "confirmed_wrong"
        if (audit.get(sid, {}).get("verdict") in ("GT_WRONG", "UNSURE", "AMBIGUOUS", "ITEM_INVALID")
                or lab["item_validity"] != "VALID"):
            return "suspect"
        ref = str(sealed.get(sid, {}).get("reference_answer", ""))
        return "unverified" if ("NOT_VERIFIED" in ref or ref.endswith("?")) else "verified"

    items = json.loads((ANN / "items.js").read_text(encoding="utf-8").split("=", 1)[1].rstrip().rstrip(";"))
    out = []
    for it in items:
        lab = labels[it["sample_id"]]
        tr = traces.get(it["sample_id"])
        quote = (lab["evidence_quote"] or "").strip()
        pattern = re.compile(r"\s+".join(map(re.escape, quote.split()))) if quote else None
        in_trace = bool(pattern and tr and pattern.search(tr["reasoning"] + "\n" + tr["final"]))
        if pattern and not in_trace and pattern.search(it.get("reasoning") or ""):
            # older prelabels quote the original baseline answer text (the baseline kept no reasoning trace)
            tr = {"run": "baseline", "answer": it["model_answer"], "correct": False, "tokens": it.get("completion_tokens"),
                  "reasoning": "", "final": it.get("reasoning") or ""}
        out.append({
            "no": it["no"], "sample_id": it["sample_id"], "set": it["set"], "domain": it["domain"],
            "ground_truth": it["ground_truth"], "baseline_answer": it["model_answer"],
            "question_text": it.get("question_text_reference", ""), "human_description": it.get("human_description", ""),
            "label": {k: lab[k] for k in ("item_validity", "required_evidence", "evidence_check", "primary_failure", "secondary_failure",
                                          "minimal_intervention", "confidence", "evidence_quote", "notes")},
            "trace": tr, "gt_status": gt_status(it["sample_id"], lab),
        })
    dst = ANN / "review_data.js"
    dst.write_text("window.REVIEW = " + json.dumps(out, ensure_ascii=False) + ";\n", encoding="utf-8")
    print(f"wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB): {len(out)} items, {sum(1 for o in out if o['trace'])} with traces, "
          f"{sum(1 for o in out if o['label']['primary_failure'] == 'PENDING_TRACE')} still pending; GT status "
          f"{dict(__import__('collections').Counter(o['gt_status'] for o in out))}")


if __name__ == "__main__":
    main()
