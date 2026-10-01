"""Evaluation and scoring module reproducing official VMMU evaluation logic."""

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional


def extract_answer_from_text(text: Optional[str]) -> Optional[str]:
    """Extract answer from curly braces in text following official VMMU protocol.
    
    Example:
        "{A}" -> "A"
        "Đáp án là {B}." -> "B"
    """
    if not text:
        return None
    matches = re.findall(r'\{([^}]*)\}', text)
    if matches:
        return matches[-1].strip()
    
    # Optional robust fallback if curly braces are omitted by model:
    # Look for explicit patterns like 'Đáp án: A', 'Answer: A', or trailing single letter
    fallback_match = re.search(r'(?:đáp án|answer|chọn|choice)[\s:]*([A-D])\b', text, re.IGNORECASE)
    if fallback_match:
        return fallback_match.group(1).strip()

    return None


def normalize_answer(answer: Optional[str]) -> str:
    """Normalize answer by removing spaces, commas, and other punctuation."""
    if not answer:
        return ""
    normalized = re.sub(r'[,\s\.\-\(\)\[\]]+', '', str(answer))
    return normalized.upper()


def check_answer_correctness(extracted_answer: Optional[str], ground_truth: str, is_multiple_choice: bool = False) -> bool:
    """Check whether extracted answer matches ground truth after normalization."""
    if extracted_answer is None or not ground_truth:
        return False
        
    if is_multiple_choice:
        # For multiple questions, ground truth is like "CB" and extracted might be "C, B"
        # We extract only alphanumeric characters, split into lists, sort, and compare
        # to ensure order-agnostic matching (e.g., ["C", "B"] == ["B", "C"])
        norm_extracted = re.sub(r'[^A-Z0-9]', '', str(extracted_answer).upper())
        norm_gt = re.sub(r'[^A-Z0-9]', '', str(ground_truth).upper())
        return sorted(list(norm_extracted)) == sorted(list(norm_gt))
    else:
        return normalize_answer(extracted_answer) == normalize_answer(ground_truth)


def calculate_rates_by_subject(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate extraction rate and accuracy rate partitioned by subject."""
    subject_stats = defaultdict(lambda: {'total': 0, 'extracted': 0, 'correct': 0})
    
    for result in results:
        subject = result.get('subject', 'Unknown')
        subject_stats[subject]['total'] += 1
        if result.get('has_extraction', False):
            subject_stats[subject]['extracted'] += 1
        if result.get('is_correct', False):
            subject_stats[subject]['correct'] += 1
            
    rates = {}
    total_samples = 0
    total_extracted = 0
    total_correct = 0

    for subject, stats in subject_stats.items():
        n = stats['total']
        ext = stats['extracted']
        corr = stats['correct']
        total_samples += n
        total_extracted += ext
        total_correct += corr
        
        rates[subject] = {
            'total': n,
            'extracted': ext,
            'correct': corr,
            'extraction_rate': ext / n if n > 0 else 0.0,
            'accuracy_rate': corr / n if n > 0 else 0.0,
        }

    rates['OVERALL'] = {
        'total': total_samples,
        'extracted': total_extracted,
        'correct': total_correct,
        'extraction_rate': total_extracted / total_samples if total_samples > 0 else 0.0,
        'accuracy_rate': total_correct / total_samples if total_samples > 0 else 0.0,
    }

    return rates
