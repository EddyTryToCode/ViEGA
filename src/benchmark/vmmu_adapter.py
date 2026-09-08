"""VMMU Benchmark Adapter ensuring strict Clean Input Contract (zero leakage)."""

from typing import Any, Dict, List, Optional
from PIL import Image


class VMMUAdapter:
    """Benchmark adapter providing a secure contract between VMMU Parquet records
    and Model Runners / Evaluators.
    """

    @staticmethod
    def build_model_input(record: Dict[str, Any], prompt_language: str = "vn") -> Dict[str, Any]:
        """Creates the input dictionary strictly passed to the VLM.
        
        LEAKAGE POLICY:
        - Contains ONLY 'image' and 'prompt'.
        - Excludes 'ID', 'image_path', 'ground_truth', 'subject', 'multiple_question'
          because IDs and filenames frequently contain '_key_<GT>_' leakage.
        """
        prompt_col = "vn_prompt" if prompt_language == "vn" else "en_prompt"
        prompt_text = record.get(prompt_col, "")
        image = record.get("image")

        return {
            "image": image,
            "prompt": prompt_text,
            "prompt_language": prompt_language,
        }

    @staticmethod
    def build_evaluator_metadata(record: Dict[str, Any]) -> Dict[str, Any]:
        """Extracts metadata isolated exclusively for evaluation and reporting.
        NEVER pass this to the model runner.
        """
        return {
            "id": str(record.get("ID", "")),
            "sample_id": str(record.get("ID", "")),
            "ground_truth": str(record.get("ground_truth", "")).strip(),
            "subject": str(record.get("subject", "")).strip(),
            "multiple_question": bool(record.get("multiple_question", False)),
            "image_path": str(record.get("image_path", "")),
        }

    @staticmethod
    def create_prediction_record(
        sample_id: str,
        model_name: str,
        prompt_language: str,
        raw_output: str,
        parsed_answer: Optional[str],
        ground_truth: str,
        subject: str,
        is_correct: bool,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: float = 0.0,
        tool_calls: Optional[List[Any]] = None,
        backend_model_id: Optional[str] = None,
        condition: str = "multimodal",
        backend: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a standardized VMMU prediction record."""
        return {
            "id": str(sample_id),
            "sample_id": str(sample_id),
            "model": model_name,
            "backend_model_id": backend_model_id,
            "backend": backend,
            "condition": condition,
            "prompt_language": prompt_language,
            "raw_output": raw_output,
            "parsed_answer": parsed_answer,
            "ground_truth": ground_truth,
            "subject": subject,
            "correct": is_correct,
            "is_correct": is_correct,
            "has_extraction": parsed_answer is not None,
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(total_tokens),
            "latency_ms": round(float(latency_ms), 2),
            "tool_calls": tool_calls or [],
        }
