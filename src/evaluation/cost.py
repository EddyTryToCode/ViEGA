"""Cost accounting module for Frontier API inference on VMMU benchmark."""

from typing import Any, Dict, List, Optional


def calculate_sample_cost(
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    pricing_config: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Calculates financial cost in USD for a single inference call.
    
    Pricing rules conforming to Section 5:
    - If usage is missing: return nulls and status='unavailable'.
    - If usage is present but pricing is missing: return nulls and status='missing_pricing'.
    - If both present: compute input, output, and total USD costs.
    """
    if prompt_tokens is None and completion_tokens is None:
        return {
            "input_cost_usd": None,
            "output_cost_usd": None,
            "total_cost_usd": None,
            "cost_status": "unavailable",
        }

    if not pricing_config:
        return {
            "input_cost_usd": None,
            "output_cost_usd": None,
            "total_cost_usd": None,
            "cost_status": "missing_pricing",
        }

    input_rate = float(pricing_config.get("input_usd_per_1m", 0.0)) / 1_000_000.0
    output_rate = float(pricing_config.get("output_usd_per_1m", 0.0)) / 1_000_000.0

    p_tokens = prompt_tokens or 0
    c_tokens = completion_tokens or 0

    input_cost = p_tokens * input_rate
    output_cost = c_tokens * output_rate
    total_cost = input_cost + output_cost

    return {
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(total_cost, 6),
        "cost_status": "calculated",
    }


def project_run_cost(
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    pricing_config: Optional[Dict[str, Any]],
    target_count: int = 2548,
) -> Dict[str, Any]:
    """Projects total cost for full benchmark run based on pilot sample averages."""
    if not pricing_config:
        return {
            "cost_per_sample_usd": None,
            "projected_total_usd": None,
            "status": "missing_pricing",
        }

    input_rate = float(pricing_config.get("input_usd_per_1m", 0.0)) / 1_000_000.0
    output_rate = float(pricing_config.get("output_usd_per_1m", 0.0)) / 1_000_000.0

    sample_input = mean_prompt_tokens * input_rate
    sample_output = mean_completion_tokens * output_rate
    cost_per_sample = sample_input + sample_output
    projected_total = cost_per_sample * target_count

    return {
        "mean_prompt_tokens": round(mean_prompt_tokens, 1),
        "mean_completion_tokens": round(mean_completion_tokens, 1),
        "target_count": target_count,
        "cost_per_sample_usd": round(cost_per_sample, 6),
        "projected_total_usd": round(projected_total, 4),
        "status": "projected",
    }


def summarize_costs(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates cost and token accounting across a list of prediction records."""
    total_samples = len(predictions)
    if total_samples == 0:
        return {
            "total_samples": 0,
            "samples_with_cost": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "total_input_cost_usd": 0.0,
            "total_output_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "avg_cost_per_sample_usd": 0.0,
        }

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_input_cost = 0.0
    total_output_cost = 0.0
    total_cost = 0.0
    samples_with_cost = 0
    samples_with_tokens = 0

    for p in predictions:
        pt = p.get("prompt_tokens")
        ct = p.get("completion_tokens")
        tt = p.get("total_tokens")

        if pt is not None:
            total_prompt_tokens += pt
            samples_with_tokens += 1
        if ct is not None:
            total_completion_tokens += ct
        if tt is not None:
            total_tokens += tt
        elif pt is not None or ct is not None:
            total_tokens += (pt or 0) + (ct or 0)

        in_cost = p.get("input_cost_usd")
        out_cost = p.get("output_cost_usd")
        tot_cost = p.get("estimated_cost_usd") or p.get("total_cost_usd")

        if tot_cost is not None:
            total_cost += float(tot_cost)
            samples_with_cost += 1
        if in_cost is not None:
            total_input_cost += float(in_cost)
        if out_cost is not None:
            total_output_cost += float(out_cost)

    token_divisor = max(samples_with_tokens, 1)
    cost_divisor = max(samples_with_cost, 1)

    return {
        "total_samples": total_samples,
        "samples_with_cost": samples_with_cost,
        "samples_with_tokens": samples_with_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "avg_prompt_tokens": round(total_prompt_tokens / token_divisor, 2),
        "avg_completion_tokens": round(total_completion_tokens / token_divisor, 2),
        "total_input_cost_usd": round(total_input_cost, 4),
        "total_output_cost_usd": round(total_output_cost, 4),
        "total_cost_usd": round(total_cost, 4),
        "avg_cost_per_sample_usd": round(total_cost / cost_divisor, 6) if samples_with_cost > 0 else 0.0,
    }
