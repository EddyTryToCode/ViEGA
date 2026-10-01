import json
import sys
import yaml
from pathlib import Path
from PIL import Image

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

def run_tests():
    print("--- Test 1: Config loading ---", flush=True)
    with open("configs/frontier_models.yaml") as f:
        cfg = yaml.safe_load(f)
    assert "models" in cfg
    assert "gemini_candidate" in cfg["models"]
    assert "openai_candidate" in cfg["models"]
    print("Config OK, models:", list(cfg["models"].keys()), flush=True)

    print("--- Test 2: Adapters factory ---", flush=True)
    from src.models.providers import create_adapter, GeminiAdapter, OpenAIAdapter, OpenAICompatibleAdapter
    from src.models.providers.base import BaseProviderAdapter

    g_adapt = create_adapter(cfg["models"]["gemini_candidate"])
    assert isinstance(g_adapt, GeminiAdapter)
    o_adapt = create_adapter(cfg["models"]["openai_candidate"])
    assert isinstance(o_adapt, OpenAIAdapter)
    or_adapt = create_adapter(cfg["models"]["openrouter_candidate"])
    assert isinstance(or_adapt, OpenAICompatibleAdapter)
    print("Adapters OK", flush=True)

    print("--- Test 3: Base64 encoding ---", flush=True)
    img = Image.new("RGB", (32, 32), color="blue")
    b64 = BaseProviderAdapter.encode_image_to_base64(img)
    assert isinstance(b64, str) and len(b64) > 0
    print("Base64 encoding OK", flush=True)

    print("--- Test 4: Cost module ---", flush=True)
    from src.evaluation.cost import calculate_sample_cost, project_run_cost, summarize_costs
    cost = calculate_sample_cost(1000, 200, cfg["models"]["gemini_candidate"]["pricing"])
    assert cost["cost_status"] == "calculated"
    assert cost["total_cost_usd"] > 0
    print("Sample cost calculated:", cost, flush=True)

    proj = project_run_cost(1000, 200, cfg["models"]["gemini_candidate"]["pricing"], target_count=2548)
    assert proj["projected_total_usd"] > 0
    print("Projected cost (2548):", proj["projected_total_usd"], flush=True)

    summary = summarize_costs([
        {"prompt_tokens": 100, "completion_tokens": 50, "total_cost_usd": 0.001, "estimated_cost_usd": 0.001},
        {"prompt_tokens": 200, "completion_tokens": 80, "total_cost_usd": 0.002, "estimated_cost_usd": 0.002},
    ])
    assert summary["total_samples"] == 2
    assert summary["total_prompt_tokens"] == 300
    print("Cost summary OK", flush=True)

    print("--- Test 5: Runner instantiation ---", flush=True)
    from src.models.runners.api_runner import FrontierAPIRunner
    runner = FrontierAPIRunner.from_model_key("gemini_candidate", config_path="configs/frontier_models.yaml")
    assert runner.is_mock is False
    assert runner.provider == "gemini"
    print("Runner OK:", runner.model_name, runner.provider, flush=True)

    print("--- Test 6: Evaluator instantiation ---", flush=True)
    from src.evaluation.evaluator_frontier_api import FrontierAPIEvaluator
    evaluator = FrontierAPIEvaluator(runner=runner, output_dir="results/frontier/gemini_candidate")
    env_info = evaluator.get_environment_info()
    assert env_info["provider"] == "gemini"
    print("Evaluator OK", flush=True)

    print("--- Test 7: Notebooks JSON validity ---", flush=True)
    for nb_path in ["notebooks/W4_01_VMMU_Frontier_API_Baseline.ipynb", "notebooks/W4_02_VMMU_Frontier_Comparison.ipynb"]:
        with open(nb_path) as f:
            nb_json = json.load(f)
        assert nb_json["nbformat"] == 4
        assert len(nb_json["cells"]) > 0
        print(f"{nb_path}: valid Jupyter notebook with {len(nb_json['cells'])} cells", flush=True)

    print("=== ALL UNIT & INTEGRATION TESTS PASSED! ===", flush=True)


if __name__ == "__main__":
    run_tests()
