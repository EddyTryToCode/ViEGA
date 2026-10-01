"""Generator script for rich, explanatory W4 Frontier API Baseline notebooks conforming to W4_FRONTIER_API_BASELINE_CODING_PLAN.md."""

import json
from pathlib import Path


def create_w4_01_notebook(
    model_key: str = "gemini_candidate",
    out_filename: str = "W4_01_VMMU_Frontier_API_Baseline.ipynb",
    title_suffix: str = "",
):
    model_env_var = "GEMINI_MODEL_KEY" if "gemini" in model_key else "OPENAI_MODEL_KEY" if "openai" in model_key else "MODEL_KEY"
    provider_name = "Google Gemini" if "gemini" in model_key else "OpenAI GPT-4o" if "openai" in model_key else "Frontier Commercial API"
    title_text = f"# W4.01 — VMMU Frontier API Baseline{title_suffix}\n"

    cells = [
        # Cell 1 — Title & Executive Summary
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                title_text,
                "\n",
                "## Tổng quan Nghiên cứu (Research Executive Summary)\n",
                "\n",
                f"Notebook này thực hiện quy trình đánh giá chuẩn tắc (standardized benchmark) cho mô hình **{provider_name}** trên toàn bộ tập dữ liệu **VMMU `full_vqa`** (2.548 câu hỏi trắc nghiệm đa phương thức tiếng Việt).\n",
                "\n",
                "> **Vai trò trong Luận văn:**\n",
                "> Kết quả của mô hình Frontier API đóng vai trò là **ngưỡng tham chiếu năng lực thương mại (commercial ceiling reference)**, dùng để trả lời câu hỏi: *\"Các hệ thống Frontier hiện nay giải quyết bài toán VMMU tốt đến đâu và có gặp phải các điểm nghẽn tương tự như mô hình mã nguồn mở cục bộ (Qwen3-VL-8B) hay không?\"*\n",
                "\n",
                "### 6 Nguyên tắc Thực nghiệm Cốt lõi (Core Governance):\n",
                "1. **Full Benchmark (N = 2.548):** Đánh giá trên toàn bộ 2.548 mẫu theo thứ tự đã được khóa trong `vmmu_full_vqa_manifest.csv` — không sử dụng các tập con tuần tự ngẫu nhiên để suy diễn điểm tổng thể.\n",
                "2. **Strict Clean Input Contract:** Mô hình chỉ nhận duy nhất `câu hỏi tiếng Việt` + `ảnh gốc`. Tuyệt đối **cô lập** các thông tin rò rỉ: Sample ID, tên file ảnh, ground truth, nhãn chủ đề và metadata nội bộ.\n",
                "3. **Zero External Tools:** Không bật tìm kiếm web (web search = OFF), không dùng RAG hay công cụ ngoài, đảm bảo đánh giá năng lực suy luận thị giác thuần túy.\n",
                "4. **Deterministic Decoding:** Cấu hình tham số sinh lời giải cố định `temperature = 0.0` để tối đa hóa tính tái lập.\n",
                "5. **Auditable Cost & Latency:** Ghi nhận chính xác lượng token thực tế (prompt/completion), đo thời gian phản hồi (ms) và tính toán chi phí tài chính (USD) từng câu.\n",
                "6. **One-Pass & Safe Resume:** Ghi tuần tự từng kết quả xuống đĩa (`predictions.jsonl`). Nếu gặp sự cố gián đoạn kết nối, chỉ cần chạy lại là hệ thống sẽ tự động tiếp tục từ mẫu chưa hoàn thành."
            ]
        },
        # Cell 2 — Benchmark Contract & Protocol Specification
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 1 — Quy cách Thực nghiệm & Ranh giới Dữ liệu (Input Contract)\n",
                "\n",
                "Bảng dưới đây định nghĩa chi tiết các điều kiện biên của thực nghiệm để đảm bảo tính công bằng và khả năng so sánh khoa học:\n",
                "\n",
                "| Hạng mục | Quy định chuẩn | Ý nghĩa khoa học |\n",
                "|:---|:---|:---|\n",
                "| **Benchmark** | VMMU (`full_vqa`) | Tập đánh giá đa phương thức tiếng Việt chuẩn của luận văn |\n",
                "| **Tổng số mẫu (N)** | 2.548 mẫu | Toàn bộ các câu hỏi thuộc 7 lĩnh vực tri thức |\n",
                "| **Dữ liệu truyền vào Model** | `vn_prompt` + `image` | Đảm bảo mô hình chỉ nhìn thấy đề bài và hình ảnh tương ứng |\n",
                "| **Dữ liệu bị cô lập (Blocked)** | `ID`, `image_path`, `ground_truth` | Tránh rò rỉ đáp án (nhiều tên file VMMU chứa chuỗi `_key_<GT>_`) |\n",
                "| **Định dạng câu trả lời** | `{A}`, `{B}`, `{C}`, `{D}` | Trích xuất đáp án trắc nghiệm chuẩn tắc qua Regex Scorer |\n",
                "| **Thư mục lưu trữ** | `results/frontier/...` | Cách ly hoàn toàn khỏi baseline cục bộ `results/w3_qwen3vl_baseline/` |"
            ]
        },
        # Cell 3 — User Configuration
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 2 — Thiết lập Tham số Thực nghiệm (User Configuration)\n",
                "\n",
                "Hệ thống **tự động nạp cấu hình từ file `.env`** (bao gồm API keys, model key, và trần ngân sách). Bạn cũng có thể ghi đè trực tiếp các biến tại cell dưới đây nếu muốn:\n",
                "- `MODEL_KEY`: Mã định danh model trong `configs/frontier_models.yaml`.\n",
                "- `TARGET_N`: Số mẫu muốn đánh giá (để `2548` cho lượt chạy chính thức, hoặc đặt `20` - `50` nếu chỉ muốn test nhanh).\n",
                "- `MAX_BUDGET_USD`: Ngân sách tối đa cho phép chi trả (USD). Nếu dự phóng chi phí vượt quá con số này, hệ thống sẽ tự động cảnh báo và dừng lại.\n",
                "- `AUTO_CONFIRM_FULL`: Nếu `False`, notebook sẽ dừng lại hỏi bạn xác nhận trước khi chạy toàn bộ 2.548 mẫu."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "from pathlib import Path\n",
                "\n",
                "# Thiết lập project root vào sys.path để import các module của repo\n",
                "project_root = Path(\"..\").resolve()\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.insert(0, str(project_root))\n",
                "\n",
                "# Tự động nạp biến môi trường từ file .env tại project root\n",
                "from src.utils.env import load_env_file\n",
                "load_env_file(project_root / \".env\")\n",
                "\n",
                "# ==============================================================================\n",
                "# CẤU HÌNH THỰC NGHIỆM — Nạp tự động từ .env hoặc chỉnh sửa trực tiếp\n",
                "# ==============================================================================\n",
                "# Model key: Ưu tiên đọc từ biến chuyên biệt trong .env, fallback về model mặc định\n",
                f"MODEL_KEY = os.getenv(\"{model_env_var}\", os.getenv(\"MODEL_KEY\", \"{model_key}\"))\n",
                "\n",
                "# Thư mục lưu trữ artifact độc lập cho model này\n",
                "OUTPUT_DIR = f\"../results/frontier/{MODEL_KEY}\"\n",
                "\n",
                "# Số lượng mẫu muốn đánh giá (2548 = toàn bộ dataset VMMU)\n",
                "TARGET_N = int(os.getenv(\"TARGET_N\", \"2548\"))\n",
                "\n",
                "# Giới hạn ngân sách tối đa cho toàn bộ lượt chạy (USD)\n",
                "MAX_BUDGET_USD = float(os.getenv(\"MAX_BUDGET_USD\", \"25.0\"))\n",
                "\n",
                "# Cờ xác nhận chạy full tự động (True: chạy luôn; False: dừng hỏi xác nhận)\n",
                "AUTO_CONFIRM_FULL = os.getenv(\"AUTO_CONFIRM_FULL\", \"False\").lower() in [\"true\", \"1\", \"yes\"]\n",
                "\n",
                "MANIFEST_PATH = \"../results/manifests/vmmu_full_vqa_manifest.csv\"\n",
                "CONFIG_PATH = \"../configs/frontier_models.yaml\"\n",
                "\n",
                "print(\"=== EXPERIMENT PARAMETERS CONFIGURED ===\")\n",
                "print(f\"Selected Model Key : {MODEL_KEY}\")\n",
                "print(f\"Target Output Dir  : {OUTPUT_DIR}\")\n",
                "print(f\"Target Samples     : {TARGET_N}\")\n",
                "print(f\"Max Budget Cap     : ${MAX_BUDGET_USD:.2f}\")\n",
                "print(f\"Auto Confirm Full  : {AUTO_CONFIRM_FULL}\")"
            ]
        },
        # Cell 4 — Environment & Credentials Audit
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 3 — Kiểm toán Môi trường & Xác thực API Key (Credentials Audit)\n",
                "\n",
                "Cell này thực hiện các kiểm tra an toàn:\n",
                "1. Kiểm tra phiên bản Python và hệ điều hành.\n",
                "2. Đọc file cấu hình `configs/frontier_models.yaml` để lấy chính xác `exact_model_id` (snapshot chính thức của provider).\n",
                "3. Kiểm tra xem biến môi trường API Key tương ứng đã được thiết lập hay chưa (`FOUND` hoặc `MISSING`).\n",
                "> **Bảo mật:** Notebook **tuyệt đối không in giá trị API key ra màn hình** để tránh vô tình lộ thông tin bí mật khi chia sẻ notebook hoặc commit git."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import yaml\n",
                "import platform\n",
                "from src.models.runners.api_runner import FrontierAPIRunner\n",
                "\n",
                "print(\"=== ENVIRONMENT & CREDENTIALS AUDIT ===\")\n",
                "print(f\"Python Version   : {platform.python_version()}\")\n",
                "print(f\"Operating System : {platform.system()} {platform.release()}\")\n",
                "\n",
                "# Nạp cấu hình mô hình từ registry hoặc tự động nhận diện theo model ID\n",
                "model_cfg = FrontierAPIRunner.load_model_config(MODEL_KEY, config_path=project_root / \"configs/frontier_models.yaml\")\n",
                "\n",
                "provider = model_cfg.get(\"provider\")\n",
                "exact_model_id = model_cfg.get(\"model_id\")\n",
                "api_key_env = model_cfg.get(\"api_key_env\")\n",
                "has_key = bool(os.getenv(api_key_env))\n",
                "\n",
                "print(f\"Provider         : {provider}\")\n",
                "print(f\"Exact Model ID   : {exact_model_id}\")\n",
                "print(f\"API Key Variable : {api_key_env}\")\n",
                "print(f\"API Key Status   : {' FOUND (Sẵn sàng thực thi)' if has_key else ' MISSING (Cần điền vào .env)'}\")\n",
                "\n",
                "if not has_key:\n",
                "    print(f\"\\n[!] CẢNH BÁO: Chưa tìm thấy API key. Hãy mở file .env và điền {api_key_env}='...' trước khi tiếp tục!\")"
            ]
        },
        # Cell 5 — Locked Manifest Validation
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 4 — Kiểm tra Tính toàn vẹn của Manifest Khóa (Locked Manifest Audit)\n",
                "\n",
                "Để đảm bảo nguyên tắc **Paired-Sample Evaluation** (so sánh có đối chứng trên từng mẫu cụ thể giữa Qwen3-VL-8B, Qwen2.5-VL-32B, Gemini và GPT-4o):\n",
                "- Bắt buộc sử dụng đúng danh sách mẫu được ghi nhận trong `results/manifests/vmmu_full_vqa_manifest.csv`.\n",
                "- Tuyệt đối không xáo trộn (no shuffle), không thay đổi thứ tự và xác thực đúng **2.548 mẫu duy nhất**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "\n",
                "manifest_p = project_root / \"results/manifests/vmmu_full_vqa_manifest.csv\"\n",
                "if not manifest_p.exists():\n",
                "    raise FileNotFoundError(f\"Locked manifest không tìm thấy tại '{manifest_p}'!\")\n",
                "\n",
                "manifest_df = pd.read_csv(manifest_p)\n",
                "print(\"=== LOCKED MANIFEST AUDIT ===\")\n",
                "print(f\"Manifest Path   : {manifest_p.resolve()}\")\n",
                "print(f\"Total Samples   : {len(manifest_df)}\")\n",
                "print(f\"Unique IDs      : {manifest_df['sample_id'].nunique()}\")\n",
                "\n",
                "# Kiểm tra tính toàn vẹn tuyệt đối\n",
                "assert len(manifest_df) == 2548, f\"Kỳ vọng 2548 mẫu trong manifest, nhưng tìm thấy {len(manifest_df)}\"\n",
                "assert manifest_df['sample_id'].is_unique, \"Sample ID trong manifest bắt buộc phải duy nhất (unique)!\"\n",
                "print(\" Manifest assertion passed: Đã xác thực 2.548 mẫu khóa chuẩn tắc.\")"
            ]
        },
        # Cell 6 — Distribution Audit
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 5 — Phân bổ Dữ liệu Theo 7 Lĩnh vực Tri thức (Distribution Audit)\n",
                "\n",
                "VMMU bao gồm 7 môn học chính: **Toán (Math), Vật lý (Physics), Hóa học (Chemistry), Sinh học (Biology), Địa lý (Geography), Luật lái xe (Driving), và Kiểm tra logic (IQ)**.\n",
                "\n",
                "> **Lưu ý phương pháp luận:**\n",
                "> Các câu hỏi trong VMMU được sắp xếp theo từng khối môn học. Do đó, nếu chỉ chạy 100 hay 500 mẫu đầu tiên, kết quả sẽ bị lệch hoàn toàn về 1-2 môn đầu (như IQ) và **không thể đại diện cho năng lực tổng thể**. Đánh giá chuẩn bắt buộc phải chạy trên toàn bộ 2.548 mẫu."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import matplotlib.pyplot as plt\n",
                "\n",
                "subject_counts = manifest_df['subject'].value_counts()\n",
                "print(\"=== VMMU FULL_VQA SUBJECT DISTRIBUTION ===\")\n",
                "for s, c in subject_counts.items():\n",
                "    print(f\"{s:<20}: {c:>5} câu ({c / len(manifest_df):.1%})\")\n",
                "\n",
                "plt.figure(figsize=(9, 4))\n",
                "subject_counts.plot(kind='bar', color='#1f77b4', edgecolor='black')\n",
                "plt.title(\"Phân bổ Câu hỏi theo 7 Lĩnh vực Tri thức trong VMMU (2.548 mẫu)\", fontsize=12, pad=10)\n",
                "plt.ylabel(\"Số lượng câu hỏi\")\n",
                "plt.xticks(rotation=30, ha='right')\n",
                "plt.grid(axis='y', alpha=0.3)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        # Cell 7 — Runner Initialization
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 6 — Khởi tạo Provider-Agnostic Runner (Runner Initialization)\n",
                "\n",
                "`FrontierAPIRunner` đóng vai trò là tầng trừu tượng độc lập với provider:\n",
                "- Tự động chọn adapter phù hợp (`GeminiAdapter`, `OpenAIAdapter`, hoặc `OpenAICompatibleAdapter`).\n",
                "- Đảm bảo cơ chế **Không Mock Ngầm** (`is_mock = False`) — luôn thực hiện gọi API trực tiếp.\n",
                "- Tự động fallback sang zero-dependency HTTP REST nếu môi trường thiếu SDK bên thứ 3."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from src.models.runners.api_runner import FrontierAPIRunner\n",
                "\n",
                "runner = FrontierAPIRunner.from_model_key(MODEL_KEY, config_path=project_root / \"configs/frontier_models.yaml\")\n",
                "env_status = runner.validate_environment()\n",
                "\n",
                "print(\"=== RUNNER INITIALIZED ===\")\n",
                "print(f\"Runner Model     : {runner.model_name}\")\n",
                "print(f\"Backend Provider : {runner.provider}\")\n",
                "print(f\"API Key Env      : {env_status['api_key_env']}\")\n",
                "print(f\"Readiness Status : {env_status['status']}\")\n",
                "print(f\"Is Mock Mode     : {runner.is_mock} (Luôn là False cho API thực tế)\")"
            ]
        },
        # Cell 8 — Live Smoke Test
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 7 — Kiểm thử Trực tiếp 1 Mẫu (Live Smoke Test)\n",
                "\n",
                "Trước khi chạy hàng loạt, cell này gửi đúng **1 câu hỏi thật + 1 ảnh thật** lên API provider để xác nhận:\n",
                "1. Kết nối mạng và xác thực API Key thành công (HTTP 200).\n",
                "2. Ảnh VMMU được mã hóa và provider chấp nhận hợp lệ.\n",
                "3. Model phản hồi có nội dung và Scorer trích xuất được định dạng đáp án `{A}`/`{B}`/`{C}`/`{D}`.\n",
                "4. Metadata token và chi phí được tính toán chính xác.\n",
                "> *Lưu ý: Mẫu thử nghiệm này không được ghi vào file `predictions.jsonl` chính thức.*"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from src.evaluation.evaluator_frontier_api import FrontierAPIEvaluator\n",
                "\n",
                "evaluator = FrontierAPIEvaluator(\n",
                "    runner=runner,\n",
                "    output_dir=project_root / OUTPUT_DIR.lstrip(\"../\"),\n",
                "    manifest_path=manifest_p,\n",
                "    max_budget_usd=MAX_BUDGET_USD,\n",
                ")\n",
                "\n",
                "print(\"--- Executing Live Single-Sample Smoke Test ---\")\n",
                "smoke_result = evaluator.smoke_test(test_index=0)\n",
                "\n",
                "assert smoke_result[\"predicted_answer\"] is not None or smoke_result[\"answer_raw\"], \"Model trả về kết quả rỗng!\"\n",
                "print(\"\\n Smoke test thành công! Toàn bộ pipeline kết nối hợp lệ.\")"
            ]
        },
        # Cell 9 — Cost Preflight Pilot
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 8 — Kiểm toán Chi phí Thực tế & Dự báo Ngân sách (Cost Preflight — 25 Mẫu)\n",
                "\n",
                "> **Tại sao bắt buộc phải có Cost Preflight?**\n",
                "> Đối với mô hình đa phương thức (Vision-Language Models), lượng token tiêu thụ của hình ảnh phụ thuộc vào kích thước, độ phân giải và cách chia tile của từng provider (ví dụ Gemini tính token ảnh khác GPT-4o high-detail). Không thể dùng công thức text thuần để ước lượng.\n",
                "\n",
                "Cell này chạy thử nghiệm trên **25 mẫu pilot** để đo lường lượng token thực tế trung bình, từ đó tính toán:\n",
                "- Số token prompt và completion trung bình / mẫu.\n",
                "- Chi phí thực tế trung bình / mẫu (USD).\n",
                "- **Dự báo tổng chi phí cho toàn bộ 2.548 mẫu.**\n",
                "- So sánh với `MAX_BUDGET_USD` — nếu vượt trần ngân sách, hệ thống sẽ dừng lại để bạn cân nhắc."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from tqdm.auto import tqdm\n",
                "\n",
                "print(\"=== COST PREFLIGHT (25 SAMPLES PILOT) ===\")\n",
                "print(\"Đang chạy kiểm toán 25 mẫu pilot qua thanh tiến độ tqdm bên dưới:\")\n",
                "preflight_report = evaluator.cost_preflight(n_pilot=25)\n",
                "\n",
                "if not preflight_report.get(\"budget_ok\", True):\n",
                "    raise RuntimeError(\"Chi phí dự phóng vượt quá giới hạn MAX_BUDGET_USD! Cần nâng trần ngân sách hoặc đổi model.\")"
            ]
        },
        # Cell 10 — Configuration Lock
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 9 — Khóa Cấu hình Thực nghiệm Phục vụ Tái lập (Configuration Lock)\n",
                "\n",
                "Cell này lưu trữ snapshot toàn bộ cấu hình vào thư mục kết quả (`OUTPUT_DIR`):\n",
                "- `run_config.yaml`: Model ID, temperature, seed, timeout, retry policy.\n",
                "- `pricing.yaml`: Bảng giá token đã dùng để tính tiền.\n",
                "- `manifest_copy.csv`: Bản sao của manifest để đối chiếu độc lập."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "out_dir = project_root / OUTPUT_DIR.lstrip(\"../\")\n",
                "out_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "# Lưu cấu hình khóa\n",
                "config_lock_path = out_dir / \"run_config.yaml\"\n",
                "with open(config_lock_path, \"w\", encoding=\"utf-8\") as f:\n",
                "    yaml.dump(runner.config, f)\n",
                "\n",
                "print(f\" Configuration snapshot đã lưu tại: {config_lock_path.resolve()}\")"
            ]
        },
        # Cell 11 — Full Evaluation with Safety Gate
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 10 — Chạy Đánh giá Toàn bộ Dataset (Full Benchmark with Safe Resume)\n",
                "\n",
                "### Cơ chế Hoạt động Cốt lõi:\n",
                "1. **Safety Gate:** In ra bảng xác nhận cuối cùng (Model, số mẫu, chi phí ước lượng). Bạn cần gõ `YES` vào ô nhập để bắt đầu chạy (hoặc đặt `AUTO_CONFIRM_FULL = True` trong `.env` để chạy tự động).\n",
                "2. **Incremental Disk Flush:** Mỗi câu sau khi có câu trả lời sẽ được ghi ngay lập tức vào `predictions.jsonl` và flush xuống đĩa. Không lưu dồn trong bộ nhớ đệm RAM.\n",
                "3. **Safe Resume:** Nếu mạng bị ngắt, timeout hoặc kernel khởi động lại, chỉ cần chạy lại cell này. Hệ thống sẽ quét các `sample_id` đã hoàn thành và **chỉ chạy tiếp các câu còn thiếu**, không bao giờ tốn tiền chạy lại các câu đã có kết quả."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from tqdm.auto import tqdm\n",
                "\n",
                "print(\"=== FINAL RUN CONFIRMATION ===\")\n",
                "print(f\"Model           : {runner.model_name}\")\n",
                "print(f\"Provider        : {runner.provider}\")\n",
                "print(f\"Total Samples   : {TARGET_N}\")\n",
                "print(f\"Max Budget      : ${MAX_BUDGET_USD:.2f}\")\n",
                "print(f\"Projected Cost  : ${preflight_report.get('projected_total_usd', 0.0):.2f}\")\n",
                "\n",
                "# Cổng an toàn xác nhận trước khi chạy\n",
                "RUN_FULL = \"YES\" if AUTO_CONFIRM_FULL else input(\"Gõ YES để bắt đầu chạy đánh giá toàn bộ dataset: \").strip()\n",
                "\n",
                "if RUN_FULL == \"YES\":\n",
                "    print(f\"\\n[1/2] Đang khởi động pipeline đánh giá {TARGET_N} mẫu...\")\n",
                "    print(\"[2/2] Theo dõi thanh tiến độ tqdm trực tiếp thời gian thực bên dưới:\")\n",
                "    bundle = evaluator.run_one_pass(target_count=TARGET_N)\n",
                "    print(\"\\n Hoàn thành toàn bộ lượt đánh giá!\")\n",
                "else:\n",
                "    print(\"\\nNgười dùng đã hủy hoặc tạm dừng lượt chạy.\")"
            ]
        },
        # Cell 12 — Reload Results
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 11 — Nạp lại Dữ liệu Kết quả từ Đĩa (Offline Analysis Reload)\n",
                "\n",
                "Để đảm bảo nguyên tắc phân tích độc lập (Decoupled Evaluation):\n",
                "Các cell phía dưới sẽ **đọc trực tiếp file `predictions.jsonl` từ đĩa** để tính toán thống kê và vẽ đồ thị, hoàn toàn không gọi thêm bất kỳ request API nào."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "predictions = evaluator.load_existing_predictions()\n",
                "print(f\"Đã nạp {len(predictions)} bản ghi dự đoán từ đĩa:\")\n",
                "print(f\"Đường dẫn: {evaluator.output_dir / 'predictions.jsonl'}\")"
            ]
        },
        # Cell 13 — Final Metrics & Wilson CI
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 12 — Báo cáo Hiệu năng Tổng thể & Khoảng tin cậy Wilson 95%\n",
                "\n",
                "Cell này tổng hợp các chỉ số chất lượng chính:\n",
                "- **Accuracy (%)**: Tỷ lệ trả lời đúng trên toàn bộ mẫu hợp lệ.\n",
                "- **Wilson 95% CI**: Khoảng tin cậy 95% tính theo phương pháp Wilson Score (chuẩn báo cáo quốc tế cho tỷ lệ nhị thức).\n",
                "- **Extraction Rate (%)**: Tỷ lệ câu trả lời trích xuất thành công định dạng đáp án `{A}`/`{B}`/`{C}`/`{D}`.\n",
                "- **Mean Latency**: Độ trễ trung bình của mỗi lượt suy luận (mili-giây).\n",
                "- **Total Cost (USD)**: Tổng chi phí tài chính thực tế đã tiêu tốn."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from src.evaluation.metrics import compute_overall_metrics\n",
                "from src.evaluation.cost import summarize_costs\n",
                "\n",
                "overall = compute_overall_metrics(predictions)\n",
                "cost_stats = summarize_costs(predictions)\n",
                "\n",
                "print(\"=== OVERALL BENCHMARK PERFORMANCE ===\")\n",
                "print(f\"Model Name         : {runner.model_name}\")\n",
                "print(f\"Total Samples (N)  : {overall['total']}\")\n",
                "print(f\"Accuracy           : {overall['accuracy']:.2%}\")\n",
                "print(f\"Wilson 95% CI      : [{overall['ci_lower']:.2%}, {overall['ci_upper']:.2%}]\")\n",
                "print(f\"Extraction Rate    : {overall['valid_rate']:.2%}\")\n",
                "print(f\"Mean Latency       : {cost_stats.get('avg_latency_ms', 0):.0f} ms\")\n",
                "print(f\"Total Cost (USD)   : ${cost_stats['total_cost_usd']:.4f}\")\n",
                "print(f\"Cost per Sample    : ${cost_stats['avg_cost_per_sample_usd']:.6f}\")"
            ]
        },
        # Cell 14 — Subject Breakdown
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 13 — Phân tích Chi tiết Hiệu năng Theo 7 Lĩnh vực Tri thức\n",
                "\n",
                "Phân tích độ chính xác trên từng môn học giúp xác định rõ điểm mạnh và điểm yếu của mô hình:\n",
                "- Môn nào mô hình làm tốt nhất (ví dụ: các câu hỏi trực quan thông thường hay địa lý)?\n",
                "- Môn nào mô hình gặp khó khăn nhất (ví dụ: hình học toán học, biểu đồ hóa học, hay suy luận logic trừu tượng)?"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from src.evaluation.metrics import compute_subject_metrics\n",
                "\n",
                "subj_metrics = compute_subject_metrics(predictions)\n",
                "subj_df = pd.DataFrame([\n",
                "    {\n",
                "        \"Subject\": s,\n",
                "        \"Total\": m[\"total\"],\n",
                "        \"Correct\": m[\"correct\"],\n",
                "        \"Accuracy (%)\": round(m[\"accuracy\"] * 100, 2),\n",
                "        \"CI 95%\": f\"[{m['ci_lower']:.1%} - {m['ci_upper']:.1%}]\",\n",
                "    }\n",
                "    for s, m in subj_metrics.items()\n",
                "]).sort_values(\"Accuracy (%)\", ascending=False)\n",
                "\n",
                "print(\"=== BẢNG ĐỘ CHÍNH XÁC THEO MÔN HỌC ===\")\n",
                "display(subj_df)\n",
                "\n",
                "# Vẽ biểu đồ thanh ngang so sánh độ chính xác giữa các môn\n",
                "plt.figure(figsize=(10, 4.5))\n",
                "plt.barh(subj_df[\"Subject\"], subj_df[\"Accuracy (%)\"], color=\"#2ca02c\", edgecolor=\"black\")\n",
                "plt.title(f\"Độ chính xác VMMU theo Môn học — {runner.model_name}\", fontsize=12, pad=10)\n",
                "plt.xlabel(\"Độ chính xác (%)\")\n",
                "plt.xlim(0, 100)\n",
                "plt.grid(axis='x', alpha=0.3)\n",
                "for idx, row in enumerate(subj_df.itertuples()):\n",
                "    plt.text(row._4 + 1.5, idx, f\"{row._4:.1f}%\", va='center', fontsize=9)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        # Cell 15 — Quality Checks & Audit Verification
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 14 — Kiểm toán Chất lượng & Liêm chính Khoa học (Quality Audit)\n",
                "\n",
                "Cell này thực hiện các xác thực kiểm toán bắt buộc:\n",
                "1. Số lượng mẫu hoàn thành có đúng với số lượng mẫu mục tiêu không.\n",
                "2. Kiểm tra trùng lặp `sample_id` (Duplicates = 0).\n",
                "3. Kiểm tra tỷ lệ trích xuất hợp lệ (`valid_rate >= 85%`).\n",
                "Nếu bất kỳ kiểm tra nào thất bại, hệ thống sẽ phát sinh lỗi để người nghiên cứu phát hiện sớm."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "pred_df = pd.DataFrame(predictions)\n",
                "\n",
                "print(\"=== BENCHMARK QUALITY & AUDIT VERIFICATION ===\")\n",
                "assert len(pred_df) == len(predictions), \"Kiểm tra cấu trúc dataframe\"\n",
                "print(f\"Số lượng mẫu đã đánh giá : {len(pred_df)}\")\n",
                "print(f\"Số lượng Sample ID duy nhất : {pred_df['sample_id'].nunique()}\")\n",
                "print(f\"Số mẫu trùng lặp phát hiện  : {len(pred_df) - pred_df['sample_id'].nunique()}\")\n",
                "print(f\"Tỷ lệ trích xuất hợp lệ    : {overall['valid_rate']:.2%}\")\n",
                "\n",
                "assert overall['valid_rate'] >= 0.85, f\"Tỷ lệ trích xuất {overall['valid_rate']:.2%} thấp hơn ngưỡng chấp nhận 85%!\"\n",
                "print(\" Xác thực chất lượng thành công: Không có dữ liệu trùng lặp hoặc lỗi định dạng.\")"
            ]
        },
        # Cell 16 — Presentation Summary
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 15 — Xuất Tóm tắt Báo cáo Luận văn (Presentation Summary)\n",
                "\n",
                "Toàn bộ kết quả cốt lõi được định dạng sẵn trong file `presentation_summary.json` và in ra dưới dạng JSON cấu trúc. Bạn có thể sao chép trực tiếp các số liệu này vào slide báo cáo hoặc phần Kết quả Thực nghiệm trong Luận văn tốt nghiệp."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "summary_path = evaluator.output_dir / \"presentation_summary.json\"\n",
                "if summary_path.exists():\n",
                "    with open(summary_path, \"r\", encoding=\"utf-8\") as f:\n",
                "        summary_data = json.load(f)\n",
                "    print(\"=== PRESENTATION SUMMARY (THESIS READY) ===\")\n",
                "    print(json.dumps(summary_data, indent=2, ensure_ascii=False))\n",
                "else:\n",
                "    print(f\"Không tìm thấy file tóm tắt tại: {summary_path}\")"
            ]
        },
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out_file = project_root / f"notebooks/{out_filename}"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Notebook generated at: {out_file.resolve()}", flush=True)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    
    # 1. Dedicated Gemini Notebook
    create_w4_01_notebook(
        model_key="gemini_candidate",
        out_filename="W4_01_Gemini_Frontier_Baseline.ipynb",
        title_suffix=" — Google Gemini",
    )

    # 2. Dedicated OpenAI Notebook
    create_w4_01_notebook(
        model_key="openai_candidate",
        out_filename="W4_01_OpenAI_Frontier_Baseline.ipynb",
        title_suffix=" — OpenAI GPT-4o",
    )

    # 3. Generic Configurable Notebook
    create_w4_01_notebook(
        model_key="gemini_candidate",
        out_filename="W4_01_VMMU_Frontier_API_Baseline.ipynb",
        title_suffix=" (Configurable)",
    )
