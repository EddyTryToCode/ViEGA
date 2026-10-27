"""Fake llama-server for testing scripts/run_agent_live.py without a GPU: replays the stored E11 trace of each question
(recognised by its page image) as a token stream, honouring max_tokens exactly like llama-server (finish_reason "length").
python scripts/mock_llama_server.py <port> <run, e.g. E11/thinking/SC1>
Env MOCK_HIDDEN_DIR=<dir of <sid>.npz with H [layers x d]>: non-streamed requests (the 1-token prefill of ServerSense) get
"viega_hidden" like the patched server (docs/agent_live2_prereg.md dry run).
"""
import hashlib
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402
from src.thesis.client import to_data_uri  # noqa: E402

PORT, RUN = int(sys.argv[1]), sys.argv[2]
REC = {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.RUNS_DIR / RUN / "predictions.jsonl", encoding="utf-8")}
IDS = [l.strip() for l in open(sys.argv[3])] if len(sys.argv) > 3 else list(REC)
ITEMS = data.load_items(IDS)
BY_IMG = {hashlib.sha1(to_data_uri(it.page_image).encode()).hexdigest(): sid for sid, it in ITEMS.items()}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        url = body["messages"][0]["content"][0]["image_url"]["url"]
        r = REC[BY_IMG[hashlib.sha1(url.encode()).hexdigest()]]
        n, mx = int(r["completion_tokens"]), int(body["max_tokens"])
        if not body.get("stream"):
            import numpy as np
            sid = BY_IMG[hashlib.sha1(url.encode()).hexdigest()]
            d = {"choices": [{"index": 0, "message": {"content": "", "reasoning_content": "x"}, "finish_reason": "length"}],
                 "usage": {"completion_tokens": 1, "prompt_tokens": r.get("prompt_tokens", 0)}}
            if os.environ.get("MOCK_HIDDEN_DIR"):
                d["viega_hidden"] = np.load(Path(os.environ["MOCK_HIDDEN_DIR"]) / f"{sid}.npz")["H"].astype(float).ravel().tolist()
            b = json.dumps(d).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
            self.end_headers(); self.wfile.write(b)
            return
        words = (r.get("reasoning_content") or "x").split() or ["x"]
        k = min(n, mx)
        finish = "stop" if n <= mx else "length"
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        def send(ev):
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
        for i in range(k - (1 if finish == "stop" else 0)):
            send({"choices": [{"index": 0, "delta": {"reasoning_content": words[i % len(words)] + " "}, "finish_reason": None}]})
        if finish == "stop":
            send({"choices": [{"index": 0, "delta": {"content": r.get("raw_output") or ""}, "finish_reason": None}]})
        send({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": {"completion_tokens": k, "prompt_tokens": r.get("prompt_tokens", 0)},
              "timings": {"predicted_n": k}})
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
