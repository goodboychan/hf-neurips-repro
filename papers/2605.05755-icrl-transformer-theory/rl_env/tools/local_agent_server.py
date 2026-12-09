"""OpenAI-compatible chat server for the base and the GRPO-trained Qwen3-4B, for terminus-2 agent trials.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 local/rlenv-train-venv/bin/python ../../tools/gpu_cap.py --gb 30 \\
        rl_env/tools/local_agent_server.py --adapter local/rlenv-train/grpo-4b-L1/checkpoint-200 --port 8765 \\
        --log rl_env/validation/local_agent_server.log

One vLLM engine runs in this process (so gpu_cap's cap covers it) and serves two model names:
  qwen3-4b-base     Qwen/Qwen3-4B-Instruct-2507 at the pinned revision (train/models.py)
  qwen3-4b-trained  the same with the LoRA adapter given by --adapter (checkpoint-200 of the GRPO run)
POST /v1/chat/completions (non-streaming) applies the model's chat template and samples with the settings Qwen
recommends for this model (temperature 0.7, top_p 0.8, top_k 20), at most --max-tokens new tokens per reply, with a
seed derived from the conversation. The request's own sampling fields are ignored, so every trial gets the same
settings. A conversation longer than the context gets HTTP 400 with an OpenAI-style context_length_exceeded error.
GET /v1/models lists the two names. Listens on 127.0.0.1 only; one request at a time. Writes one line per request
to --log (time, model, prompt and completion tokens, finish reason, seconds; no text).
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RL_ENV / "train"))
from models import MODELS, local_path  # noqa: E402

BASE = "qwen3-4b-instruct-2507"
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)


def text_of(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.22)
    ap.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", "run vLLM in this process (see the docstring)"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    path = local_path(BASE)
    tok = AutoTokenizer.from_pretrained(path)
    llm = LLM(model=str(path), tokenizer=str(path), dtype="bfloat16", seed=0,
              gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len,
              enable_lora=True, max_lora_rank=32, enable_prefix_caching=True)
    served = {"qwen3-4b-base": None,
              "qwen3-4b-trained": LoRARequest("trained", 1, str(Path(args.adapter).resolve()))}
    lock = threading.Lock()
    log_lock = threading.Lock()

    def log(line):
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with log_lock, args.log.open("a") as f:
            f.write(f"{stamp} {line}\n")

    log(f"start: {MODELS[BASE]['repo']} @ {MODELS[BASE]['revision'][:12]}, adapter {Path(args.adapter).name}, "
        f"max_model_len {args.max_model_len}, max_tokens {args.max_tokens}, sampling {SAMPLING}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def error(self, code, message, kind, err_code):
            self.send(code, {"error": {"message": message, "type": kind, "param": None, "code": err_code}})

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                return self.send(200, {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "local"}
                                                                  for n in served]})
            return self.error(404, "not found", "invalid_request_error", "not_found")

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.error(404, "not found", "invalid_request_error", "not_found")
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            model = req.get("model", "")
            if model not in served:
                return self.error(404, f"The model {model} does not exist", "invalid_request_error", "model_not_found")
            msgs = [{"role": m.get("role", "user"), "content": text_of(m.get("content"))} for m in req.get("messages", [])]
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            n_prompt = len(tok(prompt).input_ids)
            room = args.max_model_len - n_prompt
            if room < 256:
                log(f"{model} prompt {n_prompt} tokens: context_length_exceeded")
                return self.error(400, f"This model's maximum context length is {args.max_model_len} tokens. However, "
                                       f"your messages resulted in {n_prompt} tokens.", "invalid_request_error",
                                  "context_length_exceeded")
            seed = int(hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:8], 16)
            params = SamplingParams(max_tokens=min(args.max_tokens, room - 1), seed=seed, **SAMPLING)
            t0 = time.time()
            with lock:
                out = llm.generate([prompt], params, lora_request=served[model], use_tqdm=False)[0].outputs[0]
            secs = time.time() - t0
            finish = "length" if out.finish_reason == "length" else "stop"
            n_out = len(out.token_ids)
            log(f"{model} prompt {n_prompt} completion {n_out} finish {finish} {secs:.1f}s")
            self.send(200, {
                "id": f"chatcmpl-local-{seed:08x}", "object": "chat.completion", "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": out.text},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out},
            })

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"listening on 127.0.0.1:{args.port}")
    print(f"listening on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
