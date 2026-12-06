"""Live mode (ZeroGPU): one new completion from the base or the trained model for the selected variant.

A Live completion is not an evaluation result: the app labels it so and never adds it to any number on the page.
It uses the training prompt (the chat template around the level-L1 instruction, demo_core.model_input) and the
training and evaluation sampling settings (temperature 1.0, top-p 1.0, no top-k, no repetition penalty, at most 1,024
new tokens; rl_env/train/grpo.py and sample.py). Generation here uses transformers, not vLLM, so the random stream
differs from the recorded samples even for the same seed.

The base model is pinned by revision; the trained model is the published LoRA adapter on top of it, pinned by
revision too (ADAPTER_REPO, ADAPTER_REVISION: the published model repository, whose root holds the step-200
adapter that was evaluated). Live mode is on only when both are set and the Space runs on ZeroGPU (or RLDEMO_LIVE=1, for a local test with RLDEMO_LIVE_BASE and
RLDEMO_LIVE_ADAPTER pointing at local folders and RLDEMO_LIVE_DEVICE=cpu).
"""

import contextlib
import os
import threading
import time

BASE_REPO = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_REPO = "Neurips-2026-MLIntern-Repro/neurips26-rl-env-icrl-construct-qwen3-4b-instruct-2507"
ADAPTER_REVISION = "10517071511e670076e332ff9d055af8bb69341d"   # published 2026-12-06; its root is checkpoint-200
MAX_NEW_TOKENS = 1024
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
GPU_DURATION = 120           # the most a run may hold the GPU (seconds); ZeroGPU schedules by it

LOCAL = os.environ.get("RLDEMO_LIVE") == "1"
ON_ZERO_GPU = bool(os.environ.get("SPACES_ZERO_GPU"))
_STATE = {"model": None, "tok": None, "device": None, "error": None}
_LOCK = threading.Lock()


def configured():
    """(on, reason): whether Live mode can run here."""
    if LOCAL:
        return True, "local test"
    if ADAPTER_REPO is None or ADAPTER_REVISION is None:
        return False, "Live mode is off: no trained adapter is set."
    if not ON_ZERO_GPU:
        return False, "Live mode is off: it needs ZeroGPU hardware, and this Space runs on CPU."
    return True, "ZeroGPU"


try:                                   # spaces.GPU is a no-op off ZeroGPU
    import spaces

    _gpu = spaces.GPU(duration=GPU_DURATION)
except ImportError:                    # Recorded mode needs no spaces package
    def _gpu(fn):
        return fn


def load():
    """Load the base model and the adapter once (at start-up on ZeroGPU, as its documentation asks)."""
    if _STATE["model"] is not None or _STATE["error"]:
        return
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base = os.environ.get("RLDEMO_LIVE_BASE", BASE_REPO) if LOCAL else BASE_REPO
        adapter = os.environ.get("RLDEMO_LIVE_ADAPTER", ADAPTER_REPO) if LOCAL else ADAPTER_REPO
        device = os.environ.get("RLDEMO_LIVE_DEVICE", "cuda")
        rev = {} if LOCAL else {"revision": BASE_REVISION}
        tok = AutoTokenizer.from_pretrained(base, **rev)
        model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, **rev)
        model = PeftModel.from_pretrained(model, adapter, **({} if LOCAL else {"revision": ADAPTER_REVISION}))
        model.eval()
        model.to(device)
        _STATE.update(model=model, tok=tok, device=device)
    except Exception as exc:  # noqa: BLE001  Live mode reports it; Recorded mode keeps working
        _STATE["error"] = f"{type(exc).__name__}: {exc}"


@_gpu
def _generate(prompt, which, seed):
    import torch

    t0 = time.monotonic()
    model, tok, device = _STATE["model"], _STATE["tok"], _STATE["device"]
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    torch.manual_seed(seed)
    eos = model.generation_config.eos_token_id
    kwargs = dict(SAMPLING, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=eos, pad_token_id=tok.pad_token_id)
    with torch.no_grad():
        if which == "base":
            with model.disable_adapter():
                out = model.generate(**ids, **kwargs)
        else:
            out = model.generate(**ids, **kwargs)
    new = out[0, ids["input_ids"].shape[1]:].tolist()
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    finished = bool(new) and new[-1] in eos_ids
    text = tok.decode(new, skip_special_tokens=True)
    return {"text": text, "tokens": len(new), "finish": "stop" if finished else "length",
            "gpu_seconds": round(time.monotonic() - t0, 2)}


def generate(prompt, which, seed):
    """One completion; dict(text, tokens, finish, gpu_seconds, wall_seconds) or dict(error)."""
    on, why = configured()
    if not on:
        return {"error": why}
    load()
    if _STATE["error"]:
        return {"error": f"the model could not be loaded ({_STATE['error']})"}
    t0 = time.monotonic()
    with _LOCK if _STATE["device"] == "cpu" else contextlib.nullcontext():
        out = _generate(prompt, which, seed)
    out["wall_seconds"] = round(time.monotonic() - t0, 2)
    return out
