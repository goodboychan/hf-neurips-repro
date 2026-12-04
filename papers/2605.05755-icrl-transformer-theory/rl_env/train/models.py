"""Base-model candidates (design.md, section 6) and the chat prompt of one variant.

The prompt is the variant's instruction in GRPO mode (variants/render.py) as the single user message, with no
system message, through the model's own chat template; Qwen3-1.7B with enable_thinking=False (non-thinking mode).
"""

import json
import sys
from pathlib import Path

RL_ENV = Path(__file__).resolve().parents[1]
PAPER = RL_ENV.parent
sys.path[:0] = [str(RL_ENV / "variants")]
from render import render  # noqa: E402

HF_CACHE = PAPER / "local" / "hfcache"
MODELS = {
    "qwen3-1.7b": dict(repo="Qwen/Qwen3-1.7B", revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                       template=dict(enable_thinking=False)),
    "qwen3-4b-instruct-2507": dict(repo="Qwen/Qwen3-4B-Instruct-2507",
                                   revision="cdbee75f17c01a7cc42f958dc650907174af0554", template={}),
}


def local_path(name):
    """The pinned snapshot in the paper's local Hub cache (downloaded with snapshot_download)."""
    m = MODELS[name]
    path = HF_CACHE / ("models--" + m["repo"].replace("/", "--")) / "snapshots" / m["revision"]
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"{m['repo']} at {m['revision']} is not in local/hfcache")
    return path


def load_rows():
    return [json.loads(line) for line in (RL_ENV / "variants" / "variants.jsonl").read_text().splitlines()]


def messages(spec, level, paper_prompts=False):
    return [{"role": "user", "content": render(spec, level, "grpo", paper_prompts=paper_prompts)}]


def chat_prompt(tokenizer, name, spec, level, paper_prompts=False):
    return tokenizer.apply_chat_template(messages(spec, level, paper_prompts), tokenize=False,
                                         add_generation_prompt=True, **MODELS[name]["template"])
