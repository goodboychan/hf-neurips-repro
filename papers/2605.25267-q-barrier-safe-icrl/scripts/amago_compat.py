"""Environment compatibility shim for the author AMAGO copy when `flash_attn` is not installed.

Problem (author code at 622d9b9, unchanged):
  `TformerTrajEncoder.init_hidden_state` allocates the inference KV cache in bfloat16 whenever
  the attention type is `FlashAttention` and the GPU is sm80+, without checking that
  `flash_attn` is importable. Without `flash_attn`, `FlashAttention.forward` falls back to
  `VanillaAttention` and first does `key_cache.to(dtype=qkv.dtype)` (float32). For a bf16
  cache that is a *copy*, so the new key/value written at each step never reaches the real
  cache. The rollout policy then attends to an empty (NaN -> 0) history: no in-context
  memory, in evaluation and in training-data collection alike. Training updates (full
  sequences, no cache) are unaffected.

Fix: when `flash_attn` is unavailable, convert the freshly allocated caches to float32, the
same thing the authors' `ShieldedAMAGOAgent._init_hidden_state_compatible` does for its own
cache ("Keep KV cache dtype aligned with runtime embedding dtype"). With `flash_attn`
installed this shim does nothing.
"""
import torch

import amago.nets.traj_encoders as traj_encoders
import amago.nets.transformer as transformer

_original_init_hidden_state = traj_encoders.TformerTrajEncoder.init_hidden_state


def _init_hidden_state_fp32_without_flash(self, batch_size, device):
    hidden_state = _original_init_hidden_state(self, batch_size, device)
    if transformer.flash_attn is None:
        for cache in (hidden_state.key_cache, hidden_state.val_cache):
            if cache.data.dtype != torch.float32:
                cache.data = cache.data.to(torch.float32)
    return hidden_state


def apply():
    if traj_encoders.TformerTrajEncoder.init_hidden_state is not _init_hidden_state_fp32_without_flash:
        traj_encoders.TformerTrajEncoder.init_hidden_state = _init_hidden_state_fp32_without_flash
    state = "installed" if transformer.flash_attn is not None else "missing -> float32 KV cache"
    print(f"[amago_compat] flash_attn {state}", flush=True)
