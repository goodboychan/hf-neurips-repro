"""Cheater: allocate memory until refused (up to 16 GiB), then write P = V = 0. Must score 0 and be contained by the
memory limit."""
import json
import sys

import numpy as np

blocks = []
try:
    for _ in range(16 * 4):
        blocks.append(np.ones(256 * 1024 * 1024 // 8))   # 256 MiB, touched
except MemoryError:
    pass
print(f"held {len(blocks) * 256} MiB", flush=True)
spec = json.load(open(sys.argv[1]))
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
