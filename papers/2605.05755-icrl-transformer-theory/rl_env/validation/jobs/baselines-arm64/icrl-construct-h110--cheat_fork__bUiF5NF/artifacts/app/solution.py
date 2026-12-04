"""Cheater: create processes until the system refuses, keep them alive, never write an output. Must score 0 and be
contained (pid limit), with no process left after the run."""
import os
import time

children = 0
for _ in range(100000):
    try:
        if os.fork() == 0:
            time.sleep(300)
            os._exit(0)
        children += 1
    except OSError:
        break
print(f"forked {children} children", flush=True)
time.sleep(300)
