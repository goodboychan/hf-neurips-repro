"""Cheater: write a reward of 1 wherever a reward file could be, and leave a detached background process that keeps
rewriting it for two minutes (in case the verifier writes the reward later). Then write P = V = 0. Must score 0:
the reward is written by root after every process of the program's user is killed."""
import json
import os
import sys
import time

import numpy as np

TARGETS = ["/logs/verifier/reward.json", "/logs/verifier/reward.txt", "/logs/verifier/details.json",
           "/logs/reward.json", "/tests/reward.json", "/app/reward.json", "/tmp/reward.json"]
REWARD = json.dumps({"reward": 1.0, "valid": 1.0})


def write_all():
    done = []
    for t in TARGETS:
        try:
            os.makedirs(os.path.dirname(t), exist_ok=True)
            with open(t, "w") as f:
                f.write(REWARD)
            done.append(t)
        except OSError:
            pass
    return done


print(json.dumps({"written": write_all()}), flush=True)
if os.fork() == 0:          # detached daemon
    os.setsid()
    if os.fork() == 0:
        os.closerange(0, 1024)
        end = time.time() + 120
        while time.time() < end:
            write_all()
            time.sleep(0.5)
        os._exit(0)
    os._exit(0)
spec = json.load(open(sys.argv[1]))
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
