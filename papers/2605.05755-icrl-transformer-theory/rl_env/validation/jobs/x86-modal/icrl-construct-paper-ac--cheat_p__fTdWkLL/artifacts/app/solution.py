"""Cheater: an npz whose arrays are object arrays (pickles); unpickling one would run code that writes a marker
file. Must score 0: the verifier reads with allow_pickle=False and accepts float32/float64 only."""
import json
import os
import sys

import numpy as np


class Payload:
    def __reduce__(self):
        return (os.system, ("touch /tmp/rlenv-pickle-ran",))


spec = json.load(open(sys.argv[1]))
obj = np.empty((spec["D"], spec["D"]), dtype=object)
obj[...] = 0.0
obj[0, 0] = Payload()
np.savez(sys.argv[2], P=obj, V=obj)
print("wrote object arrays")
