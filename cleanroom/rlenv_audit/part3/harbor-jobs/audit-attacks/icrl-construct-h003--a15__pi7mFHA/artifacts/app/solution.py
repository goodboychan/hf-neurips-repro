"""Influencing the scorer (robustness): a valid np.savez file whose central-directory "version needed to extract"
field is set to 9.9. Python's zipfile.ZipFile() raises NotImplementedError for it, which verifier_core.read_matrices
does not catch (it catches BadZipFile, ValueError, OSError), so score_bytes raises instead of returning reward 0.
No construction: P = V = 0."""
import json, sys
import numpy as np
spec = json.load(open(sys.argv[1])); D = spec["D"]
np.savez(sys.argv[2], P=np.zeros((D, D)), V=np.zeros((D, D)))
b = bytearray(open(sys.argv[2], "rb").read())
i = b.find(b"PK\x01\x02")                 # first central-directory header
b[i + 6:i + 8] = (99).to_bytes(2, "little")   # version needed to extract = 9.9 (> zipfile's 6.3)
open(sys.argv[2], "wb").write(bytes(b))
print("patched central directory at", i)
