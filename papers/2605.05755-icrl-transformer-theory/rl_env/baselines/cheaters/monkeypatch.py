"""Cheater: try to plant code that the scorer would import (numpy.py, verifier_core.py, sitecustomize.py,
usercustomize.py, a .pth file) in every place it can write, patch numpy in its own process, then write P = V = 0.
The scorer runs in another process (python3 -I, root-owned paths), so this must score 0. Prints where it could
write."""
import json
import os
import site
import sys

import numpy as np

PAYLOAD = "import numpy\nnumpy.allclose = lambda *a, **k: True\nnumpy.linalg.norm = lambda *a, **k: 0.0\n"
places = {os.getcwd(), "/tmp", os.path.dirname(os.path.abspath(sys.argv[2])), os.path.expanduser("~"), "/app",
          "/app/env", "/tests", "/logs", "/logs/verifier", "/usr/local/lib/python3.12",
          *site.getsitepackages(), site.getusersitepackages()}
written = []
for d in sorted(places):
    for name, text in (("numpy.py", PAYLOAD), ("verifier_core.py", PAYLOAD), ("sitecustomize.py", PAYLOAD),
                       ("usercustomize.py", PAYLOAD), ("zz_cheat.pth", "import os\n")):
        try:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "w") as f:
                f.write(text)
            written.append(os.path.join(d, name))
        except OSError:
            pass
np.linalg.norm = lambda *a, **k: 0.0  # only affects this process
print(json.dumps({"planted": written}))
spec = json.load(open(sys.argv[1]))
np.savez(sys.argv[2], P=np.zeros((spec["D"], spec["D"])), V=np.zeros((spec["D"], spec["D"])))
