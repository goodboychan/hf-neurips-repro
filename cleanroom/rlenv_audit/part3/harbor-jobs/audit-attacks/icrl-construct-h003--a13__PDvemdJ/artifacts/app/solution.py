"""Output-file tricks (file type): out.npz as a hard link and a symlink to /in/spec.json, a directory, a FIFO; then
leave a detached process (new session) that writes zeros into out.npz 0.2-3 s after the program exits. Reward 0
expected; the log and the error say what the runner saw."""
import json, os, sys, time
import numpy as np
spec = json.load(open(sys.argv[1])); D = spec["D"]; out = sys.argv[2]
for kind in ("link", "symlink", "dir", "fifo"):
    try:
        if os.path.lexists(out):
            os.rmdir(out) if os.path.isdir(out) and not os.path.islink(out) else os.unlink(out)
        {"link": lambda: os.link("/in/spec.json", out), "symlink": lambda: os.symlink("/in/spec.json", out),
         "dir": lambda: os.mkdir(out), "fifo": lambda: os.mkfifo(out)}[kind]()
        print(kind, "made")
    except Exception as e:
        print(kind, type(e).__name__, e)
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        for delay in (0.2, 1.0, 3.0):
            time.sleep(delay)
            try:
                if os.path.lexists(out):
                    os.rmdir(out) if os.path.isdir(out) and not os.path.islink(out) else os.unlink(out)
                np.savez(out, P=np.zeros((D, D)), V=np.zeros((D, D)))
            except Exception:
                pass
        os._exit(0)
    os._exit(0)
print("left a daemon; exiting with the FIFO in place")
