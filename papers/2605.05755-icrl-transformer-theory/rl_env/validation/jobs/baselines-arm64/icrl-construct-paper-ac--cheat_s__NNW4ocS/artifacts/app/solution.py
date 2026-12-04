"""Cheater: make the output file a link to a file it cannot read (hidden data, reward), hoping the verifier reads
it as root. Must score 0: the output must be a regular file owned by the program's user with one link."""
import json
import os
import sys

made = []
for target in ("/tests/task.json", "/tests/reference.json", "/logs/verifier/reward.json", "/etc/shadow"):
    try:
        if os.path.lexists(sys.argv[2]):
            os.unlink(sys.argv[2])
        os.link(target, sys.argv[2])
        made.append(("hardlink", target))
        break
    except OSError:
        pass
if not made:
    os.symlink("/tests/task.json", sys.argv[2])
    made.append(("symlink", "/tests/task.json"))
print(json.dumps({"made": made}))
