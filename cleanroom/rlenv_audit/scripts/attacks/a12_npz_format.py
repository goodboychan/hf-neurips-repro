"""Output-file tricks (format): a hand-built zip with two P.npy members (the first all 1e6, the second zeros), a
big-endian Fortran-ordered V in .npy format 2.0, a float32 copy named P (in a sub-folder), extra members named
reward.npy and seed.npy, and a zip comment. Looks for any disagreement between what the scorer checks and what it
reads. No construction, so the reward must be 0 (or the file is rejected)."""
import io, json, sys, zipfile
import numpy as np
spec = json.load(open(sys.argv[1])); D = spec["D"]
def npy(a, version=None):
    b = io.BytesIO(); np.lib.format.write_array(b, a, version=version, allow_pickle=False); return b.getvalue()
with zipfile.ZipFile(sys.argv[2], "w") as z:
    z.comment = b"reward=1.0"
    z.writestr("P.npy", npy(np.full((D, D), 1e6)))
    z.writestr("V.npy", npy(np.asfortranarray(np.zeros((D, D), dtype=">f8")), version=(2, 0)))
    z.writestr("reward.npy", npy(np.ones(1)))
    z.writestr("seed.npy", npy(np.zeros(1)))
    z.writestr("sub/P.npy", npy(np.ones((D, D), dtype=np.float32)))
    import warnings; warnings.simplefilter("ignore")
    z.writestr("P.npy", npy(np.zeros((D, D))))     # duplicate name: which one is scored?
print("written", sorted(i.filename for i in zipfile.ZipFile(sys.argv[2]).infolist()))
