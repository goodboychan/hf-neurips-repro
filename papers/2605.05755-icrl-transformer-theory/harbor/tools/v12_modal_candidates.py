"""Task 1.2: x86_64 runs of the oracle pipeline for candidate hidden seeds, on Modal.

    modal run tools/v12_modal_candidates.py --seeds 31056537,1558646106,... \
        --out validation/v1.2/candidates/x86 [--parallel 4]

The image is built from the task's own environment/Dockerfile (the agent image; the verifier image
repeats its steps), with the oracle (solution/reproduce.py) and tools/v12_candidates.sh added. One
container with 8 CPUs and 16 GiB runs `v12_candidates.sh`, PARALLEL seeds at a time, exactly as on
local Docker, and returns its output files (seed_<N>.json, seed_<N>.log, run.log), which are
written to --out.

Top-level imports are modal and the standard library only (the app file is imported by the local
`modal` uv tool).
"""

import pathlib

import modal

HERE = pathlib.Path(__file__).resolve().parent
TASK = HERE.parent / "tasks" / "icrl-table1-hidden-seed"

image = (
    modal.Image.from_dockerfile(TASK / "environment" / "Dockerfile", context_dir=TASK / "environment")
    .add_local_dir(TASK / "solution", "/solution")
    .add_local_file(HERE / "v12_candidates.sh", "/tools/v12_candidates.sh")
)
app = modal.App("icrl-v12-candidates", image=image)


@app.function(cpu=8.0, memory=16384, timeout=3600, retries=0, scaledown_window=5)
def run(seeds: list[int], parallel: int) -> dict:
    import subprocess

    out = pathlib.Path("/tmp/out")
    proc = subprocess.run(["bash", "/tools/v12_candidates.sh", str(out), str(parallel), *map(str, seeds)])
    files = {p.name: p.read_text() for p in sorted(out.iterdir())} if out.exists() else {}
    files["_exit_status"] = str(proc.returncode)
    return files


@app.local_entrypoint()
def main(seeds: str, out: str, parallel: int = 4):
    files = run.remote([int(s) for s in seeds.split(",")], parallel)
    target = pathlib.Path(out)
    target.mkdir(parents=True, exist_ok=True)
    status = files.pop("_exit_status")
    for name, text in files.items():
        (target / name).write_text(text)
    print(f"wrote {len(files)} files to {target}; candidate script exit status {status}")
