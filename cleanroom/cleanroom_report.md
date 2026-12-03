# Clean-room re-run report: hf-neurips-repro (2026-12-02)

Task: `cleanroom/task.md` of https://github.com/goodboychan/hf-neurips-repro at commit
`f5e6e5ff14cccf7c9dcc4c3041ba3cd67ac4a29a`.

## Machine

- Fresh VM from the `ubuntu:24.04` image: 8 vCPU, 16 GiB RAM, 60 GiB disk, nothing preinstalled. Created
  2026-12-02 16:22 UTC; the runs finished at 18:10 UTC. Total VM time was about 2 h.
- `uname -a`: `Linux vm 4.4.0 #1 SMP Sun Jan 10 15:06:54 PST 2016 x86_64 x86_64 x86_64 GNU/Linux`.
  The 4.4.0 kernel string suggests a sandboxed container runtime rather than a real Linux 4.4 kernel
  (this is a guess).
- CPU (`lscpu`): vendor AuthenticAMD, model name `unknown`, CPU family 175, model 1, 8 cores with 1 thread
  per core, KVM hypervisor, avx2/fma/vaes. `lscpu` shows no avx512 flags. The full output is in the appendix.
- System packages added with apt: `python3` (3.12.3), `python3-venv`, `python3-pip`, `git` (2.43.0), `time`,
  `ca-certificates`.
- Python: 3.12.3 (Ubuntu system build) in all three venvs. The repo's runs used 3.12.16.
- Each folder's `env/requirements.txt` went into its own venv (`/root/venv1`, `/root/venv2`, `/root/venv3`)
  before any run. The `pip freeze` of each venv is in the appendix.
- No logins, tokens, Modal, uploads or pushes. Run 2's `--results-repo` stayed empty, so it pushed nothing.

---

## Run 1: 2508.18741 (soft BRM statistical complexity)

**Commands**
```sh
python3 -m venv /root/venv1
/root/venv1/bin/pip install -r papers/2508.18741-soft-brm-statistical-complexity/env/requirements.txt  # numpy==2.5.5 matplotlib==3.11.2
mkdir /root/run1 && cd /root/run1        # empty directory
. /root/venv1/bin/activate
/usr/bin/time -v sh /root/repo/papers/2508.18741-soft-brm-statistical-complexity/run_reproduction.sh
```

**Wall time:** 1:01:49 for the whole script, exit 0. That covers seed 0 + seed 1 (16:25 to 17:10, about
45 min) and the T = 80,000 check (about 17 min). The task estimated about 50 min. 580% CPU, peak RSS 1.7 GB.

**Deviations and findings**
- Finding: `run_reproduction.sh` runs `pip install numpy matplotlib` **without pins**. Here the pinned versions
  were already in the venv, so this step did nothing ("Requirement already satisfied"). In an environment
  without them it would install whatever versions are latest.
- Finding: the script needs `python` and a usable `pip` on PATH. A fresh Ubuntu 24.04 has neither: there is no
  `python` command, and the system pip refuses with PEP 668. The README does not mention this. I ran the
  script inside the activated venv, which the task requires anyway. No file was changed.
- The script's closing line says seed 0 "reproduces the authors' raw result files to <1e-12". On this
  machine the largest difference is **1.47e-12**, which is slightly above that bound (details below).
- No edits to any file.

**Comparison with `results/seed0/` and `results/seed1/`**

| Table / section of summary.json | seed 0 max abs diff | seed 1 max abs diff |
|---|---|---|
| i.i.d. H = 8 (all fields) | 0 | 0 |
| i.i.d. H = 16 (all fields) | 0 | 0 |
| i.i.d. H = 32 (all fields) | 0 | 0 |
| trajectory H = 16 (all fields) | 0 | 0 |
| whole `summary.json` | 0 | 0 |
| `tables.tex` (Tables 5-6) | byte-identical | byte-identical |

Extra check: the new seed-0 raw files against the author repo's saved `results_iid.jsonl` and
`results_traj.jsonl` (all 28 configurations, per-repetition values, timing field excluded): max abs diff
1.47e-12 (i.i.d., 22,506 numbers) and 4.6e-14 (trajectory, 7,501 numbers).

Fitted slopes of log(excess MSBE) on log n (n >= 200), with 95% bootstrap intervals. The repo value is
first and the re-run value second; they are identical.

| Curve | Seed 0 repo | Seed 0 re-run | Seed 1 repo | Seed 1 re-run |
|---|---|---|---|---|
| i.i.d. H = 8 | -0.9652 [-1.0097, -0.9205] | -0.9652 [-1.0097, -0.9205] | -1.0097 [-1.0522, -0.9652] | -1.0097 [-1.0522, -0.9652] |
| i.i.d. H = 16 | -1.0007 [-1.0480, -0.9543] | -1.0007 [-1.0480, -0.9543] | -0.9593 [-0.9977, -0.9205] | -0.9593 [-0.9977, -0.9205] |
| i.i.d. H = 32 | -1.0069 [-1.0417, -0.9720] | -1.0069 [-1.0417, -0.9720] | -0.9590 [-0.9999, -0.9184] | -0.9590 [-0.9999, -0.9184] |
| trajectory H = 16 | -0.9888 [-1.0326, -0.9442] | -0.9888 [-1.0326, -0.9442] | -1.0380 [-1.0854, -0.9937] | -1.0380 [-1.0854, -0.9937] |
| exact empirical minimizer (i.i.d. H = 16) | -1.0600 [-1.1073, -1.0155] | -1.0600 [-1.1073, -1.0155] | -1.0170 [-1.0547, -0.9794] | -1.0170 [-1.0547, -0.9794] |
| Table 5 primal stability eps_w (8 / 16 / 32 / traj) | -1.084 / -1.051 / -1.071 / -1.009 | same | -1.062 / -1.000 / -0.999 / -1.059 | same |

n x excess MSBE for i.i.d. H = 16, n = 100..6400: seed 0 is 0.834, 0.440, 0.393, 0.412, 0.385, 0.396, 0.443 in
both the repo and the re-run; seed 1 is 0.502, 0.409, 0.385, 0.408, 0.374, 0.406, 0.491 in both.

T = 80,000 check (not compared in the task, only checked against the README): n x MSBE at n = 6400 is 0.435
(H = 16) and 0.413 (H = 32), the README's values.

**Result: re-runs as documented.** The script ran unmodified with no fixes. The unpinned `pip install` is a
finding, but it had no effect here.

---

## Run 2: 2605.05755 (ICRL transformer theory)

**Commands**
```sh
python3 -m venv /root/venv2
/root/venv2/bin/pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # per the comment in requirements.txt
/root/venv2/bin/pip install -r papers/2605.05755-icrl-transformer-theory/env/requirements.txt
mkdir /root/run2 && cd /root/run2
/usr/bin/time -v /root/venv2/bin/python /root/repo/papers/2605.05755-icrl-transformer-theory/run_all.py --workers 8
```

**Wall time:** 42:36, exit 0. The driver printed "Done in 2555s; 0 failure(s)". The task estimated 60-75 min.
489% CPU, peak RSS 0.7 GB. It fetched the author tarball at `e9ad857a9` and the authors' saved metrics from
raw.githubusercontent, both public and without a token.

**Deviations and findings**
- torch 2.8.0 came from the CPU wheel index (`2.8.0+cpu`), as the comment in `env/requirements.txt` says.
  A plain `pip install -r` would pull the CUDA build from PyPI. Not a code change.
- Python 3.12.3 instead of 3.12.16. The script header requires `>=3.12`, which this meets.
- Finding: the run's own `results.md` has a "Deviations from the paper setup" section that is fixed text. It
  describes HF Jobs sandboxes, earlier driver attempts and an Intel Xeon 8375C, not the machine that produced
  the file. A reader of a fresh run gets an inaccurate provenance note. The data in the file is correct.
- Minor finding: the PEP 723 header in `run_all.py` lists `huggingface_hub` and `trackio` without pins. This only
  matters for `uv run`; `env/requirements.txt` pins both.
- No edits to any file.

**Comparison with `results/ours.json`:** 10 runs (sarsa and ac, seeds 0-4) x K = 100, 500, 1000, 5000 x
{cosine_P12, cosine_V21, scale_P12, scale_V21, builtin_cosine_P12, builtin_cosine_V21}, plus 40 held-out return
values.

| Quantity | Values compared | Largest abs diff |
|---|---|---|
| Frobenius cosines (P12, V21) | 80 | 0 |
| Scale factors c (P12, V21) | 80 | 0 |
| Authors' float32 builtin cosines | 80 | 0 |
| Held-out returns at K = 5000 | 40 | 0 |

Every number matches bit for bit. K = 5000 |cosine| ranges from 0.999992 to 0.999999 for all blocks and seeds.
The signs match the repo too: sarsa seed 4 and ac seeds 0, 3, 4 converge to c < 0. The per-seed table is in
the appendix. The run's own verdict is `verified`, with no C1/C2/C3 violations, the same as the repo's.

**Result: re-runs as documented.**

---

## Run 3: 2605.27946 (synthetic gradients bandit), CPU parity

**Commands**
```sh
git clone https://github.com/jackyzyb/sgprop /root/sgprop && git -C /root/sgprop checkout fb5c6e6   # -> fb5c6e6dd6909bb61529f6e5f830e03a9f16f91c
python3 -m venv /root/venv3
/root/venv3/bin/pip install --no-cache-dir torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
/root/venv3/bin/pip install -r papers/2605.27946-synthetic-gradients-bandit/env/requirements.txt
# MNIST pre-download, as setup.sh and the Modal image do:
/root/venv3/bin/python -c "import torchvision as tv; [tv.datasets.MNIST('/root/sgprop/exp-mnist-bandit/data', train=t, download=True) for t in (True, False)]"
cd /root/sgprop/exp-mnist-bandit
COMMON="--device auto --gradient-validation-size 256 --reward-eval-size 4000 --policy-entropy-coef 0.01 --policy-lr 0.001"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /root/venv3/bin/python ablations/mse/train.py --variant backprop --seed 0 $COMMON \
    --output-dir /root/run3/backprop/seed_0/sg_lr_none &
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /root/venv3/bin/python ablations/mse/train.py --variant sg_same --seed 0 $COMMON \
    --sg-lr 3e-5 --same-batch-sg-steps 2 --output-dir /root/run3/sg_same/seed_0/sg_lr_3e-5 &
wait
```
The argument list matches `COMMON`, `POLICY_LR` and `_spec()` in `modal_app.py`. The working directory is
`exp-mnist-bandit`, as in `train_run`.

**Wall time:** backprop 2:08 and sg_same 6:21, run at the same time (381 s together), both exit 0.
torch reports `2.5.1+cu121` with `cuda.is_available() == False`, so `--device auto` ran on the CPU. Peak RSS
was 3.8 GB per run.

**Deviations and findings**
- The folder has no local runner for these two runs. I built the commands from `modal_app.py`, as the task
  says. Outputs went to `/root/run3/...` instead of the Modal volume.
- MNIST was downloaded once before the runs. `setup.sh` and the Modal image do the same, to avoid the
  concurrent-download race.
- The two runs shared the 8-vCPU VM, with 2 threads each. Thread count, seeds and every other setting were
  as specified. Nothing was changed to bring the numbers closer.
- Python 3.12.3 (Modal used `debian_slim` with Python 3.12).
- No edits to any file.

**Comparison with `results/modal/seeds_cpu2/analysis/runs_long.csv`.** Reward is `eval_reward`. MSE is
`mean_squared_l2_error` at scope `overall`, using the backprop estimator for backprop and the sgprop estimator
for sg_same, as in `analysis_seeds.py`.

| Run | Step | Reward (repo) | Reward (re-run) | abs diff | MSE (repo) | MSE (re-run) | abs diff |
|---|---|---|---|---|---|---|---|
| backprop s0 | 200 | 0.1732784576 | 0.1732784576 | 0 | 0.1729773432 | 0.1729773432 | 0 |
| backprop s0 | 400 | 0.2575332336 | 0.2575332031 | 3.05e-08 | 0.2546340525 | 0.2546340525 | 0 |
| backprop s0 | 600 | 0.3868378601 | 0.3868378601 | 0 | 0.2615706623 | 0.2615706623 | 0 |
| backprop s0 | 800 | 0.3558324585 | 0.3558324890 | 3.05e-08 | 0.2987049818 | 0.2987049818 | 0 |
| backprop s0 | 1000 | 0.5028104553 | 0.5028104858 | 3.05e-08 | 0.3965517879 | 0.3965517879 | 0 |
| sg_same 3e-5 s0 | 200 | 0.2317746124 | 0.2317746124 | 0 | 0.009839816019 | 0.009839816019 | 0 |
| sg_same 3e-5 s0 | 400 | 0.3126888123 | 0.3126888123 | 0 | 0.01216102112 | 0.01216102298 | 1.86e-09 |
| sg_same 3e-5 s0 | 600 | 0.3997917175 | 0.3997917175 | 0 | 0.01185520273 | 0.0118552018 | 9.31e-10 |
| sg_same 3e-5 s0 | 800 | 0.5062874146 | 0.5062874146 | 0 | 0.01442376897 | 0.01442377176 | 2.79e-09 |
| sg_same 3e-5 s0 | 1000 | 0.5183027954 | 0.5183027954 | 0 | 0.01917510293 | 0.01917510107 | 1.86e-09 |

**Largest difference: 3.05e-08** (backprop reward, at float32 rounding level; the reward is a float32 average over 4000
samples). The largest MSE difference is 2.79e-09. Both are within the ~1e-7 agreement the repo reports for
other x86 CPU containers.

**Result: re-runs as documented** (commands built from `modal_app.py` as the task asks; no fixes needed).

---

## Summary

| Run | Wall time | Largest abs diff vs repo | Status |
|---|---|---|---|
| 1. 2508.18741 | 1:01:49 (task estimate ~50 min) | 0 (summary.json, both seeds); raw seed-0 vs author files 1.5e-12 | re-runs as documented |
| 2. 2605.05755 | 42:36 (task estimate 60-75 min) | 0 (all cosines, scales, held-out returns) | re-runs as documented |
| 3. 2605.27946 | 6:21 (two runs in parallel) | 3.05e-08 (reward), 2.8e-09 (MSE) | re-runs as documented |

Findings to fix in the repo (none blocked a run):
1. `2508.18741/run_reproduction.sh` runs an unpinned `pip install numpy matplotlib`, and the README does not say
   it needs a venv with `python` and `pip` on PATH. A fresh Ubuntu 24.04 has neither.
2. `2508.18741`: the run time comment (~35 + 15 min) and the task's ~50 min are low for this machine; it took
   62 min. The "<1e-12" message is slightly optimistic: 1.47e-12 here.
3. `2605.05755/run_all.py` writes a fixed "Deviations" section into `results.md` that describes the original
   HF runs, not the machine running it. Its PEP 723 header leaves `huggingface_hub` and `trackio` unpinned.
4. `2605.27946` has no local script for the CPU parity runs. They had to be built from `modal_app.py`.

---

## Appendix

### lscpu (VM)
```
Architecture:        x86_64
CPU op-mode(s):      32-bit, 64-bit
Address sizes:       46 bits physical, 48 bits virtual
Byte Order:          Little Endian
CPU(s):              8
On-line CPU(s) list: 0-7
Vendor ID:           AuthenticAMD
Model name:          unknown
CPU family:          175
Model:               1
Thread(s) per core:  1
Core(s) per socket:  8
Socket(s):           1
Stepping:            unknown
BogoMIPS:            2450.00
Flags:               fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp lm pni pclmulqdq ssse3 fma cx16 pcid sse4_1 sse4_2 x2apic movbe popcnt aes xsave avx f16c rdrand hypervisor lahf_lm cmp_legacy cr8_legacy abm sse4a misalignsse 3dnowprefetch osvw topoext fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clwb sha_ni xsaveopt xsavec xgetbv1 umip vaes vpclmulqdq rdpid fsrm
Hypervisor vendor:   KVM
Virtualization type: full
```

### venv1: python --version and pip freeze
```
Python 3.12.3
contourpy==1.4.0
cycler==0.12.1
fonttools==4.69.1
kiwisolver==1.5.1
matplotlib==3.11.2
numpy==2.5.5
packaging==26.4
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
tzdata==2026.6
```

### venv2: python --version and pip freeze
```
Python 3.12.3
anyio==4.16.0
brotli==1.2.1
click==8.5.1
contourpy==1.4.0
cycler==0.12.1
filelock==4.2.4
fonttools==4.69.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.17.0
httptools==0.9.0
httpx2==2.17.0
huggingface_hub==2.5.0
idna==3.20
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.9.4
mpmath==1.3.0
networkx==3.7
numpy==2.0.2
orjson==3.13.0
packaging==26.4
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
python-dotenv==1.2.4
python-multipart==0.0.34
PyYAML==6.0.4
scipy==1.13.1
setuptools==78.1.0
starlette==1.10.0
sympy==1.14.0
torch==2.8.0+cpu
tqdm==4.70.1
trackio==0.45.1
truststore==0.10.5
typing_extensions==4.16.0
tzdata==2026.6
uvicorn==0.55.0
uvloop==0.23.0
watchfiles==1.3.0
websockets==17.4
```

### venv3: python --version and pip freeze
```
Python 3.12.3
anyio==4.16.0
certifi==2026.11.20
click==8.5.1
contourpy==1.4.0
cycler==0.12.1
filelock==4.2.4
fonttools==4.69.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.0
httpcore2==2.17.0
httpx2==2.17.0
huggingface_hub==2.5.0
idna==3.20
Jinja2==3.1.6
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
networkx==3.7
numpy==2.5.4
nvidia-cublas-cu12==12.1.3.1
nvidia-cuda-cupti-cu12==12.1.105
nvidia-cuda-nvrtc-cu12==12.1.105
nvidia-cuda-runtime-cu12==12.1.105
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.0.2.54
nvidia-curand-cu12==10.3.2.106
nvidia-cusolver-cu12==11.4.5.107
nvidia-cusparse-cu12==12.1.0.106
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.9.86
nvidia-nvtx-cu12==12.1.105
packaging==26.4
pandas==3.1.2
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
PyYAML==6.0.4
setuptools==78.1.0
sympy==1.13.1
torch==2.5.1+cu121
torchvision==0.20.1+cu121
tqdm==4.70.1
triton==3.1.0
truststore==0.10.5
typing_extensions==4.16.0
tzdata==2026.6
```

### Run 2 per-seed comparison (repo vs re-run)

missing in re-run: []
| algo/seed | K | cos P12 repo | cos P12 re-run | cos V21 repo | cos V21 re-run | c P12 repo | c P12 re-run | c V21 repo | c V21 re-run | max abs diff |
|---|---|---|---|---|---|---|---|---|---|---|
| ac/seed0 | 100 | -0.5731003 | -0.5731003 | -0.9518293 | -0.9518293 | -0.45397 | -0.45397 | -0.75018 | -0.75018 | 0.00e+00 |
| ac/seed0 | 500 | -0.9725753 | -0.9725753 | -0.9874689 | -0.9874689 | -1.11453 | -1.11453 | -0.84533 | -0.84533 | 0.00e+00 |
| ac/seed0 | 1000 | -0.9929603 | -0.9929603 | -0.9964505 | -0.9964505 | -1.25442 | -1.25442 | -0.78609 | -0.78609 | 0.00e+00 |
| ac/seed0 | 5000 | -0.9999979 | -0.9999979 | -0.9999987 | -0.9999987 | -1.32044 | -1.32044 | -0.75740 | -0.75740 | 0.00e+00 |
| ac/seed1 | 100 | 0.5444435 | 0.5444435 | 0.9439131 | 0.9439131 | 0.43516 | 0.43516 | 0.69202 | 0.69202 | 0.00e+00 |
| ac/seed1 | 500 | 0.9743176 | 0.9743176 | 0.9887647 | 0.9887647 | 1.12024 | 1.12024 | 0.82813 | 0.82813 | 0.00e+00 |
| ac/seed1 | 1000 | 0.9926070 | 0.9926070 | 0.9955766 | 0.9955766 | 1.25945 | 1.25945 | 0.77860 | 0.77860 | 0.00e+00 |
| ac/seed1 | 5000 | 0.9999982 | 0.9999982 | 0.9999989 | 0.9999989 | 1.32739 | 1.32739 | 0.75336 | 0.75336 | 0.00e+00 |
| ac/seed2 | 100 | 0.5707516 | 0.5707516 | 0.9339737 | 0.9339737 | 0.45529 | 0.45529 | 0.74465 | 0.74465 | 0.00e+00 |
| ac/seed2 | 500 | 0.9728211 | 0.9728211 | 0.9883736 | 0.9883736 | 1.10427 | 1.10427 | 0.84652 | 0.84652 | 0.00e+00 |
| ac/seed2 | 1000 | 0.9927233 | 0.9927233 | 0.9949370 | 0.9949370 | 1.25338 | 1.25338 | 0.78963 | 0.78963 | 0.00e+00 |
| ac/seed2 | 5000 | 0.9999979 | 0.9999979 | 0.9999986 | 0.9999986 | 1.31965 | 1.31965 | 0.75781 | 0.75781 | 0.00e+00 |
| ac/seed3 | 100 | -0.5928037 | -0.5928037 | -0.9374048 | -0.9374048 | -0.48599 | -0.48599 | -0.73856 | -0.73856 | 0.00e+00 |
| ac/seed3 | 500 | -0.9753680 | -0.9753680 | -0.9887088 | -0.9887088 | -1.12761 | -1.12761 | -0.81906 | -0.81906 | 0.00e+00 |
| ac/seed3 | 1000 | -0.9927099 | -0.9927099 | -0.9946427 | -0.9946427 | -1.26747 | -1.26747 | -0.76812 | -0.76812 | 0.00e+00 |
| ac/seed3 | 5000 | -0.9999979 | -0.9999979 | -0.9999986 | -0.9999986 | -1.33286 | -1.33286 | -0.75029 | -0.75029 | 0.00e+00 |
| ac/seed4 | 100 | -0.5825603 | -0.5825603 | -0.9387299 | -0.9387299 | -0.46511 | -0.46511 | -0.71480 | -0.71480 | 0.00e+00 |
| ac/seed4 | 500 | -0.9722168 | -0.9722168 | -0.9837617 | -0.9837617 | -1.11802 | -1.11802 | -0.81234 | -0.81234 | 0.00e+00 |
| ac/seed4 | 1000 | -0.9931165 | -0.9931165 | -0.9966678 | -0.9966678 | -1.26183 | -1.26183 | -0.77678 | -0.77678 | 0.00e+00 |
| ac/seed4 | 5000 | -0.9999980 | -0.9999980 | -0.9999991 | -0.9999991 | -1.32785 | -1.32785 | -0.75310 | -0.75310 | 0.00e+00 |
| sarsa/seed0 | 100 | 0.4665328 | 0.4665328 | 0.8374762 | 0.8374762 | 0.14000 | 0.14000 | 1.12290 | 1.12290 | 0.00e+00 |
| sarsa/seed0 | 500 | 0.9781068 | 0.9781068 | 0.9676255 | 0.9676255 | 0.52434 | 0.52434 | 1.57217 | 1.57217 | 0.00e+00 |
| sarsa/seed0 | 1000 | 0.9964718 | 0.9964718 | 0.9883496 | 0.9883496 | 0.62172 | 0.62172 | 1.54477 | 1.54477 | 0.00e+00 |
| sarsa/seed0 | 5000 | 0.9999991 | 0.9999991 | 0.9999976 | 0.9999976 | 0.66385 | 0.66385 | 1.50646 | 1.50646 | 0.00e+00 |
| sarsa/seed1 | 100 | 0.4207256 | 0.4207256 | 0.8385450 | 0.8385450 | 0.12794 | 0.12794 | 1.09833 | 1.09833 | 0.00e+00 |
| sarsa/seed1 | 500 | 0.9788113 | 0.9788113 | 0.9732350 | 0.9732350 | 0.52296 | 0.52296 | 1.59335 | 1.59335 | 0.00e+00 |
| sarsa/seed1 | 1000 | 0.9961539 | 0.9961539 | 0.9910440 | 0.9910440 | 0.61967 | 0.61967 | 1.53344 | 1.53344 | 0.00e+00 |
| sarsa/seed1 | 5000 | 0.9999987 | 0.9999987 | 0.9999924 | 0.9999924 | 0.66433 | 0.66433 | 1.50471 | 1.50471 | 0.00e+00 |
| sarsa/seed2 | 100 | 0.4108245 | 0.4108245 | 0.8561938 | 0.8561938 | 0.12605 | 0.12605 | 1.16592 | 1.16592 | 0.00e+00 |
| sarsa/seed2 | 500 | 0.9794857 | 0.9794857 | 0.9636633 | 0.9636633 | 0.52630 | 0.52630 | 1.59873 | 1.59873 | 0.00e+00 |
| sarsa/seed2 | 1000 | 0.9967059 | 0.9967059 | 0.9928880 | 0.9928880 | 0.62522 | 0.62522 | 1.54440 | 1.54440 | 0.00e+00 |
| sarsa/seed2 | 5000 | 0.9999992 | 0.9999992 | 0.9999980 | 0.9999980 | 0.66764 | 0.66764 | 1.49777 | 1.49777 | 0.00e+00 |
| sarsa/seed3 | 100 | 0.3591913 | 0.3591913 | 0.8489514 | 0.8489514 | 0.11128 | 0.11128 | 1.14308 | 1.14308 | 0.00e+00 |
| sarsa/seed3 | 500 | 0.9770812 | 0.9770812 | 0.9747425 | 0.9747425 | 0.51543 | 0.51543 | 1.58051 | 1.58051 | 0.00e+00 |
| sarsa/seed3 | 1000 | 0.9964833 | 0.9964833 | 0.9922216 | 0.9922216 | 0.61798 | 0.61798 | 1.56093 | 1.56093 | 0.00e+00 |
| sarsa/seed3 | 5000 | 0.9999990 | 0.9999990 | 0.9999972 | 0.9999972 | 0.66043 | 0.66043 | 1.51426 | 1.51426 | 0.00e+00 |
| sarsa/seed4 | 100 | -0.4408558 | -0.4408558 | -0.8465241 | -0.8465241 | -0.13556 | -0.13556 | -1.14139 | -1.14139 | 0.00e+00 |
| sarsa/seed4 | 500 | -0.9813087 | -0.9813087 | -0.9738658 | -0.9738658 | -0.53074 | -0.53074 | -1.60048 | -1.60048 | 0.00e+00 |
| sarsa/seed4 | 1000 | -0.9966773 | -0.9966773 | -0.9931430 | -0.9931430 | -0.62503 | -0.62503 | -1.54655 | -1.54655 | 0.00e+00 |
| sarsa/seed4 | 5000 | -0.9999990 | -0.9999990 | -0.9999975 | -0.9999975 | -0.66497 | -0.66497 | -1.50381 | -1.50381 | 0.00e+00 |

largest |diff| cosine: 0.000e+00 ()
largest |diff| scale: 0.000e+00 ()
largest |diff| builtin_cosine: 0.000e+00 ()
largest |diff| heldout: 0.000e+00 ()

### Run 1 comparison script output
```

### seed0
whole summary.json: max |diff| = 0.000e+00 at 
  iid H=8: max |diff| = 0.000e+00 at 
  iid H=16: max |diff| = 0.000e+00 at 
  iid H=32: max |diff| = 0.000e+00 at 
  trajectory H=16: max |diff| = 0.000e+00 at 
| curve | quantity | ours (repo) slope [lo, hi] | re-run slope [lo, hi] |
|---|---|---|---|
| iid H=8 | msbe_slope | -0.9652 [-1.0097, -0.9205] | -0.9652 [-1.0097, -0.9205] |
| iid H=16 | msbe_slope | -1.0007 [-1.0480, -0.9543] | -1.0007 [-1.0480, -0.9543] |
| iid H=32 | msbe_slope | -1.0069 [-1.0417, -0.9720] | -1.0069 [-1.0417, -0.9720] |
| trajectory H=16 | msbe_slope | -0.9888 [-1.0326, -0.9442] | -0.9888 [-1.0326, -0.9442] |
| iid H=8 | oracle_slope | -1.0268 [-1.0687, -0.9853] | -1.0268 [-1.0687, -0.9853] |
| iid H=16 | oracle_slope | -1.0600 [-1.1073, -1.0155] | -1.0600 [-1.1073, -1.0155] |
| iid H=32 | oracle_slope | -1.0648 [-1.1009, -1.0287] | -1.0648 [-1.1009, -1.0287] |
| trajectory H=16 | oracle_slope | -1.0550 [-1.0971, -1.0116] | -1.0550 [-1.0971, -1.0116] |
| iid H=8 | eps_w_slope | -1.0845 [-1.1631, -1.0027] | -1.0845 [-1.1631, -1.0027] |
| iid H=16 | eps_w_slope | -1.0513 [-1.1127, -0.9919] | -1.0513 [-1.1127, -0.9919] |
| iid H=32 | eps_w_slope | -1.0713 [-1.1304, -1.0146] | -1.0713 [-1.1304, -1.0146] |
| trajectory H=16 | eps_w_slope | -1.0094 [-1.0913, -0.9330] | -1.0094 [-1.0913, -0.9330] |
n x MSBE iid H=8: repo [0.48, 0.457, 0.447, 0.42, 0.433, 0.464, 0.527] re-run [0.48, 0.457, 0.447, 0.42, 0.433, 0.464, 0.527]
n x MSBE iid H=16: repo [0.834, 0.44, 0.393, 0.412, 0.385, 0.396, 0.443] re-run [0.834, 0.44, 0.393, 0.412, 0.385, 0.396, 0.443]
n x MSBE iid H=32: repo [0.508, 0.448, 0.446, 0.391, 0.383, 0.414, 0.455] re-run [0.508, 0.448, 0.446, 0.391, 0.383, 0.414, 0.455]
n x MSBE trajectory H=16: repo [0.819, 0.461, 0.411, 0.43, 0.375, 0.429, 0.486] re-run [0.819, 0.461, 0.411, 0.43, 0.375, 0.429, 0.486]
tables.tex identical: True

### seed1
whole summary.json: max |diff| = 0.000e+00 at 
  iid H=8: max |diff| = 0.000e+00 at 
  iid H=16: max |diff| = 0.000e+00 at 
  iid H=32: max |diff| = 0.000e+00 at 
  trajectory H=16: max |diff| = 0.000e+00 at 
| curve | quantity | ours (repo) slope [lo, hi] | re-run slope [lo, hi] |
|---|---|---|---|
| iid H=8 | msbe_slope | -1.0097 [-1.0522, -0.9652] | -1.0097 [-1.0522, -0.9652] |
| iid H=16 | msbe_slope | -0.9593 [-0.9977, -0.9205] | -0.9593 [-0.9977, -0.9205] |
| iid H=32 | msbe_slope | -0.9590 [-0.9999, -0.9184] | -0.9590 [-0.9999, -0.9184] |
| trajectory H=16 | msbe_slope | -1.0380 [-1.0854, -0.9937] | -1.0380 [-1.0854, -0.9937] |
| iid H=8 | oracle_slope | -1.0651 [-1.1113, -1.0180] | -1.0651 [-1.1113, -1.0180] |
| iid H=16 | oracle_slope | -1.0170 [-1.0547, -0.9794] | -1.0170 [-1.0547, -0.9794] |
| iid H=32 | oracle_slope | -1.0142 [-1.0559, -0.9738] | -1.0142 [-1.0559, -0.9738] |
| trajectory H=16 | oracle_slope | -1.0888 [-1.1372, -1.0426] | -1.0888 [-1.1372, -1.0426] |
| iid H=8 | eps_w_slope | -1.0616 [-1.1636, -0.9580] | -1.0616 [-1.1636, -0.9580] |
| iid H=16 | eps_w_slope | -0.9998 [-1.0600, -0.9394] | -0.9998 [-1.0600, -0.9394] |
| iid H=32 | eps_w_slope | -0.9991 [-1.0638, -0.9336] | -0.9991 [-1.0638, -0.9336] |
| trajectory H=16 | eps_w_slope | -1.0589 [-1.1221, -0.9929] | -1.0589 [-1.1221, -0.9929] |
n x MSBE iid H=8: repo [0.59, 0.488, 0.43, 0.37, 0.384, 0.432, 0.461] re-run [0.59, 0.488, 0.43, 0.37, 0.384, 0.432, 0.461]
n x MSBE iid H=16: repo [0.502, 0.409, 0.385, 0.408, 0.374, 0.406, 0.491] re-run [0.502, 0.409, 0.385, 0.408, 0.374, 0.406, 0.491]
n x MSBE iid H=32: repo [0.481, 0.403, 0.354, 0.401, 0.393, 0.382, 0.471] re-run [0.481, 0.403, 0.354, 0.401, 0.393, 0.382, 0.471]
n x MSBE trajectory H=16: repo [1.007, 0.494, 0.418, 0.365, 0.423, 0.441, 0.386] re-run [1.007, 0.494, 0.418, 0.365, 0.423, 0.441, 0.386]
tables.tex identical: True
seed0 results_iid.jsonl vs author's saved file: 21 configs, 22506 numbers (timing field excluded), max |diff| = 1.473e-12, non-numeric mismatches = 0
seed0 results_traj.jsonl vs author's saved file: 7 configs, 7501 numbers (timing field excluded), max |diff| = 4.564e-14, non-numeric mismatches = 0
```
