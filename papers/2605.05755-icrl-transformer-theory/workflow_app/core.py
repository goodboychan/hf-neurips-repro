"""Core functions of the 2605.05755 workflow app. No Gradio here: test_app.py imports this module.

Everything that touches the paper's method is the authors' code, imported unchanged from author_code/ (copies of
github.com/harris-liang/Transformer-in-context-RL at commit e9ad857, MIT License, see author_code/LICENSE):

- run_control replays one test MDP of evaluate.evaluate: the trained transformer and the classical teacher update
  (model.teacher_update) run in context on the same MDP with the same trajectory and rollout random streams, and
  paper_rollout scores them every eval_every updates; the oracle (value iteration) and a uniformly random policy are
  scored the same way. For test MDP i < 100 and K = 5000 the result is row i of the committed evaluation file.
- sample_task, reference_returns, transformer_run and teacher_run are run_control split at the node boundaries of the
  gr.Workflow graph (workflow.json): the same operations in the same order, so that the test MDP, the transformer's
  run, the teacher's run and the two reference policies are separate nodes. test_app.py checks that the split gives
  run_control's numbers exactly; run_control stays as that reference.
- run_cliff runs evaluate_cliff's loop (advance, hitting_time) on the 3x3 cliff walk and also records the hitting time
  at intermediate updates; its last point is evaluate_cliff's result. The workflow graph does not use it (SARSA only);
  test_app.py still checks it.
- block_stats compares the learned effective blocks P12 and V21 with model.theoretical_matrices, with the same
  double-precision cosine and least-squares scale as the reproduction's run_all.py; block_pair and block_compare are
  the same computation split into the learned blocks, the construction and the comparison.
- constructed_transformer builds the authors' Transformer with the paper's P* and V* as weights (no training); the
  app runs it through transformer_run, the trained transformer's code path.
- perturbed_pair adds noise of relative size eps to P* and V* (the visitor's input; fixed seed, orthogonal to the
  construction); teacher_prompts and update_errors measure one update against the teacher's on fixed prompts, for the
  error-against-eps sweep; residual_size is the trained blocks' distance from the construction in the same units.
"""

import hashlib
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "author_code"))

from environments import CliffWalkTask, TabularTask  # noqa: E402
from evaluate import advance, evaluate_cliff, hitting_time, paper_rollout  # noqa: E402
from model import teacher_update, theoretical_matrices  # noqa: E402
from protocol import TaskSampler, TrajectoryPrompt  # noqa: E402
from train import load_checkpoint, make_model  # noqa: E402

AUTHOR_REPO = "https://github.com/harris-liang/Transformer-in-context-RL"
AUTHOR_COMMIT = "e9ad857a9603f89f69fa47a40bae45d4cc4757db"
# The copies in author_code/ are byte-identical to the files at AUTHOR_COMMIT.
AUTHOR_SHA256 = {
    "model.py": "e49ee4a7236e1c158c5d03d71218734846883501ddf23d6e08149040cdafa0c1",
    "environments.py": "0831fbc71c5af5fe400abe0075c6f8c197825d06a0bb2595452de894ecd0a8a9",
    "protocol.py": "e1d6611bc4c0370ce92406f9e7ab4abab968e1f55bc4bdcda38733f64bfa4bdb",
    "train.py": "669908856dffb45bb8e11975a3640494b4f832f504b4362f42234cb93623d686",
    "evaluate.py": "0c2856ed57a6fb4097d213bf20c29fe58793bce1a5e5bc7c0a227ad1352c97f1",
    "LICENSE": "be2d120fd76c5f10cdb1b2831f3f831971d4ba2c6060b5041af738d67e338315",
}

# Our trained checkpoints and committed closed-loop evaluations, downloaded at a pinned revision of the Hub dataset
# and checked against these SHA-256 hashes before use.
HUB_DATASET = "chans/transformer-icrl-table1-repro"
HUB_REVISION = "42c293d0b385ec5b1d9ead27b9d19ad6e1f75bc4"
HUB_SHA256 = {
    "ours.json": "6d1d3d46b4b2cdb2c934d3bc5cbe558ff779dea7224164664bb7b6a43ebc9179",
    "sarsa_seed0/checkpoint_100.pt": "1bfe5f18469429ddab078f46491051de536aa9c1e0455c19c8b594a31f5ae868",
    "sarsa_seed0/checkpoint_500.pt": "5b55915fee647e59b1568be9b3da12f7506a4ca5b4231595d6a8f5c51a4e1928",
    "sarsa_seed0/checkpoint_1000.pt": "69426f878f8e45d655ca6d321dbe022ffed303943f77a0332b01ac363e877e48",
    "sarsa_seed0/checkpoint_5000.pt": "d48d2950f762aa568edf210bfb28cd88cffef54f02c84a4b7dbc37ab7d35c918",
    "sarsa_seed0/sarsa_checkpoint_5000_control.npz": "615b56dc451ebd9a9660c961a8934ca0b632b0e39097b73a263182062cf4f873",
    "sarsa_seed0/sarsa_checkpoint_5000_control.json": "5f34d4c5d96ef59bb82804c0634741f012d31214c8d49d1cdef503e55885dde7",
    "sarsa_seed1/checkpoint_100.pt": "a1f56ef03b5c92b0f75853fe3aa3f03852ba8fc99d94bbb916fd39f16eadd677",
    "sarsa_seed1/checkpoint_500.pt": "1d582d43e2781163ee0a6bd893e5ef5f2ba804d4e38574974717a7d903d00ac2",
    "sarsa_seed1/checkpoint_1000.pt": "b0f723ea63227a9af0479cf6d237bb1b1b0a3ea6ba28600f7da564fbc7b69736",
    "sarsa_seed1/checkpoint_5000.pt": "099ab2668369430a5754e004e8e56a9fbff75f07e3654468f969f79e78f6df05",
    "sarsa_seed1/sarsa_checkpoint_5000_control.npz": "0deaa3347f8062bce70ac199a015c5225094ee602db9ac5ec5d97afc10fb0390",
    "sarsa_seed1/sarsa_checkpoint_5000_control.json": "7a1000ad9fc35264ca27d5be95423fbd20a4e84a30d5e54b88e0fbf0d585fe4f",
    "sarsa_seed2/checkpoint_100.pt": "bcc4edee3a1d819826338dc6fd126b830f4b32d48c81a2a1994b5a751ab6db97",
    "sarsa_seed2/checkpoint_500.pt": "23ad43ddcf209cb90d2b538db9d749a0a36ab634949ab024c7ec9551a997d66a",
    "sarsa_seed2/checkpoint_1000.pt": "f0d2e3b9066eb8c980ee5e1220962fb6ac944b8952187177724ccb00395497a1",
    "sarsa_seed2/checkpoint_5000.pt": "23cb7f6bd5c675db44b3673039c13c1302d8eb927a06884e0e0fd632fae63f84",
    "sarsa_seed2/sarsa_checkpoint_5000_control.npz": "de3d95872f768cd47aecba91e513f4813a9127773445f5abe84442aee54569ff",
    "sarsa_seed2/sarsa_checkpoint_5000_control.json": "73f1c7beb724e811bfc21193129d5f4fba12e466fe0f15dae23e21382d5bbbe6",
    "sarsa_seed3/checkpoint_100.pt": "e68ecc230e85c2c428dc493d35f1d6c33656e8b61734355ca2d1fc459ebcaa29",
    "sarsa_seed3/checkpoint_500.pt": "80483bd1d5690e199758a7a61e30608ca0ec03eb6c9534917ee9f71aad7be6a1",
    "sarsa_seed3/checkpoint_1000.pt": "567e9b5273407591c318df043567ce789c6c0910e19b9db64a30fddbc1e410b9",
    "sarsa_seed3/checkpoint_5000.pt": "508bdf126adfb8cf49edf548bf547996b6c9b4f23ccb03f9b68607808582e9af",
    "sarsa_seed3/sarsa_checkpoint_5000_control.npz": "8dc3854d1abcc14d10f24790100d7b3112af3a7819d02127ce572b996209f7a2",
    "sarsa_seed3/sarsa_checkpoint_5000_control.json": "055b34621114885d37afd7896f790de20fa8e1b89908045a8178fc7ae64f9b66",
    "sarsa_seed4/checkpoint_100.pt": "05277d2fbe4ea31a8a4edd2aaab8708057714f21c8b37729694439434860e7ab",
    "sarsa_seed4/checkpoint_500.pt": "46ac7c70b91c316842e1a3e550f77cfd5433851fd24cc07a4a57bc80940c2922",
    "sarsa_seed4/checkpoint_1000.pt": "f07b9fabffa4227507ef6b937cd3d79f95c9016f389c91d39c92d0442f32d894",
    "sarsa_seed4/checkpoint_5000.pt": "486c8fec163847b635a7a8858760ddd9521bef183a8b3df3cdcf914c814b0de4",
    "sarsa_seed4/sarsa_checkpoint_5000_control.npz": "49d06c9c67e8f09c05edcd657e27c6ce5cd3b2b376bd81956d535c13b5ac9bc1",
    "sarsa_seed4/sarsa_checkpoint_5000_control.json": "c461a798af22d13f0999f031c09e37790c9d5b638bea4cfca41f6830b2bdba70",
    "ac_seed0/checkpoint_100.pt": "c93a360b4ab60e47bbf0e3fa4c7c79876ba676484810ef5017d5796f76ca01b7",
    "ac_seed0/checkpoint_500.pt": "9552b703aede3fb6ccf91d36c59a35883b6b729fa674da3b3ad2bd38e028f852",
    "ac_seed0/checkpoint_1000.pt": "5cf63abbe86e08dcb4373c6b8d82ce340f9fe914a96de1f9d50c7db97d1d665f",
    "ac_seed0/checkpoint_5000.pt": "4f751b6f671a0f7f2ab45fe785ec26599b04b50ffd5c733598ac309488116cee",
    "ac_seed0/ac_checkpoint_5000_control.npz": "fa19e845b84f7c6c35d777b176cfd33badb1a714cfd6d7c44beb4ef15ca9a4e8",
    "ac_seed0/ac_checkpoint_5000_control.json": "9798f0801e19e47f8411be233b4c8fa4cc001aa6dba20d37f70363c65bd86316",
    "ac_seed1/checkpoint_100.pt": "a3e469ad7f426e3eba7be424be2fb5d9b1fa542cecd3c2e9065625e98fbad19a",
    "ac_seed1/checkpoint_500.pt": "956d8b0bbe88f7c32cb6b7f48f3b5a0ae368d9e2bef2b67bf01f0f636261a501",
    "ac_seed1/checkpoint_1000.pt": "dabd7a98beee1dddce332cca392f6a1b1d9e91b92195e166144d736c4bb2910a",
    "ac_seed1/checkpoint_5000.pt": "1365d9ca3e4ec2eb0112ece04fae4526fb888931a93e5f06732f57c92b92a63a",
    "ac_seed1/ac_checkpoint_5000_control.npz": "cb830303b5cfd22070fff648c5899284fcd23502aeda7bf45d92e9ed0d3605ea",
    "ac_seed1/ac_checkpoint_5000_control.json": "a08c1a1d9682d173ee6d1369b019bde4c0cbb68270329b60a6c8c0b109f998e1",
    "ac_seed2/checkpoint_100.pt": "f8b732fd998ba1519d65329b5caf0c6e49ad84e4f1239afe2e5cdc1e25280f15",
    "ac_seed2/checkpoint_500.pt": "58dedab45f42ddf8e7ec119cc9ea5828cb7800f333152df48f766b043b7fb58a",
    "ac_seed2/checkpoint_1000.pt": "3ec484ee842e914d3e34ec99c6326ea461a56f4258c56eca4d3e031b1f89e30b",
    "ac_seed2/checkpoint_5000.pt": "3fd10b7347581cd543178bae96439f13763403dd53804ea51b9ce73f90bd6c12",
    "ac_seed2/ac_checkpoint_5000_control.npz": "148b93cb3918d647f42074cfab662eebcf25b493df6dcde9d6f4dee615c6ac59",
    "ac_seed2/ac_checkpoint_5000_control.json": "fca2495c34b675207802d290352974e672bc7d08d2498c47e968a3325e8c9ed5",
    "ac_seed3/checkpoint_100.pt": "abd4de1f02afe4182faf2a59df9fa389911ec8f5cedafa31c2e170c630f256c3",
    "ac_seed3/checkpoint_500.pt": "8cefed0b11127e481f5ad92a2f7e098d4c156d6da5e3e25a5ecc02413bad40c7",
    "ac_seed3/checkpoint_1000.pt": "223c432485bad3c5a88f1465fe63d8343458395a85e4fa549f884877cd346f06",
    "ac_seed3/checkpoint_5000.pt": "0b061614ac9e502dd680745dcd5cf5c79ab54f5d3c3e9aa1c3c0003ed0120feb",
    "ac_seed3/ac_checkpoint_5000_control.npz": "373676aec095bb9409d4679faecfd096dc1aad79ac81d4108c4988d1bc0e6120",
    "ac_seed3/ac_checkpoint_5000_control.json": "1a48ca4400bc94701719fe93e2ec7d48accfb2dbb85b8696280c7fb8bde78d5e",
    "ac_seed4/checkpoint_100.pt": "5cb090522fad845d2b5416029fa190ab9beb6fca5b463534c2f8980316b51e09",
    "ac_seed4/checkpoint_500.pt": "a4b36acf177c9b0d90d0e31dcba7c6755e3914cf570eb162d9520035aaa55d08",
    "ac_seed4/checkpoint_1000.pt": "587eb2deae16fb13b96a05d20c6e6635532bf0f84d81904b4410e3f65b37618e",
    "ac_seed4/checkpoint_5000.pt": "2dd3aeeb049f0a9f999519e433298f795410c812440187a045089d93f31a1d6c",
    "ac_seed4/ac_checkpoint_5000_control.npz": "328c22a9817da220024a5e2ff9681fe0219a199e952ff019e83142d0a51e262f",
    "ac_seed4/ac_checkpoint_5000_control.json": "b3bd1ed6683dcfea8d470177b87ed756c6ef18ea578dcc2dbacd0357bbeb16b5",
}

ALGORITHMS = ("sarsa", "ac")
SEEDS = (0, 1, 2, 3, 4)
BUDGETS = (100, 500, 1000, 5000)
# evaluate.py defaults, used for every committed closed-loop evaluation (see each *_control.json "evaluation").
UPDATES = {"sarsa": 100, "ac": 3000}
EVAL_EVERY, EPISODES, EVAL_HORIZON, EVAL_SEED = 10, 32, 50, 0
NUM_COMMITTED_TASKS = 100

# The authors' protocol draws the actor-critic initial parameters from torch's global random stream (seeded inside
# iter_control). Two runs in parallel threads would interleave their draws and both come out wrong, so iter_control
# holds this lock whenever it seeds or draws from that stream.
TORCH_RNG_LOCK = threading.Lock()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_author_code():
    for name, digest in AUTHOR_SHA256.items():
        got = sha256(HERE / "author_code" / name)
        if got != digest:
            raise RuntimeError(f"author_code/{name}: SHA-256 {got} != {digest} (commit {AUTHOR_COMMIT[:7]})")


def fetch(rel):
    """Download one file of the Hub dataset at HUB_REVISION and check its SHA-256."""
    from huggingface_hub import hf_hub_download

    if rel not in HUB_SHA256:
        raise ValueError(f"{rel} is not one of the pinned files")
    path = Path(hf_hub_download(HUB_DATASET, rel, repo_type="dataset", revision=HUB_REVISION))
    got = sha256(path)
    if got != HUB_SHA256[rel]:
        raise RuntimeError(f"{HUB_DATASET}@{HUB_REVISION[:7]}:{rel}: SHA-256 {got} != {HUB_SHA256[rel]}")
    return path


def checkpoint_file(algo, seed, K):
    return f"{algo}_seed{seed}/checkpoint_{K}.pt"


def control_file(algo, seed, ext):
    return f"{algo}_seed{seed}/{algo}_checkpoint_5000_control.{ext}"


def hub_url(rel):
    return f"https://huggingface.co/datasets/{HUB_DATASET}/blob/{HUB_REVISION}/{rel}"


def load_all():
    """Load every checkpoint, committed evaluation and ours.json once (about 6 MB in all)."""
    check_author_code()
    models, control = {}, {}
    for algo in ALGORITHMS:
        for seed in SEEDS:
            for K in BUDGETS:
                models[algo, seed, K] = load_checkpoint(fetch(checkpoint_file(algo, seed, K)))
            with np.load(fetch(control_file(algo, seed, "npz"))) as z:
                arrays = {key: z[key] for key in z.files}
            meta = json.loads(fetch(control_file(algo, seed, "json")).read_text())
            control[algo, seed] = dict(arrays, meta=meta)
    ours = json.loads(fetch("ours.json").read_text())
    return models, control, ours


def run_control(model, config, task_index, **kwargs):
    """Test MDP number task_index of evaluate.evaluate(model, config, seed=eval_seed), and only that one.

    evaluate.evaluate draws test-MDP seeds in sequence from default_rng(eval_seed); the actor-critic initial
    parameters come from the global torch stream, which evaluate seeds once and then advances by one draw per prompt
    (transformer prompt, then teacher prompt, for each test MDP in turn). Replaying those draws for the earlier test
    MDPs makes test MDP i identical to row i of a full evaluation. Unlike evaluate, a diverging run is reported
    (curve cut at that update) instead of stopping the whole evaluation. See iter_control for the arguments.
    """
    for _, out in iter_control(model, config, task_index, **kwargs):
        pass
    return out


@torch.no_grad()
def iter_control(model, config, task_index, updates=None, eval_every=EVAL_EVERY, episodes=EPISODES,
                 eval_horizon=EVAL_HORIZON, eval_seed=EVAL_SEED):
    """run_control in two steps: yields ("transformer", out) when the transformer's run is done, then ("done", out).

    The same operations in the same order as evaluate.evaluate for one test MDP. The global torch stream is used only
    when each prompt draws its initial parameter; those two moments hold TORCH_RNG_LOCK inside fork_rng, and the
    stream's state after the transformer's draw is saved and restored for the teacher's draw, exactly as if nothing
    ran in between. Nothing else in the loop draws from torch.
    """
    algo = config["algorithm"]
    if config["family"] != "random" or algo not in ALGORITHMS:
        raise ValueError("closed-loop control needs a random-MDP SARSA or actor-critic checkpoint")
    if task_index < 0:
        raise ValueError("task_index must be >= 0")
    updates = UPDATES[algo] if updates is None else updates
    model.eval()
    steps = sorted(set(range(0, updates + 1, eval_every)) | {updates})
    column = {t: j for j, t in enumerate(steps)}
    master = np.random.default_rng(eval_seed)
    task_seeds = [int(master.integers(0, 2**31 - 1)) for _ in range(task_index + 1)]
    task_seed = task_seeds[task_index]
    c = dict(config, horizon=(updates + 2) * config["window"])
    out = dict(steps=np.asarray(steps), task_seed=task_seed, task_index=task_index, updates=updates)
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        make_model(config)
        if algo == "ac":
            for _ in range(config["tasks"]):
                torch.rand((config["m"] + config["d"], 1))
            for _ in range(2 * task_index):
                torch.rand((config["m"] + config["d"], 1))
        stream = TaskSampler(c, seed=task_seed, feature_seed=config["seed"] + task_index,
                             value_seed=config["seed"] + task_index)
        task = stream.draw(random_init=False)
        for baseline in ("oracle", "random"):
            out[baseline] = paper_rollout(task, None, np.random.default_rng(task_seed + 1), episodes, eval_horizon,
                                          baseline)
        prompts = {"transformer": TrajectoryPrompt(task, c, np.random.RandomState(task_seed + 100),
                                                   random_init=algo == "ac")}
        torch_state = torch.get_rng_state()
    # On every prompt of the transformer's run, the teacher's update on that same prompt is computed as well (no
    # random draws, so the run is unchanged): step_error[t] = |TF(H) - teacher(H)| / |teacher(H) - theta|.
    step_error = np.full(updates, np.nan)
    out["step_error"] = step_error
    for key, predictor in (("transformer", model), ("teacher", None)):
        if key == "teacher":
            # As in evaluate: the teacher's prompt is built after the transformer's run, on the same task object
            # (actor-critic: its first window uses the policy that run ended with) and the next torch draw.
            with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
                torch.set_rng_state(torch_state)
                prompts[key] = TrajectoryPrompt(task, c, np.random.RandomState(task_seed + 100),
                                                random_init=algo == "ac")
        prompt = prompts[key]
        returns = np.full(len(steps), np.nan)
        out[key + "_theta0"] = prompt.theta.numpy().copy()
        out[key + "_diverged"] = None
        for t in range(updates + 1):
            if t in column:
                returns[column[t]] = paper_rollout(task, prompt.theta.numpy(),
                                                   np.random.default_rng(task_seed + 2 + 1000 * t),
                                                   episodes, eval_horizon)
            if t < updates:
                target = teacher_update(prompt.teacher_H, algo, task.d, task.m, c["alpha"], c["beta"])
                theta = predictor.predict(prompt.H) if predictor is not None else target
                if predictor is not None:
                    step = float((target - prompt.theta).norm())
                    step_error[t] = float((theta - target).norm()) / step if step > 0 else np.nan
                if not torch.isfinite(theta).all() or float(theta.norm()) > 1e6:
                    out[key + "_diverged"] = t + 1
                    break
                prompt.step(theta)
        out[key] = returns
        out[key + "_theta"] = prompt.theta.numpy().copy()
        yield ("transformer" if key == "transformer" else "done"), out


# ------------------------------------------------------------------------------- run_control split into graph nodes
#
# iter_control in four parts. They draw from the same random streams in the same order:
#   sample_task        test-MDP seed i from default_rng(eval_seed), TaskSampler.draw (numpy only, no torch draws);
#   reference_returns  paper_rollout of the oracle and the random policy with default_rng(task_seed + 1);
#   transformer_run    the prompt's initial parameter is torch draw tasks + 2i + 1 after torch.manual_seed(seed) and
#                      make_model (actor-critic; SARSA starts at zero), trajectory stream RandomState(task_seed + 100);
#   teacher_run        the next torch draw (tasks + 2i + 2), a fresh RandomState(task_seed + 100), and the task's
#                      paper_theta set to the parameter the transformer's run ended with, which is the state the
#                      shared task object has in iter_control when the teacher's prompt is built.
# The torch draws are replayed under TORCH_RNG_LOCK inside fork_rng, as in iter_control, instead of carrying the
# generator state from one node to the next.

def task_seed_of(task_index, eval_seed=EVAL_SEED):
    """Seed of test MDP task_index, as evaluate.evaluate draws them from default_rng(eval_seed)."""
    master = np.random.default_rng(eval_seed)
    return [int(master.integers(0, 2**31 - 1)) for _ in range(task_index + 1)][task_index]


def _check_control(config, task_index):
    if config["family"] != "random" or config["algorithm"] not in ALGORITHMS:
        raise ValueError("closed-loop control needs a random-MDP SARSA or actor-critic checkpoint")
    if task_index < 0:
        raise ValueError("task_index must be >= 0")


def sample_task(config, task_index, updates=None, eval_seed=EVAL_SEED):
    """Test MDP task_index of evaluate.evaluate (feature and value seeds: training seed + task_index)."""
    _check_control(config, task_index)
    updates = UPDATES[config["algorithm"]] if updates is None else updates
    seed = task_seed_of(task_index, eval_seed)
    c = dict(config, horizon=(updates + 2) * config["window"])
    stream = TaskSampler(c, seed=seed, feature_seed=config["seed"] + task_index, value_seed=config["seed"] + task_index)
    return stream.draw(random_init=False), seed


TASK_FIELDS = ("P0", "P", "R", "phi", "x")


def task_arrays(task):
    """The sampled MDP as plain lists (float32 values, which JSON carries exactly) for passing between nodes."""
    out = {name: (None if getattr(task, name) is None else getattr(task, name).tolist()) for name in TASK_FIELDS}
    out.update(algorithm=task.algorithm, gamma=task.gamma, epsilon=task.epsilon,
               paper_theta=task.paper_theta.tolist())
    return out


def task_from_arrays(data):
    """Inverse of task_arrays: the same TabularTask, value for value."""
    arrays = {name: (None if data[name] is None else np.asarray(data[name], dtype=np.float32))
              for name in TASK_FIELDS}
    task = TabularTask(data["algorithm"], arrays["P0"], arrays["P"], arrays["R"], arrays["phi"], arrays["x"],
                       data["gamma"], data["epsilon"])
    task.paper_theta = np.asarray(data["paper_theta"], dtype=np.float32)
    return task


def reference_returns(task, task_seed, episodes=EPISODES, eval_horizon=EVAL_HORIZON):
    """The oracle (value iteration) and the uniformly random policy, scored as in evaluate.evaluate."""
    return {baseline: paper_rollout(task, None, np.random.default_rng(task_seed + 1), episodes, eval_horizon, baseline)
            for baseline in ("oracle", "random")}


@torch.no_grad()
def transformer_run(model, config, task, task_index, task_seed, updates=None, eval_every=EVAL_EVERY,
                    episodes=EPISODES, eval_horizon=EVAL_HORIZON):
    """The transformer's in-context run on the task (iter_control's first part). Also records step_error[t] =
    |TF(H) - teacher(H)| / |teacher(H) - theta| on each prompt H of the run (no random draws)."""
    model.eval()
    return _in_context(model, config, task, task_index, task_seed, 2 * task_index, updates, eval_every, episodes,
                       eval_horizon)


@torch.no_grad()
def teacher_run(config, task, task_index, task_seed, start_policy, updates=None, eval_every=EVAL_EVERY,
                episodes=EPISODES, eval_horizon=EVAL_HORIZON):
    """The classical update's run on the same task (iter_control's second part). start_policy is the parameter the
    transformer's run ended with: in the authors' actor-critic protocol the teacher's first window is collected with
    it (task.paper_theta); for SARSA the prompt resets it to zero before use, so it has no effect."""
    task.paper_theta = np.asarray(start_policy, dtype=np.float32).copy()
    return _in_context(None, config, task, task_index, task_seed, 2 * task_index + 1, updates, eval_every, episodes,
                       eval_horizon)


def _in_context(predictor, config, task, task_index, task_seed, earlier_draws, updates, eval_every, episodes,
                eval_horizon):
    algo = config["algorithm"]
    _check_control(config, task_index)
    updates = UPDATES[algo] if updates is None else updates
    steps = sorted(set(range(0, updates + 1, eval_every)) | {updates})
    column = {t: j for j, t in enumerate(steps)}
    c = dict(config, horizon=(updates + 2) * config["window"])
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        make_model(config)
        if algo == "ac":
            for _ in range(config["tasks"] + earlier_draws):
                torch.rand((config["m"] + config["d"], 1))
        prompt = TrajectoryPrompt(task, c, np.random.RandomState(task_seed + 100), random_init=algo == "ac")
    returns = np.full(len(steps), np.nan)
    step_error = np.full(updates, np.nan) if predictor is not None else None
    out = dict(steps=np.asarray(steps), theta0=prompt.theta.numpy().copy(), diverged=None, updates=updates)
    for t in range(updates + 1):
        if t in column:
            returns[column[t]] = paper_rollout(task, prompt.theta.numpy(),
                                               np.random.default_rng(task_seed + 2 + 1000 * t), episodes, eval_horizon)
        if t < updates:
            target = teacher_update(prompt.teacher_H, algo, task.d, task.m, c["alpha"], c["beta"])
            theta = predictor.predict(prompt.H) if predictor is not None else target
            if predictor is not None:
                step = float((target - prompt.theta).norm())
                step_error[t] = float((theta - target).norm()) / step if step > 0 else np.nan
            if not torch.isfinite(theta).all() or float(theta.norm()) > 1e6:
                out["diverged"] = t + 1
                break
            prompt.step(theta)
    out.update(returns=returns, step_error=step_error, theta=prompt.theta.numpy().copy())
    return out


@torch.no_grad()
def run_cliff(model, config, seed=0, updates=100, episodes=32, cap=100, every=10):
    """evaluate_cliff's loop with the hitting time also measured every `every` updates.

    Each measurement uses a fresh default_rng(seed + 1), as evaluate_cliff does, so the point at u updates equals
    evaluate_cliff(model, config, updates=u, ...)["transformer" / "teacher"]. The random policy and the optimal
    expected hitting time come from evaluate_cliff itself (with updates=0).
    """
    model.eval()
    reference = evaluate_cliff(model, config, updates=0, episodes=episodes, cap=cap, seed=seed)
    task = CliffWalkTask(np.random.default_rng(seed))
    steps = sorted(set(range(0, updates + 1, every)) | {updates})
    out = dict(steps=np.asarray(steps), random=reference["random"],
               optimal_expected_steps=reference["optimal_expected_steps"], seed=seed, updates=updates)
    for name, policy_model in (("transformer", model), ("teacher", None)):
        mean_steps, success = np.full(len(steps), np.nan), np.full(len(steps), np.nan)
        theta, state = np.zeros(task.d, dtype=np.float32), None
        collection_rng = np.random.default_rng(np.random.SeedSequence([seed, 3]))
        out[name + "_diverged"] = None
        for u in range(updates + 1):
            if u in steps:
                h = hitting_time(task, theta, np.random.default_rng(seed + 1), episodes, cap)
                j = steps.index(u)
                mean_steps[j], success[j] = h["mean_steps"], h["success_rate"]
            if u < updates:
                try:
                    theta, state = advance(task, theta, policy_model, config, collection_rng, state)
                except RuntimeError:
                    out[name + "_diverged"] = u + 1
                    break
        out[name] = dict(mean_steps=mean_steps, success_rate=success)
    return out


def block_stats(model, config):
    """Learned effective blocks against theoretical_matrices (as model.cosine_similarity and run_all.block_stats).

    P12 = P[:r, r:] and V21 = V[r+1:, :r] with r = 2d + m + 1. The cosine is computed in double precision; the scale
    c = <learned, target> / <target, target> is the least-squares multiple of the construction.
    """
    d, m = config["d"], config["m"]
    r = 2 * d + m + 1
    P, V = theoretical_matrices(config["algorithm"], d, m, config["alpha"], config["beta"])
    pairs = (("P12", model.P[0][:r, r:], P[:r, r:]), ("V21", model.V[0][r + 1:, :r], V[r + 1:, :r]))
    stats = {}
    for name, learned, target in pairs:
        # Same operations, in the same order, as run_all.block_stats (flattened vectors), so the values are equal
        # bit for bit to the committed ones.
        lf = learned.detach().cpu().flatten().double()
        tf = target.flatten().double()
        stats[name] = dict(learned=learned.detach().cpu().double().numpy(), target=target.double().numpy(),
                           cosine=float((lf @ tf) / (lf.norm() * tf.norm())),
                           scale=float((lf @ tf) / (tf @ tf)))
    return stats


BLOCKS = ("P12", "V21")


def block_pair(P, V, d, m):
    """P12 = P[:r, r:] and V21 = V[r+1:, :r] (r = 2d + m + 1) as float32 nested lists, which JSON carries exactly."""
    r = 2 * d + m + 1
    return {"P12": P[:r, r:].detach().cpu().float().tolist(), "V21": V[r + 1:, :r].detach().cpu().float().tolist()}


def learned_pair(model, config):
    return block_pair(model.P[0], model.V[0], config["d"], config["m"])


def construction_pair(config):
    P, V = theoretical_matrices(config["algorithm"], config["d"], config["m"], config["alpha"], config["beta"])
    return block_pair(P, V, config["d"], config["m"])


def block_compare(learned, target):
    """block_stats on blocks given as lists: the same float32 values, flattened, then the same double-precision
    operations in the same order, so cosine and scale equal block_stats bit for bit."""
    lf = torch.tensor(learned, dtype=torch.float32).flatten().double()
    tf = torch.tensor(target, dtype=torch.float32).flatten().double()
    return dict(cosine=float((lf @ tf) / (lf.norm() * tf.norm())), scale=float((lf @ tf) / (tf @ tf)))


# ------------------------------------------------------------------------------------ the constructed transformer
#
# The paper's theorem is about the construction itself: a one-layer linear-attention transformer with weights P*, V*
# carries out the SARSA / actor-critic update. Every nonzero entry of model.theoretical_matrices lies in the two
# effective blocks P12 = P[:r, r:] and V21 = V[r+1:, :r], so the transformer is determined by construction_pair.
# check_construction.py measured that it equals model.teacher_update to float32 rounding on 3.1 million prompts
# (logs/check_construction.log).

def constructed_transformer(config, blocks):
    """The authors' Transformer (train.make_model(config): one linear-attention head) with P[0] and V[0] zero except
    P[:r, r:] = blocks["P12"] and V[r+1:, :r] = blocks["V21"], r = 2d + m + 1. With blocks = construction_pair(config)
    this is P[0] = P*, V[0] = V* of model.theoretical_matrices, value for value (test_app.py checks it). No training.
    make_model draws its random initial weights from torch's global stream, then they are overwritten. The draw runs
    inside fork_rng, so the stream is restored afterwards, and under TORCH_RNG_LOCK: fork_rng saves and restores the
    one global stream, so without the lock it would undo or interleave with the draws of a run that another thread
    (another node of the same canvas level, or another visitor) is making at that moment (test_app.py runs both nodes
    together to check this)."""
    if config["heads"] != 1 or config["activation"] != "linear" or config["raw"]:
        raise ValueError("the construction is one linear-attention head on the teacher's prompt")
    d, m = config["d"], config["m"]
    r = 2 * d + m + 1
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        model = make_model(config)
    with torch.no_grad():
        P, V = model.P[0], model.V[0]
        P.zero_()
        V.zero_()
        P[:r, r:] = torch.tensor(blocks["P12"], dtype=torch.float32)
        V[r + 1:, :r] = torch.tensor(blocks["V21"], dtype=torch.float32)
    return model.eval()


# ---------------------------------------------------------------------------- the construction with noise of size eps
#
# The visitor's input: how far can the weights move from P*, V* before the update stops being the classical one?
# perturbed_pair adds noise of relative size eps to the two effective blocks, in a fixed direction (one seed), and
# orthogonal to the construction, so that eps is exactly the quantity that Table 1's cosine measures: a block at
# relative distance eps from the construction, after the best scale, has |cos| = 1 / sqrt(1 + eps^2). The trained
# blocks' own distance, residual_size, is the same quantity for the learned weights.

NOISE_SEED = 0
SWEEP_PROMPTS = 100  # prompts of the error-against-eps sweep: the first 100 updates (all of a SARSA run)
SWEEP_EPS = tuple(float(f"{10 ** (k / 2):.3g}") for k in range(-14, 2))  # 1e-07, 3.16e-07, ..., 1, 3.16


def perturbed_pair(blocks, eps, seed=NOISE_SEED):
    """P12 and V21 with noise of relative size eps. Each block B becomes B + eps * |B| * N / |N| (Frobenius norms),
    where N is a standard normal matrix of B's shape, drawn from numpy's default_rng(seed) (P12 first, then V21),
    with its component along B removed. So the noise is orthogonal to B, its least-squares scale on B is 1 and its
    cosine with B is 1 / sqrt(1 + eps^2), in exact arithmetic. The direction depends only on the seed and the block
    shapes, so every eps moves the blocks along the same line. Computed in float64, rounded to float32 (the model's
    dtype); eps = 0 gives B value for value. Entries outside P12 and V21 stay zero, as in every trained checkpoint.
    The sums are math.fsum (exactly rounded) and the rest is elementwise, so the result does not depend on how a CPU
    orders a sum: this machine and the x86 Space build the same blocks."""
    eps = float(eps)
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps must be a finite number >= 0")
    rng = np.random.default_rng(seed)
    out = {}
    for name in BLOCKS:
        B = np.asarray(blocks[name], dtype=np.float32).astype(np.float64)
        N = rng.standard_normal(B.shape)
        N = N - math.fsum((N * B).ravel()) / math.fsum((B * B).ravel()) * B
        N = N * (math.sqrt(math.fsum((B * B).ravel())) / math.sqrt(math.fsum((N * N).ravel())))
        out[name] = (B + eps * N).astype(np.float32).tolist()
    return out


def residual_size(learned, target):
    """|L - c T| / |c T| (Frobenius) with c the least-squares scale of L on T: the relative distance of the learned
    block from the closest multiple of the construction, in double precision. Equals tan(angle) = sqrt(1 - cos^2) /
    |cos|, the eps that perturbed_pair would need for the same cosine."""
    L = np.asarray(learned, dtype=np.float32).astype(np.float64)
    T = np.asarray(target, dtype=np.float32).astype(np.float64)
    c = (L * T).sum() / (T * T).sum()
    return float(np.linalg.norm(L - c * T) / np.linalg.norm(c * T))


@torch.no_grad()
def teacher_prompts(config, task, task_index, task_seed, count=SWEEP_PROMPTS):
    """The first `count` prompts of the classical update's run from the start that the trained and the constructed
    transformer share in _in_context (actor-critic: initial-parameter draw tasks + 2i + 1; SARSA: zero), with the same
    trajectory stream. Stepping with the teacher's own update, these are the prompts the
    constructed transformer at eps = 0 sees, to rounding. A list of (H, teacher_H, theta): the transformer's input,
    the teacher's prompt and the parameter, as _in_context uses them. No return estimates, so this is cheap."""
    algo = config["algorithm"]
    _check_control(config, task_index)
    c = dict(config, horizon=(UPDATES[algo] + 2) * config["window"])
    with TORCH_RNG_LOCK, torch.random.fork_rng(devices=[]):
        torch.manual_seed(config["seed"])
        make_model(config)
        if algo == "ac":
            for _ in range(config["tasks"] + 2 * task_index):
                torch.rand((config["m"] + config["d"], 1))
        prompt = TrajectoryPrompt(task, c, np.random.RandomState(task_seed + 100), random_init=algo == "ac")
    out = []
    for _ in range(count):
        out.append((prompt.H.clone(), prompt.teacher_H.clone(), prompt.theta.clone()))
        prompt.step(teacher_update(prompt.teacher_H, algo, task.d, task.m, c["alpha"], c["beta"]))
    return out


@torch.no_grad()
def update_errors(predictor, prompts, config):
    """|predictor(H) - teacher(teacher_H)| / |teacher(teacher_H) - theta| on each prompt: _in_context's step_error."""
    errors = np.full(len(prompts), np.nan)
    for j, (H, teacher_H, theta) in enumerate(prompts):
        target = teacher_update(teacher_H, config["algorithm"], config["d"], config["m"], config["alpha"],
                                config["beta"])
        step = float((target - theta).norm())
        if step > 0:
            errors[j] = float((predictor.predict(H) - target).norm()) / step
    return errors
