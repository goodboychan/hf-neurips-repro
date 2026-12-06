"""Run rl_env/train/sample.py unchanged, but defer scoring (the GPU VM has no Docker).

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python /path/to/sample_deferred.py <sample.py arguments>   (from the paper folder)

Generation is exactly sample.py's (same prompts, vLLM settings, seeds, greedy pass). Only SandboxRunner is replaced
by a stub that returns reward 0 with error_message "deferred"; the completions are written as usual. The rewards
are then computed with rescore.py through the Docker sandbox (SandboxRunner, unchanged) on the CPU VM, using the
same extract_program and the same variant seed and paper prompts as sample.py would."""
import runpy, sys
from pathlib import Path
sys.path[:0] = ["rl_env/train", "rl_env/sandbox", "rl_env/validation"]
import runner


class DeferredRunner:
    def __init__(self, *a, **k):
        pass

    def score_many(self, jobs):
        return [dict(valid=False, reward=0.0, blocks=None, error_message="deferred", run=None) for _ in jobs]


runner.SandboxRunner = DeferredRunner
sys.argv = ["rl_env/train/sample.py"] + sys.argv[1:]
runpy.run_path("rl_env/train/sample.py", run_name="__main__")
