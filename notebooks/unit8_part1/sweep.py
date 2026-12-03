"""Short parallel sweeps for ppo.py (no Hub upload).

    uv run python sweep.py                 # grid sweep: ent-coef x gamma x seed
    uv run python sweep.py --sweep arch    # architecture sweep: hidden size x seed
    uv run python sweep.py --sweep steps   # num-steps {256..2048} x seed, minibatch size fixed at 128
    uv run python sweep.py --sweep long    # 3M steps, annealing, num-steps {256,1024} x 4 seeds
    uv run python sweep.py --sweep timeout # --handle-timeout off/on x seed (gamma 0.99)
    uv run python sweep.py --sweep arch --summary   # only summarise existing runs
"""
import argparse
import glob
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TIMESTEPS = 700_000

BASE = {
    "--env-id": "LunarLander-v2",
    "--total-timesteps": TIMESTEPS,
    "--num-envs": 16,
    "--num-steps": 1024,
    "--num-minibatches": 128,
    "--update-epochs": 4,
    "--learning-rate": "3e-4",
    "--anneal-lr": "False",
    "--gae-lambda": 0.98,
    "--clip-coef": 0.2,
    "--max-grad-norm": 0.5,
}


def grid_configs():
    for ent, gamma, seed in itertools.product([0.0, 0.001, 0.005], [0.999, 0.99], [1, 2]):
        yield dict(name=f"sweep_ent{ent}_g{gamma}_s{seed}",
                   args={"--ent-coef": ent, "--gamma": gamma, "--seed": seed},
                   params=dict(ent=ent, gamma=gamma, seed=seed))


def arch_configs():
    for hidden, seed in itertools.product([64, 128, 256], [1, 2, 3, 4]):
        yield dict(name=f"arch_h{hidden}_s{seed}",
                   args={"--ent-coef": 0.001, "--gamma": 0.99, "--seed": seed, "--hidden-size": hidden},
                   params=dict(hidden=hidden, seed=seed))


def timeout_configs():
    for handle, seed in itertools.product([False, True], [1, 2, 3, 4]):
        yield dict(name=f"timeout_h{int(handle)}_s{seed}",
                   args={"--ent-coef": 0.001, "--gamma": 0.99, "--seed": seed, "--handle-timeout": handle},
                   params=dict(handle_timeout=handle, seed=seed))


def steps_configs():
    # keep the minibatch size fixed at 128 samples: num-minibatches = num-envs * num-steps / 128
    for steps, seed in itertools.product([256, 512, 1024, 2048], [1, 2]):
        yield dict(name=f"steps_n{steps}_s{seed}",
                   args={"--ent-coef": 0.001, "--gamma": 0.99, "--seed": seed,
                         "--num-steps": steps, "--num-minibatches": BASE["--num-envs"] * steps // 128},
                   params=dict(num_steps=steps, seed=seed))


def long_configs():
    # 3M steps with lr annealing: does giving the agent more data make more seeds take off?
    for steps, seed in itertools.product([256, 1024], [1, 2, 3, 4]):
        yield dict(name=f"long_n{steps}_s{seed}",
                   args={"--ent-coef": 0.001, "--gamma": 0.99, "--seed": seed, "--total-timesteps": 3_000_000,
                         "--anneal-lr": "True", "--num-steps": steps,
                         "--num-minibatches": BASE["--num-envs"] * steps // 128},
                   params=dict(num_steps=steps, seed=seed))


SWEEPS = {"grid": grid_configs, "arch": arch_configs, "timeout": timeout_configs, "steps": steps_configs,
          "long": long_configs}


def run(cfg):
    cmd = [sys.executable, "ppo.py", "--no-upload", "--exp-name", cfg["name"]]
    for k, v in {**BASE, **cfg["args"]}.items():
        if v is True:  # boolean flag
            cmd.append(k)
        elif v is not False:
            cmd += [k, str(v)]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    os.makedirs("sweep_logs", exist_ok=True)
    with open(f"sweep_logs/{cfg['name']}.txt", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    print("finished", cfg["name"], flush=True)


def summary(cfgs):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    rows = []
    for cfg in cfgs:
        dirs = sorted(glob.glob(f"runs/LunarLander-v2__{cfg['name']}__*"), key=os.path.getmtime)
        if not dirs:
            continue
        ea = EventAccumulator(dirs[-1], size_guidance={"scalars": 0})
        ea.Reload()
        try:
            r, n, e = (ea.Scalars(t) for t in ("charts/episodic_return", "charts/episodic_length", "losses/entropy"))
        except KeyError:
            continue
        s = np.array([x.step for x in r])
        v = np.array([x.value for x in r])
        ln = np.array([x.value for x in n])
        m = s >= s[-1] - 150_000  # last 150k steps
        rows.append((cfg["params"], int(s[-1]), v[m].mean(), (ln[m] >= 1000).mean(), e[-1].value))
    for p, step, ret, to, ent in sorted(rows, key=lambda x: (x[3], -x[2])):
        print(" ".join(f"{k}={v}" for k, v in p.items()), f"| step={step} ret={ret:.1f} timeout={to:.2f} entropy={ent:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=list(SWEEPS), default="grid")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    a = ap.parse_args()
    cfgs = list(SWEEPS[a.sweep]())
    if not a.summary:
        print(f"{len(cfgs)} runs, {a.workers} in parallel")
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(run, cfgs))
    summary(cfgs)
