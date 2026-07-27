# warehouse-environment

PyBullet warehouse order-packing environment paired with a context-sensitive
Counting Reward Machine (CRM), together with the pretrained policy and demo
from the paper *Counting Reward Machines: A Turing-Complete Framework for
Reward Specification in Non-Markovian Reinforcement Learning*.

A 7-DoF Franka Emika Panda packs customer orders $R^nG^nB^n$ ($n$ of each of
three products). The CRM's counters carry the task state, so a policy trained
only on the $n=3$ order generalises zero-shot to unseen order sizes — the
demo below packs the 30-product order $R^{10}G^{10}B^{10}$.

A video of a solved $R^{10}G^{10}B^{10}$ episode is included in
[`media/`](media/).

## Demo (one command)

The trained checkpoint is public:
[TristanBester/Warehouse-Order-Packer](https://huggingface.co/TristanBester/Warehouse-Order-Packer)
(single file `warehouse-policy.zip`, an SB3 SAC save; ~3.5 MB). The demo
script downloads it automatically into `models/` — no Hugging Face account or
extra dependency required.

```bash
# 1. Set up the environment (Python 3.10, uv-managed venv)
uv sync

# 2. Watch the policy pack R^10 G^10 B^10 in the PyBullet GUI
.venv/bin/python scripts/demo.py
```

The GUI opens the full warehouse scene (feed conveyors, shipping tray) and
plays at 4x real time by default (`--speed` to change, `--n` for other order
sizes).

## Reproduce a paper episode

Every evaluation episode reported in the paper is bit-reproducible from its
seed. `--headless` runs one seeded episode and prints a summary:

```bash
# Quick smoke test: R^2 G^2 B^2 (6 products), ~10 s
.venv/bin/python scripts/demo.py --headless --n 2

# The n=100 stress order (300 products); ~10-25 min on commodity hardware
.venv/bin/python scripts/demo.py --headless --n 100
```

`scripts/demo.py --headless` is a thin wrapper around
`scripts/evaluate_distribution.py`, the exact script behind every reported
episode — plug in the `n` and seed of any reported result to regenerate that
episode. `scripts/evaluate.py` is the interactive variant (rendering, camera,
scene, and tolerance options).

## Training

`src/exp/train/` contains the Soft Actor-Critic (SAC) and Counterfactual SAC
(C-SAC) training entrypoints with Weights & Biases integration.
