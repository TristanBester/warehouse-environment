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
