"""Run one seeded evaluation episode and write the result as JSON.

Companion to evaluate.py for building success-rate statistics over a
distribution of orders. Seeds both the environment and the policy's action
sampling, so stochastic episodes are exactly reproducible.

Usage:
    python scripts/evaluate_distribution.py --counter R G B --seed S --out FILE
"""

import argparse
import json
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.utils import set_random_seed

import core  # noqa: F401  (registers Warehouse-v0)
from exp.logging_wrapper import WarehouseLoggingWrapper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counter", type=int, nargs=3, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-steps", type=int, default=600000)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--pos-tol", type=float, default=None)
    parser.add_argument("--model", default="models/warehouse-policy.zip")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    lf_kwargs = {"position_waypoint_tol": args.pos_tol} if args.pos_tol else {}
    env = WarehouseLoggingWrapper(
        gym.make(
            "Warehouse-v0",
            ground_env_kwargs={"control_type": "ee", "render_mode": "rgb_array"},
            crm_kwargs={"c_0": tuple(args.counter)},
            lf_kwargs=lf_kwargs,
            crossproduct_kwargs={
                "max_steps": args.max_steps,
                "memory_scale": 100000.0,
            },
        )
    )
    model = SAC.load(args.model, device="cpu")
    # Must come after SAC.load: load() restores the checkpoint's saved seed
    # into the global RNGs, which would make every episode identical.
    set_random_seed(args.seed)

    obs, info = env.reset(seed=args.seed)
    total_reward, steps = 0.0, 0
    prev_c = tuple(env.c)
    pack_steps = []  # step index at which each product was packed
    start = time.time()

    while True:
        action, _ = model.predict(
            obs.astype(np.float32), deterministic=args.deterministic
        )
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        c = tuple(env.c)
        if c != prev_c:
            pack_steps.append(steps)
            prev_c = c
        if terminated or truncated:
            break

    result = {
        "counter": args.counter,
        "seed": args.seed,
        "deterministic": args.deterministic,
        "pos_tol": args.pos_tol,
        "solved": bool(terminated),
        "steps": steps,
        "return": round(total_reward, 1),
        "products_packed": len(pack_steps),
        "products_total": sum(args.counter),
        "wall_seconds": round(time.time() - start, 1),
        "pack_steps": pack_steps,
    }
    with open(args.out, "w") as f:
        json.dump(result, f)
    env.close()


if __name__ == "__main__":
    main()
