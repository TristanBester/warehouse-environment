"""Evaluate the pretrained SAC policy from HuggingFace on Warehouse-v0.

Usage:
    python scripts/evaluate.py [--episodes N] [--max-steps N] [--model PATH]

The checkpoint was trained with an action space of Box(-0.1, 0.1, (4,)),
while the current panda-gym exposes Box(-1, 1, (4,)). The environment clips
end-effector displacement to +/-0.025 and thresholds the gripper on sign, so
the policy's native outputs can be fed to the env directly; we load without
an env to skip stable-baselines3's strict space equality check.
"""

import argparse
import time

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC

import core  # noqa: F401  (registers Warehouse-v0)
from exp.logging_wrapper import WarehouseLoggingWrapper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=15000)
    parser.add_argument(
        "--counter",
        type=int,
        nargs=3,
        default=None,
        metavar=("RED", "GREEN", "BLUE"),
        help="CRM initial counter c_0 (default (3, 3, 3))",
    )
    parser.add_argument(
        "--memory-scale",
        type=float,
        default=100000.0,
        help=(
            "Divisor for the counter-configuration observation. Larger = more "
            "aggressive rescaling, keeping high counts in the policy's trained "
            "range. Training used 100000 with counts <=3."
        ),
    )
    parser.add_argument(
        "--pos-tol",
        type=float,
        default=None,
        help=(
            "Labelling-function waypoint tolerance (position_waypoint_tol). "
            "Larger = the arm registers waypoints more easily. Training default 0.025."
        ),
    )
    parser.add_argument(
        "--no-respawn",
        action="store_true",
        help=(
            "Disable teleporting a cube back to its spawn position when its "
            "counter decrements. Without respawning, dropped cubes accumulate "
            "at the release points and eventually obstruct waypoints on long "
            "orders (n > ~10)."
        ),
    )
    parser.add_argument("--model", default="models/warehouse-policy.zip")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument(
        "--render",
        choices=["rgb_array", "human"],
        default="rgb_array",
        help="'human' opens the PyBullet GUI",
    )
    parser.add_argument(
        "--scene",
        choices=["basic", "fancy"],
        default="basic",
        help=(
            "'fancy' renders the full warehouse scene (conveyors, tray, "
            "feed rows) used for the paper's visualisations; packed cubes "
            "cycle back to the head of their feed row so any order size "
            "can be shown"
        ),
    )
    parser.add_argument("--render-width", type=int, default=720)
    parser.add_argument("--render-height", type=int, default=480)
    parser.add_argument("--render-yaw", type=float, default=135)
    parser.add_argument("--render-pitch", type=float, default=-20)
    parser.add_argument("--render-distance", type=float, default=1.4)
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="real-time multiplier for human rendering (sim runs unpaced otherwise)",
    )
    args = parser.parse_args()

    crm_kwargs = {"c_0": tuple(args.counter)} if args.counter else {}
    lf_kwargs = {"position_waypoint_tol": args.pos_tol} if args.pos_tol else {}
    env = WarehouseLoggingWrapper(
        gym.make(
            "Warehouse-v0",
            ground_env_kwargs={
                "control_type": "ee",
                "render_mode": args.render,
                "scene": args.scene,
                "scene_cycle": args.scene == "fancy",
                "render_width": args.render_width,
                "render_height": args.render_height,
                "render_yaw": args.render_yaw,
                "render_pitch": args.render_pitch,
                "render_distance": args.render_distance,
            },
            crm_kwargs=crm_kwargs,
            lf_kwargs=lf_kwargs,
            crossproduct_kwargs={
                "max_steps": args.max_steps,
                "memory_scale": args.memory_scale,
            },
        )
    )
    model = SAC.load(args.model, device=args.device)

    # Seconds of wall-clock per env step when pacing the GUI to real time.
    step_dt = env.unwrapped.ground_env.unwrapped.sim.dt / args.speed

    scene_manager = env.unwrapped.ground_env.unwrapped.task.scene_manager

    for episode in range(args.episodes):
        obs, info = env.reset(seed=episode)
        total_reward, steps = 0.0, 0
        trace = [(env.u, tuple(env.c))]
        start = time.time()

        while True:
            step_start = time.time()
            action, _ = model.predict(
                obs.astype(np.float32), deterministic=not args.stochastic
            )
            prev_c = tuple(env.c)
            obs, reward, terminated, truncated, info = env.step(action)
            if not args.no_respawn:
                for i, colour in enumerate(("red", "green", "blue")):
                    if env.c[i] < prev_c[i]:
                        getattr(scene_manager, f"animate_{colour}_block")()
            if args.scene == "fancy":
                for i, dest in ((0, "green"), (1, "blue"), (2, "end")):
                    if env.c[i] < prev_c[i] and env.c[i] == 0:
                        scene_manager.move_tray(dest)
            if args.render == "human":
                time.sleep(max(0.0, step_dt - (time.time() - step_start)))
            total_reward += float(reward)
            steps += 1
            if (env.u, tuple(env.c)) != trace[-1]:
                trace.append((env.u, tuple(env.c)))
            if terminated or truncated:
                break

        outcome = "terminated (task solved)" if terminated else "truncated (timeout)"
        completed = {k: v for k, v in info["subtask_info"].items() if v}
        print(
            f"episode {episode}: {outcome} | steps={steps} "
            f"| return={total_reward:.1f} | {time.time() - start:.1f}s"
        )
        print(f"  (u, counters) trace: {trace}")
        print(f"  subtasks completed ({len(completed)}/24): {sorted(completed)}")

    env.close()


if __name__ == "__main__":
    main()
