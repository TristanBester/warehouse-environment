"""Render paper-quality snapshots and a video of an episode in the fancy scene.

Runs one seeded stochastic episode (protocol identical to
evaluate_distribution.py) in the fancy warehouse scene and captures:
  - six labelled snapshot frames (descend, place red, place green, grasp
    blue, place blue, order complete) composed into a grid PNG
  - optionally an MP4 of the full episode at a real-time multiple

Packed cubes respawn at the head of their feed row a short delay after
being deposited (the arm is already en route back), and the shipping tray
teleports to the next colour's release station when a colour completes.
Both are pure visualisation: they never step the simulation, and all
labelling events are functions of the end-effector state alone.

Usage:
    python scripts/render_snapshots.py --counter 10 10 10 --seed 0 --video
"""

import argparse
import subprocess
from contextlib import contextmanager
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import SAC
from stable_baselines3.common.utils import set_random_seed

import core  # noqa: F401  (registers Warehouse-v0)

RESPAWN_DELAY_STEPS = 150

PANEL_LABELS = [
    "(a) descend towards red product",
    "(b) place red product",
    "(c) place green product",
    "(d) grasp blue product",
    "(e) place blue product",
    "(f) order complete",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counter", type=int, nargs=3, default=[10, 10, 10])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=60000)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--model", default="models/warehouse-policy.zip")
    parser.add_argument("--out-dir", default="results/media")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1440)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video-width", type=int, default=1280)
    parser.add_argument("--video-height", type=int, default=960)
    parser.add_argument("--video-speed", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--render-yaw", type=float, default=135)
    parser.add_argument("--render-pitch", type=float, default=-30)
    parser.add_argument("--render-distance", type=float, default=1.4)
    parser.add_argument(
        "--honest",
        action="store_true",
        help=(
            "no cube resets (orders up to n=3 only): feed rows physically "
            "advance as products are packed, packed cubes accumulate in the "
            "tray, and the tray slides between release stations carrying them"
        ),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_tag = "x".join(str(c) for c in args.counter)

    env = gym.make(
        "Warehouse-v0",
        ground_env_kwargs={
            "control_type": "ee",
            "render_mode": "rgb_array",
            "scene": "fancy",
            "scene_cycle": not args.honest,
            "render_width": args.width,
            "render_height": args.height,
            "render_yaw": args.render_yaw,
            "render_pitch": args.render_pitch,
            "render_distance": args.render_distance,
        },
        crm_kwargs={"c_0": tuple(args.counter)},
        crossproduct_kwargs={
            "max_steps": args.max_steps,
            "memory_scale": 100000.0,
        },
    )
    ground = env.unwrapped.ground_env
    scene = ground.unwrapped.task.scene_manager
    model = SAC.load(args.model, device="cpu")
    # Must come after SAC.load: load() restores the checkpoint's saved seed.
    set_random_seed(args.seed)

    obs, _ = env.reset(seed=args.seed)

    dt = ground.unwrapped.sim.dt
    stride = max(1, round(args.video_speed / (args.fps * dt)))

    ffmpeg = None
    if args.video:
        video_path = out_dir / f"warehouse_fancy_n{n_tag}_{args.video_speed:g}x.mp4"
        ffmpeg = subprocess.Popen(
            [
                "ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
                "-i", "-", "-an",
                "-vf", f"scale={args.video_width}:{args.video_height}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                str(video_path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    if args.honest and max(args.counter) > 3:
        raise SystemExit("--honest supports orders up to n=3 (three-cube feed rows)")

    snapshots: dict[str, np.ndarray] = {}
    pending: list[tuple[int, str]] = []  # (due_step, action) visual queue
    prev_c = tuple(env.c)
    prev_u = env.u
    steps = 0
    blue_u_advances = 0

    # Render directly through the physics client so the segmentation mask
    # can black out the void behind the finite ground plane, matching the
    # paper's OpenGL-rendered figures. The stable DIRECT-mode software
    # renderer is used; the hardware renderer's GUI thread is unreliable
    # for long frame sequences on macOS.
    sim = ground.unwrapped.sim
    view_matrix = sim.physics_client.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=np.zeros(3),
        distance=args.render_distance,
        yaw=args.render_yaw,
        pitch=args.render_pitch,
        roll=0,
        upAxisIndex=2,
    )
    proj_matrix = sim.physics_client.computeProjectionMatrixFOV(
        fov=60, aspect=float(args.width) / args.height, nearVal=0.1, farVal=100.0
    )

    def frame() -> np.ndarray:
        _, _, rgba, _, seg = sim.physics_client.getCameraImage(
            width=args.width,
            height=args.height,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            shadow=True,
            renderer=pybullet.ER_TINY_RENDERER,
        )
        rgb = np.array(rgba, dtype=np.uint8).reshape(
            (args.height, args.width, 4)
        )[..., :3]
        mask = np.array(seg).reshape((args.height, args.width))
        rgb[mask < 0] = 0
        return np.ascontiguousarray(rgb)

    # The legacy scene animations (feed-row advance, tray translation) run
    # their own simulation steps; wrap sim.step during an animation so the
    # video shows that motion instead of skipping over it.
    anim_substeps = 0

    @contextmanager
    def capture_animation():
        if ffmpeg is None:
            yield
            return
        original_step = sim.step

        def stepping() -> None:
            nonlocal anim_substeps
            original_step()
            anim_substeps += 1
            if anim_substeps % stride == 0:
                ffmpeg.stdin.write(frame().tobytes())

        sim.step = stepping
        try:
            yield
        finally:
            sim.step = original_step

    while True:
        action, _ = model.predict(
            obs.astype(np.float32), deterministic=args.deterministic
        )
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        c = tuple(env.c)

        # --- snapshot triggers -------------------------------------------
        if "descend" not in snapshots and env.u != prev_u and steps > 1:
            # first machine-state advance: arm has descended to the red cube
            snapshots["descend"] = frame()
        for i, key in enumerate(("place_red", "place_green", "place_blue")):
            if key not in snapshots and c[i] < prev_c[i]:
                snapshots[key] = frame()
        if (
            "grasp_blue" not in snapshots
            and c == (0, 0, args.counter[2])
            and env.u != prev_u
        ):
            # third machine-state advance of the first blue pack cycle:
            # the gripper has just closed on the cube (approach, align, grasp)
            blue_u_advances += 1
            if blue_u_advances == 3:
                snapshots["grasp_blue"] = frame()

        # --- visual bookkeeping ------------------------------------------
        for i, colour in enumerate(("red", "green", "blue")):
            if c[i] < prev_c[i]:
                pending.append((steps + RESPAWN_DELAY_STEPS, f"respawn_{colour}"))
                if c[i] == 0:
                    dest = {"red": "green", "green": "blue", "blue": "end"}[colour]
                    pending.append((steps + RESPAWN_DELAY_STEPS, f"tray_{dest}"))
        still_pending = []
        for due, what in pending:
            if steps >= due:
                kind, _, target = what.partition("_")
                if kind == "respawn":
                    with capture_animation():
                        getattr(scene, f"animate_{target}_block")()
                else:
                    with capture_animation():
                        if args.honest:
                            if target != "red":  # tray starts at red
                                scene.translate_tray(target)
                        else:
                            scene.move_tray(target)
            else:
                still_pending.append((due, what))
        pending = still_pending

        if ffmpeg is not None and steps % stride == 0:
            ffmpeg.stdin.write(np.ascontiguousarray(frame()).tobytes())

        prev_c = c
        prev_u = env.u
        if terminated or truncated:
            snapshots["complete"] = frame()
            break

    solved = bool(terminated)
    print(f"episode: solved={solved} steps={steps} packed="
          f"{sum(args.counter) - sum(env.c)}/{sum(args.counter)}")

    if ffmpeg is not None:
        ffmpeg.stdin.close()
        ffmpeg.wait()
        print(f"video written: {video_path}")

    # --- compose the labelled grid ---------------------------------------
    order = ["descend", "place_red", "place_green",
             "grasp_blue", "place_blue", "complete"]
    missing = [k for k in order if k not in snapshots]
    if missing:
        print(f"WARNING: missing snapshots: {missing}")

    panels = [snapshots[k] for k in order if k in snapshots]
    label_h = 90
    pad = 12
    pw, ph = args.width, args.height + label_h
    grid = Image.new("RGB", (3 * pw + 4 * pad, 2 * ph + 3 * pad), "white")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 52)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(grid)
    for idx, (panel, label) in enumerate(zip(panels, PANEL_LABELS)):
        row, col = divmod(idx, 3)
        x = pad + col * (pw + pad)
        y = pad + row * (ph + pad)
        grid.paste(Image.fromarray(panel), (x, y))
        text_w = draw.textlength(label, font=font)
        draw.text(
            (x + (pw - text_w) / 2, y + args.height + 18),
            label, fill="black", font=font,
        )
    grid_path = out_dir / f"snapshot_grid_fancy_n{n_tag}.png"
    grid.save(grid_path)
    print(f"snapshot grid written: {grid_path}")

    for k in order:
        if k in snapshots:
            Image.fromarray(snapshots[k]).save(out_dir / f"snapshot_{k}_n{n_tag}.png")

    env.close()


if __name__ == "__main__":
    main()
