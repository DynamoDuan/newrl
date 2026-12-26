"""Closed-loop evaluation of a BC checkpoint through its TaskSpec and frozen controller."""

from __future__ import annotations

import argparse
from pathlib import Path

from newrl.algos.bc import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", nargs="*", default=None, help="optional shards for layout check")
    parser.add_argument("--controller", type=Path, default=None)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument(
        "--stride", type=int, default=None,
        help="commands executed per predicted chunk before replanning "
             "(default: checkpoint eval_stride, else horizon)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument(
        "--mp4", type=Path, default=None,
        help="render the batched closed-loop rollout to this MP4",
    )
    parser.add_argument(
        "--mp4-worlds", type=int, default=None,
        help="number of world clips to render sequentially in one MP4 from the "
             "single batched rollout, chosen evenly across --envs "
             "(16 envs + 16 mp4-worlds = one follow camera per spot; "
             "default: combined overview if --envs > 1, else single view)",
    )
    parser.add_argument(
        "--render-workers", type=int, default=1,
        help="parallel render processes for --mp4-worlds replay (default: 1)",
    )
    args = parser.parse_args()
    if args.mp4_worlds is not None and args.mp4 is None:
        parser.error("--mp4-worlds requires --mp4")
    if args.mp4_worlds is not None and not 1 <= args.mp4_worlds <= args.envs:
        parser.error(f"--mp4-worlds must be in [1, --envs={args.envs}]")
    if args.render_workers < 1:
        parser.error("--render-workers must be positive")
    metrics = evaluate_checkpoint(
        args.checkpoint,
        args.data or None,
        controller=args.controller,
        eval_stride=args.stride,
        envs=args.envs,
        seed=args.seed,
        steps=args.steps,
        device=args.device,
        perturb=args.perturb,
        progress_every=args.progress_every,
        mp4=args.mp4,
        mp4_worlds=args.mp4_worlds,
        render_workers=args.render_workers,
    )
    print(" ".join(f"{name}={value:.4f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
