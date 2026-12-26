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
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--stride", type=int, default=None,
        help="commands executed per predicted chunk before replanning "
             "(default: checkpoint eval_stride, else horizon)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--perturb", action="store_true")
    args = parser.parse_args()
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
    )
    print(" ".join(f"{name}={value:.4f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
