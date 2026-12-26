"""Train a state-based behavioral-cloning policy from recorded trajectory shards.

The feature layout travels with each shard.  ``--inputs`` selects the input
blocks (and their consecutive control-frame histories) fed to the MLP; the
policy predicts the next ``--horizon`` Spot command vectors. Training uses
every valid control step as a decision time, while closed-loop evaluation
executes ``--eval-stride`` commands (default: the full horizon) from each
prediction through the frozen controller before replanning.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from newrl.algos.bc import (
    BCConfig,
    evaluate_checkpoint,
    parse_inputs,
    parse_widths,
    train_bc,
)
from newrl.tasks.spot import make_task, task_names

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO_ROOT / "newrl-mpc/recordings/chair_fsm/seed0/trajectories.pt"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "outputs/bc/chair"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", nargs="+", default=None,
        help=f"trajectory shard paths, directories or globs (default: {DEFAULT_DATA})",
    )
    parser.add_argument("--task", choices=task_names(), default="chair")
    parser.add_argument(
        "--inputs", type=str, default=None,
        help="comma-separated block or block:HISTORY entries "
             "(default: every task block with history 1)",
    )
    parser.add_argument(
        "--horizon", type=int, default=25,
        help="future control steps predicted per decision",
    )
    parser.add_argument(
        "--eval-stride", type=int, default=None,
        help="commands executed per predicted chunk before replanning "
             "(default: --horizon)",
    )
    parser.add_argument(
        "--widths", type=str, default="512,512,256",
        help="comma-separated hidden widths",
    )
    parser.add_argument(
        "--residual", action="store_true",
        help="use width-preserving residual blocks in the MLP",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT,
        help=f"checkpoint directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--updates", type=int, default=6000,
        help="total update target, counting updates already done in --resume",
    )
    parser.add_argument(
        "--resume", type=Path, default=None,
        help="continue training from this checkpoint up to --updates",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--controller", type=Path, default=None,
        help="frozen SpotArmLoco checkpoint override",
    )
    parser.add_argument(
        "--eval-only", type=Path, default=None,
        help="skip training and evaluate this checkpoint in closed loop",
    )
    parser.add_argument(
        "--eval-every", type=int, default=500,
        help="closed-loop evaluation interval in updates; 0 disables it",
    )
    parser.add_argument("--eval-envs", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, default=2000)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--eval-perturb", action="store_true")
    parser.add_argument(
        "--eval-progress-every", type=int, default=200,
        help="print closed-loop evaluation progress every N steps; 0 disables it",
    )
    args = parser.parse_args()

    if args.eval_only is not None:
        metrics = evaluate_checkpoint(
            args.eval_only,
            args.data or None,
            controller=args.controller,
            eval_stride=args.eval_stride,
            envs=args.eval_envs,
            seed=args.eval_seed,
            steps=args.eval_steps,
            device=args.device,
            perturb=args.eval_perturb,
            progress_every=args.eval_progress_every,
        )
        print(" ".join(f"{name}={value:.4f}" for name, value in metrics.items()))
        return

    if not DEFAULT_DATA.is_file() and not args.data:
        parser.error(f"default trajectory shard not found: {DEFAULT_DATA}; pass --data")
    data = args.data or [str(DEFAULT_DATA)]
    cfg = BCConfig(
        task=make_task(args.task),
        inputs=parse_inputs(args.inputs),
        horizon=args.horizon,
        widths=parse_widths(args.widths),
        residual=args.residual,
    )
    train_bc(
        cfg,
        data,
        args.out,
        updates=args.updates,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        log_every=args.log_every,
        val_fraction=args.val_fraction,
        seed=args.seed,
        device=args.device,
        controller=args.controller,
        eval_every=args.eval_every,
        eval_stride=args.eval_stride,
        eval_envs=args.eval_envs,
        eval_steps=args.eval_steps,
        eval_seed=args.eval_seed,
        eval_perturb=args.eval_perturb,
        eval_progress_every=args.eval_progress_every,
        resume=args.resume,
    )
    print(f"checkpoints written to {args.out}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(130)
