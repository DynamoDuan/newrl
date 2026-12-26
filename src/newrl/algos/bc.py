"""State-based behavioral cloning over named observation blocks and Spot commands.

The trainer is task-agnostic: a task config supplies the named feature blocks,
its layout travels with the demonstration shards, and the command vector is
the 12-dimensional downstream Spot command. Input blocks and their individual
history lengths are explicit in :class:`BCConfig`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, override

import torch
from tensordict import TensorDict
from torch import nn

from newrl.tasks.spot import BlockLayout, TaskSpec

# Default input blocks. Each entry is (block name, number of decision frames);
# the CLI --inputs string overrides this and is stored in the checkpoint.
DEFAULT_INPUTS: tuple[tuple[str, int], ...] = (
    ("state", 1),
    ("prev_command", 1),
    ("pose", 1),
    ("twist", 1),
    ("gripper", 1),
    ("goal", 1),
    ("nearest_points", 1),
    ("touch", 1),
)


@dataclass(frozen=True)
class BCConfig:
    """Single-task training configuration shared by training and rollout eval."""

    task: TaskSpec
    inputs: tuple[tuple[str, int], ...] = DEFAULT_INPUTS
    horizon: int = 25
    widths: tuple[int, ...] = (512, 512, 256)
    residual: bool = False

    def __post_init__(self) -> None:
        if not self.inputs:
            raise ValueError("At least one input block is required")
        names = [name for name, _ in self.inputs]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate input block names: {names}")
        if any(not isinstance(h, int) or h < 1 for _, h in self.inputs):
            raise ValueError("Every input block history must be a positive integer")
        if self.horizon < 1:
            raise ValueError("horizon must be positive")
        if not self.widths or any(width < 1 for width in self.widths):
            raise ValueError("widths must contain positive integers")


def parse_inputs(text: str | None) -> tuple[tuple[str, int], ...]:
    """Parse ``name`` / ``name:N`` entries from the command line."""
    if text is None:
        return DEFAULT_INPUTS
    entries: list[tuple[str, int]] = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            raise ValueError("Empty --inputs entry")
        if item.count(":") > 1:
            raise ValueError(f"Invalid --inputs entry {raw!r}; expected name or name:N")
        if "@" in item:
            raise ValueError(f"Invalid --inputs entry {raw!r}; explicit offsets are not supported")
        if ":" in item:
            name, count = item.split(":", 1)
            name = name.strip()
            try:
                history = int(count)
            except ValueError as error:
                raise ValueError(f"Invalid history in --inputs entry {raw!r}") from error
        else:
            name, history = item, 1
        if not name or history < 1:
            raise ValueError(f"Invalid --inputs entry {raw!r}")
        entries.append((name, history))
    if len({name for name, _ in entries}) != len(entries):
        raise ValueError(f"Duplicate block in --inputs: {text!r}")
    return tuple(entries)


def parse_widths(text: str) -> tuple[int, ...]:
    try:
        widths = tuple(int(part.strip()) for part in text.split(","))
    except ValueError as error:
        raise ValueError(f"Invalid --widths {text!r}") from error
    if not widths or any(width < 1 for width in widths):
        raise ValueError("--widths must be a comma-separated list of positive integers")
    return widths


def layout_widths(layout: BlockLayout) -> dict[str, int]:
    return {name: width for name, _, width in layout}


def input_width(inputs: Sequence[tuple[str, int]], widths: dict[str, int]) -> int:
    total = 0
    for name, history in inputs:
        if name not in widths:
            raise KeyError(f"Input block {name!r} is missing from data layout {tuple(widths)}")
        total += widths[name] * history
    return total


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.branch = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width),
            nn.Mish(),
            nn.Linear(width, width),
        )

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch(x)


class MLP(nn.Module):
    """Plain MLP with optional width-preserving residual blocks.

    ``widths`` is the tuple of hidden widths in order. With ``residual=True``,
    consecutive equal widths are residual blocks; changes in width use a linear
    transition followed by Mish. The final linear layer maps to ``output_dim``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        widths: Sequence[int] = (512, 512, 256),
        residual: bool = False,
    ):
        super().__init__()
        if input_dim < 1 or output_dim < 1:
            raise ValueError("input_dim and output_dim must be positive")
        widths = tuple(widths)
        if not widths or any(width < 1 for width in widths):
            raise ValueError("widths must be a non-empty tuple of positive integers")
        layers: list[nn.Module] = [nn.Linear(input_dim, widths[0]), nn.Mish()]
        previous = widths[0]
        if residual:
            for width in widths[1:]:
                if width == previous:
                    layers.append(ResidualBlock(width))
                else:
                    layers.append(nn.Sequential(
                        nn.LayerNorm(previous), nn.Linear(previous, width), nn.Mish(),
                    ))
                previous = width
            layers.append(nn.LayerNorm(previous))
        else:
            for width in widths[1:]:
                layers.append(nn.Linear(previous, width))
                layers.append(nn.Mish())
                previous = width
        layers.append(nn.Linear(previous, output_dim))
        self.net = nn.Sequential(*layers)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BCPolicy(nn.Module):
    """Normalization wrapper around the MLP policy."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        horizon: int = 25,
        widths: Sequence[int] = (512, 512, 256),
        residual: bool = False,
    ):
        super().__init__()
        if action_dim < 1 or horizon < 1:
            raise ValueError("action_dim and horizon must be positive")
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.widths = tuple(widths)
        self.residual = residual
        self.register_buffer("center", torch.zeros(input_dim))
        self.register_buffer("scale", torch.ones(input_dim))
        self.net = MLP(input_dim, horizon * action_dim, widths, residual=residual)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = ((x - self.center) / self.scale).clamp(-5.0, 5.0)
        return self.net(state).unflatten(-1, (self.horizon, self.action_dim))


@dataclass(frozen=True)
class TrajectoryData:
    """Per-control-step demonstration data loaded from one or more shards."""

    layout: BlockLayout
    observation: torch.Tensor
    action: torch.Tensor
    valid: torch.Tensor
    length: torch.Tensor
    task: str
    joint_names: tuple[str, ...]
    action_fields: tuple[str, ...]
    control_dt: float

    @property
    def num_trajectories(self) -> int:
        return int(self.length.numel())

    @property
    def action_dim(self) -> int:
        return int(self.action.shape[-1])

    @property
    def widths(self) -> dict[str, int]:
        return layout_widths(self.layout)


def _expand_paths(patterns: Sequence[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for raw in patterns:
        text = str(raw)
        path = Path(text)
        if any(char in text for char in "*?["):
            matches = sorted(path.parent.glob(path.name))
            if not matches:
                raise FileNotFoundError(f"No data shards match {text!r}")
            paths.extend(matches)
        elif path.is_dir():
            matches = sorted(path.rglob("*.pt"))
            if not matches:
                raise FileNotFoundError(f"No .pt shards under {path}")
            paths.extend(matches)
        else:
            if not path.is_file():
                raise FileNotFoundError(f"Data shard not found: {path}")
            paths.append(path)
    return list(dict.fromkeys(path.resolve() for path in paths))


def _load_shard(path: Path) -> dict[str, Any]:
    shard = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(shard, dict):
        raise ValueError(f"{path}: expected a dict shard")
    required = ("layout", "observation", "action", "valid")
    missing = [name for name in required if name not in shard]
    if missing:
        raise ValueError(
            f"{path}: missing {missing}; this is not a per-control-step BC shard "
            "(re-record with the updated FSM recorder)"
        )
    if "task" not in shard:
        raise ValueError(f"{path}: missing task metadata")
    return shard


def _layout_tuple(value: Any, path: Path) -> BlockLayout:
    try:
        layout = tuple((str(name), int(start), int(width)) for name, start, width in value)
    except Exception as error:
        raise ValueError(f"{path}: malformed layout") from error
    if not layout:
        raise ValueError(f"{path}: empty layout")
    expected = 0
    names: set[str] = set()
    for name, start, width in layout:
        if start != expected or width < 1 or name in names:
            raise ValueError(f"{path}: invalid layout {layout}")
        names.add(name)
        expected += width
    return layout


def load_data(patterns: Sequence[str | Path], *, expected_task: str | None = None) -> TrajectoryData:
    """Load and concatenate per-step shards, honoring their valid masks."""
    paths = _expand_paths(patterns)
    shards = [(_load_shard(path), path) for path in paths]
    first, first_path = shards[0]
    layout = _layout_tuple(first["layout"], first_path)
    width = layout[-1][1] + layout[-1][2]
    task = str(first["task"])
    joint_names = tuple(str(name) for name in first.get("joint_names", ()))
    action_fields = tuple(str(name) for name in first.get("action_fields", ()))
    control_dt = float(first.get("control_dt", 0.0))
    action_dim = int(first["action"].shape[-1])
    if action_dim < 1:
        raise ValueError(f"{first_path}: empty action")

    observations: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    valids: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    for shard, path in shards:
        this_layout = _layout_tuple(shard["layout"], path)
        if this_layout != layout:
            raise ValueError(f"{path}: layout differs from {first_path}")
        if str(shard["task"]) != task:
            raise ValueError(f"{path}: task {shard['task']!r} differs from {first_path} task {task!r}")
        if tuple(str(name) for name in shard.get("joint_names", ())) != joint_names:
            raise ValueError(f"{path}: joint_names differ from {first_path}")
        if tuple(str(name) for name in shard.get("action_fields", ())) != action_fields:
            raise ValueError(f"{path}: action_fields differ from {first_path}")
        if float(shard.get("control_dt", 0.0)) != control_dt:
            raise ValueError(f"{path}: control_dt differs from {first_path}")
        obs = shard["observation"].float()
        act = shard["action"].float()
        valid = shard["valid"].bool()
        if obs.ndim != 3 or obs.shape[-1] != width:
            raise ValueError(f"{path}: observation shape {tuple(obs.shape)} does not match layout width {width}")
        if act.ndim != 3 or act.shape[:2] != obs.shape[:2] or act.shape[-1] != action_dim:
            raise ValueError(f"{path}: action shape {tuple(act.shape)} is inconsistent with observation {tuple(obs.shape)}")
        if valid.shape != obs.shape[:2]:
            raise ValueError(f"{path}: valid shape {tuple(valid.shape)} is inconsistent with observation {tuple(obs.shape[:2])}")
        if obs.shape[0] < 1:
            raise ValueError(f"{path}: shard has no trajectories")
        observations.append(obs)
        actions.append(act)
        valids.append(valid)
        lengths.append(valid.sum(-1).long())

    max_time = max(obs.shape[1] for obs in observations)
    padded_obs, padded_act, padded_valid = [], [], []
    for obs, act, valid in zip(observations, actions, valids, strict=True):
        pad = max_time - obs.shape[1]
        if pad:
            obs = torch.cat((obs, obs.new_zeros((obs.shape[0], pad, obs.shape[2]))), 1)
            act = torch.cat((act, act.new_zeros((act.shape[0], pad, act.shape[2]))), 1)
            valid = torch.cat((valid, valid.new_zeros((valid.shape[0], pad))), 1)
        padded_obs.append(obs)
        padded_act.append(act)
        padded_valid.append(valid)

    observation = torch.cat(padded_obs, 0)
    action = torch.cat(padded_act, 0)
    valid = torch.cat(padded_valid, 0)
    length = torch.cat(lengths, 0)
    if expected_task is not None and task != expected_task:
        raise ValueError(f"Data task {task!r} does not match requested task {expected_task!r}")
    return TrajectoryData(
        layout=layout,
        observation=observation,
        action=action,
        valid=valid,
        length=length,
        task=task,
        joint_names=joint_names,
        action_fields=action_fields,
        control_dt=control_dt,
    )


class CandidateSet:
    """Decision times available for training/validation."""

    def __init__(self, data: TrajectoryData, trajectory_ids: torch.Tensor):
        self.data = data
        self.trajectory_ids = trajectory_ids
        ts = []
        trajs = []
        for traj in trajectory_ids.tolist():
            end = int(data.length[traj])
            if end < 1:
                continue
            steps = torch.arange(0, end, dtype=torch.long)
            selected = steps[data.valid[traj, steps]]
            if selected.numel():
                ts.append(selected)
                trajs.append(torch.full_like(selected, traj))
        if not ts:
            raise ValueError("No valid decision times in the split")
        self.t = torch.cat(ts, 0)
        self.traj = torch.cat(trajs, 0)
        self.length = data.length[self.traj]

    def __len__(self) -> int:
        return int(self.t.numel())

    def subset(self, indices: torch.Tensor) -> "CandidateSet":
        new = object.__new__(CandidateSet)
        new.data = self.data
        new.trajectory_ids = self.trajectory_ids
        new.t = self.t[indices]
        new.traj = self.traj[indices]
        new.length = self.length[indices]
        return new


def _block_slices(layout: BlockLayout) -> dict[str, slice]:
    return {name: slice(start, start + width) for name, start, width in layout}


def build_inputs(
    candidates: CandidateSet,
    indices: torch.Tensor,
    inputs: Sequence[tuple[str, int]],
) -> torch.Tensor:
    """Stack each configured block's recent consecutive control frames."""
    data = candidates.data
    ts = candidates.t[indices]
    traj = candidates.traj[indices]
    slices = _block_slices(data.layout)
    parts: list[torch.Tensor] = []
    for name, count in inputs:
        if name not in slices:
            raise KeyError(f"Input block {name!r} is missing from data layout {tuple(slices)}")
        block_slice = slices[name]
        frames = []
        for k in range(count):
            lookback = (ts - k).clamp_min(0)
            frames.append(data.observation[traj, lookback][:, block_slice])
        parts.append(torch.cat(frames, -1))
    return torch.cat(parts, -1)


def build_batch(
    candidates: CandidateSet,
    indices: torch.Tensor,
    inputs: Sequence[tuple[str, int]],
    *,
    horizon: int,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (x, target, valid-mask) for selected candidate decision times.

    History offsets are previous consecutive control steps. Targets are the
    next ``horizon`` consecutive control steps. Positions beyond a trajectory's
    end or outside its valid mask are zeroed and excluded from the loss mask.
    """
    data = candidates.data
    ts = candidates.t[indices]
    traj = candidates.traj[indices]
    lengths = candidates.length[indices]
    x = build_inputs(candidates, indices, inputs)

    step = torch.arange(horizon, dtype=torch.long)[None, :]
    time = ts[:, None] + step
    in_bounds = time < lengths[:, None]
    clamped = time.clamp_max((lengths - 1)[:, None].clamp_min(0))
    targets = data.action[traj[:, None], clamped]
    action_valid = data.valid[traj[:, None], clamped] & in_bounds
    targets = targets * action_valid[..., None]
    if device is not None:
        x = x.to(device)
        targets = targets.to(device)
        action_valid = action_valid.to(device)
    return x, targets, action_valid


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid (timestep, action) values."""
    if valid.sum() == 0:
        return prediction.new_tensor(0.0)
    return ((prediction - target).square().mean(-1) * valid).sum() / valid.sum()


def compute_normalization(
    candidates: CandidateSet,
    inputs: Sequence[tuple[str, int]],
    *,
    horizon: int,
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming mean/std of the constructed policy input."""
    total = None
    total_sq = None
    count = 0
    for start in range(0, len(candidates), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(candidates)))
        x = build_inputs(candidates, indices, inputs).float()
        batch_sum = x.sum(0)
        batch_sq = x.square().sum(0)
        total = batch_sum if total is None else total + batch_sum
        total_sq = batch_sq if total_sq is None else total_sq + batch_sq
        count += len(x)
    assert total is not None and total_sq is not None
    mean = total / count
    variance = (total_sq / count - mean.square()).clamp_min(0.0)
    std = variance.sqrt().clamp_min(0.05)
    return mean, std


@torch.no_grad()
def evaluate_loss(
    policy: nn.Module,
    candidates: CandidateSet,
    inputs: Sequence[tuple[str, int]],
    *,
    horizon: int,
    device: torch.device | str,
    batch_size: int = 1024,
) -> float:
    training = policy.training
    policy.eval()
    total_sq = 0.0
    total_count = 0
    for start in range(0, len(candidates), batch_size):
        indices = torch.arange(start, min(start + batch_size, len(candidates)))
        x, y, valid = build_batch(
            candidates, indices, inputs, horizon=horizon, device=device,
        )
        pred = policy(x)
        if valid.sum() == 0:
            continue
        sq = (pred - y).square().mean(-1)
        total_sq += float((sq * valid).sum().cpu())
        total_count += int(valid.sum().cpu())
    if training:
        policy.train()
    return total_sq / max(total_count, 1)


def _write_command(row: TensorDict, command: torch.Tensor, env: Any) -> TensorDict:
    """Write a 12-dimensional Spot command into a controller input row."""
    offsets: dict[str, slice] = {}
    column = 0
    for name, term in env.mdp.observations["command"].terms:
        width = int(torch.Size(term.shape).numel())
        offsets[name] = slice(column, column + width)
        column += width
    fields = tuple(env.mdp.command_fields)
    if set(fields) != set(offsets):
        raise ValueError("Command observation fields do not match MDP command fields")
    values: dict[str, torch.Tensor] = {}
    position = 0
    for name in fields:
        width = offsets[name].stop - offsets[name].start
        values[name] = command[:, position:position + width]
        position += width
    if position != command.shape[-1]:
        raise ValueError(f"Expected a {position}-dim command, got {command.shape[-1]}")
    observation_command = row["observation", "command"]
    device = observation_command.device
    for name, span in offsets.items():
        observation_command[:, span] = values[name].to(device)
    row["command"] = TensorDict(
        {name: value.to(device) for name, value in values.items()},
        batch_size=row.batch_size,
        device=device,
    )
    return row


def build_inputs_from_history(
    history: dict[str, list[torch.Tensor]],
    inputs: Sequence[tuple[str, int]],
) -> torch.Tensor:
    """Stack current + previous decision frames for each configured block."""
    parts = []
    for name, count in inputs:
        if name not in history or len(history[name]) < count:
            raise KeyError(f"Missing {count} history frames for block {name!r}")
        parts.append(torch.cat(history[name][:count], -1))
    return torch.cat(parts, -1)


def _frame_all_worlds(viewer: Any, *, width: int = 960, height: int = 540) -> None:
    """Point a fixed headless camera at every world in the viewport grid."""
    import math

    import numpy as np
    import warp as wp

    offsets = wp.to_torch(viewer.world_offsets).cpu().numpy()
    low = offsets[:, :2].min(0) - 2.0
    high = offsets[:, :2].max(0) + 2.0
    center = np.array([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, 0.5])
    yaw, pitch = 90.0, -20.0
    yaw_r, pitch_r = math.radians(yaw), math.radians(pitch)
    forward = np.array([
        math.cos(yaw_r) * math.cos(pitch_r),
        math.sin(yaw_r) * math.cos(pitch_r),
        math.sin(pitch_r),
    ])
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    tan_v = math.tan(math.radians(22.5))
    tan_h = tan_v * width / height
    distance = 0.0
    for x in (low[0], high[0]):
        for y in (low[1], high[1]):
            for z in (0.0, 1.6):
                corner = np.array([x, y, z]) - center
                depth = float(corner @ forward)
                distance = max(
                    distance,
                    abs(float(corner @ right)) / tan_h - depth,
                    abs(float(corner @ up)) / tan_v - depth,
                )
    distance *= 0.96
    position = center - forward * distance
    viewer._follow = None
    viewer.set_camera(wp.vec3(*position), pitch=pitch, yaw=yaw)
    viewer.camera.look_at(wp.vec3(*center))


def _replay_snapshot_worlds(
    viewer: Any, env: Any, body_q: torch.Tensor, body_qd: torch.Tensor,
    joint_q: torch.Tensor, joint_qd: torch.Tensor, done_steps: list[int],
    worlds: list[int],
) -> None:
    """Render each world's recorded state sequence with its follow camera."""
    import warp as wp
    from tqdm import tqdm

    robot = env.scene.entities["robot"]
    (local_base,), _ = robot.find_bodies(env.mdp.root_body)
    base_indices = [int(robot.body_indices[w, local_base]) for w in range(len(done_steps))]
    out_body_q = wp.to_torch(env.state.body_q)
    out_body_qd = wp.to_torch(env.state.body_qd)
    out_joint_q = wp.to_torch(env.state.joint_q)
    out_joint_qd = wp.to_torch(env.state.joint_qd)
    offsets = wp.to_torch(viewer.world_offsets).cpu().numpy()
    viewer._follow = None
    dt = float(env.control_dt)
    bar = tqdm(
        total=sum(done_steps[w] + 1 for w in worlds),
        desc=f"render {len(worlds)} worlds",
        unit="frame",
        dynamic_ncols=True,
        leave=False,
    )
    try:
        for world in worlds:
            viewer.set_visible_worlds([world], reflow=False)
            last = min(done_steps[world], len(body_q) - 1)
            for t in range(last + 1):
                out_body_q.copy_(body_q[t].to(out_body_q.device))
                out_body_qd.copy_(body_qd[t].to(out_body_qd.device))
                out_joint_q.copy_(joint_q[t].to(out_joint_q.device))
                out_joint_qd.copy_(joint_qd[t].to(out_joint_qd.device))
                viewer.begin_frame(t * dt)
                viewer.log_state(env.state)
                base = out_body_q[base_indices[world], :3].detach().cpu().numpy()
                target = base + offsets[world]
                viewer._aim(tuple(float(v) for v in target))
                viewer.end_frame()
                bar.update(1)
    finally:
        bar.close()


def _render_worker(job: tuple) -> str:
    """Worker process: replay assigned worlds from saved snapshots to one clip."""
    import torch

    from newrl.tasks.spot import make_task
    from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets

    task_name, envs, episode_steps, seed, perturb, states_path, worlds, out_path = job
    data = torch.load(states_path, map_location="cpu", weights_only=False)
    task = make_task(task_name)
    env = task.make_env(
        num_envs=envs, episode_steps=episode_steps, seed=seed,
        deterministic=False, perturb=perturb,
    )
    viewer = Mp4ViewerConfig(path=str(out_path)).build(env)
    try:
        viewer.set_model(env.model)
        spacing = viewer_world_offsets(env.config.terrain, envs)
        if envs > 1 and spacing != (0.0, 0.0, 0.0):
            spacing = (6.0, 6.0, 0.0)
        viewer.set_world_offsets(spacing)
        _replay_snapshot_worlds(
            viewer, env, data["body_q"], data["body_qd"],
            data["joint_q"], data["joint_qd"], data["done_steps"], worlds,
        )
    finally:
        viewer.close()
    return str(out_path)


def _concatenate_mp4(clips: list[str], output: Path) -> None:
    import subprocess
    import tempfile

    import imageio_ffmpeg

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "clips.txt"
        listing.write_text(
            "".join(f"file '{Path(clip).resolve()}'\n" for clip in clips),
            encoding="utf-8",
        )
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(listing),
                "-c", "copy", str(output),
            ],
            check=True,
        )


def _render_worlds_parallel(
    *, task_name: str, envs: int, episode_steps: int, seed: int, perturb: bool,
    body_q: torch.Tensor, body_qd: torch.Tensor, joint_q: torch.Tensor,
    joint_qd: torch.Tensor, done_steps: list[int], worlds: list[int],
    mp4: Path, workers: int,
) -> None:
    """Render world clips in separate processes and concatenate them in order."""
    import multiprocessing as mp
    import tempfile

    import numpy as np

    workers = min(workers, len(worlds))
    chunks = [
        chunk.tolist() for chunk in np.array_split(np.asarray(worlds), workers)
        if len(chunk)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        states_path = root / "states.pt"
        torch.save({
            "body_q": body_q, "body_qd": body_qd,
            "joint_q": joint_q, "joint_qd": joint_qd,
            "done_steps": done_steps,
        }, states_path)
        jobs = [
            (
                task_name, envs, episode_steps, seed, perturb, str(states_path),
                chunk, str(root / f"clip_{index:03d}.mp4"),
            )
            for index, chunk in enumerate(chunks)
        ]
        context = mp.get_context("spawn")
        with context.Pool(processes=len(jobs)) as pool:
            clips = pool.map(_render_worker, jobs)
        _concatenate_mp4(clips, Path(mp4))


def _seed_eval_world(env: Any, seed: int, world: int) -> None:
    """Seed a one-world environment to match batch ``seed``'s ``world``."""
    from hashlib import blake2b

    from newrl.utils.hashing import initial_keys

    modulus = 2147483646
    command_rng = ((seed % modulus) + world * 104729) % modulus + 1
    env.mdp_state["command_rng"][0] = command_rng
    env.mdp_state["reset_rng"][0] = (command_rng * 48271 + 7919) % modulus + 1
    env.mdp_state["noise_key"][0] = initial_keys(0, world + 1, env.device)[world]
    for name, pulse in env.perturbations.items():
        key = blake2b(name.encode(), digest_size=8, key=seed.to_bytes(8, "little"))
        base = int.from_bytes(key.digest(), "little") % modulus
        pulse._initial_rng[0, 0] = ((base + world * 104729) % modulus) + 1
        pulse._rng[0, 0] = pulse._initial_rng[0, 0]


@torch.no_grad()
def evaluate_rollout(
    policy: BCPolicy,
    task: Any,
    *,
    inputs: Sequence[tuple[str, int]],
    eval_stride: int,
    controller_path: str | Path,
    envs: int,
    seed: int,
    steps: int,
    device: torch.device | str,
    perturb: bool = False,
    progress_every: int = 0,
    mp4: str | Path | None = None,
    mp4_worlds: int | None = None,
    render_workers: int = 1,
    world: int | None = None,
) -> dict[str, float]:
    """Closed-loop rollout of the BC policy through a frozen Spot controller.

    Every ``eval_stride`` control steps the policy observes the same named
    feature blocks as training, replans a ``horizon`` chunk, and executes the
    first ``eval_stride`` commands. Input history is updated every control step
    so it is the last consecutive frames, as in training. Worlds that terminate
    or truncate are frozen out of the metrics while the batched simulator
    continues the remaining worlds. ``mp4`` renders the first world's rollout
    to a video at the control rate; with ``mp4_worlds`` the single batched
    rollout is rendered as ``mp4_worlds`` per-world follow-camera clips in
    sequence, chosen evenly across the batch. ``world`` seeds a single-world
    rollout to reproduce that world of the batch started with ``seed``.
    """
    from newrl.algos.rollout import learner_reset
    from newrl.control import load_controller

    if steps < 1 or envs < 1:
        raise ValueError("eval steps and envs must be positive")
    if not 1 <= eval_stride <= policy.horizon:
        raise ValueError(
            f"eval stride must be in [1, {policy.horizon}] (policy horizon), got {eval_stride}"
        )
    if progress_every < 0:
        raise ValueError("progress_every must not be negative")
    if world is not None and envs != 1:
        raise ValueError("world requires envs=1")
    if mp4_worlds is not None and mp4 is None:
        raise ValueError("mp4_worlds requires mp4")
    if mp4_worlds is not None and not 1 <= mp4_worlds <= envs:
        raise ValueError(f"mp4_worlds must be in [1, {envs}] (envs), got {mp4_worlds}")
    if render_workers < 1:
        raise ValueError("render_workers must be positive")
    if render_workers > 1 and mp4_worlds is None:
        raise ValueError("render_workers > 1 requires mp4_worlds")
    was_training = policy.training
    policy.eval()
    env = task.make_env(
        num_envs=envs,
        episode_steps=steps + 1,
        seed=seed,
        deterministic=False,
        perturb=perturb,
    )
    if world is not None:
        env.reset()
        _seed_eval_world(env, seed, world)
    controller = load_controller(str(controller_path), env)
    reader = task.reader(env)
    output = env.reset()
    goal = task.initial_goal(env)
    carry = learner_reset(controller, output)
    device = torch.device(device)
    viewer = None
    parallel_render = mp4 is not None and mp4_worlds is not None and render_workers > 1
    if mp4 is not None and not parallel_render:
        from newrl.visualizations.configs import Mp4ViewerConfig, viewer_world_offsets

        viewer = Mp4ViewerConfig(path=str(mp4)).build(env)
        viewer.set_model(env.model)
        spacing = viewer_world_offsets(env.config.terrain, envs)
        if envs > 1:
            if spacing != (0.0, 0.0, 0.0):
                spacing = (6.0, 6.0, 0.0)
            viewer.set_world_offsets(spacing)
            if mp4_worlds is None:
                _frame_all_worlds(viewer)
        else:
            viewer.set_world_offsets(spacing)
    n = envs
    active = torch.ones(n, dtype=torch.bool, device=device)
    episode_steps = torch.full((n,), steps, dtype=torch.long, device=device)
    done_steps = [steps] * n
    metrics: dict[str, torch.Tensor] = {}

    def record_finished(mask: torch.Tensor, out: TensorDict) -> None:
        values = task.metrics(out, env.mdp_state, goal)
        for name, value in values.items():
            value = value.reshape(n).float().detach()
            if name not in metrics:
                metrics[name] = torch.zeros(n, dtype=torch.float32, device=device)
            metrics[name][mask] = value[mask]

    blocks = reader(output, goal)
    block_names = tuple(blocks)
    max_history: dict[str, int] = {}
    for name, count in inputs:
        if name not in blocks:
            raise KeyError(f"Task {task.name!r} did not produce input block {name!r}; got {block_names}")
        max_history[name] = max(max_history.get(name, 0), count)
    history: dict[str, list[torch.Tensor]] = {
        name: [blocks[name].clone() for _ in range(count)]
        for name, count in max_history.items()
    }
    executed = 0
    next_progress = progress_every if progress_every > 0 else math.inf
    dt = float(env.control_dt)
    from tqdm import tqdm

    bar = tqdm(
        total=steps,
        desc=f"eval envs={envs}",
        unit="step",
        dynamic_ncols=True,
        leave=False,
        disable=progress_every > 0,
    )

    snapshots: list[tuple[torch.Tensor, ...]] | None = (
        [] if mp4_worlds is not None else None
    )

    def snapshot() -> tuple[torch.Tensor, ...]:
        import warp as wp

        state = env.state
        return tuple(
            wp.to_torch(getattr(state, name)).detach().cpu().clone()
            for name in ("body_q", "body_qd", "joint_q", "joint_qd")
        )

    def record(step: int) -> None:
        if snapshots is not None:
            snapshots.append(snapshot())
        elif viewer is not None:
            viewer.begin_frame(step * dt)
            viewer.log_state(env.state)
            viewer.end_frame()

    record(0)
    try:
        while executed < steps and bool(active.any()):
            x = build_inputs_from_history(history, inputs).to(device)
            if x.shape[-1] != policy.input_dim:
                raise ValueError(
                    f"Eval input width {x.shape[-1]} does not match policy input width {policy.input_dim}"
                )
            chunk = policy(x)  # (n, horizon, action_dim)
            budget = min(eval_stride, steps - executed)
            for k in range(budget):
                if not bool(active.any()):
                    break
                command = chunk[:, k].to(device)
                command = torch.where(active[:, None], command, torch.zeros_like(command))
                row = carry.clone()
                _write_command(row, command, env)
                action = controller.act(row, deterministic=True)
                output = env.step_(action)["next"]
                carry = output.select(*carry.keys())
                blocks = reader(output, goal)
                for name in max_history:
                    history[name] = [blocks[name].clone(), *history[name][:-1]]
                executed += 1
                bar.update(1)
                bar.set_postfix(active=int(active.sum().item()))
                record(executed)
                done = torch.zeros(n, dtype=torch.bool, device=device)
                for flag in ("terminated", "truncated", "done"):
                    if flag in output.keys():
                        done |= output[flag].reshape(n).bool()
                newly_done = active & done
                if bool(newly_done.any()):
                    record_finished(newly_done, output)
                    episode_steps[newly_done] = executed
                    for world_id in newly_done.nonzero().flatten().tolist():
                        done_steps[world_id] = executed
                    active &= ~done
                if progress_every > 0 and (executed >= next_progress or executed == steps):
                    print(
                        f"  eval {executed}/{steps} steps active={int(active.sum().item())}",
                        flush=True,
                    )
                    next_progress += progress_every
                if not bool(active.any()):
                    break

        if bool(active.any()):
            record_finished(active, output)
            episode_steps[active] = executed
        if snapshots is not None:
            import numpy as np

            body_q = torch.stack([snap[0] for snap in snapshots])
            body_qd = torch.stack([snap[1] for snap in snapshots])
            joint_q = torch.stack([snap[2] for snap in snapshots])
            joint_qd = torch.stack([snap[3] for snap in snapshots])
            if mp4_worlds == n:
                worlds = list(range(n))
            else:
                worlds = np.linspace(0, n - 1, mp4_worlds).round().astype(int).tolist()
            if parallel_render:
                _render_worlds_parallel(
                    task_name=task.name, envs=n, episode_steps=steps + 1,
                    seed=seed, perturb=perturb,
                    body_q=body_q, body_qd=body_qd, joint_q=joint_q, joint_qd=joint_qd,
                    done_steps=done_steps, worlds=worlds, mp4=Path(str(mp4)),
                    workers=render_workers,
                )
            else:
                _replay_snapshot_worlds(
                    viewer, env, body_q, body_qd, joint_q, joint_qd,
                    done_steps, worlds,
                )
    finally:
        bar.close()
        if viewer is not None:
            viewer.close()
    if metrics:
        for name, value in metrics.items():
            if value.dtype == torch.bool or name in ("success", "toppled", "fell"):
                metrics[name] = value.bool()
    result: dict[str, float] = {"mean_episode_length": float(episode_steps.float().mean().cpu())}
    for name, value in metrics.items():
        if name == "success":
            result["success_rate"] = float(value.float().mean().cpu())
        elif value.dtype == torch.bool:
            result[f"{name}_rate"] = float(value.float().mean().cpu())
        else:
            result[f"mean_{name}"] = float(value.float().mean().cpu())
    if was_training:
        policy.train()
    return result


def _trajectory_split(
    data: TrajectoryData, val_fraction: float, seed: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    count = data.num_trajectories
    if count < 1:
        raise ValueError("No trajectories to split")
    if val_fraction == 0.0:
        return torch.arange(count, dtype=torch.long), None
    if count < 2:
        raise ValueError("At least two trajectories are needed for a validation split")
    val_count = max(1, min(count - 1, round(count * val_fraction)))
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed))
    return order[val_count:], order[:val_count]


def _evaluation_better(metrics: dict[str, Any], best: dict[str, Any] | None) -> bool:
    if best is None:
        return True
    success = float(metrics.get("success_rate", 0.0))
    best_success = float(best.get("success_rate", 0.0))
    if success != best_success:
        return success > best_success
    distance = float(metrics.get("mean_final_distance", math.inf))
    best_distance = float(best.get("mean_final_distance", math.inf))
    return distance < best_distance


def train_bc(
    cfg: BCConfig,
    data_patterns: Sequence[str | Path],
    output: Path,
    *,
    updates: int = 6000,
    batch_size: int = 512,
    lr: float = 1.0e-3,
    weight_decay: float = 0.0,
    grad_clip: float = 1.0,
    log_every: int = 100,
    val_fraction: float = 0.1,
    seed: int = 0,
    device: torch.device | str | None = None,
    controller: str | Path | None = None,
    eval_every: int = 0,
    eval_stride: int | None = None,
    eval_envs: int = 16,
    eval_steps: int = 2000,
    eval_seed: int = 0,
    eval_perturb: bool = False,
    eval_progress_every: int = 200,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    """Train a BC policy on recorded named blocks and evaluate it in closed loop.

    Training uses every valid control step as a decision time with consecutive
    frame history. ``eval_stride`` is the number of commands executed from each
    predicted chunk before replanning (default: the full horizon).
    """
    if updates < 1 or batch_size < 1:
        raise ValueError("updates and batch_size must be positive")
    if log_every < 1:
        raise ValueError("log_every must be positive")
    if eval_every < 0:
        raise ValueError("eval_every must not be negative")
    if eval_every > 0 and (eval_envs < 1 or eval_steps < 1):
        raise ValueError("eval_envs and eval_steps must be positive")
    if eval_stride is None:
        eval_stride = cfg.horizon
    if not 1 <= eval_stride <= cfg.horizon:
        raise ValueError(
            f"eval_stride must be in [1, {cfg.horizon}] (horizon), got {eval_stride}"
        )
    if eval_progress_every < 0:
        raise ValueError("eval_progress_every must not be negative")
    device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(seed)
    data = load_data(data_patterns, expected_task=cfg.task.name)
    widths = data.widths
    input_dim = input_width(cfg.inputs, widths)
    action_dim = data.action_dim
    train_ids, val_ids = _trajectory_split(data, val_fraction, seed)
    train_candidates = CandidateSet(data, train_ids)
    val_candidates = (
        CandidateSet(data, val_ids) if val_ids is not None else None
    )
    print(
        f"task={data.task} trajectories={data.num_trajectories} "
        f"train={len(train_ids)} val={0 if val_ids is None else len(val_ids)} "
        f"layout={layout_widths(data.layout)} inputs={cfg.inputs} "
        f"input_dim={input_dim} action_dim={action_dim}",
        flush=True,
    )
    checkpoint: dict[str, Any] | None = None
    if resume is not None:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        expected = {
            "task": cfg.task.name,
            "inputs": tuple((str(name), int(count)) for name, count in cfg.inputs),
            "layout": data.layout,
            "horizon": cfg.horizon,
            "widths": tuple(int(width) for width in cfg.widths),
            "residual": cfg.residual,
        }
        for key, value in expected.items():
            saved = checkpoint.get(key)
            if key == "inputs" and saved is not None:
                saved = tuple((str(name), int(count)) for name, count in saved)
            elif key == "widths" and saved is not None:
                saved = tuple(int(width) for width in saved)
            elif key == "layout" and saved is not None:
                saved = tuple((str(name), int(start), int(width)) for name, start, width in saved)
            if saved != value:
                raise ValueError(
                    f"Resume checkpoint {resume} disagrees on {key}: "
                    f"checkpoint={saved!r}, current={value!r}"
                )
        if int(checkpoint["input_dim"]) != input_dim or int(checkpoint["action_dim"]) != action_dim:
            raise ValueError(
                f"Resume checkpoint dimensions {checkpoint['input_dim']}/{checkpoint['action_dim']} "
                f"do not match current {input_dim}/{action_dim}"
            )
        start_update = int(checkpoint.get("updates", 0))
        if start_update < 0 or start_update >= updates:
            raise ValueError(
                f"Resume checkpoint is at update {start_update}, but --updates is {updates}"
            )
        policy = BCPolicy(
            input_dim,
            action_dim,
            horizon=cfg.horizon,
            widths=cfg.widths,
            residual=cfg.residual,
        )
        policy.load_state_dict(checkpoint["policy"])
        policy.to(device)
        best_val = float(checkpoint.get("validation_loss", math.inf))
        best_eval: dict[str, Any] | None = checkpoint.get("eval")
    else:
        start_update = 0
        mean, std = compute_normalization(
            train_candidates, cfg.inputs, horizon=cfg.horizon,
        )
        policy = BCPolicy(
            input_dim,
            action_dim,
            horizon=cfg.horizon,
            widths=cfg.widths,
            residual=cfg.residual,
        )
        policy.center.copy_(mean)
        policy.scale.copy_(std)
        policy.to(device)
        best_val = math.inf
        best_eval = None
    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=lr, weight_decay=weight_decay,
    )
    generator = torch.Generator().manual_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    controller_path = Path(controller) if controller is not None else cfg.task.controller
    metadata: dict[str, Any] = {
        "task": cfg.task.name,
        "inputs": tuple(cfg.inputs),
        "layout": data.layout,
        "horizon": cfg.horizon,
        "eval_stride": eval_stride,
        "widths": tuple(cfg.widths),
        "residual": cfg.residual,
        "action_fields": data.action_fields,
        "joint_names": data.joint_names,
        "control_dt": data.control_dt,
        "controller": str(controller_path),
        "seed": seed,
    }
    eval_history: list[dict[str, Any]] = []
    recent_loss = 0.0
    recent_batches = 0
    final_metrics: dict[str, Any] | None = None

    for update in range(start_update + 1, updates + 1):
        indices = torch.randint(
            0, len(train_candidates), (min(batch_size, len(train_candidates)),),
            generator=generator,
        )
        x, target, valid = build_batch(
            train_candidates, indices, cfg.inputs,
            horizon=cfg.horizon, device=device,
        )
        pred = policy(x)
        loss = masked_mse(pred, target, valid)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite BC loss at update {update}: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        for group in optimizer.param_groups:
            group["lr"] = lr * (0.51 + 0.49 * math.cos(math.pi * (update - 1) / updates))
        optimizer.step()
        recent_loss += float(loss.detach().cpu())
        recent_batches += 1

        should_log = update % log_every == 0 or update == updates
        should_eval = eval_every > 0 and (update % eval_every == 0 or update == updates)
        if not (should_log or should_eval):
            continue
        step_metadata: dict[str, Any] = {
            **metadata,
            "updates": update,
            "eval": best_eval,
        }
        line = f"update {update}/{updates} lr {optimizer.param_groups[0]['lr']:.2e}"
        if should_log:
            train_loss = recent_loss / max(recent_batches, 1)
            recent_loss = 0.0
            recent_batches = 0
            val_loss = (
                evaluate_loss(
                    policy, val_candidates, cfg.inputs,
                    horizon=cfg.horizon, device=device,
                )
                if val_candidates is not None else train_loss
            )
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation loss at update {update}")
            step_metadata["train_loss"] = train_loss
            step_metadata["validation_loss"] = val_loss
            line += f" train {train_loss:.5f} val {val_loss:.5f}"
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(output / "best_val.pt", policy, step_metadata)
        if should_eval:
            save_checkpoint(output / "latest.pt", policy, step_metadata)
            print(
                f"update {update}/{updates}: closed-loop eval "
                f"{eval_envs} envs x {eval_steps} steps",
                flush=True,
            )
            eval_metrics = evaluate_rollout(
                policy,
                cfg.task,
                inputs=cfg.inputs,
                eval_stride=eval_stride,
                controller_path=controller_path,
                envs=eval_envs,
                seed=eval_seed,
                steps=eval_steps,
                device=device,
                perturb=eval_perturb,
                progress_every=eval_progress_every,
            )
            eval_history.append({"update": update, **eval_metrics})
            final_metrics = eval_metrics
            line += " eval " + " ".join(
                f"{name}={value:.4f}" for name, value in eval_metrics.items()
            )
            if _evaluation_better(eval_metrics, best_eval):
                best_eval = eval_metrics
                step_metadata["eval"] = best_eval
                save_checkpoint(output / "best_eval.pt", policy, step_metadata)
            else:
                step_metadata["eval"] = best_eval
        save_checkpoint(output / "latest.pt", policy, step_metadata)
        print(line, flush=True)

    return {
        "metadata": {
            **metadata,
            "updates": updates,
            "validation_loss": best_val,
            "eval": best_eval,
            "eval_history": eval_history,
        },
        "best_val_loss": best_val,
        "final_eval": final_metrics,
        "output": str(output),
    }


def evaluate_checkpoint(
    checkpoint: str | Path,
    data_patterns: Sequence[str | Path] | None = None,
    *,
    controller: str | Path | None = None,
    eval_stride: int | None = None,
    envs: int = 16,
    seed: int = 0,
    steps: int = 2000,
    device: torch.device | str | None = None,
    perturb: bool = False,
    progress_every: int = 0,
    mp4: str | Path | None = None,
    mp4_worlds: int | None = None,
    render_workers: int = 1,
    world: int | None = None,
) -> dict[str, float]:
    """Load a BC checkpoint and run closed-loop evaluation through its TaskSpec."""
    from newrl.tasks.spot import make_task

    device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    policy, metadata = load_checkpoint(checkpoint, device=device)
    task = make_task(str(metadata["task"]))
    if data_patterns:
        data = load_data(data_patterns, expected_task=task.name)
        if tuple(metadata["layout"]) != data.layout:
            raise ValueError("Checkpoint layout does not match the supplied data")
    controller_path = Path(controller) if controller is not None else Path(metadata["controller"])
    if eval_stride is None:
        eval_stride = int(metadata.get("eval_stride", metadata.get("horizon", policy.horizon)))
    policy.eval()
    return evaluate_rollout(
        policy,
        task,
        inputs=tuple((str(name), int(count)) for name, count in metadata["inputs"]),
        eval_stride=eval_stride,
        controller_path=controller_path,
        envs=envs,
        seed=seed,
        steps=steps,
        device=device,
        perturb=perturb,
        progress_every=progress_every,
        mp4=mp4,
        mp4_worlds=mp4_worlds,
        render_workers=render_workers,
        world=world,
    )


def save_checkpoint(path: Path, policy: BCPolicy, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        **metadata,
        "input_dim": policy.input_dim,
        "action_dim": policy.action_dim,
        "horizon": policy.horizon,
        "widths": policy.widths,
        "residual": policy.residual,
        "policy": policy.state_dict(),
    }, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[BCPolicy, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    policy = BCPolicy(
        int(checkpoint["input_dim"]),
        int(checkpoint["action_dim"]),
        horizon=int(checkpoint["horizon"]),
        widths=tuple(int(w) for w in checkpoint["widths"]),
        residual=bool(checkpoint["residual"]),
    )
    policy.load_state_dict(checkpoint["policy"])
    return policy.to(device).eval(), checkpoint
