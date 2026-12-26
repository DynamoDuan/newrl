"""Task configs shared by Spot demonstration collection, BC training and rollout eval.

A task config owns everything task-specific: how the environment is built,
which named feature blocks describe an observation, the goal constraint used
by the policy input, and the success criterion used by closed-loop evaluation.
Training and evaluation consume these blocks without knowing about chairs,
tires or any other entity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, override

import numpy as np
import torch
from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment
from newrl.mdp.perturbations import RandomForcePulse
from newrl.sensors import ContactSensorConfig
from newrl.tasks.drive import CHAIR, SpotArmChairDrag
from newrl.tasks.upright import SpotArmTireUpright
from newrl.utils.math import (
    quat_conjugate,
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_6d,
    quat_yaw,
    yaw_quat,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTROLLER = REPO_ROOT / "checkpoint_005000.pt"

BlockLayout = tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class GoalSpec:
    """Goal feature definition, in the object frame.

    ``axis`` is the object direction the task cares about. Vertical tasks use
    ``1 - axis_z`` as error; level tasks use ``|axis_z|``. ``mask`` is appended
    as a constant feature and its first component scales the offset feature.
    """

    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    level: bool = False
    mask: tuple[float, float, float] = (1.0, 1.0, 0.0)


def goal_features(relative: torch.Tensor, offset: torch.Tensor, spec: GoalSpec) -> torch.Tensor:
    """Nine-dimensional goal constraint vector."""
    direction = relative.new_tensor(spec.axis).expand(len(relative), 3)
    axis = quat_rotate(relative, direction)
    error = axis[:, 2:].abs() if spec.level else 1.0 - axis[:, 2:]
    mask = relative.new_tensor(spec.mask).expand_as(axis)
    return torch.cat((offset * mask[:, :1], axis, error, mask), -1)


def layout_from_blocks(blocks: dict[str, torch.Tensor]) -> BlockLayout:
    """Describe the ordered concatenation of named blocks as (name, start, width)."""
    layout: list[tuple[str, int, int]] = []
    offset = 0
    for name, value in blocks.items():
        width = int(value.shape[-1])
        if width <= 0:
            raise ValueError(f"Block {name!r} is empty")
        layout.append((name, offset, width))
        offset += width
    return tuple(layout)


def flatten_blocks(blocks: dict[str, torch.Tensor], layout: BlockLayout) -> torch.Tensor:
    """Concatenate blocks in ``layout`` order after checking their widths."""
    parts = []
    for name, offset, width in layout:
        if name not in blocks:
            raise KeyError(f"Missing feature block {name!r}")
        value = blocks[name]
        if value.shape[-1] != width:
            raise ValueError(f"Block {name!r} has width {value.shape[-1]}, layout says {width}")
        parts.append(value.float())
    return torch.cat(parts, -1)


class TaskReader:
    """Read named feature blocks from a Spot environment output."""

    def __init__(self, spec: "TaskSpec", env: StatefulEnvironment):
        self.spec = spec
        self.env = env
        entity = env.scene.entities[spec.entity]
        self.object = entity.root_body_index(env.model)
        robot = env.scene.entities["robot"]
        (self.base,), _ = robot.find_bodies(spec.base_body)
        (self.wrist,), _ = robot.find_bodies(spec.wrist_body)
        arm, _ = robot.find_bodies(spec.arm_pattern)
        self.arm = list(arm)
        (finger,), _ = robot.find_bodies(spec.finger_body)
        self.finger = int(finger)
        self.cloud = spec.cloud(env.device)
        self.gripper_center = torch.tensor(spec.gripper_center, device=env.device)

    def _object_pose(self, state: TensorDict) -> torch.Tensor:
        pose = state[self.spec.entity, "body_pose_w"]
        if pose.ndim == 3:
            pose = pose[:, self.object]
        return pose

    def _object_twist(self, state: TensorDict) -> torch.Tensor:
        twist = state[self.spec.entity, "body_twist_w"]
        if twist.ndim == 3:
            twist = twist[:, self.object]
        return twist

    def __call__(self, output: TensorDict, goal: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        obs = output["observation"]
        state = output["physical_state"]
        robot_pose = state["robot", "body_pose_w"]
        if robot_pose.ndim == 3:
            base = robot_pose[:, self.base]
            wrist = robot_pose[:, self.wrist]
        else:
            base = robot_pose
            wrist = robot_pose
        obj = self._object_pose(state)
        twist = self._object_twist(state)

        yaw_inv = quat_conjugate(yaw_quat(base[:, 3:7]))
        relative = quat_mul(yaw_inv, obj[:, 3:7])
        grip = wrist[:, :3] + quat_rotate(wrist[:, 3:7], self.gripper_center.expand(len(wrist), 3))

        offset = torch.zeros_like(grip)
        if goal is not None:
            offset[:, :2] = goal - obj[:, :2]
        local = quat_rotate_inverse(obj[:, 3:7], grip - obj[:, :3])
        ids = torch.cdist(local, self.cloud, compute_mode="donot_use_mm_for_euclid_dist").topk(3, largest=False).indices
        nearest = quat_rotate(
            relative[:, None].expand(-1, 3, -1).reshape(-1, 4),
            (self.cloud[ids] - local[:, None]).reshape(-1, 3),
        ).reshape(-1, 9)

        touch = state[self.spec.touch_sensor, "loaded"].float()
        blocks = {
            "state": torch.cat((obs["proprio"], obs["privileged"]), -1),
            "prev_command": obs["command"],
            "pose": torch.cat((
                quat_rotate(yaw_inv, obj[:, :3] - base[:, :3]),
                quat_to_6d(relative),
            ), -1),
            "twist": torch.cat((
                quat_rotate(yaw_inv, twist[:, :3]),
                quat_rotate(yaw_inv, twist[:, 3:]),
            ), -1),
            "gripper": torch.cat((
                quat_rotate_inverse(wrist[:, 3:7], obj[:, :3] - grip),
                quat_to_6d(quat_mul(quat_conjugate(wrist[:, 3:7]), obj[:, 3:7])),
            ), -1),
            "goal": goal_features(
                relative,
                quat_rotate(yaw_inv, offset)[:, :2],
                self.spec.goal,
            ),
            "nearest_points": nearest,
            "touch": torch.cat((
                touch[:, [self.finger]],
                touch[:, self.arm].any(-1, keepdim=True).float(),
            ), -1),
        }
        return blocks


class TaskSpec:
    """Base task config interface; subclasses provide env creation and eval criteria."""

    name: str = "spot"
    entity: str = "object"
    touch_sensor: str = "object_touch"
    goal: GoalSpec = GoalSpec()
    controller: Path = DEFAULT_CONTROLLER
    env_history: int = 1
    base_body: str = "base_link"
    wrist_body: str = "arm_link_wr1"
    finger_body: str = "arm_link_fngr"
    arm_pattern: str = "arm_.*"
    gripper_center: tuple[float, float, float] = (0.21, 0.0, 0.008)

    def make_env(
        self,
        *,
        num_envs: int = 16,
        episode_steps: int = 1000,
        cameras: tuple[str, ...] = (),
        seed: int = 0,
        deterministic: bool = False,
        perturb: bool = True,
    ) -> StatefulEnvironment:
        raise NotImplementedError

    def cloud(self, device: torch.device) -> torch.Tensor:
        raise NotImplementedError

    def reader(self, env: StatefulEnvironment) -> TaskReader:
        return TaskReader(self, env)

    def observe(self, env: StatefulEnvironment, output: TensorDict, goal: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return self.reader(env)(output, goal)

    def initial_goal(self, env: StatefulEnvironment) -> torch.Tensor | None:
        return None

    def metrics(
        self, output: TensorDict, mdp_state: TensorDict, goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def success(
        self, output: TensorDict, mdp_state: TensorDict, goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.metrics(output, mdp_state, goal)["success"]


def _flag(output: Any, name: str, num: int, device: torch.device) -> torch.Tensor:
    if name in output.keys():
        return output[name].reshape(num).bool()
    return torch.zeros(num, dtype=torch.bool, device=device)


def _root_pose(state: TensorDict, entity: str) -> torch.Tensor:
    pose = state[entity, "body_pose_w"]
    if pose.ndim == 3:
        pose = pose[:, 0]
    return pose


def _sample_box_cloud(boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]], per_box: int, seed: int) -> torch.Tensor:
    """Deterministic surface samples of box shapes, in the object frame."""
    generator = torch.Generator().manual_seed(seed)
    parts = []
    for half, center in boxes:
        hx, hy, hz = half
        points = torch.empty((per_box, 3), dtype=torch.float32)
        areas = torch.tensor([hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy])
        # Choose a face proportional to its area, then a point on it.
        faces = torch.multinomial(areas, per_box, replacement=True, generator=generator)
        u = torch.rand(per_box, 2, generator=generator) * 2.0 - 1.0
        for face in range(6):
            mask = faces == face
            count = int(mask.sum())
            if not count:
                continue
            axis, sign = divmod(face, 2)
            local = torch.empty((count, 3), dtype=torch.float32)
            local[:, axis] = (1.0 if sign == 0 else -1.0) * (hx, hy, hz)[axis]
            others = [i for i in range(3) if i != axis]
            local[:, others[0]] = u[mask, 0] * (hx, hy, hz)[others[0]]
            local[:, others[1]] = u[mask, 1] * (hx, hy, hz)[others[1]]
            points[mask] = local
        points += torch.tensor(center, dtype=torch.float32)
        parts.append(points)
    return torch.cat(parts, 0)


def _chair_boxes(chair) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    x, y, h, t = chair.depth / 2, chair.width / 2, chair.seat_height, chair.thickness / 2
    boxes = [((x, y, t), (0.0, 0.0, h - t))]
    leg = (h - 2 * t) / 2
    boxes += [
        ((t, t, leg), (dx * (x - t), dy * (y - t), leg))
        for dx in (-1, 1) for dy in (-1, 1)
    ]
    boxes.append(((t, y, chair.back_height / 2), (-x + t, 0.0, h + chair.back_height / 2)))
    rail_back = -x - chair.rail_overhang
    boxes.append((
        (chair.rail_depth / 2, y, t),
        (rail_back + chair.rail_depth / 2, 0.0, h + chair.back_height - t),
    ))
    return boxes


@cache
def _chair_cloud_cpu() -> torch.Tensor:
    return _sample_box_cloud(_chair_boxes(CHAIR), 16, seed=0)


@cache
def _tire_cloud_cpu() -> torch.Tensor:
    """Deterministic surface samples of the exported SUMO tire collision mesh."""
    from newrl.assets.objects.props import TIRE_ASSET

    with np.load(TIRE_ASSET) as data:
        vertices, faces = data["vertices"], data["faces"]
        vertex_offsets, face_offsets = data["vertex_offsets"], data["face_offsets"]
    triangles = []
    for index in range(len(vertex_offsets) - 1):
        piece = torch.from_numpy(
            vertices[vertex_offsets[index]:vertex_offsets[index + 1]].astype(np.float32)
        )
        indices = torch.from_numpy(
            faces[face_offsets[index]:face_offsets[index + 1]].astype(np.int64)
        )
        triangles.append(piece[indices])
    triangles = torch.cat(triangles, 0)
    areas = 0.5 * torch.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1,
    ).norm(dim=-1)
    count = 160
    generator = torch.Generator().manual_seed(1)
    chosen = torch.multinomial(areas, count, replacement=True, generator=generator)
    u = torch.rand((count, 2), generator=generator)
    root = u[:, 0].sqrt()
    weights = torch.stack((1.0 - root, root * (1.0 - u[:, 1]), root * u[:, 1]), -1)
    return (weights[:, :, None] * triangles[chosen]).sum(dim=1)


def _cone_cloud_cpu() -> torch.Tensor:
    """Approximate surface samples of TrafficConeConfig in its body frame."""
    boxes = [((0.18415, 0.18415, 0.01), (0.0, 0.0, 0.033))]
    boxes += [((0.03, 0.03, 0.01), (0.15 * x, 0.15 * y, 0.008))
              for x in (-1.0, 1.0) for y in (-1.0, 1.0)]
    parts = [_sample_box_cloud(boxes, 12, seed=2)]
    generator = torch.Generator().manual_seed(2)
    for radius, half_height, z in (
        (0.13335, 0.0889, 0.1139),
        (0.10, 0.0889, 0.2917),
        (0.07, 0.0889, 0.4695),
        (0.025, 0.0489, 0.6473),
    ):
        samples = 48
        angle = torch.rand(samples, generator=generator) * 2.0 * math.pi
        height = z + (torch.rand(samples, generator=generator) * 2.0 - 1.0) * half_height
        parts.append(torch.stack((
            radius * angle.cos(), radius * angle.sin(), height,
        ), -1))
    return torch.cat(parts, 0)


@dataclass(frozen=True)
class SpotDragChair(TaskSpec):
    name: str = "chair"
    entity: str = "chair"
    touch_sensor: str = "chair_touch"
    goal: GoalSpec = GoalSpec(axis=(0.0, 0.0, 1.0), level=False, mask=(1.0, 1.0, 0.0))
    controller: Path = DEFAULT_CONTROLLER
    env_history: int = 1
    tolerance: float = 0.25
    max_tilt: float = math.radians(30.0)

    @override
    def make_env(
        self,
        *,
        num_envs: int = 16,
        episode_steps: int = 1000,
        cameras: tuple[str, ...] = (),
        seed: int = 0,
        deterministic: bool = False,
        perturb: bool = True,
    ) -> StatefulEnvironment:
        task = SpotArmChairDrag(
            history=self.env_history, episode_steps=episode_steps, cameras=cameras,
        )
        task.mdp.seed = seed
        task.object_seed = seed
        task.num_envs = num_envs
        task.deterministic = deterministic
        task = replace(task, sensors={
            **task.sensors,
            self.touch_sensor: ContactSensorConfig("robot", ".*", counterpart=self.entity),
        })
        fields = (
            ("robot", "body_pose_w"),
            ("robot", "body_twist_w"),
            ("robot", "joint_pos"),
            ("robot", "joint_vel"),
            (self.entity, "body_pose_w"),
            (self.entity, "body_twist_w"),
            (self.touch_sensor, "loaded"),
        )
        task.output_physical_fields = tuple(dict.fromkeys((*task.output_physical_fields, *fields)))
        if perturb:
            task.mdp.perturbations["wrist"] = RandomForcePulse(
                body="arm_link_wr1",
                wait_s=(0.6, 1.8),
                duration_s=(0.1, 0.25),
                acceleration=(0.05, 0.2),
                collision_contacts=False,
                seed=seed,
            )
        return StatefulEnvironment(task)

    @override
    def cloud(self, device: torch.device) -> torch.Tensor:
        return _chair_cloud_cpu().to(device)

    @override
    def initial_goal(self, env: StatefulEnvironment) -> torch.Tensor | None:
        return env.mdp_state["goal_xy"].clone()

    @override
    def metrics(
        self, output: TensorDict, mdp_state: TensorDict, goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        state = output["physical_state"]
        pose = _root_pose(state, self.entity)
        num = len(pose)
        device = pose.device
        if goal is None:
            goal = mdp_state["goal_xy"]
        goal = goal.to(device)
        distance = (goal - pose[:, :2]).norm(dim=-1)
        qx, qy = pose[:, 3], pose[:, 4]
        tilt = torch.acos((1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0))
        toppled = tilt > self.max_tilt
        fallen = _flag(output, "terminated", num, device)
        success = (distance < self.tolerance) & ~toppled & ~fallen
        return {
            "success": success,
            "final_distance": distance,
            "tilt_deg": tilt * (180.0 / math.pi),
            "toppled": toppled,
            "fell": fallen,
        }


@dataclass(frozen=True)
class SpotUprightTire(TaskSpec):
    name: str = "tire"
    entity: str = "object"
    touch_sensor: str = "arm_touch"
    goal: GoalSpec = GoalSpec(axis=(0.0, 1.0, 0.0), level=True, mask=(0.0, 0.0, 1.0))
    controller: Path = DEFAULT_CONTROLLER
    env_history: int = 1
    tolerance: float = 0.1

    @override
    def make_env(
        self,
        *,
        num_envs: int = 16,
        episode_steps: int = 750,
        cameras: tuple[str, ...] = (),
        seed: int = 0,
        deterministic: bool = False,
        perturb: bool = True,
    ) -> StatefulEnvironment:
        task = SpotArmTireUpright(
            history=self.env_history, episode_steps=episode_steps, cameras=cameras,
        )
        task.mdp.seed = seed
        task.object_seed = seed
        task.num_envs = num_envs
        task.deterministic = deterministic
        task = replace(task, sensors={
            **task.sensors,
            self.touch_sensor: ContactSensorConfig("robot", ".*", counterpart=self.entity),
        })
        fields = (
            ("robot", "body_pose_w"),
            ("robot", "body_twist_w"),
            ("robot", "joint_pos"),
            ("robot", "joint_vel"),
            (self.entity, "body_pose_w"),
            (self.entity, "body_twist_w"),
            (self.touch_sensor, "loaded"),
        )
        task.output_physical_fields = tuple(dict.fromkeys((*task.output_physical_fields, *fields)))
        return StatefulEnvironment(task)

    @override
    def cloud(self, device: torch.device) -> torch.Tensor:
        return _tire_cloud_cpu().to(device)

    @override
    def metrics(
        self, output: TensorDict, mdp_state: TensorDict, goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        from newrl.tasks.manipulation.upright import axis_height, upright_error

        state = output["physical_state"]
        pose = _root_pose(state, self.entity)
        num = len(pose)
        device = pose.device
        axis = self.goal.axis
        height = axis_height(pose[:, 3:7], axis)[..., 0]
        error = upright_error(height, "level")
        fallen = _flag(output, "terminated", num, device)
        success = (error <= self.tolerance) & ~fallen
        return {
            "success": success,
            "upright_error": error,
            "fell": fallen,
        }


@dataclass(frozen=True)
class SpotUprightCone(TaskSpec):
    name: str = "cone"
    entity: str = "object"
    touch_sensor: str = "arm_touch"
    goal: GoalSpec = GoalSpec(axis=(0.0, 0.0, 1.0), level=False, mask=(0.0, 0.0, 1.0))
    controller: Path = DEFAULT_CONTROLLER
    env_history: int = 1
    tolerance: float = 0.1

    @override
    def make_env(
        self,
        *,
        num_envs: int = 16,
        episode_steps: int = 750,
        cameras: tuple[str, ...] = (),
        seed: int = 0,
        deterministic: bool = False,
        perturb: bool = True,
    ) -> StatefulEnvironment:
        from newrl.tasks.upright import SpotArmConeUpright

        task = SpotArmConeUpright(
            history=self.env_history, episode_steps=episode_steps, cameras=cameras,
        )
        task.mdp.seed = seed
        task.object_seed = seed
        task.num_envs = num_envs
        task.deterministic = deterministic
        task = replace(task, sensors={
            **task.sensors,
            self.touch_sensor: ContactSensorConfig("robot", ".*", counterpart=self.entity),
        })
        fields = (
            ("robot", "body_pose_w"),
            ("robot", "body_twist_w"),
            ("robot", "joint_pos"),
            ("robot", "joint_vel"),
            (self.entity, "body_pose_w"),
            (self.entity, "body_twist_w"),
            (self.touch_sensor, "loaded"),
        )
        task.output_physical_fields = tuple(dict.fromkeys((*task.output_physical_fields, *fields)))
        return StatefulEnvironment(task)

    @override
    def cloud(self, device: torch.device) -> torch.Tensor:
        return _cone_cloud_cpu().to(device)

    @override
    def metrics(
        self, output: TensorDict, mdp_state: TensorDict, goal: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        from newrl.tasks.manipulation.upright import axis_height, upright_error

        state = output["physical_state"]
        pose = _root_pose(state, self.entity)
        num = len(pose)
        device = pose.device
        axis = self.goal.axis
        height = axis_height(pose[:, 3:7], axis)[..., 0]
        error = upright_error(height, "vertical")
        fallen = _flag(output, "terminated", num, device)
        success = (error <= self.tolerance) & ~fallen
        return {
            "success": success,
            "upright_error": error,
            "fell": fallen,
        }


TASKS: dict[str, TaskSpec] = {
    "chair": SpotDragChair(),
    "cone": SpotUprightCone(),
    "tire": SpotUprightTire(),
}


def task_names() -> tuple[str, ...]:
    return tuple(TASKS)


def make_task(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError as error:
        raise ValueError(f"Unknown task {name!r}; available tasks: {', '.join(TASKS)}") from error
