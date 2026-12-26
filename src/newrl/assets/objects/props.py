"""Props from SUMO's Spot manipulation tasks.

Collision geometry and mass properties follow SUMO's MuJoCo models, so the
tasks built on them pose the same physical problem. Each prop has one rigid
body; its origin sits where SUMO's does.
"""

from dataclasses import dataclass
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton._src.core.types import vec5
from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW

from .config import _Procedural

TIRE_ASSET = Path(__file__).with_name("tire.npz")


def _at(position: tuple[float, float, float], rotation: wp.quat | None = None) -> wp.transform:
    return wp.transform(position, wp.quat_identity() if rotation is None else rotation)


@dataclass(frozen=True)
class TrafficConeConfig(_Procedural):
    """A 28 in PVC traffic cone, 3.36 kg, its axis along body Z.

    A square base plate with four feet and four stacked cylinders tapering to
    the tip at 0.70 m. The plate and feet grip at friction 1.5, the PVC body
    at 0.5, as in SUMO's model.
    """

    base_friction: float = 1.5
    body_friction: float = 0.5

    def build(self) -> newton.ModelBuilder:
        # SUMO's measured mass properties: the cone is a hollow shell, so its
        # center of mass sits higher than solid stacked cylinders would put it.
        b, body, root = self._root(inertial=(3.36, (0.0, 0.0, 0.24), (0.25, 0.25, 0.09)))
        base = b.default_shape_cfg.copy()
        base.mu = self.base_friction
        shell = b.default_shape_cfg.copy()
        shell.mu = self.body_friction
        b.add_shape_box(body, hx=0.18415, hy=0.18415, hz=0.01, xform=_at((0, 0, 0.033)), cfg=base)
        for x, y in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            b.add_shape_box(
                body, hx=0.03, hy=0.03, hz=0.01, xform=_at((0.15 * x, 0.15 * y, 0.008)), cfg=base,
            )
        for radius, half_height, z in (
            (0.13335, 0.0889, 0.1139),
            (0.10, 0.0889, 0.2917),
            (0.07, 0.0889, 0.4695),
            (0.025, 0.0489, 0.6473),
        ):
            b.add_shape_cylinder(
                body, radius=radius, half_height=half_height, xform=_at((0, 0, z)), cfg=shell,
            )
        b.add_articulation([root])
        return b


@dataclass(frozen=True)
class TireConfig(_Procedural):
    """A 15.3 kg car tire, its axle along body Y, its origin at its center.

    SUMO's 81 convex collision pieces are loaded from ``tire.npz`` and attached
    one convex-hull shape per piece. The mass, center of mass and inertia are
    SUMO's measured values. Friction is 1.15 sliding, 1.0 torsional and 1e-4
    rolling, with priority 6 and raw MuJoCo contact response as in SUMO.
    """

    friction: float = 1.15
    torsional_friction: float = 1.0
    rolling_friction: float = 1e-4
    contact_priority: int = 6
    solref: tuple[float, float] = (0.02, 1.0)
    solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    color: tuple[float, float, float] = (0.42, 0.42, 0.42)

    def __post_init__(self) -> None:
        if self.friction < 0 or self.torsional_friction < 0 or self.rolling_friction < 0:
            raise ValueError("TireConfig friction coefficients must be nonnegative")
        if len(self.solref) != 2 or len(self.solimp) != 5:
            raise ValueError("TireConfig requires a 2-value solref and 5-value solimp")
        if len(self.color) != 3 or any(not 0.0 <= channel <= 1.0 for channel in self.color):
            raise ValueError("TireConfig color must be an RGB triple in [0, 1]")

    def build(self) -> newton.ModelBuilder:
        # SUMO's measured mass properties: a solid ring's inertia about the axle.
        b, body, root = self._root(inertial=(15.3, (0.0, 0.0, 0.0), (0.57, 0.96, 0.57)))
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        cfg = b.default_shape_cfg.copy()
        cfg.mu = self.friction
        cfg.mu_torsional = self.torsional_friction
        cfg.mu_rolling = self.rolling_friction
        cfg.friction_mode = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
        priority = b.custom_attributes["mujoco:geom_priority"].values
        solref = b.custom_attributes["mujoco:solref"].values
        solref_modes = b.custom_attributes["mujoco:solref_mode"].values
        solimp = b.custom_attributes["mujoco:geom_solimp"].values
        with np.load(TIRE_ASSET) as data:
            vertices = data["vertices"]
            faces = data["faces"]
            vertex_offsets = data["vertex_offsets"]
            face_offsets = data["face_offsets"]
        if len(vertex_offsets) < 2 or len(vertex_offsets) != len(face_offsets):
            raise ValueError("tire.npz must have matching per-piece vertex and face offsets")
        for index in range(len(vertex_offsets) - 1):
            piece = newton.Mesh(
                vertices[vertex_offsets[index]:vertex_offsets[index + 1]],
                faces[face_offsets[index]:face_offsets[index + 1]],
                compute_inertia=False,
            )
            shape = b.add_shape_convex_hull(body, mesh=piece, cfg=cfg, color=self.color)
            priority[shape] = self.contact_priority
            solref[shape] = wp.vec2(*self.solref)
            solref_modes[shape] = SOLREF_MODE_RAW
            solimp[shape] = vec5(*self.solimp)
        b.add_articulation([root])
        return b
