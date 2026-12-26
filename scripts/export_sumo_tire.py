"""Bake SUMO's compiled Spot tire collision pieces in tire-local coordinates.

Run with the SUMO environment from its checkout:
    pixi run python ../newrl/scripts/export_sumo_tire.py
"""

from pathlib import Path

import mujoco
import numpy as np
from sumo.tasks.spot.spot_tire_upright import SpotTireUpright

output = Path(__file__).resolve().parents[1] / "src/newrl/assets/objects/tire.npz"


def main() -> None:
    model = SpotTireUpright().sim_model
    body = model.body("tire")
    vertices, faces = [], []
    for i in range(body.geomadr[0], body.geomadr[0] + body.geomnum[0]):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):
            continue
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError("Expected a tire mesh")
        mesh = model.geom_dataid[i]
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[i])
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        local = model.mesh_vert[v:v + model.mesh_vertnum[mesh]]
        vertices.append(local @ rotation.reshape(3, 3).T + model.geom_pos[i])
        faces.append(model.mesh_face[f:f + model.mesh_facenum[mesh]])
    np.savez_compressed(
        output, vertices=np.concatenate(vertices).astype(np.float32), faces=np.concatenate(faces),
        vertex_offsets=np.cumsum([0, *map(len, vertices)]), face_offsets=np.cumsum([0, *map(len, faces)]),
    )
    print(output, len(vertices), sum(map(len, vertices)), max(map(len, vertices)))


if __name__ == "__main__":
    main()
