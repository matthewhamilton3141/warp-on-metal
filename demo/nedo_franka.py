"""Put the real Franka Panda (MuJoCo Menagerie, Apache-2.0) on NeDO's franka rollout, for rendering.

NeDO's franka data carries only coarse collision hulls of the arm (19 rigid parts: 9 links, 8 finger pads,
the table, a floor slab). This fits the Menagerie model to them:
  1. frame 0: base pose + 7 joint angles + finger opening, so Menagerie's collision meshes overlay NeDO's hulls;
  2. every frame: each link follows its NeDO hull rigidly (Kabsch against frame 0), so the motion is exactly
     the simulated one;
  3. writes <run>/franka_visual.npz: Menagerie's visual meshes (body frames, a shade per part) + per-frame poses,
     which demo/nedo_render.py draws instead of the hulls (--visual).

    .venv/bin/python demo/nedo_franka.py demo/out/nedo/runs/franka
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

ROOT = Path(__file__).resolve().parents[1]
PANDA = ROOT / "demo/out/nedo/menagerie/franka_emika_panda/panda.xml"
LINKS = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand"]
# MuJoCo is z-up, NeDO y-up: nedo = C @ mj
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def body_points(m, body, collision=True, n_box=60):
    """Points on a body's collision (or visual) geometry, in the body frame."""
    pts = []
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name != body:
            continue
        is_col = m.geom_contype[g] > 0 or m.geom_conaffinity[g] > 0
        if is_col != collision:
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        R, p = R.reshape(3, 3), m.geom_pos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = (np.random.default_rng(g).uniform(-1, 1, (n_box, 3))) * m.geom_size[g]
        else:
            continue
        pts.append(v @ R.T + p)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def body_meshes(m, body):
    """Visual meshes of a body in the body frame: list of (vertices, faces, rgba)."""
    out = []
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name != body or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if m.geom_contype[g] > 0 or m.geom_conaffinity[g] > 0:
            continue
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ R.reshape(3, 3).T + m.geom_pos[g]
        f = m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
        mat = m.geom_matid[g]
        rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
        out.append((v.astype(np.float64), f.astype(np.int32), rgba.copy()))
    return out


def kabsch(a, b):
    """R, t minimising |R a + t - b|."""
    ca, cb = a.mean(0), b.mean(0)
    H = (a - ca).T @ (b - cb)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()

    data = np.load(args.run / "rollout.npz")
    body, faces = data["body_positions"].astype(np.float64), data["body_faces"]
    labels = connected_component_labels(faces_to_edges(faces))
    parts = [np.unique(faces[labels[faces[:, 0]] == c]) for c in range(labels.max() + 1)]
    links = parts[:9]                       # link0..link7, hand (NeDO's order)
    pads = parts[9:17]                      # finger pads
    print("parts", [len(p) for p in parts])

    m = mujoco.MjModel.from_xml_path(str(PANDA))
    d = mujoco.MjData(m)
    col = {b: body_points(m, b) for b in LINKS + ["left_finger", "right_finger"]}
    trees = {b: cKDTree(p) for b, p in col.items()}
    bid = {b: m.body(b).id for b in col}

    X0 = body[0]
    hand_c = X0[links[8]].mean(0)
    pad_c = np.array([X0[p].mean(0) for p in pads])
    base_c = X0[links[0]].mean(0)

    def pose(params):
        q = np.zeros(m.nq)
        q[:7] = params[:7]
        q[7] = q[8] = params[7]
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        Rw = rot_y(params[8]) @ C
        tw = params[9:12]
        return {b: (Rw @ d.xmat[bid[b]].reshape(3, 3), Rw @ d.xpos[bid[b]] + tw) for b in col}

    def residual(params):
        P = pose(params)
        res = []
        for k, b in enumerate(LINKS):
            R, t = P[b]
            local = (X0[links[k]] - t) @ R  # NeDO hull points in the body frame
            dist, _ = trees[b].query(local)
            res.append(dist)
        # finger pads: each pad to the nearer finger
        for p in pads:
            dd = []
            for b in ("left_finger", "right_finger"):
                R, t = P[b]
                dd.append(trees[b].query((X0[p] - t) @ R)[0])
            res.append(np.minimum(*dd))
        return np.concatenate(res)

    home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04])
    best = None
    rng = np.random.default_rng(0)
    for trial in range(24):
        q0 = home + (rng.normal(0, 0.6, 8) if trial else 0) * np.r_[np.ones(7), 0]
        for yaw in (0, np.pi / 2, np.pi, -np.pi / 2):
            x0 = np.r_[q0, yaw, base_c - np.array([0, 0.05, 0])]
            if trial and yaw != (trial % 4) * np.pi / 2:
                continue
            r = least_squares(residual, x0, loss="soft_l1", f_scale=0.01, max_nfev=400)
            err = np.sqrt(np.mean(residual(r.x) ** 2))
            if best is None or err < best[0]:
                best = (err, r.x)
    err, params = best
    print(f"frame-0 fit: rms {err * 1000:.1f} mm, q = {np.round(params[:8], 3)}, yaw {np.degrees(params[8]):.0f} deg")

    # per-link world pose at frame 0 from the fit, then follow NeDO's hulls rigidly
    P0 = pose(params)
    groups = {b: links[k] for k, b in enumerate(LINKS)}
    side = {}
    for p in pads:
        dl = np.linalg.norm(X0[p].mean(0) - P0["left_finger"][1])
        dr = np.linalg.norm(X0[p].mean(0) - P0["right_finger"][1])
        side.setdefault("left_finger" if dl < dr else "right_finger", []).append(p)
    for b, ps in side.items():
        groups[b] = np.concatenate(ps)
    F = len(body)
    poses = {b: np.zeros((F, 4, 4)) for b in groups}
    for b, idx in groups.items():
        R0, t0 = P0[b]
        for i in range(F):
            Rk, tk = kabsch(X0[idx], body[i][idx])
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = Rk @ R0, Rk @ t0 + tk
            poses[b][i] = M

    # visual meshes in body frames + per-frame body poses (the renderer composes them)
    verts, tris, shade, owner, offset = [], [], [], [], 0
    names = list(groups)
    for j, b in enumerate(names):
        for v, f, rgba in body_meshes(m, b):
            lum = float(0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2])
            verts.append(v.astype(np.float32))
            tris.append(f + offset)
            shade.append(np.full(len(f), lum, np.float32))
            owner.append(np.full(len(v), j, np.int32))
            offset += len(v)
    out = args.run / "franka_visual.npz"
    np.savez_compressed(out, local=np.concatenate(verts), owner=np.concatenate(owner), faces=np.concatenate(tris),
                        shade=np.concatenate(shade), poses=np.stack([poses[b] for b in names], 1).astype(np.float32),
                        names=np.array(names), fit_rms_mm=err * 1000)
    print(out, "vertices", offset, "triangles", sum(len(t) for t in tris))


if __name__ == "__main__":
    main()
