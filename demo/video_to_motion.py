"""Turn a video of someone dancing into a Unitree G1 reference motion for demo/orange_justice.py.

1. extract: MediaPipe's pose landmarker finds 33 body landmarks in 3D (metres, hip-centred) in every frame.
2. retarget: for every frame, solve for the G1's 29 joint angles and pelvis orientation so that each limb
   (upper arms, forearms, thighs, shins, feet, spine, shoulder and hip lines) points the way the dancer's
   does. Limb directions, not positions, because a G1 is not built like a person. The solve runs over all
   frames at once with PyTorch, keeping the motion smooth (and looping) and inside the joint limits.

    .venv/bin/python demo/video_to_motion.py dance.mov --name oj      # → demo/out/oj_motion.npz

The video is only read; nothing from it is stored except the joint angles.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, os.environ.get("WARP_METAL_ROOT", str(ROOT)))

import numpy as np  # noqa: E402

OUT = ROOT / "demo" / "out"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
# MediaPipe world landmarks (x right in the image, y down, z away from the camera) -> robot (x forward, y left, z up),
# for a dancer facing the camera
MP_TO_ROBOT = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], np.float64)


def extract(video: str, fps: float = 30.0):
    """3D landmarks (frames, 33, 3) in the robot's axes, their visibility (frames, 33) and the frame times."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    model = pathlib.Path.home() / ".cache" / "warp-on-metal" / "pose_landmarker_heavy.task"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model)
    opts = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(model)),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=1,
                                        min_pose_detection_confidence=0.3, min_tracking_confidence=0.3)
    cap = cv2.VideoCapture(video)
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps_in / fps))
    pts, vis, ts = [], [], []
    k = 0
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if k % step == 0:
                r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                        int(1000 * k / fps_in))
                if r.pose_world_landmarks:
                    pts.append([[p.x, p.y, p.z] for p in r.pose_world_landmarks[0]])
                    vis.append([p.visibility for p in r.pose_world_landmarks[0]])
                else:
                    pts.append(np.zeros((33, 3)))
                    vis.append(np.zeros(33))
                ts.append(k / fps_in)
            k += 1
    pts = np.asarray(pts) @ MP_TO_ROBOT.T
    return pts, np.asarray(vis), np.asarray(ts)


# segments to match: (G1 joint frame, G1 joint frame) vs (landmark, landmark), weight
# G1 joint indices are Newton joint numbers (= child body numbers); landmarks are MediaPipe's
SEGMENTS = [
    ((16, 19), (11, 13), 1.0), ((19, 20), (13, 15), 1.0),     # left upper arm, forearm
    ((23, 26), (12, 14), 1.0), ((26, 27), (14, 16), 1.0),     # right
    ((1, 4), (23, 25), 1.0), ((4, 5), (25, 27), 1.0),         # left thigh, shin
    ((7, 10), (24, 26), 1.0), ((10, 11), (26, 28), 1.0),      # right
    ((23, 16), (12, 11), 1.0),                                # shoulder line
    ((7, 1), (24, 23), 1.0),                                  # hip line
]
FEET = [(6, (27, 31)), (12, (28, 32))]                        # ankle-roll body's +x vs heel->toe, weak


def _fk_torch(torch, m, root_rot, q):
    """World transforms (B, bodies, 4, 4) and joint-frame positions (B, joints, 3) for root rotations
    (B, 4, 4, at the origin) and joint angles (B, 29)."""
    X_p = m.joint_X_p.numpy().astype(np.float64)
    axis = m.joint_axis.numpy().astype(np.float64)
    parent = m.joint_parent.numpy()
    B = q.shape[0]

    def mat(x):
        p, (qx, qy, qz, qw) = x[:3], x[3:]
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                      [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                      [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return torch.tensor(T, dtype=q.dtype)

    bodies = [root_rot]
    joint_pos = [root_rot[:, :3, 3]]
    for j in range(1, len(parent)):
        Tp = bodies[parent[j]] @ mat(X_p[j])
        joint_pos.append(Tp[:, :3, 3])
        a = torch.tensor(axis[6 + j - 1], dtype=q.dtype)
        th = q[:, j - 1]
        K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=q.dtype)
        R = torch.eye(3, dtype=q.dtype) + torch.sin(th)[:, None, None] * K + (1 - torch.cos(th))[:, None, None] * (K @ K)
        T = torch.zeros(B, 4, 4, dtype=q.dtype)
        T[:, :3, :3], T[:, 3, 3] = R, 1.0
        bodies.append(Tp @ T)
    return torch.stack(bodies, 1), torch.stack(joint_pos, 1)


def _rotvec_to_mat(torch, v):
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = v / th
    K = torch.zeros(v.shape[0], 3, 3, dtype=v.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = torch.eye(3, dtype=v.dtype) + s * K + (1 - c) * (K @ K)
    T = torch.zeros(v.shape[0], 4, 4, dtype=v.dtype)
    T[:, :3, :3], T[:, 3, 3] = R, 1.0
    return T


def retarget(pts, vis, iters=1500, loop=True, smooth=2.0, balance=50.0, log=print):
    """Joint angles (frames, 29) and pelvis quaternions (frames, 4, xyzw) that point the G1's limbs like the dancer's."""
    import torch
    import newton
    import orange_justice as O
    logging.disable(logging.CRITICAL)
    g1, _ = O.g1_free()
    m = g1.finalize(device="cpu")
    lo = torch.tensor(np.asarray(g1.joint_limit_lower[6:], np.float64) + 0.1)
    hi = torch.tensor(np.asarray(g1.joint_limit_upper[6:], np.float64) - 0.1)
    F = len(pts)
    P = torch.tensor(pts)
    V = torch.tensor(vis)
    q = torch.zeros(F, O.ND, dtype=torch.float64)
    q[:, [O.LHP, O.RHP]], q[:, [O.LK, O.RK]] = -0.2, 0.4
    q[:, [O.LE, O.RE]] = 1.0
    q.requires_grad_(True)
    rv = torch.zeros(F, 3, dtype=torch.float64, requires_grad=True)
    frozen = [O.LAR, O.RAR, 19, 20, 21, 26, 27, 28]      # ankle roll and wrists: no landmarks pin them well
    free = torch.ones(O.ND, dtype=torch.float64)
    free[frozen] = 0.0
    opt = torch.optim.Adam([q, rv], lr=0.03)
    mass = torch.tensor(m.body_mass.numpy().astype(np.float64))
    com_local = torch.tensor(m.body_com.numpy().astype(np.float64))
    foot_mid = torch.tensor([0.04, 0.0, 0.0], dtype=torch.float64)   # middle of the sole, ahead of the ankle

    def unit(x):
        return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-9)

    for it in range(iters):
        qq = q * free
        bodies, J = _fk_torch(torch, m, _rotvec_to_mat(torch, rv), qq)
        loss = 0.0
        for (ja, jb), (la, lb), w in SEGMENTS:
            d_r = unit(J[:, jb] - J[:, ja])
            d_h = unit(P[:, lb] - P[:, la])
            c = torch.minimum(V[:, la], V[:, lb])
            loss = loss + w * (c * (d_r - d_h).pow(2).sum(-1)).mean()
        # spine: mid-hips -> mid-shoulders
        d_r = unit(0.5 * (J[:, 16] + J[:, 23]) - 0.5 * (J[:, 1] + J[:, 7]))
        d_h = unit(0.5 * (P[:, 11] + P[:, 12]) - 0.5 * (P[:, 23] + P[:, 24]))
        loss = loss + (d_r - d_h).pow(2).sum(-1).mean()
        for b, (la, lb) in FEET:
            d_r = unit(bodies[:, b, :3, 0])
            d_h = unit(P[:, lb] - P[:, la])
            loss = loss + 0.3 * (d_r - d_h).pow(2).sum(-1).mean()
        # both feet on the floor when the dancer's are: match the height difference between the ankles
        # (in metres; the G1's legs are about as long as a person's)
        loss = loss + 20.0 * ((J[:, 5, 2] - J[:, 11, 2]) - (P[:, 27, 2] - P[:, 28, 2])).pow(2).mean()
        # balance: a person's proportions are not a G1's, and copying a dancer's lean can put the robot's
        # centre of mass outside its feet. Keep it over the middle of the two soles.
        com = ((bodies[:, :, :3, :3] @ com_local[None, :, :, None]).squeeze(-1) + bodies[:, :, :3, 3])
        com = (com * mass[None, :, None]).sum(1) / mass.sum()
        soles = 0.5 * ((bodies[:, 6, :3, :3] @ foot_mid) + bodies[:, 6, :3, 3] + (bodies[:, 12, :3, :3] @ foot_mid) + bodies[:, 12, :3, 3])
        loss = loss + balance * (com[:, :2] - soles[:, :2]).pow(2).sum(-1).mean()
        dq = (torch.roll(qq, -1, 0) - qq) if loop else (qq[1:] - qq[:-1])
        dr = (torch.roll(rv, -1, 0) - rv) if loop else (rv[1:] - rv[:-1])
        loss = loss + smooth * (dq.pow(2).sum(-1).mean() + dr.pow(2).sum(-1).mean())
        loss = loss + 1e-3 * qq.pow(2).sum(-1).mean()
        loss = loss + 10.0 * (torch.relu(lo - qq) + torch.relu(qq - hi)).pow(2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 250 == 0 or it == iters - 1:
            log(f"retarget {it:5d}: loss {loss.item():.4f}")
    with torch.no_grad():
        qq = torch.clamp(q * free, lo, hi).numpy()
        R = _rotvec_to_mat(torch, rv)[:, :3, :3].numpy()
    return qq.astype(np.float32), _mat_to_quat(R).astype(np.float32)


def _mat_to_quat(R):
    """(n, 3, 3) rotation matrices to (n, 4) xyzw quaternions."""
    out = np.zeros((len(R), 4))
    for i, M in enumerate(R):
        t = np.trace(M)
        if t > 0:
            s = 2 * math.sqrt(t + 1)
            out[i] = [(M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, s / 4]
        else:
            k = int(np.argmax(np.diag(M)))
            i1, i2 = (k + 1) % 3, (k + 2) % 3
            s = 2 * math.sqrt(1 + M[k, k] - M[i1, i1] - M[i2, i2])
            v = np.zeros(4)
            v[k] = s / 4
            v[i1] = (M[i1, k] + M[k, i1]) / s
            v[i2] = (M[i2, k] + M[k, i2]) / s
            v[3] = (M[i2, i1] - M[i1, i2]) / s
            out[i] = v
    return out * np.sign(out[:, 3:4] + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--name", default="dance")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--no-loop", action="store_true", help="the clip is not one loop of the dance")
    args = ap.parse_args()
    pts, vis, ts = extract(args.video, args.fps)
    fps = 1.0 / float(np.diff(ts).mean())
    print(f"{len(ts)} frames at {fps:.1f} fps, pose found in {(vis.max(1) > 0).sum()}")
    q, root_rot = retarget(pts, vis, args.iters, loop=not args.no_loop)
    OUT.mkdir(exist_ok=True)
    out = OUT / f"{args.name}_motion.npz"
    np.savez(out, q=q, root_rot=root_rot, fps=fps, loop=not args.no_loop)
    print("wrote", out, f"({len(q) / fps:.2f} s)")


if __name__ == "__main__":
    main()
