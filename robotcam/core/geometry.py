"""4x4 동차변환, FANUC W/P/R 오일러 변환 등 기본 기하 유틸리티.

단위: 길이 mm, 각도는 함수 이름/인자에 명시 (deg 또는 rad).
FANUC W,P,R 은 고정축 X->Y->Z 회전: R = Rz(r) @ Ry(p) @ Rx(w).
"""
from __future__ import annotations

import numpy as np


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def rot_axis(axis, a: float) -> np.ndarray:
    """로드리게스 회전 (axis 는 정규화되지 않아도 됨)."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def make_tf(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv_tf(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def wpr_to_rot(w: float, p: float, r: float) -> np.ndarray:
    """FANUC W,P,R (deg) -> 3x3 회전행렬."""
    w, p, r = np.radians([w, p, r])
    return rot_z(r) @ rot_y(p) @ rot_x(w)


def rot_to_wpr(R: np.ndarray) -> tuple[float, float, float]:
    """3x3 회전행렬 -> FANUC W,P,R (deg)."""
    sp = -R[2, 0]
    sp = np.clip(sp, -1.0, 1.0)
    p = np.arcsin(sp)
    if abs(np.cos(p)) > 1e-9:
        w = np.arctan2(R[2, 1], R[2, 2])
        r = np.arctan2(R[1, 0], R[0, 0])
    else:  # 짐벌락: w 를 0 으로 두고 r 에 몰아준다
        w = 0.0
        r = np.arctan2(-R[0, 1], R[1, 1])
    return tuple(float(np.degrees(v)) for v in (w, p, r))


def xyzwpr_to_tf(x, y, z, w, p, r) -> np.ndarray:
    return make_tf(wpr_to_rot(w, p, r), [x, y, z])


def tf_to_xyzwpr(T: np.ndarray) -> tuple[float, ...]:
    return (*[float(v) for v in T[:3, 3]], *rot_to_wpr(T[:3, :3]))


def frame_from_z(z, x_hint=(1.0, 0.0, 0.0)) -> np.ndarray:
    """z 축이 주어진 방향인 회전행렬. x 축은 x_hint 를 z 에 수직으로 투영."""
    z = np.asarray(z, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_hint, dtype=float)
    x = x - np.dot(x, z) * z
    if np.linalg.norm(x) < 1e-6:
        alt = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        x = alt - np.dot(alt, z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def pose_from_dict(d: dict | None) -> np.ndarray:
    """{"x":..,"y":..,"z":..,"w":..,"p":..,"r":..} -> 4x4 (누락값은 0)."""
    d = d or {}
    return xyzwpr_to_tf(*(float(d.get(k, 0.0)) for k in "xyzwpr"))
