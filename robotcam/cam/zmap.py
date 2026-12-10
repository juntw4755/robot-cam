"""Z-map (높이맵) 기반 형상 표현과 공구 형상별 접촉 높이 계산.

Z-map 은 XY 격자에서 위쪽(+Z)에서 보이는 형상의 최고 높이와 면 법선을 저장한다.
포지셔너로 공작물을 돌려 여러 방향에서 가공할 때는 방향마다 Z-map 을 새로 만든다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotcam.core.mesh import Mesh


@dataclass
class ZMap:
    x0: float
    y0: float
    res: float
    z: np.ndarray        # (ny, nx), 형상이 없는 곳은 floor
    normals: np.ndarray  # (ny, nx, 3)
    has_part: np.ndarray  # (ny, nx) bool
    floor: float

    @property
    def shape(self):
        return self.z.shape

    def xs(self) -> np.ndarray:
        return self.x0 + self.res * np.arange(self.z.shape[1])

    def ys(self) -> np.ndarray:
        return self.y0 + self.res * np.arange(self.z.shape[0])

    def index(self, x, y):
        ix = np.rint((np.asarray(x) - self.x0) / self.res).astype(int)
        iy = np.rint((np.asarray(y) - self.y0) / self.res).astype(int)
        return np.clip(ix, 0, self.z.shape[1] - 1), np.clip(iy, 0, self.z.shape[0] - 1)

    @classmethod
    def from_mesh(cls, mesh: Mesh, res: float, xy_min, xy_max, floor: float | None = None) -> "ZMap":
        """메시를 위에서 내려다보며 래스터화 (각 격자점에서 최고 높이)."""
        x0, y0 = float(xy_min[0]), float(xy_min[1])
        nx = int(np.ceil((xy_max[0] - x0) / res)) + 1
        ny = int(np.ceil((xy_max[1] - y0) / res)) + 1
        if floor is None:
            floor = float(mesh.bounds()[0][2])
        z = np.full((ny, nx), -np.inf)
        nrm = np.zeros((ny, nx, 3))
        nrm[..., 2] = 1.0
        tris = mesh.triangles
        fn = mesh.face_normals()
        vn = mesh.corner_normals()  # (M,3,3) 부드러운 법선 보간용
        for t, n, tvn in zip(tris, fn, vn):
            if abs(n[2]) < 1e-9:
                continue  # 수직면은 위에서 보이지 않음
            if n[2] < 0:
                continue  # 아래를 향한 면
            xmin, ymin = t[:, 0].min(), t[:, 1].min()
            xmax, ymax = t[:, 0].max(), t[:, 1].max()
            i0 = max(int(np.ceil((xmin - x0) / res)), 0)
            i1 = min(int(np.floor((xmax - x0) / res)), nx - 1)
            j0 = max(int(np.ceil((ymin - y0) / res)), 0)
            j1 = min(int(np.floor((ymax - y0) / res)), ny - 1)
            if i1 < i0 or j1 < j0:
                continue
            gx = x0 + res * np.arange(i0, i1 + 1)
            gy = y0 + res * np.arange(j0, j1 + 1)
            X, Y = np.meshgrid(gx, gy)
            a, b, c = t
            v0, v1 = b[:2] - a[:2], c[:2] - a[:2]
            den = v0[0] * v1[1] - v1[0] * v0[1]
            if abs(den) < 1e-12:
                continue
            px, py = X - a[0], Y - a[1]
            u = (px * v1[1] - v1[0] * py) / den
            v = (v0[0] * py - px * v0[1]) / den
            inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            if not inside.any():
                continue
            zz = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
            sub = z[j0:j1 + 1, i0:i1 + 1]
            upd = inside & (zz > sub)
            sub[upd] = zz[upd]
            nsub = nrm[j0:j1 + 1, i0:i1 + 1]
            ni = (1 - u - v)[..., None] * tvn[0] + u[..., None] * tvn[1] + v[..., None] * tvn[2]
            ni /= np.maximum(np.linalg.norm(ni, axis=-1, keepdims=True), 1e-12)
            nsub[upd] = ni[upd]
        has = np.isfinite(z)
        z[~has] = floor
        return cls(x0, y0, res, z, nrm, has, floor)


def cutter_profile(tool_type: str, R: float, r: float):
    """반경 d 에서 공구 끝(tip) 기준 공구 하면 높이 h(d)."""
    if tool_type == "flat" or r <= 0:
        return lambda d: np.zeros_like(d)
    if tool_type == "ball":
        return lambda d: R - np.sqrt(np.maximum(R * R - d * d, 0.0))
    flat = R - r

    def bull(d):
        dd = np.maximum(d - flat, 0.0)
        return r - np.sqrt(np.maximum(r * r - dd * dd, 0.0))

    return bull


def drop_cutter_rows(zmap: ZMap, rows: np.ndarray, tool_type: str, R: float, r: float = 0.0) -> np.ndarray:
    """지정한 격자 행(rows, y 인덱스)들의 각 점에 공구를 수직으로 떨어뜨렸을 때 공구 끝 높이.

    반환: (len(rows), nx)
    """
    ny, nx = zmap.z.shape
    k = int(np.ceil(R / zmap.res))
    prof = cutter_profile(tool_type, R, r)
    pad = np.full((ny + 2 * k, nx + 2 * k), zmap.floor)
    pad[k:k + ny, k:k + nx] = zmap.z
    out = np.full((len(rows), nx), -np.inf)
    rows = np.asarray(rows, dtype=int)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            d = zmap.res * np.hypot(dx, dy)
            if d > R + 1e-9:
                continue
            h = float(prof(np.array(d)))
            blk = pad[rows + k + dy][:, k + dx:k + dx + nx]
            np.maximum(out, blk - h, out=out)
    return out
