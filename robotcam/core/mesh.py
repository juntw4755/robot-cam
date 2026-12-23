"""삼각형 메시 (STEP/STL 에서 테셀레이션된 형상)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    vertices: np.ndarray  # (N,3) float mm
    faces: np.ndarray     # (M,3) int

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]  # (M,3,3)

    def face_normals(self) -> np.ndarray:
        t = self.triangles
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1.0
        return n / ln

    def corner_normals(self, crease_deg: float = 30.0) -> np.ndarray:
        """삼각형 꼭짓점별 부드러운 법선 (M,3,3).

        이웃 면 중 법선 차이가 crease_deg 이내인 면만 면적 가중 평균한다.
        → 곡면은 부드럽게, 모서리(박스 등)는 날카롭게 유지된다.
        """
        t = self.triangles
        fa = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])  # 크기 = 2*면적
        fu = self.face_normals()
        cos_c = np.cos(np.radians(crease_deg))
        M = len(self.faces)
        cv = self.faces.ravel()
        cf = np.repeat(np.arange(M), 3)
        order = np.argsort(cv, kind="stable")
        cv, cf = cv[order], cf[order]
        bounds = np.flatnonzero(np.diff(cv)) + 1
        out = np.empty((M * 3, 3))
        corner_idx = order  # 원래 (face*3+k) 인덱스
        for grp_f, grp_c in zip(np.split(cf, bounds), np.split(corner_idx, bounds)):
            U = fu[grp_f]
            W = (U @ U.T) >= cos_c          # 같은 매끈한 영역에 속하는 이웃
            n = W.astype(float) @ fa[grp_f]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            out[grp_c] = n
        return out.reshape(M, 3, 3)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def transformed(self, T: np.ndarray) -> "Mesh":
        v = self.vertices @ T[:3, :3].T + T[:3, 3]
        return Mesh(v, self.faces.copy())

    @staticmethod
    def merge(meshes: list["Mesh"]) -> "Mesh":
        vs, fs, off = [], [], 0
        for m in meshes:
            vs.append(m.vertices)
            fs.append(m.faces + off)
            off += len(m.vertices)
        if not vs:
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        return Mesh(np.vstack(vs), np.vstack(fs))


def box_mesh(xmin, ymin, zmin, xmax, ymax, zmax) -> Mesh:
    v = np.array([[x, y, z] for z in (zmin, zmax) for y in (ymin, ymax) for x in (xmin, xmax)], dtype=float)
    # 바깥쪽 법선 방향으로 감음
    f = [
        [0, 2, 1], [1, 2, 3],  # bottom (-z)
        [4, 5, 6], [5, 7, 6],  # top (+z)
        [0, 1, 4], [1, 5, 4],  # -y
        [2, 6, 3], [3, 6, 7],  # +y
        [0, 4, 2], [2, 4, 6],  # -x
        [1, 3, 5], [3, 7, 5],  # +x
    ]
    return Mesh(v, np.array(f))
