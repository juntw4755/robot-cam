"""CAD 가 없는 로봇용 단순화 링크 형상(STL) 생성: python scripts/gen_simple_robot_meshes.py

링크 치수(OPW)만으로 상자·원통을 조합해 만든다. 화면 표시와 대략적인 간섭 검사용이며,
FANUC 공식 CAD 를 링크별 STL 로 나눠 같은 폴더에 넣으면 그대로 교체된다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robotcam.core.mesh import Mesh, box_mesh  # noqa: E402
from robotcam.io.loaders import save_stl  # noqa: E402


def cyl(axis: str, r: float, a0: float, a1: float, c=(0.0, 0.0, 0.0), n: int = 32) -> Mesh:
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([r * np.cos(th), r * np.sin(th)])
    v0 = np.column_stack([ring, np.full(n, a0)])
    v1 = np.column_stack([ring, np.full(n, a1)])
    V = np.vstack([v0, v1, [[0, 0, a0], [0, 0, a1]]])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    perm = {"z": [0, 1, 2], "x": [2, 0, 1], "y": [1, 2, 0]}[axis]
    V = V[:, perm] + np.asarray(c)
    return Mesh(V, np.array(F))


def m20id(out: Path):
    c1, a1, c2, a2, c3, c4 = 425.0, 75.0, 840.0, 215.0, 890.0, 90.0
    parts = {
        "base_link": [box_mesh(-250, -250, 0, 250, 250, 40), cyl("z", 190, 40, 200)],
        "link_1": [cyl("z", 170, -c1 + 200, -120), box_mesh(-150, -170, -160, a1 + 120, 170, 60)],
        "link_2": [cyl("y", 130, -150, 150), box_mesh(-90, -75, 0, 90, 75, c2), cyl("y", 110, -140, 140, (0, 0, c2))],
        "link_3": [cyl("y", 120, -130, 130), box_mesh(-160, -110, -60, 120, 110, a2 + 90)],
        "link_4": [cyl("x", 85, 0, c3 - 120)],
        "link_5": [cyl("y", 60, -70, 70), cyl("x", 55, -60, 40)],
        "link_6": [cyl("x", 40, -c4 + 50, 0)],
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, ms in parts.items():
        save_stl(Mesh.merge(ms), out / f"{name}.stl")


if __name__ == "__main__":
    m20id(Path(__file__).resolve().parents[1] / "robotcam" / "robots" / "meshes" / "fanuc_m20id_25")
    print("ok")
