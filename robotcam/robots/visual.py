"""로봇 3D 형상 (링크별 메시) 과 링크 좌표 계산.

로봇 JSON 의 "visual" 항목:
  mesh_dir      : 메시 폴더 (JSON 파일 기준 상대경로)
  unit_scale    : 메시 단위 -> mm (m 단위 STL 이면 1000)
  base_origin_mm: 컨트롤러 WORLD -> 베이스 링크 원점
  base_mesh     : 베이스 메시
  joints[6]     : URDF 와 같은 방식. origin_mm(부모 링크 기준 관절 위치), axis(회전축), mesh(자식 링크 메시)

관절값은 기구학 모델 값(J2/J3 커플링 해제 후)을 사용한다.
FANUC 공식 CAD 를 링크별 STL 로 나눠 넣으면 그대로 더 정밀한 형상이 표시된다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robotcam.core.geometry import make_tf, rot_axis
from robotcam.core.mesh import Mesh
from robotcam.io.loaders import load_shape
from robotcam.robots.kinematics import OPWKinematics


@dataclass
class VisualJoint:
    origin: np.ndarray
    axis: np.ndarray
    mesh_file: Path | None


class RobotVisual:
    def __init__(self, kin: OPWKinematics, spec: dict, base_dir: Path):
        self.kin = kin
        self.scale = float(spec.get("unit_scale", 1.0))
        mdir = (base_dir / spec.get("mesh_dir", ".")).resolve()
        self.base_tf = make_tf(p=spec.get("base_origin_mm", [0, 0, 0]))
        self.base_mesh_file = mdir / spec["base_mesh"] if spec.get("base_mesh") else None
        self.joints = [VisualJoint(np.asarray(j["origin_mm"], float), np.asarray(j["axis"], float),
                                   mdir / j["mesh"] if j.get("mesh") else None) for j in spec["joints"]]
        self._meshes: list[Mesh | None] | None = None

    @classmethod
    def for_robot(cls, kin: OPWKinematics) -> "RobotVisual | None":
        path = getattr(kin.robot, "source_path", None)
        if not path:
            return None
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if "visual" not in d:
            return None
        return cls(kin, d["visual"], Path(path).parent)

    def meshes(self) -> list[Mesh | None]:
        """[베이스, 링크1..6] 메시 (mm). 처음 호출 시 한 번만 읽는다."""
        if self._meshes is None:
            files = [self.base_mesh_file] + [j.mesh_file for j in self.joints]
            out = []
            for f in files:
                if f is None or not f.exists():
                    out.append(None)
                    continue
                m = load_shape(f)
                out.append(Mesh(m.vertices * self.scale, m.faces))
            self._meshes = out
        return self._meshes

    def link_transforms(self, q_ctrl_deg) -> list[np.ndarray]:
        """컨트롤러 관절각 -> [베이스, 링크1..6] 의 WORLD 기준 4x4."""
        qm = np.radians(self.kin._ctrl_to_model(q_ctrl_deg))
        T = self.base_tf.copy()
        out = [T.copy()]
        for j, q in zip(self.joints, qm):
            T = T @ make_tf(p=j.origin) @ make_tf(rot_axis(j.axis, q))
            out.append(T.copy())
        return out
