"""로봇 모델 정의와 레지스트리.

새 로봇 추가: robots/data/ 에 JSON 파일을 하나 추가하면 자동으로 목록에 나타난다.
현재는 OPW(오프셋 손목, 구면 손목 6축) 기구학을 지원한다 — FANUC/ABB/KUKA/Yaskawa
대부분의 6축 다관절 로봇이 이 형태이다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"


@dataclass
class OPWParams:
    a1: float
    a2: float
    b: float
    c1: float
    c2: float
    c3: float
    c4: float
    offsets_deg: list[float] = field(default_factory=lambda: [0.0] * 6)
    sign_corrections: list[int] = field(default_factory=lambda: [1] * 6)


@dataclass
class RobotModel:
    id: str
    name: str
    manufacturer: str
    opw: OPWParams
    joint_limits_deg: np.ndarray            # (6,2)
    world_offset_z: float = 0.0             # OPW 베이스 -> 컨트롤러 월드 좌표 z 이동
    flange_correction_wpr: tuple = (0.0, 0.0, 0.0)
    j2_j3_coupling: bool = False            # FANUC 계열: 컨트롤러 J3 = 기구학 J3 + J2
    payload_kg: float = 0.0
    reach_mm: float = 0.0
    max_joint_speed_deg_s: list[float] = field(default_factory=lambda: [100.0] * 6)
    source_path: str | None = None          # 정의 JSON 경로 (3D 형상 등 부가 정보 위치)

    @classmethod
    def from_dict(cls, d: dict) -> "RobotModel":
        return cls(
            id=d["id"],
            name=d["name"],
            manufacturer=d.get("manufacturer", ""),
            opw=OPWParams(**d["opw"]),
            joint_limits_deg=np.asarray(d["joint_limits_deg"], dtype=float),
            world_offset_z=float(d.get("world_offset_z", 0.0)),
            flange_correction_wpr=tuple(d.get("flange_correction_wpr", (0, 0, 0))),
            j2_j3_coupling=bool(d.get("j2_j3_coupling", False)),
            payload_kg=float(d.get("payload_kg", 0.0)),
            reach_mm=float(d.get("reach_mm", 0.0)),
            max_joint_speed_deg_s=list(d.get("max_joint_speed_deg_s", [100.0] * 6)),
        )


def list_robots(extra_dirs: list[Path] | None = None) -> dict[str, Path]:
    """사용 가능한 로봇 id -> JSON 경로."""
    out: dict[str, Path] = {}
    for d in [DATA_DIR, *(extra_dirs or [])]:
        for p in sorted(Path(d).glob("*.json")):
            try:
                out[json.loads(p.read_text(encoding="utf-8"))["id"]] = p
            except (KeyError, json.JSONDecodeError):
                continue
    return out


def load_robot(robot_id_or_path: str) -> RobotModel:
    p = Path(robot_id_or_path)
    if not p.suffix == ".json":
        robots = list_robots()
        if robot_id_or_path not in robots:
            raise KeyError(f"알 수 없는 로봇: {robot_id_or_path}. 사용 가능: {list(robots)}")
        p = robots[robot_id_or_path]
    model = RobotModel.from_dict(json.loads(p.read_text(encoding="utf-8")))
    model.source_path = str(p.resolve())
    return model
