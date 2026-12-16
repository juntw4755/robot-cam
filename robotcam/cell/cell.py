"""로봇 가공 셀: 로봇 + 스핀들(엔드이펙터) + 1축 포지셔너 + 공작물.

좌표계 (모두 4x4, mm):
  WORLD         : 로봇 컨트롤러 WORLD 좌표계
  POSITIONER    : 포지셔너 베이스. 회전축 = 로컬 Z
  TABLE(angle)  : POSITIONER @ Rz(angle)  (회전 테이블 면)
  WORKPIECE     : TABLE @ workpiece_on_table   <- CAM 경로는 이 좌표계에서 계산
  UFRAME        : TP 프로그램의 사용자 좌표계 (WORLD 기준)
  SPINDLE       : 플랜지 기준 스핀들 기준면, +Z = 공구가 나가는 방향
  TCP           : SPINDLE @ Tz(stickout)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from robotcam.core.geometry import inv_tf, make_tf, pose_from_dict, rot_z
from robotcam.robots.kinematics import OPWKinematics
from robotcam.robots.model import RobotModel, load_robot


@dataclass
class Positioner:
    base: np.ndarray = field(default_factory=lambda: make_tf(p=[2000.0, 0.0, -400.0]))
    limits_deg: tuple = (-360.0, 360.0)
    group: int = 2           # FANUC 모션 그룹 번호
    name: str = "1-axis positioner"
    retreat_margin: float = 50.0   # 포지셔너 회전 전 후퇴 여유 (소재 회전 반경 + 이 값)

    def table(self, angle_deg: float) -> np.ndarray:
        return self.base @ make_tf(rot_z(np.radians(angle_deg)))


@dataclass
class Cell:
    robot: RobotModel
    positioner: Positioner = field(default_factory=Positioner)
    robot_base: np.ndarray = field(default_factory=lambda: np.eye(4))      # WORLD 기준 (보통 단위행렬)
    flange_to_spindle: np.ndarray = field(default_factory=lambda: make_tf(p=[0.0, 0.0, 250.0]))
    workpiece_on_table: np.ndarray = field(default_factory=lambda: np.eye(4))
    uframe: np.ndarray = field(default_factory=lambda: np.eye(4))
    uframe_num: int = 1
    utool_num: int = 1

    def __post_init__(self):
        self.kin = OPWKinematics(self.robot)

    @classmethod
    def from_dict(cls, d: dict) -> "Cell":
        pos = d.get("positioner", {})
        return cls(
            robot=load_robot(d.get("robot", "fanuc_r2000ic_165f")),
            positioner=Positioner(
                base=pose_from_dict(pos.get("base", {"x": 2000, "z": -400})),
                limits_deg=tuple(pos.get("limits_deg", (-360, 360))),
                group=int(pos.get("group", 2)),
            ),
            robot_base=pose_from_dict(d.get("robot_base")),
            flange_to_spindle=pose_from_dict(d.get("flange_to_spindle", {"z": 250})),
            workpiece_on_table=pose_from_dict(d.get("workpiece_on_table")),
            uframe=pose_from_dict(d.get("uframe")),
            uframe_num=int(d.get("uframe_num", 1)),
            utool_num=int(d.get("utool_num", 1)),
        )

    def world_from_workpiece(self, positioner_deg: float) -> np.ndarray:
        return self.positioner.table(positioner_deg) @ self.workpiece_on_table

    def flange_to_tcp(self, stickout: float) -> np.ndarray:
        return self.flange_to_spindle @ make_tf(p=[0.0, 0.0, stickout])

    def tcp_to_flange_world(self, T_tcp_world: np.ndarray, stickout: float) -> np.ndarray:
        """WORLD 기준 TCP 포즈 -> 로봇 베이스 기준 플랜지 포즈."""
        return inv_tf(self.robot_base) @ T_tcp_world @ inv_tf(self.flange_to_tcp(stickout))
