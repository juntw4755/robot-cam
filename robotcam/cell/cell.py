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
        cell = cls(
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
        if d.get("layout"):
            cell.apply_layout(d["layout"])
        return cell

    # ---- 바닥 기준 배치 (초기 설정 화면) ---------------------------------------
    def apply_layout(self, lay: dict) -> None:
        """바닥(셀) 좌표로 준 로봇 하단 중심과 인덱스(회전 테이블) 윗면 중심으로 배치를 정한다.

        lay = {"robot_base_floor": {"x","y","z","r"}, "index_center_floor": {"x","y","z","r"}}
        결과 좌표계는 로봇 컨트롤러 WORLD (J1 축, J2 높이 원점) 이므로 LS/RMI 출력은 그대로 쓸 수 있다.
          robot_base_floor : 로봇 베이스 바닥면 중심 (z = 설치면 높이, r = 로봇 정면 방향 각도)
          index_center_floor: 인덱스 테이블 윗면 중심 (z = 테이블 윗면 높이, r = 0° 기준 방향)
        """
        from robotcam.core.geometry import xyzwpr_to_tf

        rb = lay.get("robot_base_floor", {})
        ix = lay.get("index_center_floor", {})
        T_floor_base = xyzwpr_to_tf(rb.get("x", 0), rb.get("y", 0), rb.get("z", 0), 0, 0, rb.get("r", 0))
        T_floor_world = T_floor_base @ make_tf(p=[0.0, 0.0, -self.robot.world_offset_z])
        T_floor_index = xyzwpr_to_tf(ix.get("x", 2000), ix.get("y", 0), ix.get("z", 0), 0, 0, ix.get("r", 0))
        self.robot_base = np.eye(4)
        self.positioner.base = inv_tf(T_floor_world) @ T_floor_index
        self.layout = dict(lay)

    def floor_from_world(self) -> np.ndarray:
        """로봇 WORLD -> 바닥 좌표 (layout 이 없으면 로봇 베이스 바닥면을 원점으로)."""
        lay = getattr(self, "layout", None) or {}
        rb = lay.get("robot_base_floor", {})
        from robotcam.core.geometry import xyzwpr_to_tf

        return xyzwpr_to_tf(rb.get("x", 0), rb.get("y", 0), rb.get("z", 0), 0, 0, rb.get("r", 0)) @ \
            make_tf(p=[0.0, 0.0, -self.robot.world_offset_z])

    def world_from_workpiece(self, positioner_deg: float) -> np.ndarray:
        return self.positioner.table(positioner_deg) @ self.workpiece_on_table

    def flange_to_tcp(self, stickout: float) -> np.ndarray:
        return self.flange_to_spindle @ make_tf(p=[0.0, 0.0, stickout])

    def tcp_to_flange_world(self, T_tcp_world: np.ndarray, stickout: float) -> np.ndarray:
        """WORLD 기준 TCP 포즈 -> 로봇 베이스 기준 플랜지 포즈."""
        return inv_tf(self.robot_base) @ T_tcp_world @ inv_tf(self.flange_to_tcp(stickout))
