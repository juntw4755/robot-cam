"""충돌·관절 한계·특이점 검사.

검사 대상 몸체 (점 구름으로 근사):
  - 공구 홀더  : 공구 돌출길이 위 holder_length 구간, 지름 holder_diameter
  - 스핀들     : 홀더 위 ~ 플랜지, 지름 spindle_diameter
  - 로봇 링크  : 링크 3D 메시의 정점 (링크 1~6)
검사 상대:
  - 소재 (가공 진행에 따라 깎인 상태, StockSim)
  - 포지셔너 테이블 (원판)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from robotcam.cell.cell import Cell
from robotcam.cell.solver import RobotPath
from robotcam.core.geometry import inv_tf
from robotcam.robots.visual import RobotVisual
from robotcam.sim.stock import StockSim
from robotcam.tools.library import Tool


def _cylinder_points(r: float, h0: float, h1: float, n_ring: int = 24, step: float = 5.0) -> np.ndarray:
    """z 축 원통 표면 점 (반경 r, z = h0..h1)."""
    th = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    zs = np.arange(h0, h1 + 1e-9, step)
    ring = np.column_stack([r * np.cos(th), r * np.sin(th)])
    pts = [np.column_stack([ring, np.full(n_ring, z)]) for z in zs]
    # 바닥면(앞쪽 원판)도 포함
    for rr in np.linspace(0, r, 4)[:-1]:
        pts.append(np.column_stack([rr * np.cos(th), rr * np.sin(th), np.full(n_ring, h0)]))
    return np.vstack(pts)


@dataclass
class CheckSettings:
    spindle_diameter: float = 100.0
    spindle_length: float | None = None  # 홀더 위 스핀들 몸체 길이. None = 플랜지까지 거리로 추정 (동축 장착)
    table_half_size: float | None = None  # 정사각 테이블 판의 반폭. 주면 원판 대신 사각 판으로 검사
    stock_tol: float = 0.5           # 소재 안으로 이만큼 들어가면 충돌
    table_radius: float = 250.0      # 포지셔너 테이블 원판 반경
    table_tol: float = 1.0
    every: int = 1                   # n 번째 이동마다 검사
    wrist_deg: float = 10.0          # |J5| 이 값 미만 = 손목 특이점 근접
    elbow_deg: float = 10.0          # 팔꿈치가 펴짐/접힘 근접
    shoulder_mm: float = 150.0       # 손목 중심이 J1 축에 이 거리 안
    limit_margin_deg: float = 5.0    # 관절 한계까지 여유
    riser_radius: float = 25.0       # 받침대(라이저) 반경. 높이 = 셀의 workpiece_on_table Z


@dataclass
class OpReport:
    name: str
    n_points: int
    collisions: Counter = field(default_factory=Counter)   # 몸체 -> 충돌 이동 수
    first_collision: dict = field(default_factory=dict)    # 몸체 -> 이동 번호
    unreachable: int = 0
    discontinuities: int = 0
    near_wrist: int = 0
    near_elbow: int = 0
    near_shoulder: int = 0
    near_limit: int = 0
    min_abs_j5: float = 180.0
    positioner_deg: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.collisions and not self.unreachable and not self.discontinuities

    def lines(self) -> list[str]:
        s = [f"{self.name} (포지셔너 {self.positioner_deg:g}°, {self.n_points}점)"]
        if self.collisions:
            for k, v in self.collisions.items():
                s.append(f"  충돌: {k} {v}곳 (첫 위치 #{self.first_collision[k]})")
        else:
            s.append("  충돌: 없음")
        s.append(f"  도달 불가 {self.unreachable}, 절삭 중 자세 급변 {self.discontinuities}, "
                 f"손목 특이점 근접 {self.near_wrist} (최소 |J5| {self.min_abs_j5:.1f}°), "
                 f"팔꿈치 {self.near_elbow}, 어깨 {self.near_shoulder}, 관절 한계 근접 {self.near_limit}")
        return s


def singularity_flags(cell: Cell, q: np.ndarray, cs: CheckSettings) -> tuple[bool, bool, bool, bool]:
    kin = cell.kin
    qm = np.radians(kin._ctrl_to_model(q))
    th = qm * kin.signs - kin.offsets
    psi3 = np.arctan2(kin.p.a2, kin.p.c3)
    wrist = abs(q[4]) < cs.wrist_deg
    elbow = abs(np.sin(th[2] + psi3)) < np.sin(np.radians(cs.elbow_deg))
    wc, _ = kin._wrist_center_and_R0c(th)
    shoulder = np.hypot(wc[0], wc[1]) < cs.shoulder_mm
    lim = kin.limits
    near_limit = bool(np.any(q < lim[:, 0] + cs.limit_margin_deg) or np.any(q > lim[:, 1] - cs.limit_margin_deg))
    return wrist, bool(elbow), bool(shoulder), near_limit


def kinematic_report(cell: Cell, rp: RobotPath, cs: CheckSettings | None = None) -> OpReport:
    cs = cs or CheckSettings()
    rep = OpReport(rp.toolpath.name, len(rp.points), positioner_deg=rp.toolpath.positioner_deg)
    rep.unreachable = len(rp.unreachable)
    rep.discontinuities = len(rp.discontinuities())
    for p in rp.points:
        if p.q is None:
            continue
        w, e, s, lim = singularity_flags(cell, p.q, cs)
        rep.near_wrist += w
        rep.near_elbow += e
        rep.near_shoulder += s
        rep.near_limit += lim
        rep.min_abs_j5 = min(rep.min_abs_j5, abs(float(p.q[4])))
    return rep


class CollisionChecker:
    def __init__(self, cell: Cell, cs: CheckSettings | None = None):
        self.cell = cell
        self.cs = cs or CheckSettings()
        self.visual = RobotVisual.for_robot(cell.kin)
        self.link_pts = []
        if self.visual is not None:
            for i, m in enumerate(self.visual.meshes()):
                if i == 0 or m is None:
                    continue  # 베이스는 움직이지 않음
                v = m.vertices
                if len(v) > 800:
                    v = v[:: int(np.ceil(len(v) / 800))]
                self.link_pts.append((f"로봇 링크{i}", i, v))

    def _tool_bodies(self, tool: Tool) -> list[tuple[str, np.ndarray]]:
        """TCP 좌표계(공구 끝 원점, +Z = 스핀들 쪽) 기준 몸체 점들.

        주의: TCP 의 +Z 는 소재 쪽이므로 스핀들 쪽은 -Z.
        """
        h_holder0 = tool.stickout
        h_holder1 = tool.stickout + tool.holder_length
        if self.cs.spindle_length is not None:
            flange = h_holder1 + self.cs.spindle_length
        else:
            flange = tool.stickout + float(np.linalg.norm(self.cell.flange_to_spindle[:3, 3]))
        holder = _cylinder_points(tool.holder_diameter / 2, h_holder0, h_holder1, step=4.0)
        spindle = _cylinder_points(self.cs.spindle_diameter / 2, h_holder1, max(flange, h_holder1 + 1), step=8.0)
        flip = np.array([1.0, 1.0, -1.0])
        return [("툴홀더", holder * flip), ("스핀들", spindle * flip)]

    def check(self, rp: RobotPath, tool: Tool, stock: StockSim | None, rep: OpReport | None = None) -> OpReport:
        cs = self.cs
        rep = rep or kinematic_report(self.cell, rp, cs)
        bodies = self._tool_bodies(tool)
        W = self.cell.world_from_workpiece(rp.toolpath.positioner_deg)
        Wi = inv_tf(W)
        Tt = self.cell.positioner.table(rp.toolpath.positioner_deg)
        Tti = inv_tf(Tt)

        riser_h = float(self.cell.workpiece_on_table[2, 3])
        riser_xy = self.cell.workpiece_on_table[:2, 3]

        def check_move(i: int) -> None:
            if i % cs.every:
                return
            pt = rp.points[i]
            if pt.q is None:
                return
            groups = []
            T = pt.T_tcp_world
            for name, P in bodies:
                groups.append((name, P @ T[:3, :3].T + T[:3, 3]))
            if self.link_pts:
                Ls = self.visual.link_transforms(pt.q)
                for name, li, V in self.link_pts:
                    Tl = self.cell.robot_base @ Ls[li]
                    groups.append((name, V @ Tl[:3, :3].T + Tl[:3, 3]))
            for name, Pw in groups:
                hit = None
                if stock is not None:
                    Pk = Pw @ Wi[:3, :3].T + Wi[:3, 3]
                    if np.any(stock.value(Pk) > cs.stock_tol):
                        hit = f"{name}-소재"
                if hit is None:
                    Pt = Pw @ Tti[:3, :3].T + Tti[:3, 3]
                    if cs.table_half_size is not None:
                        inside = (np.abs(Pt[:, 0]) < cs.table_half_size) & (np.abs(Pt[:, 1]) < cs.table_half_size)
                    else:
                        inside = np.hypot(Pt[:, 0], Pt[:, 1]) < cs.table_radius
                    if np.any((Pt[:, 2] < -cs.table_tol) & (Pt[:, 2] > -60.0) & inside):
                        hit = f"{name}-포지셔너 테이블"
                if hit is None and riser_h > cs.table_tol:
                    if np.any((Pt[:, 2] > 0) & (Pt[:, 2] < riser_h - cs.table_tol)
                              & (np.hypot(Pt[:, 0] - riser_xy[0], Pt[:, 1] - riser_xy[1]) < cs.riser_radius)):
                        hit = f"{name}-받침대"
                if hit:
                    rep.collisions[hit] += 1
                    rep.first_collision.setdefault(hit, i)

        if stock is not None:
            stock.run(rp.toolpath, tool, check_move)
        else:
            for i in range(len(rp.points)):
                check_move(i)
        return rep
