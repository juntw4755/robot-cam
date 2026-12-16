"""공구 경로 -> 로봇 관절각 변환 (여유자유도 해소 포함).

5축 공구 경로는 공구축 둘레 회전(spin) 1자유도가 남는다. 6축 로봇은 이 자유도를 이용해
관절 한계/특이점을 피하고 관절 이동량이 최소가 되도록 spin 각을 선택한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from robotcam.cam.toolpath import Toolpath
from robotcam.cell.cell import Cell
from robotcam.core.geometry import frame_from_z, inv_tf, make_tf, rot_z


@dataclass
class RobotPoint:
    q: np.ndarray | None          # 컨트롤러 관절각 deg, None = 도달 불가
    T_tcp_world: np.ndarray
    spin_deg: float
    positioner_deg: float


@dataclass
class RobotPath:
    toolpath: Toolpath
    points: list[RobotPoint] = field(default_factory=list)

    @property
    def unreachable(self) -> list[int]:
        return [i for i, p in enumerate(self.points) if p.q is None]

    def discontinuities(self, max_deg_per_mm: float = 2.0, min_deg: float = 15.0) -> list[int]:
        """절삭/진입 중 관절이 급변하는 지점 (로봇 자세 전환이 필요해 가공면에 흔적이 남을 수 있음)."""
        out = []
        mv = self.toolpath.moves
        for i in range(1, len(self.points)):
            a, b = self.points[i - 1].q, self.points[i].q
            if a is None or b is None or mv[i].type.value in ("rapid",):
                continue
            dist = float(np.linalg.norm(mv[i].pos - mv[i - 1].pos))
            jump = float(np.max(np.abs(b - a)))
            if jump > max(min_deg, max_deg_per_mm * dist):
                out.append(i)
        return out


def fanuc_config(cell: Cell, q: np.ndarray) -> str:
    """FANUC CONFIG 문자열 (근사). ROBOGUIDE 로 반드시 검증할 것."""
    kin = cell.kin
    qm = np.radians(kin._ctrl_to_model(q))
    th = qm * kin.signs - kin.offsets
    psi3 = np.arctan2(kin.p.a2, kin.p.c3)
    flip = "F" if q[4] < 0 else "N"
    up = "U" if np.sin(th[2] + psi3) >= 0 else "D"
    wc, _ = kin._wrist_center_and_R0c(th)
    toward = "T" if wc[0] * np.cos(th[0]) + wc[1] * np.sin(th[0]) >= 0 else "B"
    turns = [int(np.floor((q[j] + 180.0) / 360.0)) for j in (0, 3, 5)]
    return f"{flip} {up} {toward}, {turns[0]}, {turns[1]}, {turns[2]}"


class PathSolver:
    def __init__(self, cell: Cell, stickout: float, spin_step_deg: float = 10.0,
                 max_joint_jump_deg: float = 20.0, x_hint=(0.0, 0.0, 1.0), q_home=None):
        self.cell = cell
        self.stickout = stickout
        self.spin_step = spin_step_deg
        self.max_jump = max_joint_jump_deg
        self.x_hint = np.asarray(x_hint, float)
        lim = cell.kin.limits
        self.q_home = np.asarray(q_home, float) if q_home is not None else np.array([0, 0, 0, 0, -90, 0], float)
        self.weights = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.3])
        _ = lim

    def tcp_world(self, pos, axis, positioner_deg, spin_deg) -> np.ndarray:
        W = self.cell.world_from_workpiece(positioner_deg)
        p = W[:3, :3] @ pos + W[:3, 3]
        z = -(W[:3, :3] @ axis)  # TCP z = 공구가 소재를 향하는 방향
        R = frame_from_z(z, self.x_hint) @ rot_z(np.radians(spin_deg))
        return make_tf(R, p)

    def _solve(self, T_tcp, q_ref):
        Tf = self.cell.tcp_to_flange_world(T_tcp, self.stickout)
        return self.cell.kin.ik(Tf, q_ref)

    def _wraps(self, q):
        """J4/J6 는 ±360° 가 같은 자세: 한계 안의 다른 표현도 후보로 (한계에서 먼 쪽을 고를 수 있게)."""
        lim = self.cell.kin.limits
        out = [q]
        for j in (3, 5):
            for qq in list(out):
                for d in (-360.0, 360.0):
                    v = qq.copy()
                    v[j] += d
                    if lim[j, 0] <= v[j] <= lim[j, 1]:
                        out.append(v)
        return out

    def _cost(self, q, q_ref, conf_ref=None):
        c = float(np.sum(self.weights * np.abs(q - q_ref)))
        c += 5.0 / (abs(np.sin(np.radians(q[4]))) + 0.05)  # 손목 특이점 회피 (약하게)
        conf = fanuc_config(self.cell, q)
        if conf_ref is not None and conf[:5] != conf_ref:
            c += 1000.0  # 자세(Flip/Up/Toward) 변경은 최후의 수단
        if conf[4] == "B":
            c += 5000.0  # 로봇이 뒤로 젖혀 머리 위로 넘어가는 자세는 피한다
        if conf[2] == "D":
            c += 2000.0  # 팔꿈치 아래 자세도 피한다
        lim = self.cell.kin.limits
        room = np.minimum(q - lim[:, 0], lim[:, 1] - q)
        c += float(np.sum(np.clip(15.0 - room, 0, None))) * 50.0  # 관절 한계 15° 안쪽은 피한다
        return c

    def solve(self, tp: Toolpath, q_start=None) -> RobotPath:
        out = RobotPath(tp)
        q_prev = np.asarray(q_start, float) if q_start is not None else None
        spin_prev = 0.0
        spins_all = np.arange(-180.0, 180.0, self.spin_step)
        for mv in tp.moves:
            best = None
            if q_prev is not None:
                T = self.tcp_world(mv.pos, mv.axis, tp.positioner_deg, spin_prev)
                sols = self._solve(T, q_prev)
                lim = self.cell.kin.limits
                if (sols and np.max(np.abs(sols[0] - q_prev)) <= self.max_jump
                        and np.all(np.minimum(sols[0] - lim[:, 0], lim[:, 1] - sols[0]) > 10.0)):
                    best = (sols[0], T, spin_prev)
            if best is None:
                ref = q_prev if q_prev is not None else self.q_home
                conf_ref = fanuc_config(self.cell, ref)[:5] if q_prev is not None else None
                cands = []
                for s in spins_all:
                    T = self.tcp_world(mv.pos, mv.axis, tp.positioner_deg, s)
                    for q in self._solve(T, ref):
                        for qv in self._wraps(q):
                            cands.append((self._cost(qv, ref, conf_ref), qv, T, s))
                if cands:
                    _, q, T, s = min(cands, key=lambda c: c[0])
                    best = (q, T, s)
            if best is None:
                T = self.tcp_world(mv.pos, mv.axis, tp.positioner_deg, spin_prev)
                out.points.append(RobotPoint(None, T, spin_prev, tp.positioner_deg))
                continue
            q, T, s = best
            out.points.append(RobotPoint(q, T, s, tp.positioner_deg))
            q_prev, spin_prev = q, s
        return out


def world_to_uframe(cell: Cell, T_world: np.ndarray) -> np.ndarray:
    return inv_tf(cell.uframe) @ inv_tf(cell.robot_base) @ T_world
