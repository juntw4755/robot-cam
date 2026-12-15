"""특이점 자동 회피 (경로 수정).

6축 로봇 + 공구축 고정(동축 스핀들)에서는 공구축 둘레 회전(spin)으로 손목 특이점(J5≈0)을 피할 수 없다.
그래서 세 단계를 쓴다 (Job.solve_robot(auto_avoid=True)):

1. 포지셔너 각도 탐색 (job.py) : 로봇이 공구를 잡는 방향 자체를 바꾼다.
2. 볼엔드밀 미소 기울임 (ball_tilt) : 볼 중심을 고정한 채 공구축만 몇 도 기울이면
   깎이는 면(볼 구 자체)은 바뀌지 않는다. J5 가 0 근처인 구간에서만 부드럽게 기울였다가 되돌린다.
   평엔드밀은 기울이면 형상이 바뀌므로 적용하지 않는다.
3. 공중 자세 전환 (split_at_flips) : 그래도 남은 절삭 중 자세 급변은 그 지점에서 경로를 끊고
   후퇴 -> (공중에서 J 동작으로 자세 전환) -> 재진입 하도록 바꾼다. 가공면에 흔적이 남지 않는다.
"""
from __future__ import annotations

import numpy as np

from robotcam.cam.toolpath import Move, MoveType, Toolpath
from robotcam.cell.solver import PathSolver, RobotPath


def _rodrigues(v: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(rotvec))
    if th < 1e-12:
        return v
    k = rotvec / th
    return v * np.cos(th) + np.cross(k, v) * np.sin(th) + k * float(k @ v) * (1 - np.cos(th))


def _perp_basis(a: np.ndarray):
    h = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, h)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _clusters(flags: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def ball_tilt(tp: Toolpath, rp: RobotPath, solver: PathSolver, radius: float,
              wrist_deg: float = 10.0, max_tilt_deg: float = 12.0, ramp: int = 15,
              q_start=None) -> tuple[Toolpath, RobotPath] | None:
    """볼엔드밀 경로에서 |J5| < wrist_deg 인 구간만 공구축을 기울여 다시 푼다. 개선 없으면 None."""
    n = len(tp.moves)
    flags = np.array([p.q is not None and abs(float(p.q[4])) < wrist_deg
                      and tp.moves[i].type != MoveType.RAPID for i, p in enumerate(rp.points)])
    if not flags.any():
        return None
    rot = np.zeros((n, 3))
    w = np.zeros(n)
    for a, b in _clusters(flags):
        c = (a + b) // 2
        mv = tp.moves[c]
        ref = rp.points[c - 1].q if c > 0 and rp.points[c - 1].q is not None else rp.points[c].q
        u, v = _perp_basis(mv.axis)
        best = None
        for ang in np.radians(np.arange(0, 360, 30)):
            k = np.cos(ang) * u + np.sin(ang) * v
            rv = k * np.radians(max_tilt_deg)
            ax = _rodrigues(mv.axis, rv)
            ctr = mv.pos + radius * mv.axis
            for s in np.arange(-180, 180, 20.0):
                T = solver.tcp_world(ctr - radius * ax, ax, tp.positioner_deg, s)
                for q in solver._solve(T, ref):
                    sc = abs(float(q[4])) - 0.02 * float(np.max(np.abs(q - ref)))
                    if best is None or sc > best[0]:
                        best = (sc, k)
        if best is None:
            continue
        lo, hi = max(0, a - ramp), min(n - 1, b + ramp)
        for i in range(lo, hi + 1):
            wi = 1.0 if a <= i <= b else (1 - (a - i) / (ramp + 1) if i < a else 1 - (i - b) / (ramp + 1))
            if wi > w[i]:
                w[i] = wi
                rot[i] = best[1] * np.radians(max_tilt_deg) * wi
    new = Toolpath(tp.name, tp.tool_number, tp.spindle_rpm, positioner_deg=tp.positioner_deg,
                   warnings=list(tp.warnings))
    for i, mv in enumerate(tp.moves):
        if w[i] > 0 and mv.type != MoveType.RAPID:
            # 공구축 기준 회전벡터를 현재 축에 수직으로 다시 투영 (구간 내 축이 조금씩 달라서)
            rv = rot[i] - mv.axis * float(rot[i] @ mv.axis)
            if np.linalg.norm(rv) > 1e-9:
                rv *= np.linalg.norm(rot[i]) / np.linalg.norm(rv)
            ax = _rodrigues(mv.axis, rv)
            ax /= np.linalg.norm(ax)
            ctr = mv.pos + radius * mv.axis
            new.moves.append(Move(mv.type, ctr - radius * ax, ax, mv.feed))
        else:
            new.moves.append(Move(mv.type, mv.pos.copy(), mv.axis.copy(), mv.feed))
    new.warnings.append(f"특이점 회피: {int(flags.sum())}점 부근에서 볼엔드밀 축을 최대 {max_tilt_deg:g}° 기울임 "
                        "(볼 중심 고정 -> 가공 형상 동일)")
    return new, solver.solve(new, q_start)


def split_at_flips(tp: Toolpath, rp: RobotPath, solver: PathSolver, clearance: float,
                   q_start=None) -> tuple[Toolpath, RobotPath] | None:
    """절삭 중 자세 급변 지점에서 후퇴 -> 공중 자세 전환 -> 재진입으로 바꾼다. 급변이 없으면 None."""
    disc = set(rp.discontinuities())
    if not disc:
        return None
    new = Toolpath(tp.name, tp.tool_number, tp.spindle_rpm, positioner_deg=tp.positioner_deg,
                   warnings=list(tp.warnings))
    for i, mv in enumerate(tp.moves):
        if i in disc:
            pv = tp.moves[i - 1]
            feed = mv.feed
            new.moves.append(Move(MoveType.RETRACT, pv.pos + pv.axis * clearance, pv.axis.copy(), feed))
            new.moves.append(Move(MoveType.RAPID, mv.pos + mv.axis * clearance, mv.axis.copy(), 0.0))
            new.moves.append(Move(MoveType.PLUNGE, mv.pos.copy(), mv.axis.copy(), feed * 0.5))
            if mv.type in (MoveType.PLUNGE, MoveType.RETRACT):
                continue
        new.moves.append(Move(mv.type, mv.pos.copy(), mv.axis.copy(), mv.feed))
    new.warnings.append(f"특이점 회피: 절삭 중 자세 급변 {len(disc)}곳을 공중 자세 전환(후퇴 -> J 동작 -> 재진입)으로 변경")
    return new, solver.solve(new, q_start)
