"""가공 작업(Job): 형상 + 소재 + 셀 + 공구 + 공정 목록을 하나로 묶고 전체 파이프라인을 실행한다.

파이프라인: STEP 불러오기 -> 공작물 좌표 배치 -> Z-map -> 공정별 공구경로 ->
           로봇 관절각 계산(도달성/특이점 검사) -> FANUC .LS 출력
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robotcam.cam.operations import (FinishParams, MachiningLimits, RoughingParams, SemiFinishParams, Stock, finishing_5axis,
                                     roughing, semi_finishing)
from robotcam.cam.toolpath import Toolpath
from robotcam.cam.zmap import ZMap
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver, RobotPath
from robotcam.core.geometry import frame_from_z, inv_tf, make_tf, pose_from_dict
from robotcam.core.mesh import Mesh
from robotcam.io.loaders import load_shape
from robotcam.post.fanuc_ls import FanucPostConfig, post_job
from robotcam.tools.library import ToolLibrary

OP_TYPES = {
    "roughing": (RoughingParams, roughing),
    "semi_finishing": (SemiFinishParams, semi_finishing),
    "finishing_5axis": (FinishParams, finishing_5axis),
    "rest_finishing_5axis": (FinishParams, finishing_5axis),  # 잔삭: ref_tool 이 못 깎은 곳만
}


@dataclass
class Job:
    part_path: Path | None
    part_placement: np.ndarray
    stock_cfg: dict
    cell: Cell
    tools: ToolLibrary
    operations: list[dict]
    post: FanucPostConfig
    zmap_resolution: float = 0.5
    safe_clearance: float = 20.0
    tessellation_mm: float = 0.02
    part_scale: float = 1.0       # 형상 크기 배율 (0.5 = 절반)
    auto_center: bool = False     # True: 형상을 테이블 중심/윗면에 자동 배치
    check: dict = field(default_factory=dict)  # 충돌 검사 설정 (sim.collision.CheckSettings 필드)
    mesh: Mesh | None = None
    stock: Stock | None = None
    toolpaths: list[Toolpath] = field(default_factory=list)
    robot_paths: list[RobotPath] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict, base_dir: Path | None = None) -> "Job":
        base_dir = base_dir or Path.cwd()
        part = d.get("part")
        return cls(
            part_path=(base_dir / part) if part else None,
            part_placement=pose_from_dict(d.get("part_placement")),
            stock_cfg=d.get("stock", {}),
            cell=Cell.from_dict(d.get("cell", {})),
            tools=ToolLibrary.from_list(d.get("tools", [])),
            operations=d.get("operations", []),
            post=FanucPostConfig.from_dict(d.get("post")),
            zmap_resolution=float(d.get("zmap_resolution", 0.5)),
            safe_clearance=float(d.get("safe_clearance", 20.0)),
            tessellation_mm=float(d.get("tessellation_mm", 0.02)),
            part_scale=float(d.get("part_scale", 1.0)),
            auto_center=bool(d.get("auto_center", False)),
            check=dict(d.get("check", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Job":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), p.parent)

    # ---- 단계별 실행 -------------------------------------------------------
    def load_part(self, mesh: Mesh | None = None) -> Mesh:
        m = mesh if mesh is not None else load_shape(self.part_path, self.tessellation_mm, 0.1)
        if self.part_scale != 1.0:
            m = Mesh(m.vertices * self.part_scale, m.faces)  # 원점 기준 균일 축소/확대
        self.mesh = m.transformed(self.part_placement)
        if self.auto_center:
            # 형상 바닥 중심을 공작물 원점(테이블 중심)에 맞춘다
            bmin, bmax = self.mesh.bounds()
            base = float(self.stock_cfg.get("margin_bottom", 0.0))  # 소재 바닥 ~ 형상 바닥 (고정용 여유)
            off = -np.array([(bmin[0] + bmax[0]) / 2, (bmin[1] + bmax[1]) / 2, bmin[2] - base])
            self.mesh = Mesh(self.mesh.vertices + off, self.mesh.faces)
        bmin, bmax = self.mesh.bounds()
        s = self.stock_cfg
        if "box" in s:
            self.stock = Stock(*s["box"])
        else:
            self.stock = Stock.around(bmin, bmax, s.get("margin_xy", 5.0), s.get("margin_top", 5.0))
            self.stock.zmin -= float(s.get("margin_bottom", 0.0)) if not self.auto_center else 0.0
            if self.auto_center:
                self.stock.zmin = 0.0
        return self.mesh

    def build_zmap(self) -> ZMap:
        rmax = max((t.radius for t in self.tools.tools), default=5.0) + 2 * self.zmap_resolution
        st = self.stock
        return ZMap.from_mesh(self.mesh, self.zmap_resolution, (st.xmin - rmax, st.ymin - rmax),
                              (st.xmax + rmax, st.ymax + rmax), floor=st.zmin)

    def approach_axis_world(self, approach: str) -> np.ndarray:
        """공정 방향: 공구축(공구 끝 -> 스핀들) 의 WORLD 방향.

        top : 위에서 (WORLD +Z)
        side: 옆에서, 포지셔너 -> 로봇 쪽 수평 방향 (로봇이 수평으로 공구를 넣는다)
        """
        if approach == "top":
            return np.array([0.0, 0.0, 1.0])
        if approach == "side":
            v = self.cell.robot_base[:3, 3] - self.cell.positioner.base[:3, 3]
            v[2] = 0.0
            n = np.linalg.norm(v)
            return v / n if n > 1e-9 else np.array([-1.0, 0.0, 0.0])
        raise ValueError(f"알 수 없는 approach: {approach}")

    def setup_frame(self, positioner_deg: float, approach: str) -> np.ndarray:
        """공정 좌표계 M (WORKPIECE 기준): +Z = 공구축 방향. CAM 은 M 에서 '위에서 아래로' 계산한다."""
        W = self.cell.world_from_workpiece(positioner_deg)
        a = W[:3, :3].T @ self.approach_axis_world(approach)
        up = W[:3, :3].T @ np.array([0.0, 0.0, 1.0])
        x_hint = up if abs(float(np.dot(up, a))) < 0.9 else np.array([1.0, 0.0, 0.0])
        return make_tf(frame_from_z(a, x_hint))

    def _add_retreat(self, tp: Toolpath, key, stock_m: Stock, safe_z: float, to_m: np.ndarray, corners_wp) -> None:
        """공정 시작/끝에 후퇴점 추가: 포지셔너가 돌 때 소재 모서리가 공구에 닿지 않는 거리까지 물러난다."""
        if not tp.moves:
            return
        from robotcam.cam.toolpath import MoveType

        ax_p = to_m[:3, :3] @ self.cell.positioner.base[:3, 3] + to_m[:3, 3]
        ax_d = to_m[:3, :3] @ self.cell.positioner.base[:3, 2]
        Mi = to_m @ self.cell.world_from_workpiece(key[0])  # WORKPIECE -> M
        cm = corners_wp @ Mi[:3, :3].T + Mi[:3, 3]

        def dist_axis(p):
            v = p - ax_p
            return float(np.linalg.norm(v - np.dot(v, ax_d) * ax_d))

        r_swept = max(dist_axis(c) for c in cm) + self.cell.positioner.retreat_margin

        def retreat_of(p):
            q = np.array([p[0], p[1], max(safe_z, p[2])])
            for _ in range(200):
                if dist_axis(q) >= r_swept or abs(ax_d[2]) > 0.99:
                    break
                q[2] += 10.0
            if abs(ax_d[2]) > 0.99:
                q[2] = max(q[2], safe_z + 30.0)
            return q

        first, last = tp.moves[0], tp.moves[-1]
        tp.moves.insert(0, type(first)(MoveType.RAPID, retreat_of(first.pos), first.axis.copy(), 0.0))
        tp.add(MoveType.RAPID, retreat_of(last.pos), last.axis)

    def _default_depth(self, kind: str, tool) -> float:
        """소재 면에서 최대 가공 깊이 기본값.

        황삭: 공구 돌출길이 - 10 mm (홀더가 소재에 닿지 않도록).
        중삭: 황삭이 파낸 깊이까지 (그보다 깊은 곳은 소재가 남아 있음). 단 자기 공구의 돌출길이 - 10 mm 를
              넘지 않는다 (짧은 공구로 깊이 들어가면 홀더가 형상에 닿음). 정삭은 간섭 검사로 대신한다.
        """
        rough = [self.tools.get(o["tool"]).stickout - 10.0 for o in self.operations if o["type"] == "roughing"]
        if kind == "roughing" or not rough:
            return tool.stickout - 10.0
        return min(max(rough), tool.stickout - 10.0)

    def generate_toolpaths(self, progress=None) -> list[Toolpath]:
        if self.mesh is None:
            self.load_part()
        self.toolpaths = []
        cache: dict = {}
        to_m_cache: dict = {}
        st = self.stock
        corners = np.array([[x, y, z] for x in (st.xmin, st.xmax) for y in (st.ymin, st.ymax) for z in (st.zmin, st.zmax)])
        rmax = max((t.radius for t in self.tools.tools), default=5.0) + 2 * self.zmap_resolution
        for i, op in enumerate(self.operations):
            kind = op["type"]
            theta = float(op.get("positioner_deg", 0.0))
            approach = op.get("approach", "top")
            prm_cls, fn = OP_TYPES[kind]
            prm = prm_cls(**{k: v for k, v in op.items() if k not in ("type", "positioner_deg", "approach", "max_depth")})
            tool = self.tools.get(prm.tool)
            key = (round(theta, 6), approach)
            if key not in cache:
                M = self.setup_frame(theta, approach)
                Mi = inv_tf(M)
                c = corners @ Mi[:3, :3].T + Mi[:3, 3]
                stock_m = Stock(*c.min(axis=0), *c.max(axis=0))
                zmap = ZMap.from_mesh(self.mesh.transformed(Mi), self.zmap_resolution,
                                      (stock_m.xmin - rmax, stock_m.ymin - rmax),
                                      (stock_m.xmax + rmax, stock_m.ymax + rmax), floor=stock_m.zmin)
                # 포지셔너 테이블 보호 평면, 회전축 평면 (M 좌표)
                W = self.cell.world_from_workpiece(theta)
                to_m = Mi @ inv_tf(W)
                T = self.cell.positioner.table(theta)
                keepout = [(to_m[:3, :3] @ T[:3, 3] + to_m[:3, 3], to_m[:3, :3] @ T[:3, 2])]
                base = float(self.stock_cfg.get("margin_bottom", 0.0)) if self.auto_center else 0.0
                if base > 0:  # 고정용 받침 윗면 보호 (공구 끝이 받침 윗면 아래로 내려가지 않음)
                    pb = T[:3, 3] + T[:3, 2] * base
                    keepout.append((to_m[:3, :3] @ pb + to_m[:3, 3], to_m[:3, :3] @ T[:3, 2], True))
                floor = None
                if approach == "side":
                    floor = float((to_m[:3, :3] @ self.cell.positioner.base[:3, 3] + to_m[:3, 3])[2])
                cache[key] = (M, stock_m, zmap, keepout, floor)
                to_m_cache[key] = to_m
            M, stock_m, zmap, keepout, floor = cache[key]
            safe_z = stock_m.zmax + self.safe_clearance
            if kind in ("roughing", "semi_finishing"):
                limits = MachiningLimits(floor_z=floor, keepout=keepout,
                                         max_depth=float(op.get("max_depth", self._default_depth(kind, tool))))
                tp = fn(zmap, stock_m, tool, prm, safe_z, limits)
            else:
                limits = MachiningLimits(floor_z=floor, keepout=keepout,
                                         max_depth=op.get("max_depth"),  # 정삭: 깊이 제한 대신 공구·홀더 간섭 검사
                                         up=to_m_cache[key][:3, :3] @ np.array([0.0, 0.0, 1.0]),
                                         min_axis_up=float(op.get("min_axis_up", -0.3)))
                # 다른 정삭 공정들의 공구축 방향 (M 좌표) -> 면마다 가장 잘 맞는 방향 하나에서만 정삭
                others = []
                for o in self.operations:
                    if o is op or o["type"] != kind:
                        continue
                    Mo = self.setup_frame(float(o.get("positioner_deg", 0.0)), o.get("approach", "top"))
                    others.append(M[:3, :3].T @ Mo[:3, 2])
                rest_ref = self.tools.get(prm.ref_tool) if prm.ref_tool is not None else None
                tp = fn(zmap, stock_m, tool, prm, safe_z, limits, others, rest_ref)
            self._add_retreat(tp, key, stock_m, safe_z, to_m_cache[key], corners)
            for mv in tp.moves:  # M -> WORKPIECE
                mv.pos = M[:3, :3] @ mv.pos + M[:3, 3]
                mv.axis = M[:3, :3] @ mv.axis
            tp.positioner_deg = theta
            if approach != "top" or theta:
                tp.name = f"{tp.name} {approach.upper()} {theta:g}"
            self.toolpaths.append(tp)
            if progress:
                progress(i + 1, len(self.operations), tp.name)
        return self.toolpaths

    def solve_robot(self, auto_avoid: bool = False, deltas=(0, 15, -15, 30, -30, 45, -45, 60, -60),
                    log=None) -> list[RobotPath]:
        """공구경로 -> 로봇 관절각.

        auto_avoid=True: 공정마다 포지셔너 각도를 base+delta 로 바꿔 보며 (공구경로는 공작물 기준이라 그대로)
        도달 불가 > 절삭 중 자세 급변 > 손목 특이점 근접 순으로 가장 좋은 각도를 고른다.
        6축 로봇 + 공구축 수직 조건에서는 공구축 둘레 회전만으로는 손목 특이점(J5≈0)을 피할 수 없으므로,
        포지셔너 회전으로 로봇이 공구를 잡는 방향 자체를 바꾸는 방식이다.
        """
        from dataclasses import replace as _replace

        from robotcam.sim.collision import CheckSettings, CollisionChecker, kinematic_report

        cs = CheckSettings(**self.check)
        # 포지셔너 각도 탐색 때는 테이블·받침대 충돌도 본다 (소재 충돌은 verify 에서). 5점마다 검사해 빠르게.
        table_chk = CollisionChecker(self.cell, _replace(cs, every=5)) if auto_avoid else None
        full_chk = CollisionChecker(self.cell, _replace(cs, every=1)) if auto_avoid else None
        self.robot_paths = []
        q_prev = None
        lo, hi = self.cell.positioner.limits_deg
        for tp in list(self.toolpaths):
            tp_orig = tp
            solver = PathSolver(self.cell, self.tools.get(tp.tool_number).stickout)
            base = tp.positioner_deg
            cands = []
            for d in (deltas if auto_avoid else (0,)):
                ang = base + d
                if not lo <= ang <= hi:
                    continue
                tp.positioner_deg = ang
                rp = solver.solve(tp, q_prev)
                rep = kinematic_report(self.cell, rp, cs)
                hits = 0
                if table_chk is not None and not rep.unreachable:
                    hits = sum(table_chk.check(rp, self.tools.get(tp.tool_number), None, rep).collisions.values())
                score = (rep.unreachable * 1000 + hits * 500 + rep.discontinuities * 20 + rep.near_wrist * 0.05
                         + rep.near_limit * 0.05 + abs(d) * 0.01)
                if log:
                    log(f"  {tp.name}: 포지셔너 {ang:g}° -> 도달불가 {rep.unreachable}, 테이블충돌 {hits}, "
                        f"자세급변 {rep.discontinuities}, 손목근접 {rep.near_wrist}")
                cands.append((score, ang, rp))
                if rep.unreachable == 0 and hits == 0 and rep.discontinuities == 0 and rep.near_wrist == 0:
                    break
            cands.sort(key=lambda c: c[0])
            if not auto_avoid:
                _, ang, rp = cands[0]
            else:
                # 5점마다 본 결과로 고른 각도를, 특이점 회피(공구 기울임)까지 적용한 뒤 모든 점으로 다시 확인.
                # 테이블·받침대에 닿으면 다음 후보 각도로 넘어간다.
                chosen = None
                for _, ang_c, rp_c in cands[:4]:
                    tp_orig.positioner_deg = ang_c
                    rp_a = self._avoid_singular(tp_orig, rp_c, solver, q_prev, cs, log)
                    rep_a = kinematic_report(self.cell, rp_a, cs)
                    full = full_chk.check(rp_a, self.tools.get(tp.tool_number), None, rep_a)
                    hits_a = sum(full.collisions.values())
                    if log and hits_a:
                        log(f"  {tp.name}: 포지셔너 {ang_c:g}° 전체 점 검사에서 테이블·받침대 충돌 {hits_a} -> 다른 각도 시도")
                    if chosen is None or hits_a < chosen[0]:
                        chosen = (hits_a, ang_c, rp_a)
                    if hits_a == 0:
                        break
                _, ang, rp = chosen
                tp = rp.toolpath
                self.toolpaths[self.toolpaths.index(tp_orig)] = tp
            tp_orig.positioner_deg = ang
            tp.positioner_deg = ang
            for pnt in rp.points:
                pnt.positioner_deg = ang
            ok = [p.q for p in rp.points if p.q is not None]
            q_prev = ok[-1] if ok else q_prev
            self.robot_paths.append(rp)
        return self.robot_paths

    def _avoid_singular(self, tp, rp, solver, q_prev, cs, log=None):
        """포지셔너로 못 피한 특이점: 볼엔드밀 미소 기울임 -> 남은 자세 급변은 공중 자세 전환."""
        from robotcam.cell.avoid import ball_tilt, split_at_flips
        from robotcam.sim.collision import kinematic_report

        def score(r):
            k = kinematic_report(self.cell, r, cs)
            return k.unreachable * 1000 + k.discontinuities * 20 + k.near_wrist * 0.05, k

        tool = self.tools.get(tp.tool_number)
        cands = [(tp, rp)]
        k0 = kinematic_report(self.cell, rp, cs)
        if not k0.discontinuities and not k0.near_wrist:
            return rp
        if tool.type == "ball" and k0.near_wrist:
            res = ball_tilt(tp, rp, solver, tool.radius, wrist_deg=cs.wrist_deg, q_start=q_prev)
            if res is not None:
                cands.append(res)
        best = None
        for i, (t, r) in enumerate(cands):
            s, k = score(r)
            if k.discontinuities:
                res = split_at_flips(t, r, solver, self.safe_clearance, q_start=q_prev)
                if res is not None:
                    s2, k2 = score(res[1])
                    if s2 < s and k2.unreachable <= k.unreachable:
                        t, r, s, k = res[0], res[1], s2, k2
            if log:
                log(f"  {tp.name}: {'볼엔드밀 기울임' if i else '기울임 없음'} + 공중 자세 전환 -> "
                    f"자세급변 {k.discontinuities}, 손목근접 {k.near_wrist} (최소 |J5| {k.min_abs_j5:.1f}°)")
            if best is None or s < best[0]:
                best = (s, r)
        rp = best[1]
        return rp

    def verify(self, stock_res: float = 1.0, cs=None, log=None):
        """충돌(툴홀더·스핀들·로봇 vs 깎이는 소재·포지셔너 테이블) + 관절 한계 + 특이점 검사. 공정 순서대로 소재를 깎아 나간다."""
        from robotcam.sim.collision import CheckSettings, CollisionChecker
        from robotcam.sim.stock import StockSim

        cs = cs or CheckSettings(**self.check)
        sim = StockSim(self.stock, stock_res)
        chk = CollisionChecker(self.cell, cs)
        reports = []
        for rp in self.robot_paths:
            rep = chk.check(rp, self.tools.get(rp.toolpath.tool_number), sim)
            reports.append(rep)
            if log:
                for line in rep.lines():
                    log(line)
        self.stock_sim = sim
        return reports

    def export(self, out_dir: str | Path) -> list[Path]:
        return post_job(self.cell, self.robot_paths, out_dir, self.post)

    def run(self, out_dir: str | Path) -> list[Path]:
        self.load_part()
        self.generate_toolpaths()
        self.solve_robot()
        return self.export(out_dir)
