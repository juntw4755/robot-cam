"""가공 작업(Job): 형상 + 소재 + 셀 + 공구 + 공정 목록을 하나로 묶고 전체 파이프라인을 실행한다.

파이프라인: STEP 불러오기 -> 공작물 좌표 배치 -> Z-map -> 공정별 공구경로 ->
           로봇 관절각 계산(도달성/특이점 검사) -> FANUC .LS 출력
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robotcam.cam.operations import (FinishParams, RoughingParams, SemiFinishParams, Stock, finishing_5axis,
                                     roughing, semi_finishing)
from robotcam.cam.toolpath import Toolpath
from robotcam.cam.zmap import ZMap
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver, RobotPath
from robotcam.core.geometry import pose_from_dict
from robotcam.core.mesh import Mesh
from robotcam.io.loaders import load_shape
from robotcam.post.fanuc_ls import FanucPostConfig, post_job
from robotcam.tools.library import ToolLibrary

OP_TYPES = {
    "roughing": (RoughingParams, roughing),
    "semi_finishing": (SemiFinishParams, semi_finishing),
    "finishing_5axis": (FinishParams, finishing_5axis),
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
        )

    @classmethod
    def load(cls, path: str | Path) -> "Job":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")), p.parent)

    # ---- 단계별 실행 -------------------------------------------------------
    def load_part(self, mesh: Mesh | None = None) -> Mesh:
        m = mesh if mesh is not None else load_shape(self.part_path)
        self.mesh = m.transformed(self.part_placement)
        bmin, bmax = self.mesh.bounds()
        s = self.stock_cfg
        if "box" in s:
            self.stock = Stock(*s["box"])
        else:
            self.stock = Stock.around(bmin, bmax, s.get("margin_xy", 5.0), s.get("margin_top", 5.0))
        return self.mesh

    def build_zmap(self) -> ZMap:
        rmax = max((t.radius for t in self.tools.tools), default=5.0) + 2 * self.zmap_resolution
        st = self.stock
        return ZMap.from_mesh(self.mesh, self.zmap_resolution, (st.xmin - rmax, st.ymin - rmax),
                              (st.xmax + rmax, st.ymax + rmax), floor=st.zmin)

    def generate_toolpaths(self, progress=None) -> list[Toolpath]:
        if self.mesh is None:
            self.load_part()
        zmap = self.build_zmap()
        safe_z = self.stock.zmax + self.safe_clearance
        self.toolpaths = []
        for i, op in enumerate(self.operations):
            kind = op["type"]
            prm_cls, fn = OP_TYPES[kind]
            prm = prm_cls(**{k: v for k, v in op.items() if k not in ("type", "positioner_deg")})
            tp = fn(zmap, self.stock, self.tools.get(prm.tool), prm, safe_z)
            tp.positioner_deg = float(op.get("positioner_deg", 0.0))
            self.toolpaths.append(tp)
            if progress:
                progress(i + 1, len(self.operations), tp.name)
        return self.toolpaths

    def solve_robot(self) -> list[RobotPath]:
        self.robot_paths = []
        q_prev = None
        for tp in self.toolpaths:
            solver = PathSolver(self.cell, self.tools.get(tp.tool_number).stickout)
            rp = solver.solve(tp, q_prev)
            ok = [p.q for p in rp.points if p.q is not None]
            q_prev = ok[-1] if ok else q_prev
            self.robot_paths.append(rp)
        return self.robot_paths

    def export(self, out_dir: str | Path) -> list[Path]:
        return post_job(self.cell, self.robot_paths, out_dir, self.post)

    def run(self, out_dir: str | Path) -> list[Path]:
        self.load_part()
        self.generate_toolpaths()
        self.solve_robot()
        return self.export(out_dir)
