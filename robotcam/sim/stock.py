"""소재 제거 시뮬레이션 (부호 거리장, SDF 복셀).

F(x) > 0 : 소재 안쪽 (값 = 소재 표면까지 거리의 근사)
공구가 지나갈 때마다 F = min(F, 공구까지의 부호 거리) 로 깎는다.
WORKPIECE 좌표계, mm.
"""
from __future__ import annotations

import numpy as np

from robotcam.cam.operations import Stock
from robotcam.cam.toolpath import MoveType, Toolpath
from robotcam.tools.library import Tool


def tool_sd(P: np.ndarray, tip: np.ndarray, a: np.ndarray, tool: Tool) -> np.ndarray:
    """점들 P 에서 공구(날 길이까지) 표면까지 부호 거리 (공구 안쪽 음수)."""
    rel = P - tip
    h = rel @ a
    rho = np.linalg.norm(rel - h[:, None] * a, axis=1)
    R, L = tool.radius, max(tool.flute_length, tool.radius)
    if tool.type == "ball":
        hc = np.clip(h, R, max(L, R))
        return np.sqrt(rho ** 2 + (h - hc) ** 2) - R
    dr = rho - R
    dh = np.maximum(-h, h - L)
    return np.minimum(np.maximum(dr, dh), 0) + np.sqrt(np.maximum(dr, 0) ** 2 + np.maximum(dh, 0) ** 2)


class StockSim:
    def __init__(self, stock: Stock, res: float = 1.0, margin: float = 2.0):
        self.res = res
        self.lo = np.array([stock.xmin, stock.ymin, stock.zmin]) - margin
        hi = np.array([stock.xmax, stock.ymax, stock.zmax]) + margin
        self.n = np.ceil((hi - self.lo) / res).astype(int) + 1
        self.g = [self.lo[i] + res * np.arange(self.n[i]) for i in range(3)]
        X, Y, Z = np.meshgrid(*self.g, indexing="ij")
        F = np.minimum.reduce([X - stock.xmin, stock.xmax - X, Y - stock.ymin, stock.ymax - Y,
                               Z - stock.zmin, stock.zmax - Z]).astype(np.float32)
        self.F = np.asfortranarray(F)

    # ---- 깎기 ---------------------------------------------------------------
    def stamp(self, tip: np.ndarray, a: np.ndarray, tool: Tool) -> None:
        R, L = tool.radius, max(tool.flute_length, tool.radius)
        ends = np.array([tip, tip + a * L])
        bmin = np.floor((ends.min(0) - R - self.res - self.lo) / self.res).astype(int)
        bmax = np.ceil((ends.max(0) + R + self.res - self.lo) / self.res).astype(int)
        bmin = np.clip(bmin, 0, self.n - 1)
        bmax = np.clip(bmax, 0, self.n - 1)
        if np.any(bmax < bmin):
            return
        sl = tuple(slice(bmin[i], bmax[i] + 1) for i in range(3))
        sub = self.F[sl]
        if sub.size == 0 or float(sub.max()) <= -self.res:
            return
        xx, yy, zz = np.meshgrid(self.g[0][sl[0]], self.g[1][sl[1]], self.g[2][sl[2]], indexing="ij")
        P = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        d = tool_sd(P, tip, a, tool).reshape(sub.shape).astype(np.float32)
        np.minimum(sub, d, out=sub)

    def cut_move(self, p0, p1, a0, a1, tool: Tool) -> None:
        L = float(np.linalg.norm(p1 - p0))
        k = max(int(np.ceil(L / (self.res * 0.8))), 1)
        for s in np.linspace(0.0, 1.0, k + 1)[1:]:
            a = a0 * (1 - s) + a1 * s
            self.stamp(p0 * (1 - s) + p1 * s, a / np.linalg.norm(a), tool)

    def run(self, tp: Toolpath, tool: Tool, callback=None) -> None:
        """공구경로 전체를 깎는다. callback(i) 는 i 번째 이동이 끝난 뒤 호출 (충돌 검사용)."""
        for i in range(1, len(tp.moves)):
            m0, m1 = tp.moves[i - 1], tp.moves[i]
            if m1.type in (MoveType.CUT, MoveType.PLUNGE):
                self.cut_move(m0.pos, m1.pos, m0.axis, m1.axis, tool)
            if callback:
                callback(i)

    # ---- 조회 ---------------------------------------------------------------
    def value(self, P: np.ndarray) -> np.ndarray:
        """점들의 F 값 (최근접 복셀). 격자 밖은 -inf (소재 없음)."""
        idx = np.rint((P - self.lo) / self.res).astype(int)
        inside = np.all((idx >= 0) & (idx < self.n), axis=1)
        out = np.full(len(P), -np.inf, dtype=np.float32)
        if inside.any():
            j = idx[inside]
            out[inside] = self.F[j[:, 0], j[:, 1], j[:, 2]]
        return out
