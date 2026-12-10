"""가공 공정: 황삭(Roughing) -> 중삭(Semi-finishing) -> 정삭(5축 법선 Finishing).

모든 경로는 WORKPIECE 좌표계(+Z = 포지셔너 테이블에서 위쪽)에서 계산된다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robotcam.cam.toolpath import MoveType, Toolpath, simplify_polyline
from robotcam.cam.zmap import ZMap, cutter_profile, drop_cutter_rows
from robotcam.tools.library import Tool


@dataclass
class Stock:
    xmin: float
    ymin: float
    zmin: float
    xmax: float
    ymax: float
    zmax: float

    @classmethod
    def around(cls, bmin, bmax, margin_xy: float = 5.0, margin_top: float = 5.0) -> "Stock":
        return cls(bmin[0] - margin_xy, bmin[1] - margin_xy, bmin[2],
                   bmax[0] + margin_xy, bmax[1] + margin_xy, bmax[2] + margin_top)


@dataclass
class RoughingParams:
    tool: int
    allowance: float = 1.0          # 남길 여유 (mm)
    stepdown: float | None = None   # None 이면 공구 조건 사용
    stepover: float | None = None


@dataclass
class SemiFinishParams:
    tool: int
    allowance: float = 0.3
    stepover: float | None = None


@dataclass
class FinishParams:
    tool: int
    allowance: float = 0.0
    stepover: float | None = None
    scallop: float | None = None    # 지정하면 볼엔드밀 스캘럽 높이로 스텝오버 계산
    lead_deg: float = 0.0           # 0 = 공구축이 가공면 법선과 정확히 일치
    max_tilt_deg: float = 75.0      # 이보다 기울어진 면은 이 방향에서 가공하지 않음
    gouge_tol: float = 0.03


def _rows_for(zmap: ZMap, lo: float, hi: float, step: float) -> np.ndarray:
    n = max(int(np.ceil((hi - lo) / step - 1e-9)), 0)
    ys = lo + np.arange(n + 1) * (hi - lo) / max(n, 1)
    _, iy = zmap.index(np.zeros_like(ys), ys)
    return np.unique(iy)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """True 연속 구간 [start, end] 목록."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def _link_safe(zmap: ZMap, a: np.ndarray, b: np.ndarray, R: float, z_link: float) -> bool:
    """a->b 직선을 z_link 높이로 이동할 때 공구(반경 R)가 형상과 간섭하지 않는지 (보수적 검사)."""
    lo = np.minimum(a[:2], b[:2]) - R
    hi = np.maximum(a[:2], b[:2]) + R
    i0, j0 = zmap.index(lo[0], lo[1])
    i1, j1 = zmap.index(hi[0], hi[1])
    region = zmap.z[j0:j1 + 1, i0:i1 + 1]
    return region.size == 0 or float(region.max()) <= z_link + 1e-6


def _emit_segments(tp: Toolpath, segments: list[np.ndarray], zmap: ZMap, tool: Tool, safe_z: float,
                   link_dist: float, axis=(0.0, 0.0, 1.0)) -> None:
    prev_end = None
    for seg in segments:
        idx = simplify_polyline(seg, np.tile(axis, (len(seg), 1)))
        seg = seg[idx]
        start = seg[0]
        direct = (
            prev_end is not None
            and np.linalg.norm(start[:2] - prev_end[:2]) <= link_dist
            and _link_safe(zmap, prev_end, start, tool.radius, min(prev_end[2], start[2]) - 1e-3)
        )
        if direct:
            tp.add(MoveType.CUT, start, axis, tool.feed_mm_min)
        else:
            if prev_end is not None:
                tp.add(MoveType.RETRACT, [prev_end[0], prev_end[1], safe_z], axis, tool.plunge_mm_min)
            tp.add(MoveType.RAPID, [start[0], start[1], safe_z], axis)
            tp.add(MoveType.PLUNGE, start, axis, tool.plunge_mm_min)
        for p in seg[1:]:
            tp.add(MoveType.CUT, p, axis, tool.feed_mm_min)
        prev_end = seg[-1]
    if prev_end is not None:
        tp.add(MoveType.RETRACT, [prev_end[0], prev_end[1], safe_z], axis, tool.plunge_mm_min)


def roughing(zmap: ZMap, stock: Stock, tool: Tool, prm: RoughingParams, safe_z: float) -> Toolpath:
    """Z 레벨 지그재그 황삭. 각 층에서 남길 여유를 지키며 소재를 제거한다."""
    stepdown = prm.stepdown or tool.stepdown
    stepover = prm.stepover or tool.stepover
    tp = Toolpath(f"ROUGH T{tool.number}", tool.number, tool.spindle_rpm)
    rows = _rows_for(zmap, stock.ymin, stock.ymax, stepover)
    ch = drop_cutter_rows(zmap, rows, tool.type, tool.radius, tool.effective_corner_radius) + prm.allowance
    xs = zmap.xs()
    ys = zmap.ys()[rows]
    xmask = (xs >= stock.xmin - 1e-9) & (xs <= stock.xmax + 1e-9)
    zmin = max(float(ch[:, xmask].min()), stock.zmin)
    levels = []
    z = stock.zmax - stepdown
    while z > zmin + 1e-6:
        levels.append(z)
        z -= stepdown
    levels.append(zmin)

    prev = stock.zmax
    for lvl in levels:
        segs = []
        for k, y in enumerate(ys):
            target = np.maximum(ch[k], lvl)
            mask = xmask & (ch[k] < prev - 1e-6)
            for a, b in _runs(mask):
                pts = np.column_stack([xs[a:b + 1], np.full(b - a + 1, y), target[a:b + 1]])
                segs.append(pts if k % 2 == 0 else pts[::-1])
        _emit_segments(tp, segs, zmap, tool, safe_z, link_dist=stepover * 1.5)
        prev = lvl
    return tp


def semi_finishing(zmap: ZMap, stock: Stock, tool: Tool, prm: SemiFinishParams, safe_z: float) -> Toolpath:
    """3축 평행(래스터) 중삭: 공구를 형상에 떨어뜨린 높이 + 여유로 한 번에 따라간다."""
    stepover = prm.stepover or tool.stepover
    tp = Toolpath(f"SEMI T{tool.number}", tool.number, tool.spindle_rpm)
    rows = _rows_for(zmap, stock.ymin, stock.ymax, stepover)
    ch = drop_cutter_rows(zmap, rows, tool.type, tool.radius, tool.effective_corner_radius) + prm.allowance
    xs = zmap.xs()
    xmask = (xs >= stock.xmin - 1e-9) & (xs <= stock.xmax + 1e-9)
    segs = []
    for k, y in zip(range(len(rows)), zmap.ys()[rows]):
        for a, b in _runs(xmask & (ch[k] < stock.zmax)):
            pts = np.column_stack([xs[a:b + 1], np.full(b - a + 1, y), ch[k, a:b + 1]])
            segs.append(pts if k % 2 == 0 else pts[::-1])
    _emit_segments(tp, segs, zmap, tool, safe_z, link_dist=stepover * 1.5)
    return tp


def _tilt(n: np.ndarray, feed_dir: np.ndarray, lead_deg: float) -> np.ndarray:
    if abs(lead_deg) < 1e-9:
        return n
    side = np.cross(n, feed_dir)
    ln = np.linalg.norm(side)
    if ln < 1e-9:
        return n
    side /= ln
    a = np.radians(lead_deg)
    # 로드리게스 회전 (n ⟂ side)
    return n * np.cos(a) + np.cross(side, n) * np.sin(a)


def _gouge_mask(zmap: ZMap, tips: np.ndarray, axes: np.ndarray, tool: Tool, tol: float) -> np.ndarray:
    """공구 끝/공구축 자세에서 주변 형상이 공구 내부로 들어오는지 검사 (True = 간섭)."""
    R = tool.radius
    prof = cutter_profile(tool.type, R, tool.effective_corner_radius)
    k = int(np.ceil(R / zmap.res)) + 1
    ny, nx = zmap.z.shape
    out = np.zeros(len(tips), dtype=bool)
    ix, iy = zmap.index(tips[:, 0], tips[:, 1])
    offs = np.array([(dx, dy) for dy in range(-k, k + 1) for dx in range(-k, k + 1)])
    for i in range(len(tips)):
        jx = np.clip(ix[i] + offs[:, 0], 0, nx - 1)
        jy = np.clip(iy[i] + offs[:, 1], 0, ny - 1)
        sel = zmap.has_part[jy, jx]
        if not sel.any():
            continue
        P = np.column_stack([zmap.x0 + zmap.res * jx[sel], zmap.y0 + zmap.res * jy[sel], zmap.z[jy[sel], jx[sel]]])
        rel = P - tips[i]
        h = rel @ axes[i]
        rho = np.linalg.norm(rel - np.outer(h, axes[i]), axis=1)
        inside = (rho < R - 1e-9) & (h > prof(rho) + tol) & (h < tool.flute_length)
        out[i] = bool(inside.any())
    return out


def finishing_5axis(zmap: ZMap, stock: Stock, tool: Tool, prm: FinishParams, safe_z: float) -> Toolpath:
    """5축 정삭: 공구축을 항상 가공면 법선과 일치시킨다 (lead_deg=0).

    공구 끝점 = 접촉점 + allowance*법선. 볼/플랫 모두 공구축이 법선이면 끝점이 곧 접촉점이다.
    """
    if prm.scallop and tool.type == "ball":
        stepover = 2.0 * np.sqrt(max(2 * tool.radius * prm.scallop - prm.scallop ** 2, 1e-9))
    else:
        stepover = prm.stepover or tool.stepover
    tp = Toolpath(f"FINISH5X T{tool.number}", tool.number, tool.spindle_rpm)
    rows = _rows_for(zmap, stock.ymin, stock.ymax, stepover)
    xs = zmap.xs()
    cos_max = np.cos(np.radians(prm.max_tilt_deg))
    n_gouge = 0
    prev_end = None
    for k, j in enumerate(rows):
        y = zmap.ys()[j]
        nz = zmap.normals[j, :, 2]
        valid = zmap.has_part[j] & (nz >= cos_max)
        for a, b in _runs(valid):
            idx = np.arange(a, b + 1)
            if k % 2:
                idx = idx[::-1]
            S = np.column_stack([xs[idx], np.full(len(idx), y), zmap.z[j, idx]])
            N = zmap.normals[j, idx]
            fdir = np.array([1.0 if k % 2 == 0 else -1.0, 0.0, 0.0])
            A = np.array([_tilt(n, fdir, prm.lead_deg) for n in N])
            T = S + prm.allowance * N
            g = _gouge_mask(zmap, T, A, tool, prm.gouge_tol)
            n_gouge += int(g.sum())
            for c, d in _runs(~g):
                P, Ax = T[c:d + 1], A[c:d + 1]
                if len(P) < 2:
                    continue
                keep = simplify_polyline(P, Ax, tol=0.005, ang_tol_deg=0.5)
                P, Ax = P[keep], Ax[keep]
                approach = P[0] + Ax[0] * 5.0
                if prev_end is not None:
                    tp.add(MoveType.RETRACT, [prev_end[0][0], prev_end[0][1], safe_z], prev_end[1], tool.plunge_mm_min)
                tp.add(MoveType.RAPID, [approach[0], approach[1], safe_z], Ax[0])
                tp.add(MoveType.RAPID, approach, Ax[0])
                tp.add(MoveType.PLUNGE, P[0], Ax[0], tool.plunge_mm_min)
                for p, ax in zip(P[1:], Ax[1:]):
                    tp.add(MoveType.CUT, p, ax, tool.feed_mm_min)
                lift = P[-1] + Ax[-1] * 5.0
                tp.add(MoveType.RETRACT, lift, Ax[-1], tool.plunge_mm_min)
                prev_end = (lift, Ax[-1])
    if prev_end is not None:
        tp.add(MoveType.RETRACT, [prev_end[0][0], prev_end[0][1], safe_z], prev_end[1], tool.plunge_mm_min)
    if n_gouge:
        tp.warnings.append(f"간섭(가우지) 가능성으로 {n_gouge}개 점을 건너뜀. 더 작은 공구 또는 다른 포지셔너 각도로 보완 필요.")
    nsteep = int((zmap.has_part & (zmap.normals[..., 2] < cos_max)).sum())
    if nsteep:
        tp.warnings.append(f"경사 {prm.max_tilt_deg:.0f}° 초과 면 {nsteep}개 격자점은 이 방향에서 정삭하지 않음 (포지셔너 회전 공정 필요).")
    return tp
