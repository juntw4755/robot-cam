"""공구 경로 데이터 구조. 좌표는 WORKPIECE 좌표계, 단위 mm.

axis 는 '공구 끝 -> 스핀들' 방향 단위벡터 (3축 가공이면 (0,0,1)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class MoveType(str, Enum):
    RAPID = "rapid"       # 비절삭 이동 (안전 높이)
    PLUNGE = "plunge"     # 진입
    CUT = "cut"           # 절삭
    RETRACT = "retract"   # 후퇴


@dataclass
class Move:
    type: MoveType
    pos: np.ndarray
    axis: np.ndarray
    feed: float  # mm/min (RAPID 는 무시하고 포스트의 rapid 속도 사용)


@dataclass
class Toolpath:
    name: str
    tool_number: int
    spindle_rpm: float
    moves: list[Move] = field(default_factory=list)
    positioner_deg: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def add(self, type_: MoveType, pos, axis=(0.0, 0.0, 1.0), feed: float = 0.0) -> None:
        self.moves.append(Move(MoveType(type_), np.asarray(pos, float), np.asarray(axis, float), float(feed)))

    def positions(self) -> np.ndarray:
        return np.array([m.pos for m in self.moves]) if self.moves else np.zeros((0, 3))

    def axes(self) -> np.ndarray:
        return np.array([m.axis for m in self.moves]) if self.moves else np.zeros((0, 3))

    def cut_length(self) -> float:
        L = 0.0
        for a, b in zip(self.moves, self.moves[1:]):
            if b.type == MoveType.CUT:
                L += float(np.linalg.norm(b.pos - a.pos))
        return L

    def estimated_time_min(self, rapid_mm_min: float = 30000.0) -> float:
        t = 0.0
        for a, b in zip(self.moves, self.moves[1:]):
            d = float(np.linalg.norm(b.pos - a.pos))
            f = rapid_mm_min if b.type == MoveType.RAPID else max(b.feed, 1.0)
            t += d / f
        return t


def simplify_polyline(points: np.ndarray, axes: np.ndarray, tol: float = 0.01, ang_tol_deg: float = 0.5) -> np.ndarray:
    """공차 내 중간점 제거 (로봇 프로그램 포인트 수 절감). 남길 인덱스를 반환."""
    n = len(points)
    if n <= 2:
        return np.arange(n)
    keep = [0]
    cos_tol = np.cos(np.radians(ang_tol_deg))
    anchor = 0
    for i in range(2, n):
        a, b = points[anchor], points[i]
        seg = b - a
        L = np.linalg.norm(seg)
        mids = points[anchor + 1:i]
        if L < 1e-12:
            dev = np.linalg.norm(mids - a, axis=1).max()
        else:
            u = seg / L
            rel = mids - a
            dev = np.linalg.norm(rel - np.outer(rel @ u, u), axis=1).max()
        adev = (axes[anchor + 1:i + 1] @ axes[anchor]).min()
        if dev > tol or adev < cos_tol:
            keep.append(i - 1)
            anchor = i - 1
    keep.append(n - 1)
    return np.array(keep)
