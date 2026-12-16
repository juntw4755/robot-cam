"""공구 라이브러리 및 공구별 가공 조건.

머시닝센터 CAM 과 같은 방식으로 공구마다 회전수/이송/절입량/스텝오버를 지정한다.
JSON 파일로 저장/불러오기 한다.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Tool:
    number: int                       # 공구 번호 (자동 공구 교환 시 포켓 번호)
    name: str
    type: str = "flat"                # flat | ball | bull
    diameter: float = 10.0            # mm
    corner_radius: float = 0.0        # bull 의 코너 R (ball 은 자동으로 D/2)
    flutes: int = 2
    flute_length: float = 30.0
    stickout: float = 60.0            # 스핀들 기준면 -> 공구 끝 길이 (TCP 계산에 사용)
    holder_diameter: float = 40.0
    holder_length: float = 60.0       # 간섭 검사용 홀더 길이 (돌출길이 위쪽)
    # 가공 조건
    spindle_rpm: float = 18000.0
    feed_mm_min: float = 3000.0
    plunge_mm_min: float = 1000.0
    stepdown: float = 5.0             # 축방향 절입 (ap)
    stepover: float = 5.0             # 반경방향 절입 (ae)
    comment: str = ""

    @property
    def radius(self) -> float:
        return self.diameter / 2.0

    @property
    def effective_corner_radius(self) -> float:
        if self.type == "ball":
            return self.radius
        if self.type == "bull":
            return min(self.corner_radius, self.radius)
        return 0.0

    def chipload(self) -> float:
        """날당 이송 (mm/tooth)."""
        return self.feed_mm_min / max(self.spindle_rpm * self.flutes, 1e-9)

    @staticmethod
    def feed_from_chipload(rpm: float, flutes: int, fz: float) -> float:
        return rpm * flutes * fz


@dataclass
class ToolLibrary:
    tools: list[Tool] = field(default_factory=list)

    def get(self, number: int) -> Tool:
        for t in self.tools:
            if t.number == number:
                return t
        raise KeyError(f"공구 번호 {number} 없음")

    def add(self, tool: Tool) -> None:
        if any(t.number == tool.number for t in self.tools):
            raise ValueError(f"공구 번호 {tool.number} 중복")
        self.tools.append(tool)

    def to_list(self) -> list[dict]:
        return [asdict(t) for t in self.tools]

    @classmethod
    def from_list(cls, items: list[dict]) -> "ToolLibrary":
        return cls([Tool(**d) for d in items])

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"tools": self.to_list()}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ToolLibrary":
        return cls.from_list(json.loads(Path(path).read_text(encoding="utf-8"))["tools"])
