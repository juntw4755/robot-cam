"""로봇 연결 방식 레지스트리. 설정 파일의 "connection": {"type": ..., ...} 로 선택한다.

새 방식 추가: RobotConnection 을 상속한 클래스를 만들고 register() 로 등록하면
GUI/설정에서 바로 선택할 수 있다 (예: FANUC RMI, Socket Messaging, SNPX, 타사 로봇).
"""
from __future__ import annotations

from typing import Callable

from robotcam.connect.base import RobotConnection, RobotState, SimulatedConnection
from robotcam.connect.rmi import RMIConnection
from robotcam.connect.stream_motion import StreamMotionConnection

_REGISTRY: dict[str, Callable[..., RobotConnection]] = {}


def register(kind: str, factory: Callable[..., RobotConnection]) -> None:
    _REGISTRY[kind] = factory


def available() -> list[str]:
    return sorted(_REGISTRY)


def create_connection(cfg: dict) -> RobotConnection:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in _REGISTRY:
        raise KeyError(f"알 수 없는 연결 방식 '{kind}'. 사용 가능: {available()}")
    return _REGISTRY[kind](**cfg)


register("simulated", SimulatedConnection)
register("stream_motion", StreamMotionConnection)
register("rmi", RMIConnection)

__all__ = ["RobotConnection", "RobotState", "create_connection", "register", "available"]
