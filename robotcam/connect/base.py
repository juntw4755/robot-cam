"""로봇 연결(실시간 모니터링) 공통 인터페이스.

새 통신 방식(RMI, SNPX, 다른 제조사 등)은 RobotConnection 을 상속해서 추가한다.
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class RobotState:
    timestamp: float                 # 수신 시각 (PC 기준 s)
    joints_deg: np.ndarray           # (6,) 컨트롤러 관절각
    tcp_xyzwpr: np.ndarray | None = None  # (6,) 현재 UF/UT 기준 TCP (제공되는 경우)
    extra_axes_deg: np.ndarray | None = None  # 포지셔너 등 부가축
    in_motion: bool = False
    raw_status: int = 0


class RobotConnection(ABC):
    """폴링 스레드를 돌며 최신 RobotState 를 유지한다. GUI 는 latest() 만 읽으면 된다."""

    def __init__(self):
        self._latest: RobotState | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = False
        self.error: str | None = None

    @abstractmethod
    def _open(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    @abstractmethod
    def _read(self) -> RobotState | None:
        """다음 상태 1개를 읽는다 (블로킹 가능, 타임아웃 시 None)."""

    def start(self) -> None:
        self._open()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._close()

    def _loop(self) -> None:
        while self._running:
            try:
                st = self._read()
            except Exception as e:  # noqa: BLE001 - 연결 오류는 GUI 에 표시
                self.error = str(e)
                time.sleep(0.2)
                continue
            if st is not None:
                with self._lock:
                    self._latest = st

    def latest(self) -> RobotState | None:
        with self._lock:
            return self._latest


class SimulatedConnection(RobotConnection):
    """실제 로봇 없이 화면 연동을 시험하기 위한 가상 연결 (관절각 목록을 재생)."""

    def __init__(self, joint_seq: list[np.ndarray], rate_hz: float = 125.0):
        super().__init__()
        self.seq = [np.asarray(q, float) for q in joint_seq]
        self.dt = 1.0 / rate_hz
        self.i = 0

    def _open(self) -> None:
        self.i = 0

    def _close(self) -> None:
        pass

    def _read(self) -> RobotState | None:
        time.sleep(self.dt)
        if not self.seq:
            return None
        q = self.seq[self.i % len(self.seq)]
        self.i += 1
        return RobotState(time.time(), q, in_motion=True)
