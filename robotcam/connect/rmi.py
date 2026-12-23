"""FANUC Remote Motion Interface (RMI, 옵션 R912) 클라이언트.

R-30iB Plus 의 기본 이더넷 포트로 TCP 소켓 + JSON 메시지를 주고받는다 (추가 보드 불필요).

  1) PC -> 로봇:16001  {"Communication": "FRC_Connect"}       -> 응답의 PortNumber (보통 16002) 로 다시 접속
  2) Command    (즉시 응답) : FRC_Initialize, FRC_GetStatus, FRC_ReadError, FRC_Abort, FRC_Pause, FRC_Continue,
                              FRC_Reset, FRC_SetOverRide, FRC_ReadJointAngles, FRC_WriteNumericRegister ...
  3) Instruction(동작 완료 시 응답, SequenceID 로 구분) : FRC_JointMotionJRep, FRC_LinearMotionJRep,
                              FRC_WaitTime, FRC_Call, FRC_SetIOPort ...
     컨트롤러 버퍼는 동시에 8개까지 받는다. 응답이 오면 다음 명령을 보낸다.

주의: 메시지 이름·필드는 FANUC RMI 매뉴얼(B-84184EN) 형식을 따랐다. 컨트롤러 소프트웨어 버전에 따라
일부 이름(특히 I/O, 프로그램 호출)이 다를 수 있으니 실기에서 한 번 확인할 것.
"""
from __future__ import annotations

import json
import queue
import socket
import threading
import time

import numpy as np

from robotcam.connect.base import RobotConnection, RobotState

DEFAULT_PORT = 16001
MAX_IN_FLIGHT = 8


class RMIError(RuntimeError):
    pass


class RMIClient:
    def __init__(self, host: str, port: int = DEFAULT_PORT, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self._buf = b""
        self._reader: threading.Thread | None = None
        self._running = False
        self._cmd_q: dict[str, queue.Queue] = {}
        self._cmd_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self.instr_done: queue.Queue = queue.Queue()   # Instruction 응답 dict
        self.closed_reason: str | None = None

    # ---- 연결 -------------------------------------------------------------
    def connect(self) -> dict:
        s = socket.create_connection((self.host, self.port), timeout=self.timeout)
        s.sendall(b'{"Communication": "FRC_Connect"}\r\n')
        resp = self._read_line_blocking(s)
        s.close()
        if resp.get("ErrorID", 0) != 0:
            raise RMIError(f"FRC_Connect 실패: {resp}")
        port2 = int(resp.get("PortNumber", self.port + 1))
        self.sock = socket.create_connection((self.host, port2), timeout=self.timeout)
        self.sock.settimeout(0.2)
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        return resp

    def close(self) -> None:
        if self.sock is None:
            return
        try:
            self._send({"Communication": "FRC_Disconnect"})
        except OSError:
            pass
        self._running = False
        if self._reader:
            self._reader.join(timeout=1.0)
        try:
            self.sock.close()
        finally:
            self.sock = None

    def _read_line_blocking(self, s: socket.socket) -> dict:
        buf = b""
        end = time.time() + self.timeout
        while b"\n" not in buf:
            if time.time() > end:
                raise RMIError("응답 시간 초과")
            chunk = s.recv(4096)
            if not chunk:
                raise RMIError("연결 끊김")
            buf += chunk
        return json.loads(buf.split(b"\n", 1)[0].decode())

    def _read_loop(self) -> None:
        while self._running:
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                continue
            except OSError as e:
                self.closed_reason = str(e)
                break
            if not chunk:
                self.closed_reason = "로봇 쪽에서 연결을 끊음"
                break
            self._buf += chunk
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode())
                except ValueError:
                    continue
                if "Instruction" in msg:
                    self.instr_done.put(msg)
                else:
                    key = msg.get("Command") or msg.get("Communication") or "?"
                    self._q(key).put(msg)
        self._running = False

    def _q(self, key: str) -> queue.Queue:
        with self._cmd_lock:
            return self._cmd_q.setdefault(key, queue.Queue())

    def _send(self, msg: dict) -> None:
        if self.sock is None:
            raise RMIError("연결되지 않음")
        with self._send_lock:
            self.sock.sendall((json.dumps(msg) + "\r\n").encode())

    @property
    def alive(self) -> bool:
        return self.sock is not None and self._running

    # ---- Command (요청-응답) -------------------------------------------------
    def command(self, name: str, timeout: float | None = None, **fields) -> dict:
        q = self._q(name)
        while not q.empty():
            q.get_nowait()
        self._send({"Command": name, **fields})
        try:
            return q.get(timeout=timeout or self.timeout)
        except queue.Empty:
            raise RMIError(f"{name} 응답 없음 ({self.closed_reason or '시간 초과'})") from None

    def initialize(self) -> dict:
        return self.command("FRC_Initialize", GroupMask=1)

    def status(self) -> dict:
        return self.command("FRC_GetStatus")

    def read_error(self) -> str:
        r = self.command("FRC_ReadError", Count=1)
        return str(r.get("ErrorData", "")).strip()

    def joints(self, group: int = 1) -> np.ndarray:
        r = self.command("FRC_ReadJointAngles", Group=group)
        ja = r.get("JointAngle", {})
        return np.array([float(ja.get(f"J{i}", 0.0)) for i in range(1, 7)])

    def abort(self) -> dict:
        return self.command("FRC_Abort")

    def pause(self) -> dict:
        return self.command("FRC_Pause")

    def resume(self) -> dict:
        return self.command("FRC_Continue")

    def reset(self) -> dict:
        return self.command("FRC_Reset")

    def set_override(self, pct: int) -> dict:
        return self.command("FRC_SetOverRide", Value=int(pct))

    def write_register(self, num: int, value: float) -> dict:
        return self.command("FRC_WriteNumericRegister", RegisterNumber=int(num), RegisterValue=float(value))

    # ---- Instruction (동작) ---------------------------------------------------
    def send_instruction(self, name: str, seq: int, **fields) -> None:
        self._send({"Instruction": name, "SequenceID": int(seq), **fields})


def joint_dict(q) -> dict:
    return {f"J{i + 1}": round(float(v), 4) for i, v in enumerate(q)}


class RMIConnection(RobotConnection):
    """실시간 화면 연동용: RMI 로 관절각과 상태를 주기적으로 읽는다 (동작 명령은 보내지 않음)."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, rate_hz: float = 20.0, client: RMIClient | None = None):
        super().__init__()
        self.client = client or RMIClient(host, port)
        self._own = client is None
        self.dt = 1.0 / rate_hz

    def _open(self) -> None:
        if self._own:
            self.client.connect()

    def _close(self) -> None:
        if self._own:
            self.client.close()

    def _read(self) -> RobotState | None:
        time.sleep(self.dt)
        q = self.client.joints()
        st = self.client.status()
        return RobotState(time.time(), q, in_motion=bool(st.get("RMIMotionStatus", 0)),
                          raw_status=int(st.get("ServoReady", 0)))
