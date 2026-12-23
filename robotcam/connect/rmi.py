"""FANUC Remote Motion Interface (RMI, 옵션 R912) 클라이언트 — 매뉴얼 B-84184EN/01 기준.

R-30iB Plus 의 기본 이더넷 포트로 TCP 소켓 + JSON 비슷한 ASCII 문자열(끝은 \r\n)을 주고받는다 (추가 보드 불필요).

  1) PC -> 로봇:16001  {"Communication": "FRC_Connect"} -> 응답의 PortNumber 로 다시 접속 (16001 은 이것만)
  2) Command     : 즉시 실행. 앞 명령의 응답이 온 뒤에 다음 명령을 보내야 한다 (매뉴얼 2.3)
                   FRC_Initialize, FRC_Abort, FRC_Pause, FRC_Continue, FRC_ReadError, FRC_GetStatus,
                   FRC_SetOverRide, FRC_Reset, FRC_ReadJointAngles, FRC_WriteDOUT, FRC_ReadDIN ...
  3) Instruction : RMI_MOVE TP 프로그램 끝에 한 줄씩 붙는다. 실행이 끝나면 같은 SequenceID 로 응답.
                   동시에 8개까지 (9번째는 RMIT-028). SequenceID 는 FRC_Initialize 뒤 1 부터 연속.
                   지원 명령: FRC_WaitDIN, FRC_SetUFrame, FRC_SetUTool, FRC_WaitTime, FRC_SetPayLoad,
                   FRC_LinearMotion(Relative), FRC_JointMotion(Relative), FRC_CircularMotion(Relative),
                   FRC_JointMotionJRep, FRC_JointRelativeJRep, FRC_LinearMotionJRep, FRC_LinearRelativeJRep
                   (프로그램 호출, 숫자 레지스터 쓰기, 그룹 2 동작은 없음 — RMI 는 1그룹만 지원, 매뉴얼 1.4.1)
  4) 로봇 -> PC  : {"Communication": "FRC_SystemFault", "SequenceID": n}  (알람으로 RMI_MOVE 일시정지)
                   {"Communication": "FRC_Terminate"}  (60분 무통신)

주의: CNT 동작은 다음 동작이 들어올 때까지 실행되지 않는다. 마지막 동작과, 대기(I/O 등) 직전 동작은 FINE.
     40 ms 보다 짧은 동작은 컨트롤러가 40 ms 로 늘린다 (매뉴얼 1.4.4).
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
        self._reply_q: queue.Queue = queue.Queue()     # Command 응답 (한 번에 하나만 보내므로 순서대로)
        self._cmd_lock = threading.Lock()
        self.system_fault: dict | None = None           # FRC_SystemFault 받은 내용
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
                elif "Communication" in msg:
                    kind = msg["Communication"]
                    if kind == "FRC_SystemFault":
                        self.system_fault = msg
                    elif kind == "FRC_Terminate":
                        self.closed_reason = "로봇이 연결을 종료함 (FRC_Terminate, 장시간 무통신)"
                        self._running = False
                    else:
                        self._reply_q.put(msg)
                else:
                    # 응답 이름은 매뉴얼에도 오타가 있어(FRC_GetUFrameUtool 등) 이름 대신 순서로 맞춘다.
                    # 해석 못 한 요청에는 {"Command": "Unknown"} 이 온다.
                    self._reply_q.put(msg)
        self._running = False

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
        with self._cmd_lock:   # 앞 명령의 응답을 받은 뒤 다음 명령 (매뉴얼 2.3)
            while not self._reply_q.empty():
                self._reply_q.get_nowait()
            self._send({"Command": name, **fields})
            try:
                r = self._reply_q.get(timeout=timeout or self.timeout)
            except queue.Empty:
                raise RMIError(f"{name} 응답 없음 ({self.closed_reason or '시간 초과'})") from None
        if r.get("Command") == "Unknown":
            raise RMIError(f"{name}: 컨트롤러가 해석하지 못한 명령 (ErrorID {r.get('ErrorID')})")
        return r

    def initialize(self) -> dict:
        self.system_fault = None
        return self.command("FRC_Initialize", timeout=max(self.timeout, 10.0))

    def status(self) -> dict:
        return self.command("FRC_GetStatus")

    def read_error(self) -> str:
        r = self.command("FRC_ReadError")
        return str(r.get("ErrorData", "")).strip()

    def joints(self, n: int = 6) -> np.ndarray:
        """현재 관절각. n=7 이면 확장축 J7(인덱스를 1그룹 확장축으로 붙인 경우) 까지."""
        r = self.command("FRC_ReadJointAngles")
        ja = r.get("JointAngle", {})
        return np.array([float(ja.get(f"J{i}", 0.0)) for i in range(1, n + 1)])

    def abort(self) -> dict:
        return self.command("FRC_Abort")

    def pause(self) -> dict:
        return self.command("FRC_Pause")

    def resume(self) -> dict:
        return self.command("FRC_Continue")

    def reset(self) -> dict:
        return self.command("FRC_Reset", timeout=max(self.timeout, 10.0))

    def set_override(self, pct: int) -> dict:
        return self.command("FRC_SetOverRide", Value=int(pct))

    def write_dout(self, port: int, on: bool) -> dict:
        return self.command("FRC_WriteDOUT", PortNumber=int(port), PortValue="ON" if on else "OFF")

    def read_din(self, port: int) -> int:
        return int(self.command("FRC_ReadDIN", PortNumber=int(port)).get("PortValue", 0))

    # ---- Instruction (동작) ---------------------------------------------------
    def send_instruction(self, name: str, seq: int, **fields) -> None:
        self._send({"Instruction": name, "SequenceID": int(seq), **fields})


def joint_dict(q, ext=None) -> dict:
    """{"J1"..."J6"} (+ "J7" 확장축). 확장축이 없으면 J7~J9 는 생략 가능 (매뉴얼 2.4.12)."""
    d = {f"J{i + 1}": round(float(v), 4) for i, v in enumerate(q[:6])}
    if ext is not None:
        d["J7"] = round(float(ext), 4)
    return d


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
