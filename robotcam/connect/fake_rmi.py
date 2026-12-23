"""모의 FANUC 제어기 (RMI 서버) — 실제 로봇 없이 '동작 → 정지 → 알람' 흐름을 시험한다.

RMI 매뉴얼 B-84184EN/01 의 동작을 흉내 낸다.
  * 16001 역할 포트에서 FRC_Connect 를 받고 두 번째 포트 번호를 돌려준다.
  * Command 는 즉시 응답. 매뉴얼에 없는 Command/Instruction 은 {"Command": "Unknown"} 으로 돌려준다.
  * Instruction 은 최대 8개까지 받는다 (넘으면 RMIT-028). SequenceID 가 1 부터 연속이 아니면 RMIT-029 + HOLD.
  * CNT 동작은 다음 Instruction 이 들어올 때까지 실행하지 않는다 (FINE 이 아니면 마지막 동작이 멈춰 있음).
  * 관절 동작은 관절별 최대 속도와 속도 % 로 걸리는 시간을 계산하고 time_scale 배 빠르게 진행한다.
  * 관절 한계를 넘는 목표는 MOTN-017 알람. fault_at_seq 번째 동작에서 지정한 알람을 낸다.
  * 알람이 나면 FRC_SystemFault 패킷을 보내고 서보 OFF.
  * estop() 으로 비상정지(SRVO-001)를 언제든 걸 수 있다.
  * din_rules = {DO번호: (DI번호, 지연초)} : DO 가 ON 되면 지연 뒤 DI 를 ON (외부 장치 흉내), OFF 면 DI OFF.
  * ext_limits=(lo, hi) 이면 확장축 J7 (인덱스를 1그룹 확장축으로 연결한 경우) 을 받는다.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque

import numpy as np

COMMANDS = {"FRC_Initialize", "FRC_Abort", "FRC_Pause", "FRC_Continue", "FRC_ReadError", "FRC_SetUFrameUTool",
            "FRC_GetStatus", "FRC_ReadUFrameData", "FRC_WriteUFrameData", "FRC_ReadUToolData",
            "FRC_WriteUToolData", "FRC_ReadDIN", "FRC_WriteDOUT", "FRC_ReadCartesianPosition",
            "FRC_ReadJointAngles", "FRC_SetOverRide", "FRC_GetUFrameUTool", "FRC_ReadPositionRegister",
            "FRC_WritePositionRegister", "FRC_Reset", "FRC_ReadTCPSpeed"}
INSTRUCTIONS = {"FRC_WaitDIN", "FRC_WaitDin", "FRC_SetUFrame", "FRC_SetUTool", "FRC_WaitTime", "FRC_SetPayLoad",
                "FRC_PayLoad", "FRC_LinearMotion", "FRC_LinearRelative", "FRC_JointMotion", "FRC_JointRelative",
                "FRC_CircularMotion", "FRC_CircularRelative", "FRC_JointMotionJRep", "FRC_JointRelativeJRep",
                "FRC_LinearMotionJRep", "FRC_LinearRelativeJRep"}
ERR_MOTION = 2556950           # 모의 오류 코드
ERR_BUFFER_FULL = 2556956      # RMIT-028
ERR_SEQ = 2556957              # RMIT-029


class FakeRMIController:
    def __init__(self, joint_limits_deg, max_speed_deg_s, host: str = "127.0.0.1", port: int = 0,
                 time_scale: float = 50.0, fault_at_seq: int | None = None,
                 fault_text: str = "SRVO-050 Collision Detect Alarm (G:1 A:3)",
                 din_rules: dict | None = None, ext_limits=None, ext_speed_deg_s: float = 90.0):
        self.lim = np.asarray(joint_limits_deg, float)
        self.vmax = np.asarray(max_speed_deg_s, float)
        self.ext_lim = None if ext_limits is None else np.asarray(ext_limits, float)
        self.ext_v = ext_speed_deg_s
        self.time_scale = time_scale
        self.fault_at_seq = fault_at_seq
        self.fault_text = fault_text
        self.q = np.array([0, 0, 0, 0, -90, 0], float)
        self.ext = 0.0
        self.dout: dict[int, int] = {}
        self.din: dict[int, int] = {}
        self.din_rules = din_rules or {}
        self.servo_ready = 1
        self.tp_mode = 0
        self.rmi_running = 0
        self.prog_aborted = 0
        self.hold = False
        self.paused = False
        self.override = 100
        self.error = ""
        self.executed = 0
        self.next_seq = 1
        self.unknown: list[str] = []    # 매뉴얼에 없는 이름으로 온 요청
        self.log: list[str] = []
        self.dout_log: list[tuple[int, int, float]] = []
        self._queue: deque = deque()
        self._lock = threading.Lock()
        self._running = False
        self._conn: socket.socket | None = None
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(1)
        self.port = self.srv.getsockname()[1]
        self.srv2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv2.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv2.bind((host, 0))
        self.srv2.listen(1)
        self.port2 = self.srv2.getsockname()[1]

    # ---- 수명 ---------------------------------------------------------------
    def start(self) -> "FakeRMIController":
        self._running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()
        threading.Thread(target=self._motion_loop, daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False
        for s in (self.srv, self.srv2, self._conn):
            try:
                if s:
                    s.close()
            except OSError:
                pass

    def estop(self, text: str = "SRVO-001 Operator panel E-stop") -> None:
        self._fault(text, seq=self._queue[0].get("SequenceID", 0) if self._queue else 0)

    def drop_connection(self) -> None:
        if self._conn:
            self._conn.close()

    # ---- 내부 ---------------------------------------------------------------
    def _fault(self, text: str, seq: int = 0) -> None:
        with self._lock:
            self.error = text
            self.servo_ready = 0
            self.paused = True
            self.log.append("ALARM " + text)
        self._send({"Communication": "FRC_SystemFault", "SequenceID": int(seq)})

    def _send(self, msg: dict) -> None:
        try:
            if self._conn:
                self._conn.sendall((json.dumps(msg) + "\r\n").encode())
        except OSError:
            pass

    def _accept_loop(self) -> None:
        self.srv.settimeout(0.5)
        while self._running:
            try:
                c, _ = self.srv.accept()
            except (socket.timeout, OSError):
                continue
            c.settimeout(2.0)
            try:
                req = c.recv(4096)
                ok = b"FRC_Connect" in req and req.endswith(b"\r\n")
                c.sendall((json.dumps({"Communication": "FRC_Connect", "ErrorID": 0 if ok else 2556939,
                                       "PortNumber": self.port2, "MajorVersion": 1,
                                       "MinorVersion": 0}) + "\r\n").encode())
            finally:
                c.close()
            if not ok:
                continue
            self.srv2.settimeout(3.0)
            try:
                self._conn, _ = self.srv2.accept()
            except (socket.timeout, OSError):
                continue
            self._serve(self._conn)

    def _serve(self, c: socket.socket) -> None:
        c.settimeout(0.2)
        buf = b""
        while self._running:
            try:
                chunk = c.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\r\n" in buf:
                line, buf = buf.split(b"\r\n", 1)
                if line.strip():
                    try:
                        self._handle(json.loads(line.decode()))
                    except ValueError:
                        self._send({"Command": "Unknown", "ErrorID": 2556942})
        self._conn = None

    def _set_dout(self, port: int, val: int) -> None:
        self.dout[port] = val
        self.dout_log.append((port, val, time.time()))
        if port in self.din_rules:
            di, delay = self.din_rules[port]
            if val:
                def later():
                    time.sleep(delay / self.time_scale)
                    with self._lock:
                        if self.dout.get(port):
                            self.din[di] = 1
                threading.Thread(target=later, daemon=True).start()
            else:
                self.din[di] = 0

    def _handle(self, m: dict) -> None:
        first = next(iter(m), "")
        if first == "Communication":
            if m["Communication"] == "FRC_Disconnect":
                self._send({"Communication": "FRC_Disconnect", "ErrorID": 0})
            return
        if first == "Command":
            name = m["Command"]
            if name not in COMMANDS:
                self.unknown.append(name)
                self._send({"Command": "Unknown", "ErrorID": 2556942})
                return
            r = {"Command": name, "ErrorID": 0}
            with self._lock:
                if name == "FRC_GetStatus":
                    r.update(ServoReady=self.servo_ready, TPMode=self.tp_mode, RMIMotionStatus=self.rmi_running,
                             ProgramStatus=self.prog_aborted, SingleStepMode=0, NumberUTool=10,
                             NextSequenceID=self.next_seq, NumberUFrame=9)
                elif name == "FRC_ReadError":
                    r["ErrorData"] = self.error
                elif name == "FRC_ReadJointAngles":
                    ja = {f"J{i + 1}": float(v) for i, v in enumerate(self.q)}
                    if self.ext_lim is not None:
                        ja["J7"] = float(self.ext)
                    r.update(TimeTag=int(time.time() * 500) & 0x7FFFFFFF, JointAngle=ja)
                elif name == "FRC_Abort":
                    self._queue.clear()
                    self.paused = False
                    self.hold = False
                    self.rmi_running = 0
                    self.prog_aborted = 1
                elif name == "FRC_Pause":
                    self.paused = True
                elif name == "FRC_Continue":
                    if not self.rmi_running:
                        r["ErrorID"] = 2556944
                    else:
                        self.paused = False
                elif name == "FRC_Reset":
                    self.error = ""
                    self.servo_ready = 1
                    self.hold = False
                elif name == "FRC_SetOverRide":
                    v = int(m.get("Value", 100))
                    if 1 <= v <= 100:
                        self.override = v
                    else:
                        r["ErrorID"] = 2556945
                elif name == "FRC_WriteDOUT":
                    self._set_dout(int(m["PortNumber"]), 1 if str(m.get("PortValue")).upper() == "ON" else 0)
                elif name == "FRC_ReadDIN":
                    p = int(m["PortNumber"])
                    r.update(PortNumber=p, PortValue=int(self.din.get(p, 0)))
                elif name == "FRC_Initialize":
                    if self.error or not self.servo_ready or self.tp_mode:
                        r["ErrorID"] = 7015
                    else:
                        self._queue.clear()
                        self.rmi_running = 1
                        self.prog_aborted = 0
                        self.paused = False
                        self.next_seq = 1
            self._send(r)
            return
        if first == "Instruction":
            name = m["Instruction"]
            seq = int(m.get("SequenceID", m.get("SID", 0)))
            if name not in INSTRUCTIONS:
                self.unknown.append(name)
                self._send({"Command": "Unknown", "ErrorID": 2556942})
                return
            with self._lock:
                err = 0
                if not self.rmi_running or not self.servo_ready or self.hold:
                    err = ERR_MOTION
                elif len(self._queue) >= 8:
                    err = ERR_BUFFER_FULL
                elif seq != self.next_seq:
                    err = ERR_SEQ
                    self.hold = True
                if err:
                    self._send({"Instruction": name, "ErrorID": err, "SequenceID": seq})
                    return
                self.next_seq += 1
                self._queue.append(m)
            return
        self._send({"Command": "Unknown", "ErrorID": 2556943})   # 첫 키 규칙 위반 (RMIT-022)

    def _move(self, m: dict) -> int:
        ja = m["JointAngle"]
        target = np.array([float(ja[f"J{i}"]) for i in range(1, 7)])
        ext_t = float(ja["J7"]) if ("J7" in ja and self.ext_lim is not None) else self.ext
        if np.any(target < self.lim[:, 0] - 1e-6) or np.any(target > self.lim[:, 1] + 1e-6) or (
                self.ext_lim is not None and not self.ext_lim[0] - 1e-6 <= ext_t <= self.ext_lim[1] + 1e-6):
            self._fault("MOTN-017 Limit error (G:1)", int(m.get("SequenceID", 0)))
            return ERR_MOTION
        speed = float(m.get("Speed", 100))
        frac = min(1.0, speed / 1000.0) if m.get("SpeedType") == "mmSec" else speed / 100.0
        frac *= self.override / 100.0
        dur = float(np.max(np.abs(target - self.q) / (self.vmax * max(frac, 1e-3))))
        dur = max(dur, abs(ext_t - self.ext) / (self.ext_v * max(frac, 1e-3)), 0.040)   # 최소 40 ms
        t0, q0, e0 = time.time(), self.q.copy(), self.ext
        T = dur / self.time_scale
        while True:
            if not self.servo_ready or not self.rmi_running:
                return ERR_MOTION
            if self.paused:
                time.sleep(0.005)
                t0 += 0.005
                continue
            s = min(1.0, (time.time() - t0) / T)
            with self._lock:
                self.q = q0 + (target - q0) * s
                self.ext = e0 + (ext_t - e0) * s
            if s >= 1.0:
                return 0
            time.sleep(0.002)

    def _motion_loop(self) -> None:
        while self._running:
            with self._lock:
                m = self._queue[0] if (self._queue and not self.paused and self.servo_ready) else None
                # CNT 동작은 다음 명령이 들어와야 실행 (매뉴얼 2.4)
                if m is not None and m.get("TermType") == "CNT" and len(self._queue) < 2:
                    m = None
            if m is None:
                time.sleep(0.002)
                continue
            seq = int(m.get("SequenceID", 0))
            name = m["Instruction"]
            err = 0
            if self.fault_at_seq is not None and seq == self.fault_at_seq:
                self._fault(self.fault_text, seq)
                err = ERR_MOTION
            elif name in ("FRC_JointMotionJRep", "FRC_LinearMotionJRep"):
                err = self._move(m)
            elif name == "FRC_WaitTime":
                time.sleep(float(m.get("Time", 0)) / self.time_scale)
            elif name in ("FRC_WaitDIN", "FRC_WaitDin"):
                port = int(m.get("PortNumber", 0))
                want = 1 if str(m.get("PortValue", m.get("portValue", "ON"))).upper() == "ON" else 0
                while self._running and self.servo_ready and self.rmi_running and self.din.get(port, 0) != want:
                    time.sleep(0.002)
                if not self.servo_ready or not self.rmi_running:
                    err = ERR_MOTION
            with self._lock:
                if self._queue and self._queue[0] is m:
                    self._queue.popleft()
                elif not self._queue or self._queue[0] is not m:
                    continue          # 중단(FRC_Abort)으로 버려진 명령은 응답하지 않음
                if err == 0:
                    self.executed += 1
            self._send({"Instruction": name, "ErrorID": err, "SequenceID": seq})
