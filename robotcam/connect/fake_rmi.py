"""모의 FANUC 제어기 (RMI 서버) — 실제 로봇 없이 '동작 → 정지 → 알람' 흐름을 시험한다.

RMIClient 가 쓰는 메시지를 같은 형식으로 받아 처리한다.
  * 관절 동작은 관절별 최대 속도와 속도 % 로 걸리는 시간을 계산하고 time_scale 배 빠르게 진행한다.
  * 관절 한계를 넘는 목표는 MOTN-017 알람.
  * fault_at_seq 번째 동작에서 지정한 알람(기본: 충돌 감지 SRVO-050)을 낸다.
  * estop() 으로 비상정지(SRVO-001)를 언제든 걸 수 있다.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque

import numpy as np


class FakeRMIController:
    def __init__(self, joint_limits_deg, max_speed_deg_s, host: str = "127.0.0.1", port: int = 0,
                 time_scale: float = 50.0, fault_at_seq: int | None = None,
                 fault_text: str = "SRVO-050 Collision Detect Alarm (G:1 A:3)"):
        self.lim = np.asarray(joint_limits_deg, float)
        self.vmax = np.asarray(max_speed_deg_s, float)
        self.time_scale = time_scale
        self.fault_at_seq = fault_at_seq
        self.fault_text = fault_text
        self.q = np.array([0, 0, 0, 0, -90, 0], float)
        self.registers: dict[int, float] = {}
        self.dout: dict[int, int] = {}
        self.calls: list[str] = []
        self.servo_ready = 1
        self.paused = False
        self.override = 100
        self.error = ""
        self.executed = 0
        self.log: list[str] = []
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
        self._fault(text)

    def drop_connection(self) -> None:
        if self._conn:
            self._conn.close()

    # ---- 내부 ---------------------------------------------------------------
    def _fault(self, text: str) -> None:
        with self._lock:
            self.error = text
            self.servo_ready = 0
            self.log.append("ALARM " + text)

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
                c.recv(4096)
                c.sendall((json.dumps({"Communication": "FRC_Connect", "ErrorID": 0, "PortNumber": self.port2,
                                       "MajorVersion": 5, "MinorVersion": 0}) + "\r\n").encode())
            finally:
                c.close()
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
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    self._handle(json.loads(line.decode()))
        self._conn = None

    def _handle(self, m: dict) -> None:
        if m.get("Communication") == "FRC_Disconnect":
            self._send({"Communication": "FRC_Disconnect", "ErrorID": 0})
            return
        if "Command" in m:
            name = m["Command"]
            r = {"Command": name, "ErrorID": 0}
            with self._lock:
                if name == "FRC_GetStatus":
                    r.update(ServoReady=self.servo_ready, TPMode=0, RMIMotionStatus=int(bool(self._queue)),
                             ProgramStatus=1 if self._queue else 0, Override=self.override,
                             NextSequenceID=self.executed + 1)
                elif name == "FRC_ReadError":
                    r["ErrorData"] = self.error
                elif name == "FRC_ReadJointAngles":
                    r["JointAngle"] = {f"J{i + 1}": float(v) for i, v in enumerate(self.q)}
                elif name in ("FRC_Abort",):
                    self._queue.clear()
                    self.paused = False
                elif name == "FRC_Pause":
                    self.paused = True
                elif name == "FRC_Continue":
                    self.paused = False
                elif name == "FRC_Reset":
                    self.error = ""
                    self.servo_ready = 1
                elif name == "FRC_SetOverRide":
                    self.override = int(m.get("Value", 100))
                elif name == "FRC_WriteNumericRegister":
                    self.registers[int(m["RegisterNumber"])] = float(m["RegisterValue"])
                elif name == "FRC_Initialize":
                    if self.error:
                        r["ErrorID"] = 7015
            self._send(r)
            return
        if "Instruction" in m:
            with self._lock:
                if not self.servo_ready:
                    self._send({"Instruction": m["Instruction"], "SequenceID": m.get("SequenceID", 0),
                                "ErrorID": 2556950})
                    return
                self._queue.append(m)

    def _motion_loop(self) -> None:
        while self._running:
            with self._lock:
                m = self._queue[0] if (self._queue and not self.paused and self.servo_ready) else None
            if m is None:
                time.sleep(0.002)
                continue
            seq = int(m.get("SequenceID", 0))
            name = m["Instruction"]
            err = 0
            if self.fault_at_seq is not None and seq == self.fault_at_seq:
                self._fault(self.fault_text)
                err = 2556950
            elif name in ("FRC_JointMotionJRep", "FRC_LinearMotionJRep"):
                ja = m["JointAngle"]
                target = np.array([float(ja[f"J{i}"]) for i in range(1, 7)])
                if np.any(target < self.lim[:, 0] - 1e-6) or np.any(target > self.lim[:, 1] + 1e-6):
                    self._fault("MOTN-017 Limit error (G:1)")
                    err = 2556950
                else:
                    speed = float(m.get("Speed", 100))
                    if m.get("SpeedType") == "mmSec":
                        frac = min(1.0, speed / 1000.0)  # 모의: 1000 mm/s = 관절 최대 속도
                    else:
                        frac = speed / 100.0
                    frac *= self.override / 100.0
                    dur = float(np.max(np.abs(target - self.q) / (self.vmax * max(frac, 1e-3))))
                    t0, q0 = time.time(), self.q.copy()
                    T = dur / self.time_scale
                    while True:
                        if not self.servo_ready:
                            err = 2556950
                            break
                        if self.paused:
                            time.sleep(0.005)
                            t0 += 0.005
                            continue
                        s = 1.0 if T <= 0 else min(1.0, (time.time() - t0) / T)
                        with self._lock:
                            self.q = q0 + (target - q0) * s
                        if s >= 1.0:
                            break
                        time.sleep(0.002)
            elif name == "FRC_WaitTime":
                time.sleep(float(m.get("Time", 0)) / self.time_scale)
            elif name == "FRC_Call":
                self.calls.append(str(m.get("ProgramName")))
            elif name == "FRC_SetIOPort":
                self.dout[int(m.get("PortNumber", 0))] = int(m.get("PortValue", 0))
            with self._lock:
                if self._queue and self._queue[0] is m:
                    self._queue.popleft()
                if err == 0:
                    self.executed += 1
            self._send({"Instruction": name, "SequenceID": seq, "ErrorID": err})
