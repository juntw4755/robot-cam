"""가공 경로를 로봇에 보내 자동 운전 (RMI) — 알람·이상 시 즉시 정지하고 알린다.

흐름
  1) build_steps(job)   : 로봇 경로 -> 실행 단계 목록 (관절/직선 동작, 공구 교환, 인덱스 회전, 스핀들 I/O)
  2) JobRunner.start()  : 별도 스레드에서 RMI 로 단계들을 보낸다 (동시에 최대 8개)
     - 동작 완료 응답에 오류가 있거나, 상태 조회에서 서보 OFF/알람이 보이거나, 통신이 끊기면 ALARM
     - ALARM 이면 남은 동작을 버리고(FRC_Abort) 화면에 알람 내용을 띄운다
     - 수동 공구 교환 단계에서는 멈추고 작업자 확인(confirm)을 기다린다

로봇 쪽 준비 (robotcam.run.tp_helpers 로 LS 생성)
  RCINDEX.LS  : R[50] 각도로 인덱스(그룹 2) 회전
  RCTOOL.LS   : R[51] 번 공구로 자동 공구 교환 (ATC 사용 시. 현장 ATC 시퀀스로 내용 작성)
  스핀들      : DO[spindle_do] = 회전, R[52] = 회전수 (스핀들 인버터 연결 방식에 맞게 수정)

안전: 스핀들 정지·비상정지는 반드시 로봇 제어기 하드웨어(알람 시 DO OFF, 안전회로)로도 걸어 둘 것.
PC 프로그램의 정지는 보조 수단이다.
"""
from __future__ import annotations

import enum
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from robotcam.cam.toolpath import MoveType
from robotcam.cell.solver import fanuc_config
from robotcam.connect.rmi import MAX_IN_FLIGHT, RMIClient, RMIError, joint_dict


@dataclass
class Step:
    kind: str                 # joint | linear | call | register | dout | operator | wait
    q: np.ndarray | None = None
    speed: float = 0.0        # joint: %, linear: mm/s
    cnt: int | None = None    # None = FINE
    text: str = ""
    num: int = 0
    value: float = 0.0
    op_index: int = -1        # 몇 번째 공정인지
    point_index: int = -1


@dataclass
class RunConfig:
    joint_speed_pct: float = 20.0
    rapid_mm_s: float = 300.0
    cut_cnt: int = 50
    override_pct: int = 100
    tool_change: str = "manual"      # manual | auto
    spindle_do: int = 1
    reg_index: int = 50
    reg_tool: int = 51
    reg_rpm: int = 52
    index_program: str = "RCINDEX"
    tool_program: str = "RCTOOL"
    rapid_joint_threshold_deg: float = 30.0
    home_q: list = field(default_factory=lambda: [0, 0, 0, 0, -90, 0])


def build_steps(job, cfg: RunConfig | None = None) -> list[Step]:
    cfg = cfg or RunConfig()
    steps: list[Step] = []
    cur_tool = None
    cur_index = None
    for oi, rp in enumerate(job.robot_paths):
        tp = rp.toolpath
        tool = job.tools.get(tp.tool_number)
        if tp.tool_number != cur_tool:
            steps.append(Step("dout", num=cfg.spindle_do, value=0, op_index=oi, text="스핀들 정지"))
            if cfg.tool_change == "auto":
                steps.append(Step("register", num=cfg.reg_tool, value=tp.tool_number, op_index=oi))
                steps.append(Step("call", text=cfg.tool_program, op_index=oi))
            else:
                steps.append(Step("operator", op_index=oi,
                                  text=f"T{tp.tool_number} {tool.name} 로 공구를 바꾸고 '계속'을 누르세요"))
            cur_tool = tp.tool_number
        if cur_index is None or abs(tp.positioner_deg - cur_index) > 1e-6:
            steps.append(Step("register", num=cfg.reg_index, value=tp.positioner_deg, op_index=oi))
            steps.append(Step("call", text=cfg.index_program, op_index=oi))
            cur_index = tp.positioner_deg
        steps.append(Step("register", num=cfg.reg_rpm, value=tp.spindle_rpm, op_index=oi))
        steps.append(Step("dout", num=cfg.spindle_do, value=1, op_index=oi, text="스핀들 회전"))
        steps.append(Step("wait", value=2.0, op_index=oi, text="스핀들 가속 대기"))
        prev_q = None
        for i, (mv, pt) in enumerate(zip(tp.moves, rp.points)):
            if pt.q is None:
                raise ValueError(f"{tp.name} #{i} 도달 불가 점이 있어 실행할 수 없습니다")
            reconf = prev_q is not None and (
                fanuc_config(job.cell, prev_q)[:5] != fanuc_config(job.cell, pt.q)[:5]
                or float(np.max(np.abs(pt.q - prev_q))) > cfg.rapid_joint_threshold_deg)
            if prev_q is None or (mv.type == MoveType.RAPID and reconf):
                steps.append(Step("joint", q=pt.q, speed=cfg.joint_speed_pct, op_index=oi, point_index=i))
            elif mv.type == MoveType.RAPID:
                steps.append(Step("linear", q=pt.q, speed=cfg.rapid_mm_s, cnt=50, op_index=oi, point_index=i))
            elif mv.type == MoveType.CUT:
                steps.append(Step("linear", q=pt.q, speed=max(mv.feed / 60.0, 0.1), cnt=cfg.cut_cnt,
                                  op_index=oi, point_index=i))
            else:
                steps.append(Step("linear", q=pt.q, speed=max(mv.feed / 60.0, 0.1), cnt=10,
                                  op_index=oi, point_index=i))
            prev_q = pt.q
    steps.append(Step("dout", num=cfg.spindle_do, value=0, text="스핀들 정지"))
    steps.append(Step("joint", q=np.asarray(cfg.home_q, float), speed=cfg.joint_speed_pct, text="원점 복귀"))
    _ = tool
    return steps


class RunState(str, enum.Enum):
    IDLE = "대기"
    RUNNING = "운전 중"
    PAUSED = "일시정지"
    WAIT_OPERATOR = "작업자 확인 대기"
    ALARM = "알람 정지"
    STOPPED = "정지"
    DONE = "완료"


class JobRunner:
    """RMI 로 단계 목록을 실행. on_event(kind, data) 로 GUI 에 알린다 (다른 스레드에서 호출됨)."""

    def __init__(self, client: RMIClient, steps: list[Step], cfg: RunConfig | None = None,
                 on_event=None, poll_s: float = 0.1):
        self.client = client
        self.steps = steps
        self.cfg = cfg or RunConfig()
        self.on_event = on_event or (lambda kind, data: None)
        self.poll_s = poll_s
        self.state = RunState.IDLE
        self.alarm_text = ""
        self.sent = 0
        self.done = 0
        self.current_step = -1
        self._cmd: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    # ---- 외부 조작 -------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pause(self):
        self._cmd.put("pause")

    def resume(self):
        self._cmd.put("resume")

    def stop(self):
        self._cmd.put("stop")

    def confirm(self):
        self._cmd.put("confirm")

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    # ---- 내부 ------------------------------------------------------------------
    def _set(self, st: RunState, msg: str = ""):
        self.state = st
        self.on_event("state", {"state": st, "message": msg})

    def _alarm(self, text: str):
        try:
            self.client.abort()
        except (RMIError, OSError):
            pass
        try:
            err = self.client.read_error()
        except (RMIError, OSError):
            err = ""
        self.alarm_text = err or text
        step = self.steps[self.current_step] if 0 <= self.current_step < len(self.steps) else None
        where = f" (공정 {step.op_index + 1}, 점 #{step.point_index})" if step and step.op_index >= 0 else ""
        self._set(RunState.ALARM, self.alarm_text + where)
        self.on_event("alarm", {"text": self.alarm_text, "detail": text, "step": self.current_step,
                                "op_index": step.op_index if step else -1,
                                "point_index": step.point_index if step else -1})

    def _instr(self, s: Step, seq: int):
        c = self.client
        if s.kind == "joint":
            c.send_instruction("FRC_JointMotionJRep", seq, JointAngle=joint_dict(s.q), SpeedType="Percent",
                               Speed=int(round(s.speed)), TermType="FINE")
        elif s.kind == "linear":
            kw = {"TermType": "FINE"} if s.cnt is None else {"TermType": "CNT", "TermValue": int(s.cnt)}
            c.send_instruction("FRC_LinearMotionJRep", seq, JointAngle=joint_dict(s.q), SpeedType="mmSec",
                               Speed=round(float(s.speed), 2), **kw)
        elif s.kind == "call":
            c.send_instruction("FRC_Call", seq, ProgramName=s.text)
        elif s.kind == "dout":
            c.send_instruction("FRC_SetIOPort", seq, PortType="DOUT", PortNumber=int(s.num), PortValue=int(s.value))
        elif s.kind == "wait":
            c.send_instruction("FRC_WaitTime", seq, Time=float(s.value))
        else:
            raise ValueError(s.kind)

    def _run(self):
        c = self.client
        try:
            st = c.status()
            if not st.get("ServoReady", 0):
                err = c.read_error()
                self._alarm(f"서보 준비 안 됨 {err}")
                return
            r = c.initialize()
            if r.get("ErrorID", 0):
                self._alarm(f"FRC_Initialize 오류 {r.get('ErrorID')}")
                return
            c.set_override(self.cfg.override_pct)
        except (RMIError, OSError) as e:
            self._alarm(f"통신 오류: {e}")
            return
        self._set(RunState.RUNNING)
        in_flight: dict[int, int] = {}       # seq -> step index
        nxt = 0
        seq = 0
        paused = False
        waiting_operator = False
        last_poll = 0.0
        while True:
            # 1) 조작 명령
            try:
                while True:
                    cmd = self._cmd.get_nowait()
                    if cmd == "stop":
                        try:
                            c.abort()
                        except (RMIError, OSError):
                            pass
                        self._set(RunState.STOPPED, "작업자 정지")
                        return
                    if cmd == "pause" and not paused:
                        c.pause()
                        paused = True
                        self._set(RunState.PAUSED)
                    elif cmd == "resume" and paused:
                        c.resume()
                        paused = False
                        self._set(RunState.RUNNING)
                    elif cmd == "confirm" and waiting_operator:
                        waiting_operator = False
                        nxt += 1
                        self.done += 1
                        self._set(RunState.RUNNING)
            except queue.Empty:
                pass
            # 2) 완료 응답
            try:
                while True:
                    m = c.instr_done.get_nowait()
                    sq = int(m.get("SequenceID", -1))
                    if m.get("ErrorID", 0):
                        self.current_step = in_flight.get(sq, self.current_step)
                        self._alarm(f"{m.get('Instruction')} 오류 코드 {m.get('ErrorID')}")
                        return
                    if sq in in_flight:
                        self.current_step = in_flight.pop(sq)
                        self.done += 1
                        self.on_event("progress", {"done": self.done, "total": len(self.steps),
                                                   "step": self.current_step})
            except queue.Empty:
                pass
            # 3) 상태 감시
            now = time.time()
            if now - last_poll > self.poll_s:
                last_poll = now
                if not c.alive:
                    self._alarm(f"통신 끊김: {c.closed_reason}")
                    return
                try:
                    st = c.status()
                except (RMIError, OSError) as e:
                    self._alarm(f"상태 조회 실패: {e}")
                    return
                if not st.get("ServoReady", 1):
                    self._alarm("서보 OFF (비상정지 또는 알람)")
                    return
                if st.get("TPMode", 0):
                    self._alarm("티치펜던트가 켜져 있어 원격 운전이 멈춤")
                    return
            # 4) 다음 단계 보내기
            while not paused and not waiting_operator and nxt < len(self.steps) and len(in_flight) < MAX_IN_FLIGHT:
                s = self.steps[nxt]
                if s.kind == "operator":
                    if in_flight:
                        break  # 앞 동작이 끝날 때까지
                    waiting_operator = True
                    self.current_step = nxt
                    self._set(RunState.WAIT_OPERATOR, s.text)
                    self.on_event("operator", {"text": s.text, "step": nxt})
                    break
                if s.kind == "register":
                    if in_flight:
                        break  # 레지스터는 즉시 쓰이므로 앞 동작 완료 후
                    try:
                        c.write_register(s.num, s.value)
                    except (RMIError, OSError) as e:
                        self._alarm(f"레지스터 쓰기 실패: {e}")
                        return
                    nxt += 1
                    self.done += 1
                    continue
                seq += 1
                try:
                    self._instr(s, seq)
                except (RMIError, OSError) as e:
                    self._alarm(f"명령 전송 실패: {e}")
                    return
                in_flight[seq] = nxt
                nxt += 1
                self.sent += 1
            if nxt >= len(self.steps) and not in_flight and not waiting_operator:
                self._set(RunState.DONE, "가공 완료")
                return
            time.sleep(0.002)
