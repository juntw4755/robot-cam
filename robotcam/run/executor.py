"""가공 경로를 로봇에 보내 자동 운전 (RMI, 매뉴얼 B-84184EN/01 기준) — 알람·이상 시 즉시 정지하고 알린다.

흐름
  1) build_steps(job)   : 로봇 경로 -> 실행 단계 목록 (관절/직선 동작, 공구 교환, 인덱스 회전, 스핀들 I/O)
  2) JobRunner.start()  : 별도 스레드에서 RMI 로 단계들을 보낸다 (동시에 최대 8개)
     - 동작 응답에 오류, FRC_SystemFault 수신, 상태 조회에서 서보 OFF·TP 켜짐·RMI 정지, 통신 끊김 -> ALARM
     - ALARM 이면 남은 동작을 버리고(FRC_Abort) 화면에 알람 내용을 띄운다 (매뉴얼 3.4 복구 불가 오류 처리)
     - 수동 공구 교환·작업자 확인 단계에서는 멈추고 확인(confirm)을 기다린다

RMI 에 없는 것과 대신 쓰는 방법
  * 숫자 레지스터 쓰기·TP 프로그램 호출 없음 -> 스핀들은 FRC_WriteDOUT(명령), 외부 장치 완료는 FRC_WaitDIN
  * RMI 는 1그룹만 지원 -> 인덱스(회전 테이블) 회전 방식 3가지 (RunConfig.index_mode)
      "ext_axis" : 인덱스를 로봇 1그룹의 확장축(J7)으로 연결. 각 동작의 JointAngle 에 J7 = 인덱스 각도
      "io"       : 인덱스를 외부 서보/PLC 가 돌림. DO 로 각도 번호를 주고 DI 완료 신호를 기다림
      "operator" : 작업자가 인덱스를 돌리고 '계속'
  * DO 출력(FRC_WriteDOUT)은 즉시 실행되는 명령이라, 앞 동작이 모두 끝난 뒤(대기열이 빈 뒤) 보낸다.
    CNT 동작은 다음 동작이 와야 실행되므로 이런 지점 바로 앞 동작은 FINE 으로 만든다.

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
    kind: str                 # joint | linear | dout | wait_din | operator | wait
    q: np.ndarray | None = None
    speed: float = 0.0        # joint: %, linear: mm/s
    cnt: int | None = None    # None = FINE
    text: str = ""
    num: int = 0
    value: float = 0.0
    op_index: int = -1        # 몇 번째 공정인지
    point_index: int = -1
    ext: float | None = None  # 확장축 J7 (index_mode="ext_axis")


@dataclass
class RunConfig:
    joint_speed_pct: float = 20.0
    rapid_mm_s: float = 300.0
    cut_cnt: int = 50
    override_pct: int = 100
    tool_change: str = "manual"      # manual | auto (auto 는 atc_racks 가 있어야 함)
    index_mode: str = "ext_axis"     # ext_axis | io | operator
    spindle_do: int = 1              # 스핀들 회전 DO (인버터 운전 신호)
    spindle_ready_di: int = 0        # 스핀들 정속 도달 DI (0 = 없음, 시간 대기)
    spindle_wait_s: float = 2.0
    index_angle_do: list = field(default_factory=lambda: [11, 12, 13])   # io: 각도 번호(2진) DO
    index_start_do: int = 10         # io: 회전 시작 DO
    index_done_di: int = 10          # io: 회전 완료 DI
    index_angles: list = field(default_factory=lambda: [0, 90, 180, 270])  # io: 번호 -> 각도
    atc_racks: dict = field(default_factory=dict)  # {공구번호: {"above": [6], "at": [6]}} 관절각
    atc_unclamp_do: int = 20
    atc_clamped_di: int = 20
    rapid_joint_threshold_deg: float = 30.0
    merge_tol_mm: float = 0.01       # 직선 위 절삭점 합치기 허용 오차 (RMI 40 ms 최소 동작 대책, 0 = 끔)
    merge_axis_deg: float = 0.5      # 공구축 방향이 이보다 더 바뀌면 합치지 않음
    home_q: list = field(default_factory=lambda: [0, 0, 0, 0, -90, 0])


def _drain_point(steps: list) -> None:
    """앞 동작이 실제로 끝나도록 마지막 동작을 FINE 으로 (CNT 는 다음 동작이 와야 실행됨)."""
    for st in reversed(steps):
        if st.kind in ("joint", "linear"):
            st.cnt = None
            return
        if st.kind in ("operator", "wait_din"):
            return


def merge_keep(tp, rp, cfg: RunConfig) -> list[bool]:
    """일직선 위의 연속 절삭점은 끝점만 남긴다. RMI 는 40 ms 보다 짧은 동작을 늘리고 한 번에 8개만 받으므로
    점이 촘촘하면(0.5 mm 간격 등) 실제 이송이 떨어진다. 남긴 점 사이 모든 점이 직선에서 tol 이내일 때만 합친다."""
    n = len(tp.moves)
    keep = [True] * n
    if cfg.merge_tol_mm <= 0:
        return keep
    cos_lim = np.cos(np.radians(cfg.merge_axis_deg))
    i = 0
    while i < n - 1:
        if tp.moves[i + 1].type != MoveType.CUT:
            i += 1
            continue
        a = tp.moves[i].pos
        ax = tp.moves[i].axis
        j = i + 1
        best = i + 1
        while j < n and tp.moves[j].type == MoveType.CUT and abs(tp.moves[j].feed - tp.moves[i + 1].feed) < 1e-6:
            b = tp.moves[j].pos
            ab = b - a
            L = float(np.linalg.norm(ab))
            ok = L > 1e-9 and float(np.dot(tp.moves[j].axis, ax)) >= cos_lim
            if ok:
                u = ab / L
                for k in range(i + 1, j):
                    v = tp.moves[k].pos - a
                    t = float(np.dot(v, u))
                    if t < -1e-9 or t > L + 1e-9 or np.linalg.norm(v - t * u) > cfg.merge_tol_mm \
                            or float(np.dot(tp.moves[k].axis, ax)) < cos_lim:
                        ok = False
                        break
            if not ok:
                break
            best = j
            j += 1
        for k in range(i + 1, best):
            keep[k] = False
        i = best
    return keep


def build_steps(job, cfg: RunConfig | None = None) -> list[Step]:
    cfg = cfg or RunConfig()
    steps: list[Step] = []
    cur_tool = None
    cur_index = None
    ext_on = cfg.index_mode == "ext_axis"

    def dout(num, on, oi, text):
        _drain_point(steps)
        steps.append(Step("dout", num=num, value=1 if on else 0, op_index=oi, text=text))

    for oi, rp in enumerate(job.robot_paths):
        tp = rp.toolpath
        tool = job.tools.get(tp.tool_number)
        ang = float(tp.positioner_deg)
        ext = ang if ext_on else None
        if tp.tool_number != cur_tool:
            dout(cfg.spindle_do, False, oi, "스핀들 정지")
            racks = cfg.atc_racks
            if cfg.tool_change == "auto" and tp.tool_number in racks and (cur_tool is None or cur_tool in racks):
                def rack_move(r, unclamp, din):
                    steps.append(Step("joint", q=np.asarray(r["above"], float), speed=cfg.joint_speed_pct,
                                      op_index=oi, ext=cur_index if ext_on else None, text="공구대 위"))
                    steps.append(Step("linear", q=np.asarray(r["at"], float), speed=50, op_index=oi,
                                      ext=cur_index if ext_on else None, text="공구대"))
                    dout(cfg.atc_unclamp_do, unclamp, oi, "공구 풀기" if unclamp else "공구 잡기")
                    if din:
                        steps.append(Step("wait_din", num=cfg.atc_clamped_di, value=1, op_index=oi,
                                          text="공구 클램프 확인"))
                    else:
                        steps.append(Step("wait", value=1.0, op_index=oi, text="공구 풀림 대기"))
                    steps.append(Step("linear", q=np.asarray(r["above"], float), speed=50, op_index=oi,
                                      ext=cur_index if ext_on else None, text="공구대 위"))
                if cur_tool is not None:
                    rack_move(racks[cur_tool], True, False)      # 쓰던 공구 내려놓기
                    _drain_point(steps)
                    dout(cfg.atc_unclamp_do, False, oi, "")
                    steps[-1].text = "공구 풀기 해제"
                rack_move(racks[tp.tool_number], True, False)
                dout(cfg.atc_unclamp_do, False, oi, "공구 잡기")
                steps.append(Step("wait_din", num=cfg.atc_clamped_di, value=1, op_index=oi, text="공구 클램프 확인"))
                steps.append(Step("linear", q=np.asarray(racks[tp.tool_number]["above"], float), speed=50,
                                  op_index=oi, ext=cur_index if ext_on else None, text="공구대 위"))
                _drain_point(steps)
            else:
                why = "" if cfg.tool_change != "auto" else " (자동 교환용 공구대 위치가 없어 수동)"
                steps.append(Step("operator", op_index=oi,
                                  text=f"T{tp.tool_number} {tool.name} 로 공구를 바꾸고 '계속'을 누르세요{why}"))
            cur_tool = tp.tool_number
        if cur_index is None or abs(ang - cur_index) > 1e-6:
            if cfg.index_mode == "io":
                if ang not in [float(a) for a in cfg.index_angles]:
                    raise ValueError(f"인덱스 각도 {ang:g}° 가 I/O 각도 표 {cfg.index_angles} 에 없습니다")
                code = [float(a) for a in cfg.index_angles].index(ang)
                for bit, port in enumerate(cfg.index_angle_do):
                    dout(port, bool(code >> bit & 1), oi, f"인덱스 각도 번호 {code} ({ang:g}°)")
                dout(cfg.index_start_do, True, oi, "인덱스 회전 시작")
                steps.append(Step("wait_din", num=cfg.index_done_di, value=1, op_index=oi,
                                  text=f"인덱스 {ang:g}° 회전 완료 대기"))
                dout(cfg.index_start_do, False, oi, "인덱스 시작 신호 끔")
            elif cfg.index_mode == "operator":
                _drain_point(steps)
                steps.append(Step("operator", op_index=oi, text=f"인덱스를 {ang:g}° 로 돌리고 '계속'을 누르세요"))
            # ext_axis: 이 공정의 첫 관절 동작에서 J7 과 함께 움직인다
            cur_index = ang
        dout(cfg.spindle_do, True, oi, f"스핀들 회전 ({tp.spindle_rpm:g} rpm 은 인버터에서 설정)")
        if cfg.spindle_ready_di:
            steps.append(Step("wait_din", num=cfg.spindle_ready_di, value=1, op_index=oi, text="스핀들 정속 대기"))
        else:
            steps.append(Step("wait", value=cfg.spindle_wait_s, op_index=oi, text="스핀들 가속 대기"))
        prev_q = None
        keep = merge_keep(tp, rp, cfg)
        for i, (mv, pt) in enumerate(zip(tp.moves, rp.points)):
            if not keep[i]:
                continue
            if pt.q is None:
                raise ValueError(f"{tp.name} #{i} 도달 불가 점이 있어 실행할 수 없습니다")
            reconf = prev_q is not None and (
                fanuc_config(job.cell, prev_q)[:5] != fanuc_config(job.cell, pt.q)[:5]
                or float(np.max(np.abs(pt.q - prev_q))) > cfg.rapid_joint_threshold_deg)
            if prev_q is None or (mv.type == MoveType.RAPID and reconf):
                steps.append(Step("joint", q=pt.q, speed=cfg.joint_speed_pct, op_index=oi, point_index=i, ext=ext))
            elif mv.type == MoveType.RAPID:
                steps.append(Step("linear", q=pt.q, speed=cfg.rapid_mm_s, cnt=50, op_index=oi, point_index=i, ext=ext))
            elif mv.type == MoveType.CUT:
                steps.append(Step("linear", q=pt.q, speed=max(mv.feed / 60.0, 1.0), cnt=cfg.cut_cnt,
                                  op_index=oi, point_index=i, ext=ext))
            else:
                steps.append(Step("linear", q=pt.q, speed=max(mv.feed / 60.0, 1.0), cnt=10,
                                  op_index=oi, point_index=i, ext=ext))
            prev_q = pt.q
    dout(cfg.spindle_do, False, -1, "스핀들 정지")
    steps.append(Step("joint", q=np.asarray(cfg.home_q, float), speed=cfg.joint_speed_pct, text="원점 복귀",
                      ext=cur_index if ext_on else None))
    return steps


def short_move_stats(job, cfg: RunConfig | None = None, min_s: float = 0.040) -> dict:
    """RMI 는 40 ms 보다 짧은 동작을 40 ms 로 늘린다 (매뉴얼 1.4.4). 점 합치기 뒤 그런 동작 수와 늘어나는 시간."""
    cfg = cfg or RunConfig()
    n = short = raw = 0
    extra = 0.0
    for rp in job.robot_paths:
        tp = rp.toolpath
        raw += max(len(tp.moves) - 1, 0)
        idx = [i for i, k in enumerate(merge_keep(tp, rp, cfg)) if k]
        for ia, ib in zip(idx[:-1], idx[1:]):
            a, b = tp.moves[ia], tp.moves[ib]
            v = cfg.rapid_mm_s if b.type == MoveType.RAPID else max(b.feed / 60.0, 1.0)
            t = float(np.linalg.norm(np.asarray(b.pos) - np.asarray(a.pos))) / v
            n += 1
            if t < min_s:
                short += 1
                extra += min_s - t
    return {"moves": n, "raw_moves": raw, "short": short, "extra_s": extra}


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
            c.send_instruction("FRC_JointMotionJRep", seq, JointAngle=joint_dict(s.q, s.ext), SpeedType="Percent",
                               Speed=max(1, int(round(s.speed))), TermType="FINE" if s.cnt is None else "CNT",
                               **({} if s.cnt is None else {"TermValue": int(s.cnt)}))
        elif s.kind == "linear":
            kw = {"TermType": "FINE"} if s.cnt is None else {"TermType": "CNT", "TermValue": int(s.cnt)}
            c.send_instruction("FRC_LinearMotionJRep", seq, JointAngle=joint_dict(s.q, s.ext), SpeedType="mmSec",
                               Speed=max(1, int(round(s.speed))), **kw)
        elif s.kind == "wait":
            c.send_instruction("FRC_WaitTime", seq, Time=round(float(s.value), 2))
        elif s.kind == "wait_din":
            c.send_instruction("FRC_WaitDIN", seq, PortNumber=int(s.num), PortValue="ON" if s.value else "OFF")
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
                if c.system_fault is not None:
                    sq = int(c.system_fault.get("SequenceID", -1))
                    self.current_step = in_flight.get(sq, self.current_step)
                    self._alarm(f"컨트롤러 알람으로 RMI_MOVE 정지 (FRC_SystemFault, 순번 {sq})")
                    return
                if not st.get("ServoReady", 1):
                    self._alarm("서보 OFF (비상정지 또는 알람)")
                    return
                if st.get("TPMode", 0):
                    self._alarm("티치펜던트가 켜져 있어 원격 운전이 멈춤")
                    return
                if not paused and (st.get("RMIMotionStatus", 1) == 0 or st.get("ProgramStatus", 0) == 1):
                    self._alarm("RMI_MOVE 프로그램이 멈춤 (중단됨)")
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
                if s.kind == "dout":
                    if in_flight:
                        break  # DO 는 즉시 바뀌므로 앞 동작이 다 끝난 뒤
                    try:
                        r = c.write_dout(s.num, bool(s.value))
                    except (RMIError, OSError) as e:
                        self._alarm(f"DO[{s.num}] 출력 실패: {e}")
                        return
                    if r.get("ErrorID", 0):
                        self._alarm(f"DO[{s.num}] 출력 오류 코드 {r.get('ErrorID')}")
                        return
                    self.current_step = nxt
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
