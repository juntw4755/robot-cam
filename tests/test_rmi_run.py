import time

import numpy as np

from robotcam.cam.toolpath import MoveType, Toolpath
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver
from robotcam.connect.fake_rmi import FakeRMIController
from robotcam.connect.netutil import check_tcp, local_ips, same_subnet
import pytest

from robotcam.connect.rmi import RMIClient, RMIError
from robotcam.robots.model import load_robot
from robotcam.run.executor import JobRunner, RunConfig, RunState, build_steps, short_move_stats
from robotcam.tools.library import Tool, ToolLibrary


class _Job:  # build_steps 에 필요한 최소 속성
    def __init__(self):
        self.cell = Cell(load_robot("fanuc_r2000ic_165f"))
        self.tools = ToolLibrary.from_list([{"number": 1, "name": "D10", "stickout": 60}])
        tp = Toolpath("T", 1, 18000)
        tp.add(MoveType.RAPID, [0, 0, 50])
        tp.add(MoveType.PLUNGE, [0, 0, 10], feed=600)
        for x in np.linspace(0, 100, 11):
            tp.add(MoveType.CUT, [x, 0, 10], feed=3000)
        tp.add(MoveType.RETRACT, [100, 0, 50], feed=600)
        tp2 = Toolpath("T90", 1, 18000)
        tp2.moves = list(tp.moves)
        tp2.positioner_deg = 90.0
        solver = PathSolver(self.cell, 60)
        self.robot_paths = [solver.solve(tp), solver.solve(tp2)]


def _run(fault=None, tool_change="manual", estop_after=None, index_mode="ext_axis"):
    job = _Job()
    r = job.cell.robot
    cfg = RunConfig(tool_change=tool_change, index_mode=index_mode, index_angles=[0, 90])
    ctl = FakeRMIController(r.joint_limits_deg, r.max_joint_speed_deg_s, time_scale=200, fault_at_seq=fault,
                            din_rules={cfg.index_start_do: (cfg.index_done_di, 1.0)},
                            ext_limits=(-360, 360) if index_mode == "ext_axis" else None).start()
    cli = RMIClient("127.0.0.1", ctl.port)
    cli.connect()
    events = []
    run = JobRunner(cli, build_steps(job, cfg), cfg, on_event=lambda k, d: events.append((k, d)))
    run.start()
    t0 = time.time()
    while run.state not in (RunState.DONE, RunState.ALARM, RunState.STOPPED) and time.time() - t0 < 20:
        if run.state == RunState.WAIT_OPERATOR:
            run.confirm()
        if estop_after and time.time() - t0 > estop_after and not ctl.error:
            ctl.estop()
        time.sleep(0.01)
    cli.close()
    ctl.stop()
    return run, ctl, events


def test_run_to_completion_ext_axis():
    """인덱스 = 1그룹 확장축 J7. 매뉴얼에 있는 명령만 쓰고 끝까지 간다 (CNT 대기에 걸려 멈추지 않음)."""
    run, ctl, ev = _run()
    assert run.state == RunState.DONE, run.alarm_text
    assert ctl.unknown == []
    assert np.allclose(ctl.q, [0, 0, 0, 0, -90, 0])
    assert abs(ctl.ext - 90.0) < 1e-6          # 두 번째 공정의 인덱스 각도
    assert ctl.dout[1] == 0
    assert sum(1 for p, v, _ in ctl.dout_log if p == 1 and v == 1) == 2   # 공정마다 스핀들 ON


def test_index_by_io_handshake():
    run, ctl, ev = _run(index_mode="io")
    assert run.state == RunState.DONE, run.alarm_text
    assert ctl.unknown == []
    starts = [v for p, v, _ in ctl.dout_log if p == 10]
    assert starts == [1, 0, 1, 0]
    assert ctl.dout[11] == 1                   # 마지막 각도 번호 1 (=90°)


def test_alarm_stops_and_reports():
    run, ctl, ev = _run(fault=8)
    assert run.state == RunState.ALARM
    assert "SRVO-050" in run.alarm_text
    assert any(k == "alarm" for k, _ in ev)
    assert ctl.executed < 8


def test_estop_during_motion():
    run, ctl, ev = _run(estop_after=0.15)
    assert run.state == RunState.ALARM
    assert "SRVO-001" in run.alarm_text


def test_operator_waits():
    run, ctl, ev = _run(index_mode="operator")
    assert run.state == RunState.DONE
    texts = [d["text"] for k, d in ev if k == "operator"]
    assert any("공구" in t for t in texts) and any("인덱스" in t for t in texts)


def test_unsupported_command_rejected():
    r = load_robot("fanuc_r2000ic_165f")
    ctl = FakeRMIController(r.joint_limits_deg, r.max_joint_speed_deg_s).start()
    cli = RMIClient("127.0.0.1", ctl.port)
    cli.connect()
    with pytest.raises(RMIError):
        cli.command("FRC_WriteNumericRegister", RegisterNumber=1, RegisterValue=1.0)
    assert cli.status()["ServoReady"] == 1
    cli.close()
    ctl.stop()


def test_short_move_stats():
    st = short_move_stats(_Job())
    # 직선 절삭 10구간은 끝점 하나로 합쳐짐. 절삭 시작점이 내린 점과 같아 길이 0 인 동작은 공정마다 1개
    assert st["raw_moves"] == 26 and st["moves"] == 8 and st["short"] == 2


def test_network_helpers():
    assert local_ips()
    assert same_subnet("192.168.0.10", "192.168.0.200") and not same_subnet("192.168.0.10", "192.168.1.2")
    ok, _ = check_tcp("127.0.0.1", 1, timeout=0.2)
    assert not ok
