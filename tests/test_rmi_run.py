import time

import numpy as np

from robotcam.cam.toolpath import MoveType, Toolpath
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver
from robotcam.connect.fake_rmi import FakeRMIController
from robotcam.connect.netutil import check_tcp, local_ips, same_subnet
from robotcam.connect.rmi import RMIClient
from robotcam.robots.model import load_robot
from robotcam.run.executor import JobRunner, RunConfig, RunState, build_steps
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
        self.robot_paths = [PathSolver(self.cell, 60).solve(tp)]


def _run(fault=None, tool_change="auto", estop_after=None):
    job = _Job()
    r = job.cell.robot
    ctl = FakeRMIController(r.joint_limits_deg, r.max_joint_speed_deg_s, time_scale=200, fault_at_seq=fault).start()
    cli = RMIClient("127.0.0.1", ctl.port)
    cli.connect()
    cfg = RunConfig(tool_change=tool_change)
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


def test_run_to_completion():
    run, ctl, ev = _run()
    assert run.state == RunState.DONE, run.alarm_text
    assert "RCTOOL" in ctl.calls and "RCINDEX" in ctl.calls
    assert ctl.registers[50] == 0.0 and ctl.registers[51] == 1
    assert np.allclose(ctl.q, [0, 0, 0, 0, -90, 0])
    assert ctl.dout[1] == 0


def test_alarm_stops_and_reports():
    run, ctl, ev = _run(fault=8)
    assert run.state == RunState.ALARM
    assert "SRVO-050" in run.alarm_text
    assert any(k == "alarm" for k, _ in ev)
    assert ctl.executed < 8


def test_manual_tool_change_waits_for_operator():
    run, ctl, ev = _run(tool_change="manual")
    assert run.state == RunState.DONE
    assert any(k == "operator" for k, _ in ev)


def test_network_helpers():
    assert local_ips()
    assert same_subnet("192.168.0.10", "192.168.0.200") and not same_subnet("192.168.0.10", "192.168.1.2")
    ok, _ = check_tcp("127.0.0.1", 1, timeout=0.2)
    assert not ok
