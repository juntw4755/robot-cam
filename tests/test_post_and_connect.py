import socket
import struct
import time

import numpy as np

from robotcam.cam.toolpath import MoveType, Toolpath
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver
from robotcam.connect import available, create_connection
from robotcam.connect.stream_motion import STATE_FMT, STATE_SIZE, parse_state
from robotcam.post.fanuc_ls import FanucPostConfig, post_job
from robotcam.robots.model import load_robot


def simple_toolpath():
    tp = Toolpath("TEST T1", 1, 18000)
    tp.add(MoveType.RAPID, [0, 0, 50])
    tp.add(MoveType.PLUNGE, [0, 0, 10], feed=600)
    for x in np.linspace(0, 100, 11):
        tp.add(MoveType.CUT, [x, 0, 10], feed=3000)
    tp.add(MoveType.RETRACT, [100, 0, 50], feed=600)
    return tp


def test_solver_and_post(tmp_path):
    cell = Cell(load_robot("fanuc_r2000ic_165f"))
    tp = simple_toolpath()
    rp = PathSolver(cell, 60).solve(tp)
    assert not rp.unreachable
    assert not rp.discontinuities()
    # 계산된 관절각으로 다시 FK 하면 TCP 가 목표 위치
    for pt in rp.points:
        Tf = cell.robot_base @ cell.kin.fk(pt.q) @ cell.flange_to_tcp(60)
        assert np.allclose(Tf, pt.T_tcp_world, atol=1e-6)
    files = post_job(cell, [rp, rp], tmp_path, FanucPostConfig(max_points=8, tool_change="auto"))
    names = [f.name for f in files]
    assert names[0] == "RCMAIN.LS"
    main = files[0].read_text()
    assert "CALL TOOL_CHG(1)" in main and "CALL RCO01_002" in main
    sub = files[1].read_text()
    assert sub.count("P[") == 2 * 8 and "GP2:" in sub and sub.strip().endswith("/END")


def test_parse_stream_motion_state():
    vals = [0, 1, 42, 0b1001, 0, 0, 0, 0, 1234] + list(range(9)) + [10.0, 20, 30, 40, 50, 60, 70, 0, 0] + [0] * 9
    data = struct.pack(STATE_FMT, *vals)
    assert len(data) == STATE_SIZE == 132
    st = parse_state(data)
    assert np.allclose(st.joints_deg, [10, 20, 30, 40, 50, 60])
    assert st.extra_axes_deg[0] == 70 and st.in_motion


def test_stream_motion_connection_with_fake_robot():
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.settimeout(2)
    port = srv.getsockname()[1]
    conn = create_connection({"type": "stream_motion", "host": "127.0.0.1", "port": port})
    conn.start()
    try:
        msg, addr = srv.recvfrom(64)
        assert struct.unpack(">II", msg) == (0, 1)  # start packet
        vals = [0, 1, 1, 0, 0, 0, 0, 0, 0] + [0] * 9 + [1.0, 2, 3, 4, 5, 6, 0, 0, 0] + [0] * 9
        for _ in range(3):
            srv.sendto(struct.pack(STATE_FMT, *vals), addr)
        t0 = time.time()
        while conn.latest() is None and time.time() - t0 < 2:
            time.sleep(0.01)
        assert np.allclose(conn.latest().joints_deg, [1, 2, 3, 4, 5, 6])
    finally:
        conn.stop()
        srv.close()


def test_connection_registry():
    assert {"simulated", "stream_motion"} <= set(available())
