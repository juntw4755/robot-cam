import numpy as np

from robotcam.cam.operations import Stock
from robotcam.cam.toolpath import Move, MoveType, Toolpath
from robotcam.cell.avoid import _rodrigues, split_at_flips
from robotcam.cell.cell import Cell
from robotcam.cell.solver import PathSolver
from robotcam.robots.model import load_robot
from robotcam.sim.collision import CheckSettings, CollisionChecker, kinematic_report
from robotcam.sim.stock import StockSim
from robotcam.tools.library import Tool


def _line(z_cut, z_safe=60.0):
    tp = Toolpath("T", 1, 18000)
    tp.add(MoveType.RAPID, [-40, 0, z_safe])
    tp.add(MoveType.PLUNGE, [-40, 0, z_cut], feed=600)
    for x in np.linspace(-40, 40, 17):
        tp.add(MoveType.CUT, [x, 0, z_cut], feed=3000)
    tp.add(MoveType.RETRACT, [40, 0, z_safe], feed=600)
    return tp


def test_stock_sim_removes_material():
    sim = StockSim(Stock(-30, -30, 0, 30, 30, 40), res=1.0)
    tool = Tool(1, "D10", "flat", 10.0, flute_length=30, stickout=60)
    assert sim.value(np.array([[0.0, 0, 35]]))[0] > 0
    sim.run(_line(30.0), tool)
    assert sim.value(np.array([[0.0, 0, 35]]))[0] < 0      # 깎였다
    assert sim.value(np.array([[0.0, 15, 35]]))[0] > 0     # 공구 밖은 그대로


def test_holder_collision_detected():
    cell = Cell(load_robot("fanuc_r2000ic_165f"))
    chk = CollisionChecker(cell, CheckSettings())
    stock = Stock(-30, -30, 0, 30, 30, 40)
    short = Tool(1, "D10", "flat", 10.0, flute_length=10, stickout=15, holder_length=40)
    long_ = Tool(1, "D10", "flat", 10.0, flute_length=30, stickout=80, holder_length=40)
    # 25mm 깊이 홈: 날 길이 10mm 짧은 공구는 홀더가 소재에 닿고, 긴 공구는 안 닿는다
    for tool, expect in ((short, True), (long_, False)):
        tp = _line(15.0)
        rp = PathSolver(cell, tool.stickout).solve(tp)
        rep = chk.check(rp, tool, StockSim(stock, res=1.0))
        assert any("소재" in k for k in rep.collisions) == expect, rep.collisions


def test_split_at_flips_moves_reconfiguration_into_air():
    cell = Cell(load_robot("fanuc_r2000ic_165f"))
    solver = PathSolver(cell, 60)
    tp = _line(20.0)
    rp = solver.solve(tp)
    # 가운데 절삭점에서 강제로 자세 급변을 만든다
    i = 10
    rp.points[i].q = rp.points[i].q + np.array([0, 0, 0, 90, 0, -90.0])
    assert i in rp.discontinuities()
    new_tp, new_rp = split_at_flips(tp, rp, solver, clearance=15.0)
    # 들어갈 때와 나올 때 두 곳 -> 각각 후퇴/공중이동/재진입 3개 추가
    assert len(new_tp.moves) == len(tp.moves) + 3 * len(rp.discontinuities())
    kinds = [m.type for m in new_tp.moves[i:i + 4]]
    assert kinds == [MoveType.RETRACT, MoveType.RAPID, MoveType.PLUNGE, MoveType.CUT]
    assert not new_rp.discontinuities()


def test_ball_tilt_keeps_ball_center():
    r = 2.0
    pos, axis = np.array([1.0, 2, 3]), np.array([0, 0, 1.0])
    ax = _rodrigues(axis, np.array([0, np.radians(12), 0]))
    new_tip = pos + r * axis - r * ax
    assert np.allclose(new_tip + r * ax, pos + r * axis)
    assert abs(np.degrees(np.arccos(ax @ axis)) - 12.0) < 1e-9


def test_kinematic_report_counts():
    cell = Cell(load_robot("fanuc_r2000ic_165f"))
    rp = PathSolver(cell, 60).solve(_line(20.0))
    rep = kinematic_report(cell, rp, CheckSettings())
    assert rep.unreachable == 0 and rep.discontinuities == 0
    assert rep.min_abs_j5 <= 180
