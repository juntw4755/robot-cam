import numpy as np
import pytest

from robotcam.cam.operations import (FinishParams, RoughingParams, SemiFinishParams, Stock, finishing_5axis,
                                     roughing, semi_finishing)
from robotcam.cam.toolpath import MoveType
from robotcam.cam.zmap import ZMap, drop_cutter_rows
from robotcam.core.mesh import Mesh, box_mesh
from robotcam.tools.library import Tool


def sphere_cap_mesh(R=30.0, zc=0.0, n=60):
    """z>=0 인 반구 (+ 바닥은 없음) — 법선이 바깥쪽."""
    th = np.linspace(0, np.pi / 2, n)
    ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    V = [[0, 0, zc + R]]
    for t in th[1:]:
        for p in ph:
            V.append([R * np.sin(t) * np.cos(p), R * np.sin(t) * np.sin(p), zc + R * np.cos(t)])
    V = np.array(V)
    F = []
    m = len(ph)
    for j in range(m):
        F.append([0, 1 + j, 1 + (j + 1) % m])
    for i in range(len(th) - 2):
        for j in range(m):
            a = 1 + i * m + j
            b = 1 + i * m + (j + 1) % m
            c = a + m
            d = b + m
            F += [[a, c, b], [b, c, d]]
    return Mesh(V, np.array(F))


@pytest.fixture
def box_setup():
    part = box_mesh(-20, -20, 0, 20, 20, 10)
    stock = Stock(-25, -25, 0, 25, 25, 15)
    zm = ZMap.from_mesh(part, 0.5, (-35, -35), (35, 35), floor=0.0)
    return part, stock, zm


def test_zmap_box(box_setup):
    _, _, zm = box_setup
    ix, iy = zm.index(0, 0)
    assert zm.z[iy, ix] == pytest.approx(10)
    assert np.allclose(zm.normals[iy, ix], [0, 0, 1])
    ix, iy = zm.index(30, 30)
    assert not zm.has_part[iy, ix]


def test_drop_cutter_flat_near_edge(box_setup):
    _, _, zm = box_setup
    _, iy = zm.index(0, 0)
    ch = drop_cutter_rows(zm, np.array([iy]), "flat", 5.0)[0]
    xs = zm.xs()
    assert ch[np.argmin(abs(xs - 24))] == pytest.approx(10)  # 공구 가장자리가 박스에 걸림
    assert ch[np.argmin(abs(xs - 26))] == pytest.approx(0)


def test_roughing_respects_allowance(box_setup):
    part, stock, zm = box_setup
    tool = Tool(1, "D10", "flat", 10, stepdown=4, stepover=6)
    tp = roughing(zm, stock, tool, RoughingParams(1, allowance=1.0), safe_z=40)
    P = np.array([m.pos for m in tp.moves if m.type == MoveType.CUT])
    assert len(P) > 0
    # 공구(반경 5) 아래 형상 최고점 + 여유 이상이어야 한다 (가우지 없음)
    X, Y = np.meshgrid(zm.xs(), zm.ys())
    for p in P:
        near = (X - p[0]) ** 2 + (Y - p[1]) ** 2 <= 5.0 ** 2
        assert p[2] >= zm.z[near].max() + 1.0 - 1e-6
    assert any(abs(p[2] - 11.0) < 1e-6 for p in P)  # 박스 위 여유 1mm 남김
    assert P[:, 2].min() == pytest.approx(1.0)  # 바깥은 바닥 + 여유까지


def test_semi_and_finish_on_box(box_setup):
    part, stock, zm = box_setup
    ball = Tool(2, "R3", "ball", 6, stepover=2)
    tp = semi_finishing(zm, stock, ball, SemiFinishParams(2, allowance=0.3), safe_z=40)
    P = np.array([m.pos for m in tp.moves if m.type == MoveType.CUT])
    assert P[:, 2].min() >= 0.3 - 1e-6
    fin = finishing_5axis(zm, stock, ball, FinishParams(2, stepover=2), safe_z=40)
    cuts = [m for m in fin.moves if m.type == MoveType.CUT]
    assert cuts
    for m in cuts:
        assert np.allclose(m.axis, [0, 0, 1])
        assert m.pos[2] == pytest.approx(10.0)


def test_finish_axis_is_surface_normal():
    R = 30.0
    mesh = sphere_cap_mesh(R)
    zm = ZMap.from_mesh(mesh, 0.5, (-40, -40), (40, 40), floor=0.0)
    stock = Stock(-32, -32, 0, 32, 32, 35)
    tool = Tool(3, "R3", "ball", 6, flute_length=20, stepover=3)
    fin = finishing_5axis(zm, stock, tool, FinishParams(3, stepover=3, max_tilt_deg=60), safe_z=60)
    cuts = [m for m in fin.moves if m.type == MoveType.CUT]
    assert len(cuts) > 50
    for m in cuts:
        radial = m.pos / np.linalg.norm(m.pos)
        assert np.dot(radial, m.axis) > 0.999       # 공구축 = 구면 법선
        assert np.linalg.norm(m.pos) == pytest.approx(R, abs=0.1)  # 공구 끝이 표면 위
        assert np.degrees(np.arccos(m.axis[2])) <= 60 + 1e-6


def test_rest_finishing_only_where_big_tool_cannot_reach():
    # 바닥 위에 좁은 홈(폭 3mm)이 있는 블록: D4 볼은 홈 바닥에 못 들어가고 D2 볼은 들어간다
    a = box_mesh(-20, -10, 0, -1.5, 10, 10)
    b = box_mesh(1.5, -10, 0, 20, 10, 10)
    c = box_mesh(-1.5, -10, 0, 1.5, 10, 7)
    zm = ZMap.from_mesh(Mesh.merge([a, b, c]), 0.1, (-25, -15), (25, 15), floor=0.0)
    stock = Stock(-20, -10, 0, 20, 10, 12)
    big = Tool(3, "R2", "ball", 4, flute_length=12, stickout=40, holder_diameter=20)
    small = Tool(4, "R1", "ball", 2, flute_length=6, stickout=25, holder_diameter=20)
    rest = finishing_5axis(zm, stock, small, FinishParams(4, stepover=1.0, ref_tool=3, rest_margin=0.5), 40,
                           rest_ref=big)
    P = np.array([m.pos for m in rest.moves if m.type == MoveType.CUT])
    assert len(P) > 0
    assert np.all(np.abs(P[:, 0]) < 3.5)         # 홈 근처만 잔삭
    assert P[:, 2].min() == pytest.approx(7.0)    # 홈 바닥까지 내려감
