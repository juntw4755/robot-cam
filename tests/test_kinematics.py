import numpy as np
import pytest

from robotcam.core.geometry import rot_to_wpr, tf_to_xyzwpr, wpr_to_rot
from robotcam.robots.kinematics import OPWKinematics
from robotcam.robots.model import list_robots, load_robot


def test_registry_has_r2000ic():
    assert "fanuc_r2000ic_165f" in list_robots()


def test_wpr_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        w, p, r = rng.uniform(-179, 179), rng.uniform(-89, 89), rng.uniform(-179, 179)
        assert np.allclose(rot_to_wpr(wpr_to_rot(w, p, r)), (w, p, r), atol=1e-6)


def test_zero_pose_r2000ic():
    k = OPWKinematics(load_robot("fanuc_r2000ic_165f"))
    x, y, z, *_ = tf_to_xyzwpr(k.fk(np.zeros(6)))
    assert (x, y, z) == pytest.approx((1807.0, 0.0, 1300.0), abs=1e-6)


@pytest.mark.parametrize("rid", list(list_robots()))
def test_fk_ik_roundtrip(rid):
    k = OPWKinematics(load_robot(rid))
    rng = np.random.default_rng(0)
    for _ in range(300):
        q = rng.uniform(k.limits[:, 0], k.limits[:, 1])
        q[3], q[5] = rng.uniform(-170, 170, 2)
        T = k.fk(q)
        sols = k.ik_all(T)
        assert sols, "해가 있어야 함"
        for s in sols:
            assert np.allclose(k.fk(s), T, atol=1e-6)
        diff = [np.max(np.abs((s - q + 180) % 360 - 180)) for s in sols]
        assert min(diff) < 1e-5


def test_ik_respects_limits_and_ref():
    k = OPWKinematics(load_robot("fanuc_r2000ic_165f"))
    q = np.array([10, 20, -10, 30, -40, 50.0])
    sols = k.ik(k.fk(q), q_ref=q)
    assert np.allclose(sols[0], q, atol=1e-6)
    assert all(k.within_limits(s) for s in sols)


def test_visual_chain_matches_kinematics():
    """3D 형상용 링크 체인의 플랜지가 IK/FK 모델과 정확히 일치해야 화면과 실제 동작이 같다."""
    from robotcam.core.geometry import make_tf
    from robotcam.robots.visual import RobotVisual

    k = OPWKinematics(load_robot("fanuc_r2000ic_165f"))
    v = RobotVisual.for_robot(k)
    assert v is not None and all(m is not None for m in v.meshes())
    tool0 = make_tf(wpr_to_rot(180, -90, 0))  # URDF link_6 -> FANUC 페이스플레이트
    rng = np.random.default_rng(3)
    for _ in range(100):
        q = rng.uniform(k.limits[:, 0], k.limits[:, 1])
        assert np.allclose(v.link_transforms(q)[-1] @ tool0, k.fk(q), atol=1e-9)
