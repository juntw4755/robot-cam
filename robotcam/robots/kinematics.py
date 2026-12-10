"""OPW 기구학 (Brandstötter et al., 2014, "An analytical solution of the inverse
kinematics problem of industrial serial manipulators with an ortho-parallel basis
and a spherical wrist").

관절각 입출력은 '컨트롤러 관절각' (deg) 이다. FANUC 의 J2/J3 커플링도 여기서 처리한다.
반환되는 포즈는 로봇 월드 좌표계(컨트롤러 WORLD) 기준 플랜지 포즈이다.
"""
from __future__ import annotations

import numpy as np

from robotcam.core.geometry import make_tf, rot_y, rot_z, wpr_to_rot
from robotcam.robots.model import RobotModel


class OPWKinematics:
    def __init__(self, robot: RobotModel):
        self.robot = robot
        p = robot.opw
        self.p = p
        self.offsets = np.radians(p.offsets_deg)
        self.signs = np.asarray(p.sign_corrections, dtype=float)
        self.T_world_base = make_tf(p=[0.0, 0.0, robot.world_offset_z])
        self.T_world_base_inv = make_tf(p=[0.0, 0.0, -robot.world_offset_z])
        Rc = wpr_to_rot(*robot.flange_correction_wpr)
        self.T_flange_corr = make_tf(Rc)
        self.T_flange_corr_inv = make_tf(Rc.T)
        self.limits = np.asarray(robot.joint_limits_deg, dtype=float)

    # ---- 관절각 변환 -------------------------------------------------------
    def _ctrl_to_model(self, q_deg) -> np.ndarray:
        q = np.array(q_deg, dtype=float)
        if self.robot.j2_j3_coupling:
            q[2] = q[2] - q[1]
        return q

    def _model_to_ctrl(self, q_deg) -> np.ndarray:
        q = np.array(q_deg, dtype=float)
        if self.robot.j2_j3_coupling:
            q[2] = q[2] + q[1]
        return q

    # ---- 순기구학 ----------------------------------------------------------
    def _wrist_center_and_R0c(self, th):
        p = self.p
        psi3 = np.arctan2(p.a2, p.c3)
        k = np.hypot(p.a2, p.c3)
        cx1 = p.c2 * np.sin(th[1]) + k * np.sin(th[1] + th[2] + psi3) + p.a1
        cy1 = p.b
        cz1 = p.c2 * np.cos(th[1]) + k * np.cos(th[1] + th[2] + psi3)
        c1, s1 = np.cos(th[0]), np.sin(th[0])
        c = np.array([cx1 * c1 - cy1 * s1, cx1 * s1 + cy1 * c1, cz1 + p.c1])
        R0c = rot_z(th[0]) @ rot_y(th[1] + th[2])
        return c, R0c

    def fk(self, q_deg) -> np.ndarray:
        """컨트롤러 관절각(deg) -> 월드 기준 플랜지 4x4."""
        qm = np.radians(self._ctrl_to_model(q_deg))
        th = qm * self.signs - self.offsets
        c, R0c = self._wrist_center_and_R0c(th)
        Rce = rot_z(th[3]) @ rot_y(th[4]) @ rot_z(th[5])
        R = R0c @ Rce
        pos = c + self.p.c4 * R[:, 2]
        return self.T_world_base @ make_tf(R, pos) @ self.T_flange_corr

    def link_points(self, q_deg) -> np.ndarray:
        """간이 시각화용 관절 위치들 (월드): base, J2, J3, wrist center, flange."""
        qm = np.radians(self._ctrl_to_model(q_deg))
        th = qm * self.signs - self.offsets
        p = self.p
        rz = rot_z(th[0])
        j2 = rz @ np.array([p.a1, p.b, p.c1])
        j3 = j2 + rz @ (rot_y(th[1]) @ np.array([0.0, 0.0, p.c2]))
        wc, _ = self._wrist_center_and_R0c(th)
        pts = np.array([np.zeros(3), j2, j3, wc]) + np.array([0.0, 0.0, self.robot.world_offset_z])
        return np.vstack([pts, self.fk(q_deg)[:3, 3]])

    # ---- 역기구학 ----------------------------------------------------------
    def ik_all(self, T_flange_world: np.ndarray) -> list[np.ndarray]:
        """월드 기준 플랜지 포즈 -> 최대 8개의 해 (컨트롤러 관절각 deg, 관절 한계 미검사)."""
        p = self.p
        T = self.T_world_base_inv @ T_flange_world @ self.T_flange_corr_inv
        R = T[:3, :3]
        c = T[:3, 3] - p.c4 * R[:, 2]
        cx0, cy0, cz0 = c
        nx1 = np.sqrt(max(cx0 ** 2 + cy0 ** 2 - p.b ** 2, 0.0)) - p.a1
        cz1 = cz0 - p.c1
        s1_2 = nx1 ** 2 + cz1 ** 2
        s2_2 = (nx1 + 2 * p.a1) ** 2 + cz1 ** 2
        k_2 = p.a2 ** 2 + p.c3 ** 2
        k = np.sqrt(k_2)
        s1, s2 = np.sqrt(s1_2), np.sqrt(s2_2)

        th1_i = np.arctan2(cy0, cx0) - np.arctan2(p.b, nx1 + p.a1)
        th1_ii = np.arctan2(cy0, cx0) + np.arctan2(p.b, nx1 + p.a1) - np.pi
        psi = np.arctan2(p.a2, p.c3)

        sols = []
        for th1, s, s_2, base_ang in (
            (th1_i, s1, s1_2, np.arctan2(nx1, cz1)),
            (th1_ii, s2, s2_2, -np.arctan2(nx1 + 2 * p.a1, cz1)),
        ):
            ca = (s_2 + p.c2 ** 2 - k_2) / (2 * s * p.c2) if s > 1e-9 else 2.0
            cb = (s_2 - p.c2 ** 2 - k_2) / (2 * p.c2 * k)
            if abs(ca) > 1 + 1e-9 or abs(cb) > 1 + 1e-9:
                continue  # 도달 불가
            A = np.arccos(np.clip(ca, -1, 1))
            B = np.arccos(np.clip(cb, -1, 1))
            for th2, th3 in ((-A + base_ang, B - psi), (A + base_ang, -B - psi)):
                R0c = rot_z(th1) @ rot_y(th2 + th3)
                Rce = R0c.T @ R
                th5 = np.arctan2(np.hypot(Rce[0, 2], Rce[1, 2]), Rce[2, 2])
                if abs(np.sin(th5)) > 1e-9:
                    th4 = np.arctan2(Rce[1, 2], Rce[0, 2])
                    th6 = np.arctan2(Rce[2, 1], -Rce[2, 0])
                else:  # 손목 특이점: th4 = 0 으로 고정
                    th4 = 0.0
                    M = rot_y(th5).T @ Rce
                    th6 = np.arctan2(M[1, 0], M[0, 0])
                for w in ((th4, th5, th6), (th4 + np.pi, -th5, th6 + np.pi)):
                    th = np.array([th1, th2, th3, *w])
                    qm = (th + self.offsets) * self.signs
                    qm = np.degrees(np.arctan2(np.sin(qm), np.cos(qm)))
                    sols.append(self._model_to_ctrl(qm))
        return sols

    def within_limits(self, q) -> bool:
        return bool(np.all(q >= self.limits[:, 0] - 1e-6) and np.all(q <= self.limits[:, 1] + 1e-6))

    def ik(self, T_flange_world: np.ndarray, q_ref=None) -> list[np.ndarray]:
        """관절 한계 내의 해. 다회전 관절(J4,J6 등)은 q_ref 에 가장 가까운 2π 배수로 맞춘다.

        q_ref 가 주어지면 거리 순으로 정렬해서 반환한다.
        """
        out = []
        for q in self.ik_all(T_flange_world):
            q = q.copy()
            for j in range(6):
                lo, hi = self.limits[j]
                if hi - lo > 360:
                    ref = q_ref[j] if q_ref is not None else 0.5 * (lo + hi)
                    q[j] += 360.0 * np.round((ref - q[j]) / 360.0)
                    while q[j] > hi:
                        q[j] -= 360
                    while q[j] < lo:
                        q[j] += 360
            if self.within_limits(q):
                out.append(q)
        if q_ref is not None:
            out.sort(key=lambda s: float(np.sum(np.abs(s - q_ref))))
        return out
