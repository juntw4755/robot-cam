"""설정 화면: 셀 배치(로봇·포지셔너·스핀들·공작물·좌표계), 가공 공통값, FANUC 출력, 로봇 연결."""
from __future__ import annotations

import copy

from PySide6 import QtWidgets

from robotcam.connect import available as available_connections
from robotcam.robots.model import list_robots, load_robot


class PoseEdit(QtWidgets.QWidget):
    """X, Y, Z (mm) / W, P, R (deg) 입력."""

    KEYS = ("x", "y", "z", "w", "p", "r")

    def __init__(self, d: dict | None = None):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.boxes = {}
        for k in self.KEYS:
            b = QtWidgets.QDoubleSpinBox()
            b.setRange(-100000, 100000) if k in "xyz" else b.setRange(-360, 360)
            b.setDecimals(1 if k in "xyz" else 2)
            b.setSuffix(" mm" if k in "xyz" else "°")
            b.setPrefix(k.upper() + " ")
            b.setValue(float((d or {}).get(k, 0.0)))
            b.setMinimumWidth(92)
            lay.addWidget(b)
            self.boxes[k] = b

    def value(self) -> dict:
        return {k: round(b.value(), 4) for k, b in self.boxes.items()}


def _spin(val, lo, hi, dec=1, suffix=""):
    b = QtWidgets.QDoubleSpinBox()
    b.setRange(lo, hi)
    b.setDecimals(dec)
    b.setSuffix(suffix)
    b.setValue(float(val))
    return b


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, job_dict: dict, conn_cfg: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("설정")
        self.resize(900, 560)
        self.d = copy.deepcopy(job_dict)
        cell = self.d.setdefault("cell", {})
        post = self.d.setdefault("post", {})
        tabs = QtWidgets.QTabWidget()

        # --- 셀 배치
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.robot = QtWidgets.QComboBox()
        for rid in list_robots():
            self.robot.addItem(load_robot(rid).name, rid)
        self.robot.setCurrentIndex(max(self.robot.findData(cell.get("robot", "fanuc_r2000ic_165f")), 0))
        f.addRow("로봇 기종", self.robot)
        self.robot_base = PoseEdit(cell.get("robot_base"))
        f.addRow("로봇 설치 위치 (WORLD)", self.robot_base)
        pos = cell.get("positioner", {})
        self.pos_base = PoseEdit(pos.get("base", {"x": 2000, "z": -400}))
        f.addRow("포지셔너 위치 (회전축 = Z)", self.pos_base)
        lim = pos.get("limits_deg", [-360, 360])
        lim_w = QtWidgets.QWidget()
        ll = QtWidgets.QHBoxLayout(lim_w)
        ll.setContentsMargins(0, 0, 0, 0)
        self.pos_lo, self.pos_hi = _spin(lim[0], -720, 720, 1, "°"), _spin(lim[1], -720, 720, 1, "°")
        self.pos_grp = QtWidgets.QSpinBox()
        self.pos_grp.setRange(1, 8)
        self.pos_grp.setValue(int(pos.get("group", 2)))
        self.pos_grp.setPrefix("모션 그룹 ")
        for x in (self.pos_lo, QtWidgets.QLabel("~"), self.pos_hi, self.pos_grp):
            ll.addWidget(x)
        f.addRow("포지셔너 회전 범위", lim_w)
        self.spindle = PoseEdit(cell.get("flange_to_spindle", {"z": 250}))
        f.addRow("스핀들 장착 (플랜지 기준)", self.spindle)
        self.wp = PoseEdit(cell.get("workpiece_on_table"))
        f.addRow("공작물 위치 (테이블 기준)", self.wp)
        self.part = PoseEdit(self.d.get("part_placement"))
        f.addRow("STEP 형상 배치 (공작물 기준)", self.part)
        sw = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        self.scale = _spin(float(self.d.get("part_scale", 1.0)) * 100.0, 1, 1000, 1, " %")
        self.auto_center = QtWidgets.QCheckBox("테이블 중심에 자동 배치")
        self.auto_center.setChecked(bool(self.d.get("auto_center", False)))
        sl.addWidget(self.scale)
        sl.addWidget(self.auto_center)
        sl.addStretch(1)
        f.addRow("STEP 크기 배율", sw)
        self.uframe = PoseEdit(cell.get("uframe"))
        f.addRow("사용자 좌표계 UFRAME", self.uframe)
        uw = QtWidgets.QWidget()
        ul = QtWidgets.QHBoxLayout(uw)
        ul.setContentsMargins(0, 0, 0, 0)
        self.uf_num, self.ut_num = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
        for b, v, pre in ((self.uf_num, cell.get("uframe_num", 1), "UF "), (self.ut_num, cell.get("utool_num", 1), "UT ")):
            b.setRange(0, 10)
            b.setValue(int(v))
            b.setPrefix(pre)
            ul.addWidget(b)
        ul.addStretch(1)
        f.addRow("좌표계 번호", uw)
        tabs.addTab(w, "셀 배치")

        # --- 가공 공통
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        st = self.d.get("stock", {})
        self.margin_xy = _spin(st.get("margin_xy", 5), 0, 500, 1, " mm")
        self.margin_top = _spin(st.get("margin_top", 5), 0, 500, 1, " mm")
        self.res = _spin(self.d.get("zmap_resolution", 0.5), 0.05, 5, 2, " mm")
        self.clear = _spin(self.d.get("safe_clearance", 20), 1, 500, 1, " mm")
        f.addRow("소재 여유 (옆면)", self.margin_xy)
        f.addRow("소재 여유 (윗면)", self.margin_top)
        f.addRow("계산 격자 간격 (작을수록 정밀·느림)", self.res)
        f.addRow("안전 높이 (소재 윗면 위)", self.clear)
        tabs.addTab(w, "가공 공통")

        # --- FANUC 출력
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.prefix = QtWidgets.QLineEdit(post.get("prefix", "RC"))
        self.max_pts = QtWidgets.QSpinBox()
        self.max_pts.setRange(100, 10000)
        self.max_pts.setValue(int(post.get("max_points", 1500)))
        self.rapid = _spin(post.get("rapid_speed_mm_s", 500), 1, 4000, 0, " mm/sec")
        self.jpct = QtWidgets.QSpinBox()
        self.jpct.setRange(1, 100)
        self.jpct.setSuffix(" %")
        self.jpct.setValue(int(post.get("joint_speed_pct", 20)))
        self.cnt = QtWidgets.QSpinBox()
        self.cnt.setRange(0, 100)
        self.cnt.setPrefix("CNT")
        self.cnt.setValue(int(post.get("cut_cnt", 100)))
        self.tc = QtWidgets.QComboBox()
        self.tc.addItem("수동 (MESSAGE + PAUSE)", "manual")
        self.tc.addItem("자동 (CALL 공구교환 프로그램)", "auto")
        self.tc.setCurrentIndex(max(self.tc.findData(post.get("tool_change", "manual")), 0))
        self.tc_prog = QtWidgets.QLineEdit(post.get("tool_change_prog", "TOOL_CHG"))
        self.home = QtWidgets.QLineEdit(post.get("home_prog", ""))
        self.sp_on = QtWidgets.QPlainTextEdit("\n".join(post.get("spindle_on", ["GO[1]={rpm}", "DO[1]=ON", "WAIT 3.00(sec)"])))
        self.sp_off = QtWidgets.QPlainTextEdit("\n".join(post.get("spindle_off", ["DO[1]=OFF", "WAIT 2.00(sec)"])))
        for t in (self.sp_on, self.sp_off):
            t.setFixedHeight(70)
        f.addRow("프로그램 이름 접두어", self.prefix)
        f.addRow("서브프로그램당 최대 점 수", self.max_pts)
        f.addRow("비절삭 이동 속도", self.rapid)
        f.addRow("관절 이동 속도", self.jpct)
        f.addRow("절삭 경로 위치결정", self.cnt)
        f.addRow("공구 교환 방식", self.tc)
        f.addRow("공구 교환 프로그램 (자동)", self.tc_prog)
        f.addRow("홈 복귀 프로그램 (선택)", self.home)
        f.addRow("스핀들 ON 명령 ({rpm} = 회전수)", self.sp_on)
        f.addRow("스핀들 OFF 명령", self.sp_off)
        tabs.addTab(w, "FANUC 출력")

        # --- 로봇 연결
        w = QtWidgets.QWidget()
        f = QtWidgets.QFormLayout(w)
        self.conn_type = QtWidgets.QComboBox()
        self.conn_type.addItems(available_connections())
        self.conn_type.setCurrentText(conn_cfg.get("type", "stream_motion"))
        self.conn_host = QtWidgets.QLineEdit(conn_cfg.get("host", "192.168.0.10"))
        self.conn_port = QtWidgets.QSpinBox()
        self.conn_port.setRange(1, 65535)
        self.conn_port.setValue(int(conn_cfg.get("port", 60015)))
        f.addRow("연결 방식", self.conn_type)
        f.addRow("컨트롤러 IP", self.conn_host)
        f.addRow("포트", self.conn_port)
        f.addRow(QtWidgets.QLabel("Stream Motion: 컨트롤러에서 IBGN start[*] 가 포함된 TP 프로그램을 실행한 상태에서 연결합니다.\n"
                                  "현재는 로봇 자세를 읽기만 하며, PC 에서 로봇을 움직이지 않습니다."))
        tabs.addTab(w, "로봇 연결")

        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(tabs)
        lay.addWidget(bb)
        self.tabs = tabs

    def result_dicts(self) -> tuple[dict, dict]:
        d = self.d
        cell = d.setdefault("cell", {})
        cell["robot"] = self.robot.currentData()
        cell["robot_base"] = self.robot_base.value()
        cell["positioner"] = {"base": self.pos_base.value(), "limits_deg": [self.pos_lo.value(), self.pos_hi.value()],
                              "group": self.pos_grp.value()}
        cell["flange_to_spindle"] = self.spindle.value()
        cell["workpiece_on_table"] = self.wp.value()
        cell["uframe"] = self.uframe.value()
        cell["uframe_num"] = self.uf_num.value()
        cell["utool_num"] = self.ut_num.value()
        d["part_placement"] = self.part.value()
        d["part_scale"] = round(self.scale.value() / 100.0, 6)
        d["auto_center"] = self.auto_center.isChecked()
        d["stock"] = {**d.get("stock", {}), "margin_xy": self.margin_xy.value(), "margin_top": self.margin_top.value()}
        d["zmap_resolution"] = self.res.value()
        d["safe_clearance"] = self.clear.value()
        d["post"] = {**d.get("post", {}), "prefix": self.prefix.text().strip() or "RC", "max_points": self.max_pts.value(),
                     "rapid_speed_mm_s": self.rapid.value(), "joint_speed_pct": self.jpct.value(),
                     "cut_cnt": self.cnt.value(), "tool_change": self.tc.currentData(),
                     "tool_change_prog": self.tc_prog.text().strip(), "home_prog": self.home.text().strip(),
                     "spindle_on": [s for s in self.sp_on.toPlainText().splitlines() if s.strip()],
                     "spindle_off": [s for s in self.sp_off.toPlainText().splitlines() if s.strip()]}
        conn = {"type": self.conn_type.currentText(), "host": self.conn_host.text().strip(), "port": self.conn_port.value()}
        return d, conn
