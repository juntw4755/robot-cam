"""RobotCAM 메인 화면 (PySide6 + VTK).

화면 흐름 (왼쪽 탭)
  ① 초기 설정   : 로봇 사양 선택, 바닥 기준 로봇 하단 중심·인덱스 중심 위치, 이 PC IP / 로봇 IP,
                  로봇 핸드(스핀들) 기구 연결(6축 플랜지 기준 위치·각도) -> [초기 설정 완료]
  ② 가공 설정   : 소재 크기·높이(받침대 포함), 3D 모델 파일, 공구 데이터, 공정
  ③ 경로·가공   : 경로 생성(간섭 회피) -> 간섭 확인 -> 가공 영상 재생 -> 동작 -> 알람 시 정지·경고

실행: python -m robotcam.gui.main_window [job.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

import vtk
from robotcam.cam.toolpath import MoveType
from robotcam.connect.netutil import check_tcp, local_ips, same_subnet
from robotcam.core.geometry import inv_tf, make_tf, tf_to_xyzwpr, xyzwpr_to_tf
from robotcam.gui.settings_dialog import SettingsDialog
from robotcam.gui.viewer import SceneBuilder, _actor
from robotcam.job import OP_TYPES, Job
from robotcam.robots.model import list_robots, load_robot
from robotcam.robots.visual import RobotVisual
from robotcam.run.executor import JobRunner, RunConfig, RunState, build_steps

TOOL_COLS = [("number", "번호", int), ("name", "이름", str), ("type", "형상(flat/ball/bull)", str),
             ("diameter", "직경", float), ("corner_radius", "코너R", float), ("flute_length", "날길이", float),
             ("stickout", "돌출길이", float), ("holder_diameter", "홀더Ø", float), ("holder_length", "홀더길이", float),
             ("spindle_rpm", "회전수(rpm)", float), ("feed_mm_min", "이송(mm/min)", float),
             ("plunge_mm_min", "진입이송", float), ("stepdown", "절입(ap)", float), ("stepover", "스텝오버(ae)", float)]
OP_COLS = [("type", "공정", str), ("tool", "공구번호", int), ("allowance", "남길여유", float),
           ("approach", "방향(top/side)", str), ("positioner_deg", "인덱스각", float)]
OP_LABEL = {"roughing": "황삭", "semi_finishing": "중삭", "finishing_5axis": "정삭(5축 법선)",
            "rest_finishing_5axis": "잔삭(5축 법선)"}
HAND_PRESETS = {
    "동축 (공구축 = 6축 중심축)": {"x": 0, "y": 0, "z": 250, "w": 0, "p": 0, "r": 0},
    "직각 90° (REV4 설계안)": {"x": -219, "y": 0, "z": 143, "w": 0, "p": -90, "r": 0},
    "직각 90° + 플랜지 둘레 90° 회전": {"x": 0, "y": -219, "z": 143, "w": 90, "p": 0, "r": 0},
}
SETUP_FILE = Path.home() / ".robotcam" / "initial_setup.json"
DEFAULT_JOB = Path(__file__).resolve().parents[2] / "examples" / "dome_job.json"


def _spin(val=0.0, lo=-1e5, hi=1e5, dec=1, suffix="", step=1.0):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(float(val))
    if suffix:
        s.setSuffix(suffix)
    s.setMinimumWidth(90)
    return s


class _Events(QtCore.QObject):
    """작업 스레드(JobRunner) -> GUI 스레드 신호."""
    runner = QtCore.Signal(str, object)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, job_path: str | None = None):
        super().__init__()
        self.setWindowTitle("RobotCAM - 로봇 가공 CAM")
        self.resize(1700, 1000)
        self.job_dict: dict = {}
        self.job_dir = Path.cwd()
        self.job: Job | None = None
        self.visual: RobotVisual | None = None
        self.reports = None
        self.runner: JobRunner | None = None
        self.client = None
        self.fake_ctl = None
        self.ev = _Events()
        self.ev.runner.connect(self._on_runner_event)
        self._building = False

        # ---- 3D 뷰 (가운데)
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.ren = vtk.vtkRenderer()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.ren)
        self.scene = SceneBuilder(self.ren)
        center = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        self.banner = QtWidgets.QLabel("")
        self.banner.setVisible(False)
        self.banner.setStyleSheet("background:#c62828;color:white;font-size:16px;font-weight:bold;padding:8px;")
        self.banner.setWordWrap(True)
        cl.addWidget(self.banner)
        cl.addWidget(self.vtk_widget, 1)
        sl = QtWidgets.QHBoxLayout()
        sl.addWidget(QtWidgets.QLabel("경로 위치"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.on_scrub)
        sl.addWidget(self.slider, 1)
        self.pose_label = QtWidgets.QLabel("-")
        self.pose_label.setMinimumWidth(520)
        sl.addWidget(self.pose_label)
        cl.addLayout(sl)
        self.setCentralWidget(center)

        # ---- 왼쪽 탭
        dock = QtWidgets.QDockWidget("작업", self)
        dock.setFeatures(QtWidgets.QDockWidget.NoDockWidgetFeatures)
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._scroll(self._build_setup_tab()), "① 초기 설정")
        self.tabs.addTab(self._scroll(self._build_machining_tab()), "② 가공 설정")
        self.tabs.addTab(self._scroll(self._build_run_tab()), "③ 경로 생성·가공")
        pl.addWidget(self.tabs, 1)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        pl.addWidget(self.log)
        dock.setWidget(panel)
        dock.setMinimumWidth(640)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

        tb = self.addToolBar("main")
        for text, fn in (("작업 열기", self.on_open_job), ("작업 저장", self.on_save_job),
                         ("고급 설정(출력·통신)", self.on_settings)):
            tb.addAction(text).triggered.connect(fn)

        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self._play_tick)
        self.live_timer = QtCore.QTimer(self)
        self.live_timer.timeout.connect(self._live_tick)

        self.load_job_file(job_path or (DEFAULT_JOB if DEFAULT_JOB.exists() else None))

    # ================================================================ 탭 ①
    def _scroll(self, w):
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setWidget(w)
        return sa

    def _build_setup_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        g = QtWidgets.QGroupBox("1. 로봇 사양")
        gl = QtWidgets.QFormLayout(g)
        self.robot_combo = QtWidgets.QComboBox()
        for rid in list_robots():
            self.robot_combo.addItem(load_robot(rid).name, rid)
        self.robot_combo.currentIndexChanged.connect(self._on_robot_changed)
        gl.addRow("로봇 기종", self.robot_combo)
        self.robot_spec = QtWidgets.QLabel("-")
        self.robot_spec.setWordWrap(True)
        self.robot_spec.setTextFormat(QtCore.Qt.RichText)
        gl.addRow(self.robot_spec)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("2. 배치 (바닥 기준 좌표, mm / °)")
        gl = QtWidgets.QGridLayout(g)
        self.lay_robot = [_spin(0), _spin(0), _spin(0), _spin(0, -360, 360)]
        self.lay_index = [_spin(2000), _spin(0), _spin(600), _spin(0, -360, 360)]
        heads = ["X", "Y", "Z(높이)", "방향"]
        for c, h in enumerate(heads):
            gl.addWidget(QtWidgets.QLabel(h), 0, c + 1)
        gl.addWidget(QtWidgets.QLabel("로봇 하단(베이스 바닥면) 중심"), 1, 0)
        gl.addWidget(QtWidgets.QLabel("인덱스(회전 테이블) 윗면 중심"), 2, 0)
        for c, s in enumerate(self.lay_robot):
            gl.addWidget(s, 1, c + 1)
            s.valueChanged.connect(self._on_layout_changed)
        for c, s in enumerate(self.lay_index):
            gl.addWidget(s, 2, c + 1)
            s.valueChanged.connect(self._on_layout_changed)
        gl.addWidget(QtWidgets.QLabel("인덱스 판 크기(정사각 한 변)"), 3, 0)
        self.index_size = _spin(500, 0, 5000)
        self.index_size.valueChanged.connect(self._on_layout_changed)
        gl.addWidget(self.index_size, 3, 1)
        gl.addWidget(QtWidgets.QLabel("인덱스 축 / 그룹"), 3, 2)
        self.index_group = QtWidgets.QSpinBox()
        self.index_group.setRange(1, 8)
        self.index_group.setValue(2)
        gl.addWidget(self.index_group, 3, 3)
        self.layout_info = QtWidgets.QLabel("")
        self.layout_info.setWordWrap(True)
        gl.addWidget(self.layout_info, 4, 0, 1, 5)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("3. 네트워크")
        gl = QtWidgets.QFormLayout(g)
        row = QtWidgets.QHBoxLayout()
        self.my_ip = QtWidgets.QLabel("-")
        self.my_ip.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        b = QtWidgets.QPushButton("새로 고침")
        b.clicked.connect(self._refresh_ip)
        row.addWidget(self.my_ip, 1)
        row.addWidget(b)
        gl.addRow("이 PC 의 IP 주소", row)
        self.robot_ip = QtWidgets.QLineEdit("192.168.0.10")
        self.robot_ip.textChanged.connect(self._check_subnet)
        gl.addRow("로봇 제어기 IP", self.robot_ip)
        self.conn_type = QtWidgets.QComboBox()
        self.conn_type.addItem("Remote Motion Interface (R912, 권장)", "rmi")
        self.conn_type.addItem("모의 제어기 (실제 로봇 없이 시험)", "simulated")
        self.conn_type.addItem("Stream Motion (J519, 모니터링)", "stream_motion")
        gl.addRow("통신 방식", self.conn_type)
        self.rmi_port = QtWidgets.QSpinBox()
        self.rmi_port.setRange(1, 65535)
        self.rmi_port.setValue(16001)
        gl.addRow("포트", self.rmi_port)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("접속 시험")
        b.clicked.connect(self._test_connection)
        self.net_result = QtWidgets.QLabel("")
        self.net_result.setWordWrap(True)
        row.addWidget(b)
        row.addWidget(self.net_result, 1)
        gl.addRow(row)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("4. 로봇 핸드(스핀들) 기구 연결 — 6축 플랜지 기준")
        gl = QtWidgets.QGridLayout(g)
        self.hand_preset = QtWidgets.QComboBox()
        self.hand_preset.addItems(list(HAND_PRESETS) + ["사용자 입력"])
        self.hand_preset.activated.connect(self._apply_hand_preset)
        gl.addWidget(QtWidgets.QLabel("장착 형태"), 0, 0)
        gl.addWidget(self.hand_preset, 0, 1, 1, 3)
        self.hand = {}
        for i, (k, label, suf) in enumerate([("x", "X", " mm"), ("y", "Y", " mm"), ("z", "Z", " mm"),
                                              ("w", "W", "°"), ("p", "P", "°"), ("r", "R", "°")]):
            s = _spin(0, -2000 if suf == " mm" else -360, 2000 if suf == " mm" else 360, 1, suf)
            s.valueChanged.connect(self._on_hand_changed)
            self.hand[k] = s
        gl.addWidget(QtWidgets.QLabel("스핀들 기준점 위치 X / Y / Z"), 1, 0)
        gl.addWidget(QtWidgets.QLabel("스핀들 방향 W / P / R"), 2, 0)
        for c, k in enumerate("xyz"):
            gl.addWidget(self.hand[k], 1, c + 1)
        for c, k in enumerate("wpr"):
            gl.addWidget(self.hand[k], 2, c + 1)
        self.sp_dia = _spin(110, 10, 500, 0, " mm")
        self.sp_len = _spin(430, 10, 2000, 0, " mm")
        for s in (self.sp_dia, self.sp_len):
            s.valueChanged.connect(self._on_hand_changed)
        gl.addWidget(QtWidgets.QLabel("스핀들 몸체 지름 / 길이"), 3, 0)
        gl.addWidget(self.sp_dia, 3, 1)
        gl.addWidget(self.sp_len, 3, 2)
        self.hand_info = QtWidgets.QLabel("")
        self.hand_info.setWordWrap(True)
        self.hand_info.setStyleSheet("color:#1565c0;")
        gl.addWidget(self.hand_info, 4, 0, 1, 4)
        self.hand_vtk = QVTKRenderWindowInteractor(g)
        self.hand_vtk.setMinimumHeight(260)
        self.hand_ren = vtk.vtkRenderer()
        self.hand_ren.SetBackground(0.93, 0.94, 0.96)
        self.hand_vtk.GetRenderWindow().AddRenderer(self.hand_ren)
        gl.addWidget(self.hand_vtk, 5, 0, 1, 4)
        note = QtWidgets.QLabel("스핀들 기준점 = 홀더 끝면 중심, 스핀들 Z = 공구가 나가는 방향. "
                                "파란 축이 6축 중심축(플랜지 Z), 빨강 X·초록 Y. 회색 = 스핀들, 주황 = 공구.")
        note.setWordWrap(True)
        gl.addWidget(note, 6, 0, 1, 4)
        lay.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        self.setup_btn = QtWidgets.QPushButton("초기 설정 완료")
        self.setup_btn.setStyleSheet("font-weight:bold;padding:8px;")
        self.setup_btn.clicked.connect(self.on_setup_done)
        self.setup_state = QtWidgets.QLabel("초기 설정 미완료")
        row.addWidget(self.setup_btn)
        row.addWidget(self.setup_state, 1)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    # ================================================================ 탭 ②
    def _build_machining_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        g = QtWidgets.QGroupBox("1. 가공물(소재) — 가공 전 테이블에 올라가 있는 소재")
        gl = QtWidgets.QGridLayout(g)
        self.stock_w, self.stock_d, self.stock_h = _spin(100, 1, 5000), _spin(100, 1, 5000), _spin(100, 1, 5000)
        self.riser_h = _spin(0, 0, 2000)
        self.riser_d = _spin(50, 1, 2000)
        self.margin_bottom = _spin(10, 0, 500)
        for r, (label, ws) in enumerate([("가로 X / 세로 Y / 높이 Z (mm)", (self.stock_w, self.stock_d, self.stock_h)),
                                         ("받침대 높이 / 지름 (mm)", (self.riser_h, self.riser_d)),
                                         ("바닥 남김(고정부) (mm)", (self.margin_bottom,))]):
            gl.addWidget(QtWidgets.QLabel(label), r, 0)
            for c, s in enumerate(ws):
                gl.addWidget(s, r, c + 1)
        self.auto_center = QtWidgets.QCheckBox("3D 모델을 소재 가운데·바닥 남김 위에 자동 배치")
        self.auto_center.setChecked(True)
        gl.addWidget(self.auto_center, 3, 0, 1, 4)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("2. 3D 모델 파일")
        gl = QtWidgets.QFormLayout(g)
        row = QtWidgets.QHBoxLayout()
        self.part_label = QtWidgets.QLabel("(없음)")
        b = QtWidgets.QPushButton("STEP/STL 불러오기…")
        b.clicked.connect(self.on_open_step)
        row.addWidget(self.part_label, 1)
        row.addWidget(b)
        gl.addRow("모델", row)
        self.part_scale = _spin(1.0, 0.001, 100, 4)
        gl.addRow("배율", self.part_scale)
        self.part_info = QtWidgets.QLabel("")
        gl.addRow(self.part_info)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("3. 가공 공구 데이터")
        gl = QtWidgets.QVBoxLayout(g)
        self.tool_table = QtWidgets.QTableWidget(0, len(TOOL_COLS))
        self.tool_table.setHorizontalHeaderLabels([c[1] for c in TOOL_COLS])
        self.tool_table.setMinimumHeight(170)
        gl.addWidget(self.tool_table)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("공구 추가", self.add_tool_row), ("삭제", lambda: self._del_row(self.tool_table))):
            bb = QtWidgets.QPushButton(text)
            bb.clicked.connect(fn)
            row.addWidget(bb)
        self.tool_change_combo = QtWidgets.QComboBox()
        self.tool_change_combo.addItem("수동 공구 교환 (작업자 확인)", "manual")
        self.tool_change_combo.addItem("자동 공구 교환 (ATC)", "auto")
        row.addWidget(self.tool_change_combo)
        gl.addLayout(row)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("4. 공정 (위에서부터 순서대로)")
        gl = QtWidgets.QVBoxLayout(g)
        self.op_table = QtWidgets.QTableWidget(0, len(OP_COLS))
        self.op_table.setHorizontalHeaderLabels([c[1] for c in OP_COLS])
        self.op_table.setMinimumHeight(170)
        gl.addWidget(self.op_table)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("공정 추가", lambda: self.add_op_row({"type": "roughing", "tool": 1})),
                         ("삭제", lambda: self._del_row(self.op_table))):
            bb = QtWidgets.QPushButton(text)
            bb.clicked.connect(fn)
            row.addWidget(bb)
        gl.addLayout(row)
        lay.addWidget(g)

        b = QtWidgets.QPushButton("가공 설정 적용")
        b.setStyleSheet("font-weight:bold;padding:8px;")
        b.clicked.connect(lambda: self.rebuild_job(load_part=True))
        lay.addWidget(b)
        lay.addStretch(1)
        return w

    # ================================================================ 탭 ③
    def _build_run_tab(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        big = "font-size:15px;font-weight:bold;padding:10px;text-align:left;"

        self.btn_gen = QtWidgets.QPushButton("1. 가공 경로 생성 (로봇 간섭·특이점 자동 회피)")
        self.btn_ver = QtWidgets.QPushButton("2. 생성된 경로 간섭 확인 (툴홀더·스핀들·로봇 vs 소재·테이블)")
        self.btn_play = QtWidgets.QPushButton("3. 경로 확인 영상 재생 (빠른 가공 시뮬레이션)")
        self.btn_run = QtWidgets.QPushButton("4. 동작 — 로봇 자동 운전 시작")
        for b, fn in ((self.btn_gen, self.on_generate), (self.btn_ver, self.on_verify),
                      (self.btn_play, self.on_play), (self.btn_run, self.on_run)):
            b.setStyleSheet(big)
            b.clicked.connect(fn)
            lay.addWidget(b)
        self.btn_run.setStyleSheet(big + "background:#2e7d32;color:white;")

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("영상 속도"))
        self.play_speed = QtWidgets.QComboBox()
        for x in (10, 30, 100, 300, 1000):
            self.play_speed.addItem(f"x{x}", x)
        self.play_speed.setCurrentIndex(2)
        row.addWidget(self.play_speed)
        self.play_stock = QtWidgets.QCheckBox("소재 깎이는 모습 표시")
        self.play_stock.setChecked(True)
        row.addWidget(self.play_stock)
        row.addStretch(1)
        lay.addLayout(row)

        row = QtWidgets.QHBoxLayout()
        self.btn_pause = QtWidgets.QPushButton("일시정지")
        self.btn_pause.setCheckable(True)
        self.btn_pause.toggled.connect(self.on_pause)
        self.btn_stop = QtWidgets.QPushButton("정지")
        self.btn_stop.setStyleSheet("background:#c62828;color:white;font-weight:bold;padding:8px;")
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_confirm = QtWidgets.QPushButton("계속 (작업자 확인)")
        self.btn_confirm.setEnabled(False)
        self.btn_confirm.clicked.connect(self.on_confirm)
        for b in (self.btn_pause, self.btn_stop, self.btn_confirm):
            row.addWidget(b)
        lay.addLayout(row)

        g = QtWidgets.QGroupBox("상태")
        gl = QtWidgets.QFormLayout(g)
        self.st_path = QtWidgets.QLabel("경로 없음")
        self.st_check = QtWidgets.QLabel("검사 안 함")
        self.st_robot = QtWidgets.QLabel("대기")
        self.progress = QtWidgets.QProgressBar()
        gl.addRow("경로", self.st_path)
        gl.addRow("간섭 검사", self.st_check)
        gl.addRow("로봇", self.st_robot)
        gl.addRow("진행", self.progress)
        lay.addWidget(g)

        g = QtWidgets.QGroupBox("운전 옵션")
        gl = QtWidgets.QFormLayout(g)
        self.override = QtWidgets.QSpinBox()
        self.override.setRange(1, 100)
        self.override.setValue(30)
        self.override.setSuffix(" %")
        gl.addRow("속도 오버라이드", self.override)
        self.index_mode = QtWidgets.QComboBox()
        self.index_mode.addItem("확장축 J7 (인덱스를 로봇 1그룹 7축으로 연결)", "ext_axis")
        self.index_mode.addItem("I/O 신호 (외부 서보/PLC 가 회전)", "io")
        self.index_mode.addItem("작업자가 돌림 (확인 후 계속)", "operator")
        self.index_mode.setToolTip("RMI 는 1그룹만 움직일 수 있어(매뉴얼 1.4.1) 그룹 2 포지셔너는 직접 돌릴 수 없습니다")
        gl.addRow("인덱스 회전 방식", self.index_mode)
        self.spindle_do = QtWidgets.QSpinBox()
        self.spindle_do.setRange(1, 512)
        self.spindle_do.setValue(1)
        self.spindle_do.setPrefix("DO[")
        self.spindle_do.setSuffix("]")
        gl.addRow("스핀들 회전 출력", self.spindle_do)
        self.sim_scale = QtWidgets.QSpinBox()
        self.sim_scale.setRange(1, 5000)
        self.sim_scale.setValue(200)
        self.sim_scale.setSuffix(" 배속")
        gl.addRow("모의 제어기 속도", self.sim_scale)
        self.btn_fault = QtWidgets.QPushButton("모의 알람 발생 (시험용: 충돌 감지)")
        self.btn_fault.clicked.connect(self.on_fake_fault)
        gl.addRow(self.btn_fault)
        b = QtWidgets.QPushButton("LS 프로그램 내보내기 (로봇에서 직접 실행할 때)")
        b.clicked.connect(self.on_export)
        gl.addRow(b)
        lay.addWidget(g)
        lay.addStretch(1)
        return w

    # ================================================================ 초기 설정 동작
    def _on_robot_changed(self, *_):
        rid = self.robot_combo.currentData()
        if not rid:
            return
        r = load_robot(rid)
        lim = "  ".join(f"J{i + 1} {a:g}~{b:g}°" for i, (a, b) in enumerate(r.joint_limits_deg))
        spd = " / ".join(f"{v:g}" for v in r.max_joint_speed_deg_s)
        d = json.loads(Path(r.source_path).read_text(encoding="utf-8")) if r.source_path else {}
        o = d.get("opw", {})
        self.robot_spec.setText(
            f"<b>{r.name}</b> — 가반중량 {r.payload_kg:g} kg, 도달거리 {r.reach_mm:g} mm<br>"
            f"관절 범위: {lim}<br>최대 속도(°/s): {spd}<br>"
            f"링크: J2 높이 {o.get('c1', 0):g}, J1 오프셋 {o.get('a1', 0):g}, 상완 {o.get('c2', 0):g}, "
            f"J3-J4 {abs(o.get('a2', 0)):g}, 전완 {o.get('c3', 0):g}, 손목 {o.get('c4', 0):g} mm<br>"
            f"<span style='color:#666'>{d.get('_spec_source', '')}</span>")
        if not self._building:
            self.rebuild_job(load_part=False)

    def _layout_dict(self):
        r, i = self.lay_robot, self.lay_index
        return {"robot_base_floor": {"x": r[0].value(), "y": r[1].value(), "z": r[2].value(), "r": r[3].value()},
                "index_center_floor": {"x": i[0].value(), "y": i[1].value(), "z": i[2].value(), "r": i[3].value()}}

    def _on_layout_changed(self, *_):
        if self._building:
            return
        self.rebuild_job(load_part=False)

    def _refresh_ip(self):
        ips = local_ips()
        self.my_ip.setText(",  ".join(ips))
        self._check_subnet()

    def _check_subnet(self, *_):
        ip = self.robot_ip.text().strip()
        mine = [x for x in self.my_ip.text().replace(" ", "").split(",") if x]
        if not ip or not mine:
            return
        ok = any(same_subnet(ip, m) for m in mine)
        self.net_result.setText("같은 네트워크(/24)" if ok else
                                "⚠ 이 PC 와 로봇 IP 의 앞 세 자리가 다릅니다. PC 의 IP 를 로봇과 같은 대역으로 설정하세요.")

    def _test_connection(self):
        kind = self.conn_type.currentData()
        if kind == "simulated":
            self.net_result.setText("모의 제어기: 운전할 때 이 PC 안에서 자동으로 켜집니다.")
            return
        port = self.rmi_port.value() if kind == "rmi" else 60015
        if kind == "stream_motion":
            self.net_result.setText("Stream Motion 은 UDP 라 접속 시험 없이 연결 버튼으로 확인합니다.")
            return
        ok, msg = check_tcp(self.robot_ip.text().strip(), port)
        self.net_result.setText(("✔ " if ok else "✘ ") + msg + ("" if ok else
                                "  — 케이블·IP·로봇의 RMI(R912) 옵션 설치를 확인하세요."))
        self.print(msg)

    def _hand_dict(self):
        return {k: s.value() for k, s in self.hand.items()}

    def _apply_hand_preset(self, idx):
        name = self.hand_preset.itemText(idx)
        if name in HAND_PRESETS:
            self._building = True
            for k, v in HAND_PRESETS[name].items():
                self.hand[k].setValue(v)
            self._building = False
            self._on_hand_changed()

    def _on_hand_changed(self, *_):
        if self._building:
            return
        T = xyzwpr_to_tf(*[self.hand[k].value() for k in "xyzwpr"])
        z = T[:3, 2]
        ang = float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))
        p = T[:3, 3]
        radial = float(np.hypot(p[0], p[1]))
        around = float(np.degrees(np.arctan2(p[1], p[0]))) if radial > 1e-6 else 0.0
        kind = "동축" if ang < 1 and radial < 1 else ("직각" if abs(ang - 90) < 1 else f"{ang:.1f}° 기울어짐")
        self.hand_info.setText(
            f"공구축과 6축 중심축 사이 각도 {ang:.1f}° ({kind}).  스핀들 기준점은 플랜지 면에서 축 방향 {p[2]:.1f} mm, "
            f"축에서 {radial:.1f} mm 떨어짐 (플랜지 X 축 기준 {around:.1f}° 방향).  "
            f"공구 방향(플랜지 좌표) = ({z[0]:.2f}, {z[1]:.2f}, {z[2]:.2f})")
        self._draw_hand_preview(T)
        self.rebuild_job(load_part=False)

    def _draw_hand_preview(self, T_fs):
        ren = self.hand_ren
        ren.RemoveAllViewProps()
        ax = vtk.vtkAxesActor()
        ax.SetTotalLength(150, 150, 150)
        ax.SetShaftTypeToCylinder()
        ax.SetCylinderRadius(0.03)
        ax.SetXAxisLabelText("X")
        ax.SetYAxisLabelText("Y")
        ax.SetZAxisLabelText("J6")
        for cap in (ax.GetXAxisCaptionActor2D(), ax.GetYAxisCaptionActor2D(), ax.GetZAxisCaptionActor2D()):
            cap.GetTextActor().SetTextScaleModeToNone()
            cap.GetCaptionTextProperty().SetFontSize(12)
        ren.AddActor(ax)
        fl = vtk.vtkCylinderSource()
        fl.SetRadius(60)
        fl.SetHeight(20)
        fl.SetResolution(40)
        fl.Update()
        a = _actor(fl.GetOutput(), (0.98, 0.82, 0.05))
        a.SetUserMatrix(self.scene._matrix(make_tf_rot_x90() @ make_tf(p=[0, -10, 0])))
        ren.AddActor(a)

        def cyl(T, r, h0, h1, color):
            c = vtk.vtkCylinderSource()
            c.SetRadius(r)
            c.SetHeight(abs(h1 - h0))
            c.SetResolution(32)
            c.Update()
            act = _actor(c.GetOutput(), color)
            Ry2z = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
            act.SetUserMatrix(self.scene._matrix(T @ make_tf(p=[0, 0, (h0 + h1) / 2]) @ Ry2z))
            ren.AddActor(act)

        L, D = self.sp_len.value(), self.sp_dia.value()
        cyl(T_fs, D / 2, -50 - L, -50, (0.62, 0.64, 0.68))
        cyl(T_fs, 23, -50, 0, (0.35, 0.36, 0.4))
        cyl(T_fs, 5, 0, 60, (0.95, 0.55, 0.1))
        p0, p1 = np.zeros(3), (T_fs @ np.array([0, 0, -50 - L / 2, 1.0]))[:3]
        if np.linalg.norm(p1) > 1 and abs(T_fs[2, 2]) < 0.99:
            line = vtk.vtkLineSource()
            line.SetPoint1(*p0)
            line.SetPoint2(*p1)
            tube = vtk.vtkTubeFilter()
            tube.SetInputConnection(line.GetOutputPort())
            tube.SetRadius(25)
            tube.Update()
            ren.AddActor(_actor(tube.GetOutput(), (0.95, 0.6, 0.2), 0.8))
        c = (T_fs @ np.array([0, 0, -50 - L / 2, 1.0]))[:3] * 0.5
        span = max(400.0, L + 300.0, float(np.linalg.norm(T_fs[:3, 3])) * 2 + 200)
        cam = ren.GetActiveCamera()
        cam.SetFocalPoint(*c)
        cam.SetPosition(c[0] + span * 1.1, c[1] - span * 1.5, c[2] + span * 0.9)
        cam.SetViewUp(0, 0, 1)
        ren.ResetCameraClippingRange()
        self.hand_vtk.GetRenderWindow().Render()

    def on_setup_done(self):
        try:
            self.rebuild_job(load_part=False)
            cell = self.job.cell
            # 인덱스 중심 위 300mm 를 위/옆에서 접근할 수 있는지 확인
            from robotcam.cam.toolpath import Toolpath
            from robotcam.cell.solver import PathSolver
            tp = Toolpath("check", 1, 1)
            for a in ((0, 0, 1), (-1, 0, 0), (0, -1, 0)):
                tp.add(MoveType.CUT, [0, 0, 100], a, 1000)
            rp = PathSolver(cell, 60).solve(tp)
            bad = len(rp.unreachable)
            d = self.collect_job_dict()
            setup = {k: d[k] for k in ("cell", "check", "connection") if k in d}
            SETUP_FILE.parent.mkdir(parents=True, exist_ok=True)
            SETUP_FILE.write_text(json.dumps(setup, ensure_ascii=False, indent=2), encoding="utf-8")
            self.job_dict["setup_done"] = True
            msg = ("초기 설정 완료 ✔ (저장: " + str(SETUP_FILE) + ")" if not bad else
                   f"초기 설정 저장. ⚠ 인덱스 위 시험 위치 3개 중 {bad}개에 로봇이 닿지 않습니다. 배치를 확인하세요.")
            self.setup_state.setText(msg)
            self.setup_state.setStyleSheet("color:#2e7d32;font-weight:bold;" if not bad else "color:#c62828;")
            self.print(msg)
            if not bad:
                self.tabs.setCurrentIndex(1)
        except Exception as e:  # noqa: BLE001
            self.print(f"오류: {e}")

    # ================================================================ 표 편집
    def _del_row(self, table):
        r = table.currentRow()
        if r >= 0:
            table.removeRow(r)

    def add_tool_row(self, d: dict | None = None):
        d = d or {"number": self.tool_table.rowCount() + 1, "name": "새 공구", "type": "flat", "diameter": 10,
                  "corner_radius": 0, "flute_length": 30, "stickout": 60, "holder_diameter": 46,
                  "holder_length": 50, "spindle_rpm": 18000, "feed_mm_min": 3000, "plunge_mm_min": 1000,
                  "stepdown": 5, "stepover": 5}
        defaults = {"flute_length": 30.0, "holder_diameter": 40.0, "holder_length": 60.0, "corner_radius": 0.0}
        r = self.tool_table.rowCount()
        self.tool_table.insertRow(r)
        for c, (key, _, _) in enumerate(TOOL_COLS):
            self.tool_table.setItem(r, c, QtWidgets.QTableWidgetItem(str(d.get(key, defaults.get(key, "")))))

    def add_op_row(self, d: dict):
        r = self.op_table.rowCount()
        self.op_table.insertRow(r)
        combo = QtWidgets.QComboBox()
        for k in OP_TYPES:
            combo.addItem(OP_LABEL.get(k, k), k)
        combo.setCurrentIndex(list(OP_TYPES).index(d.get("type", "roughing")))
        self.op_table.setCellWidget(r, 0, combo)
        for c, (key, _, _) in enumerate(OP_COLS[1:], 1):
            default = "top" if key == "approach" else 0
            self.op_table.setItem(r, c, QtWidgets.QTableWidgetItem(str(d.get(key, default))))
        combo.setProperty("extra", json.dumps({k: v for k, v in d.items() if k not in {c[0] for c in OP_COLS}}))

    def _table_tools(self) -> list[dict]:
        out = []
        for r in range(self.tool_table.rowCount()):
            d = {}
            for c, (key, _, typ) in enumerate(TOOL_COLS):
                it = self.tool_table.item(r, c)
                d[key] = typ(it.text()) if it and it.text() != "" else typ()
            out.append(d)
        return out

    def _table_ops(self) -> list[dict]:
        out = []
        for r in range(self.op_table.rowCount()):
            combo = self.op_table.cellWidget(r, 0)
            d = json.loads(combo.property("extra") or "{}")
            d["type"] = combo.currentData()
            for c, (key, _, typ) in enumerate(OP_COLS[1:], 1):
                it = self.op_table.item(r, c)
                d[key] = typ(it.text()) if it and it.text() else typ()
            out.append(d)
        return out

    # ================================================================ 작업 파일
    def load_job_file(self, path):
        if not path:
            return
        path = Path(path)
        self.job_dir = path.parent
        d = json.loads(path.read_text(encoding="utf-8"))
        if "layout" not in d.get("cell", {}) and SETUP_FILE.exists() and d.get("use_saved_setup", False):
            saved = json.loads(SETUP_FILE.read_text(encoding="utf-8"))
            d.update(saved)
        self.load_job_dict(d)
        self.print(f"작업 불러옴: {path}")

    def load_job_dict(self, d: dict):
        self._building = True
        self.job_dict = d
        cell = d.get("cell", {})
        i = self.robot_combo.findData(cell.get("robot"))
        self.robot_combo.setCurrentIndex(max(i, 0))
        lay = cell.get("layout")
        if not lay:  # 예전 작업: 로봇 WORLD 기준 포지셔너 -> 바닥 기준으로 환산 (로봇 바닥면 = 원점)
            r = load_robot(cell.get("robot", "fanuc_r2000ic_165f"))
            b = cell.get("positioner", {}).get("base", {"x": 2000, "z": -400})
            lay = {"robot_base_floor": {"x": 0, "y": 0, "z": 0, "r": 0},
                   "index_center_floor": {"x": b.get("x", 0), "y": b.get("y", 0),
                                          "z": b.get("z", 0) - r.world_offset_z, "r": b.get("r", 0)}}
        rb, ix = lay["robot_base_floor"], lay["index_center_floor"]
        for s, k in zip(self.lay_robot, "xyzr"):
            s.setValue(float(rb.get(k, 0)))
        for s, k in zip(self.lay_index, "xyzr"):
            s.setValue(float(ix.get(k, 0)))
        chk = d.get("check", {})
        self.index_size.setValue(2 * float(chk.get("table_half_size") or chk.get("table_radius", 250)))
        self.index_group.setValue(int(cell.get("positioner", {}).get("group", 2)))
        fs = cell.get("flange_to_spindle", {"z": 250})
        for k in "xyzwpr":
            self.hand[k].setValue(float(fs.get(k, 0)))
        match = [n for n, v in HAND_PRESETS.items() if all(abs(float(fs.get(k, 0)) - v[k]) < 1e-6 for k in v)]
        self.hand_preset.setCurrentText(match[0] if match else "사용자 입력")
        self.sp_dia.setValue(float(chk.get("spindle_diameter", 100)))
        self.sp_len.setValue(float(chk.get("spindle_length") or 300))
        conn = d.get("connection", {})
        self.robot_ip.setText(conn.get("host", "192.168.0.10"))
        self.conn_type.setCurrentIndex(max(self.conn_type.findData(conn.get("type", "rmi")), 0))
        self.rmi_port.setValue(int(conn.get("port", 16001)))
        self.index_mode.setCurrentIndex(max(self.index_mode.findData(conn.get("index_mode", "ext_axis")), 0))
        self.spindle_do.setValue(int(conn.get("spindle_do", 1)))
        st = d.get("stock", {})
        box = st.get("box")
        if box:
            self.stock_w.setValue(box[3] - box[0])
            self.stock_d.setValue(box[4] - box[1])
            self.stock_h.setValue(box[5] - box[2])
        self.margin_bottom.setValue(float(st.get("margin_bottom", 0)))
        self.riser_h.setValue(float(cell.get("workpiece_on_table", {}).get("z", 0)))
        self.riser_d.setValue(2 * float(chk.get("riser_radius", 25)))
        self.auto_center.setChecked(bool(d.get("auto_center", bool(box))))
        self.part_label.setText(Path(str(d.get("part", "(없음)"))).name)
        self.part_scale.setValue(float(d.get("part_scale", 1.0)))
        mode = d.get("post", {}).get("tool_change", "manual")
        self.tool_change_combo.setCurrentIndex(max(self.tool_change_combo.findData(mode), 0))
        self.tool_table.setRowCount(0)
        for t in d.get("tools", []):
            self.add_tool_row(t)
        self.op_table.setRowCount(0)
        for op in d.get("operations", []):
            self.add_op_row(op)
        self.setup_state.setText("초기 설정 완료 ✔" if d.get("setup_done") else "초기 설정 미완료")
        self._building = False
        self._on_robot_changed()
        self._refresh_ip()
        self._on_hand_changed()
        self.rebuild_job(load_part=True)

    def collect_job_dict(self) -> dict:
        d = json.loads(json.dumps(self.job_dict))
        cell = d.setdefault("cell", {})
        cell["robot"] = self.robot_combo.currentData()
        cell["layout"] = self._layout_dict()
        cell.setdefault("positioner", {})["group"] = self.index_group.value()
        cell["flange_to_spindle"] = self._hand_dict()
        cell["workpiece_on_table"] = {"z": self.riser_h.value()}
        chk = d.setdefault("check", {})
        chk["table_half_size"] = self.index_size.value() / 2
        chk["spindle_diameter"] = self.sp_dia.value()
        chk["spindle_length"] = self.sp_len.value()
        chk["riser_radius"] = self.riser_d.value() / 2
        d["connection"] = {"type": self.conn_type.currentData(), "host": self.robot_ip.text().strip(),
                           "port": self.rmi_port.value(), "index_mode": self.index_mode.currentData(),
                           "spindle_do": self.spindle_do.value()}
        w, dd, h = self.stock_w.value(), self.stock_d.value(), self.stock_h.value()
        d["stock"] = {"box": [-w / 2, -dd / 2, 0, w / 2, dd / 2, h], "margin_bottom": self.margin_bottom.value()}
        d["auto_center"] = self.auto_center.isChecked()
        d["part_scale"] = self.part_scale.value()
        d.setdefault("post", {})["tool_change"] = self.tool_change_combo.currentData()
        d["tools"] = self._table_tools()
        d["operations"] = self._table_ops()
        return d

    def rebuild_job(self, load_part=False):
        if self._building:
            return
        try:
            self.job = Job.from_dict(self.collect_job_dict(), self.job_dir)
        except Exception as e:  # noqa: BLE001
            self.print(f"설정 오류: {e}")
            return
        self.visual = None
        if load_part and self.job.part_path and self.job.part_path.exists():
            self.job.load_part()
            b0, b1 = self.job.mesh.bounds()
            sz = b1 - b0
            self.part_info.setText(f"모델 크기 {sz[0]:.1f} × {sz[1]:.1f} × {sz[2]:.1f} mm, 삼각형 {len(self.job.mesh.faces)}개")
        elif self.job.part_path and self.job.part_path.exists() and getattr(self, "_mesh_cache", None) is not None:
            pass
        cell = self.job.cell
        T = cell.positioner.base
        self.layout_info.setText(
            f"로봇 WORLD 기준 인덱스 중심: X {T[0, 3]:.1f}  Y {T[1, 3]:.1f}  Z {T[2, 3]:.1f} mm "
            f"(로봇 J1 축에서 수평 거리 {np.hypot(T[0, 3], T[1, 3]):.0f} mm, 도달거리 {cell.robot.reach_mm:g} mm)")
        self.reports = None
        self.refresh_scene(reset=load_part)

    def on_open_job(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "작업 열기", str(self.job_dir), "Job (*.json)")
        if p:
            self.load_job_file(p)

    def on_save_job(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "작업 저장", str(self.job_dir / "job.json"), "Job (*.json)")
        if p:
            self.save_job(p)

    def save_job(self, p):
        d = self.collect_job_dict()
        if self.job and self.job.part_path:
            d["part"] = str(self.job.part_path)
        Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        self.print(f"저장: {p}")

    def on_open_step(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "형상 불러오기", str(self.job_dir),
                                                     "CAD (*.step *.stp *.STEP *.STP *.stl)")
        if p:
            self.set_part(p)

    def set_part(self, p):
        self.job_dict["part"] = str(Path(p).resolve())
        self.part_label.setText(Path(p).name)
        self.rebuild_job(load_part=True)

    def on_settings(self):
        conn = self.collect_job_dict()["connection"]
        dlg = SettingsDialog(self.collect_job_dict(), conn, self)
        if dlg.exec():
            d, conn = dlg.result_dicts()
            d["connection"] = conn
            self.load_job_dict(d)

    # ================================================================ 경로 생성 / 검사
    def _pump(self, s=None):
        if s:
            self.print(s)
        QtWidgets.QApplication.processEvents()

    def on_generate(self):
        try:
            self.rebuild_job(load_part=True)
            if self.job.mesh is None:
                raise RuntimeError("② 가공 설정에서 3D 모델을 먼저 불러오세요")
            self.st_path.setText("생성 중…")
            self._pump("경로 생성 시작")
            self.job.generate_toolpaths(lambda i, n, name: self._pump(f"[{i}/{n}] {name} 경로 생성"))
            self._pump("로봇 자세 계산 (특이점·관절 한계·테이블 간섭 자동 회피)…")
            self.job.solve_robot(auto_avoid=True, log=lambda s: self._pump(s) if "->" not in s or "공중" in s else None)
            unreach = sum(len(rp.unreachable) for rp in self.job.robot_paths)
            disc = sum(len(rp.discontinuities()) for rp in self.job.robot_paths)
            n = sum(len(rp.points) for rp in self.job.robot_paths)
            t = sum(rp.toolpath.estimated_time_min() for rp in self.job.robot_paths)
            self.slider.setRange(0, max(n - 1, 0))
            self.st_path.setText(f"{len(self.job.robot_paths)}개 공정, {n}점, 예상 {t:.0f}분, "
                                 f"도달 불가 {unreach}, 자세 급변 {disc}")
            self.st_path.setStyleSheet("color:#2e7d32;" if not unreach else "color:#c62828;")
            from robotcam.run.executor import short_move_stats
            sm = short_move_stats(self.job)
            self.print(f"RMI 40 ms 미만 짧은 동작: {sm['short']}/{sm['moves']}개 "
                       f"(컨트롤러가 40 ms 로 늘림, 약 {sm['extra_s']:.0f}초 늘어남)")
            self.st_check.setText("검사 안 함 (2번을 누르세요)")
            self.st_check.setStyleSheet("")
            self.reports = None
            self.refresh_scene()
            self.on_scrub(0)
            self.print("경로 생성 완료")
        except Exception as e:  # noqa: BLE001
            self.st_path.setText(f"오류: {e}")
            self.print(f"오류: {e}")

    def on_verify(self):
        if not self.job or not self.job.robot_paths:
            self.print("먼저 1번(경로 생성)을 하세요")
            return
        self.st_check.setText("검사 중…")
        self._pump("간섭 검사: 소재를 공정 순서대로 깎으며 툴홀더·스핀들·로봇 링크와 소재·테이블·받침대 비교")
        try:
            res = 1.0 if max(self.stock_w.value(), self.stock_h.value()) < 300 else 2.0
            self.reports = self.job.verify(res, log=self._pump)
            bad = [r for r in self.reports if r.collisions]
            unreach = sum(r.unreachable for r in self.reports)
            if bad or unreach:
                first = bad[0] if bad else None
                txt = (f"✘ 간섭 {len(bad)}개 공정" + (f" — 예: {first.name} " +
                       ", ".join(f"{k} {v}곳" for k, v in first.collisions.items()) if first else ""))
                self.st_check.setStyleSheet("color:#c62828;font-weight:bold;")
                if first:
                    self._jump_to(self.reports.index(first), min(first.first_collision.values()))
            else:
                txt = "✔ 간섭 없음 (모든 공정)"
                self.st_check.setStyleSheet("color:#2e7d32;font-weight:bold;")
            self.st_check.setText(txt)
            self.print(txt)
            self.scene.clear("stock_sdf")
        except Exception as e:  # noqa: BLE001
            self.st_check.setText(f"오류: {e}")
            self.print(f"오류: {e}")

    def _jump_to(self, op_index, point_index):
        idx = sum(len(rp.points) for rp in self.job.robot_paths[:op_index]) + point_index
        self.slider.setValue(idx)

    # ================================================================ 영상 재생
    def on_play(self):
        if not self.job or not self.job.robot_paths:
            self.print("먼저 1번(경로 생성)을 하세요")
            return
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play.setText("3. 경로 확인 영상 재생 (빠른 가공 시뮬레이션)")
            return
        from robotcam.sim.stock import StockSim
        self._play = {"op": 0, "i": 0, "tick": 0}
        if self.play_stock.isChecked():
            res = max(0.5, max(self.stock_w.value(), self.stock_d.value(), self.stock_h.value()) / 120)
            self._play["sim"] = StockSim(self.job.stock, res)
            self.scene._set("stock", [])
            self.scene._set("part", [])
        self.btn_play.setText("■ 영상 정지")
        self.play_timer.start(33)

    def _play_tick(self):
        st = self._play
        rps = self.job.robot_paths
        speed = self.play_speed.currentData()
        # 30fps 에서 실제 시간 x speed 만큼 진행 (이동 시간 기준)
        budget = speed / 30.0
        sim = st.get("sim")
        while budget > 0 and st["op"] < len(rps):
            rp = rps[st["op"]]
            tp = rp.toolpath
            tool = self.job.tools.get(tp.tool_number)
            i = st["i"]
            if i >= len(tp.moves) - 1:
                st["op"] += 1
                st["i"] = 0
                continue
            m0, m1 = tp.moves[i], tp.moves[i + 1]
            dist = float(np.linalg.norm(m1.pos - m0.pos))
            f = 20000.0 if m1.type == MoveType.RAPID else max(m1.feed, 1.0)
            budget -= dist / f * 60.0
            if sim is not None and m1.type in (MoveType.CUT, MoveType.PLUNGE):
                sim.cut_move(m0.pos, m1.pos, m0.axis, m1.axis, tool)
            st["i"] = i + 1
        if st["op"] >= len(rps):
            self.play_timer.stop()
            self.btn_play.setText("3. 경로 확인 영상 재생 (빠른 가공 시뮬레이션)")
            self.print("영상 재생 끝")
            st["op"] = len(rps) - 1
            st["i"] = len(rps[-1].points) - 1
        rp = rps[st["op"]]
        pt = rp.points[min(st["i"], len(rp.points) - 1)]
        st["tick"] += 1
        if sim is not None and (st["tick"] % 3 == 0 or not self.play_timer.isActive()):
            self.scene.show_stock_sdf(sim, self.job.cell.world_from_workpiece(rp.toolpath.positioner_deg))
        if pt.q is not None:
            tool = self.job.tools.get(rp.toolpath.tool_number)
            self.show_robot_q(pt.q, tool, positioner_deg=rp.toolpath.positioner_deg)
        self.pose_label.setText(f"영상: {rp.toolpath.name} ({st['op'] + 1}/{len(rps)})  "
                                f"{100.0 * st['i'] / max(len(rp.points), 1):.0f}%")
        self.vtk_widget.GetRenderWindow().Render()

    # ================================================================ 자동 운전
    def on_run(self):
        if self.runner and self.runner.state in (RunState.RUNNING, RunState.PAUSED, RunState.WAIT_OPERATOR):
            self.print("이미 운전 중입니다")
            return
        if not self.job or not self.job.robot_paths:
            self.print("먼저 1번(경로 생성)을 하세요")
            return
        if self.reports is None:
            QtWidgets.QMessageBox.warning(self, "간섭 확인 필요", "2번(간섭 확인)을 먼저 해 주세요.")
            return
        if any(r.collisions or r.unreachable for r in self.reports):
            QtWidgets.QMessageBox.critical(self, "운전 불가", "간섭 또는 도달 불가가 있는 경로는 운전할 수 없습니다.")
            return
        if not getattr(self, "auto_confirm", False):
            ok = QtWidgets.QMessageBox.question(
                self, "자동 운전 시작",
                "로봇이 자동으로 움직입니다.\n\n· 셀 안에 사람이 없는지\n· 소재가 고정되었는지\n· 공구가 맞는지\n"
                "확인했으면 '예' 를 누르세요.") == QtWidgets.QMessageBox.Yes
            if not ok:
                return
        kind = self.conn_type.currentData()
        try:
            from robotcam.connect.rmi import RMIClient
            cfg = self._run_config()
            if kind == "simulated":
                from robotcam.connect.fake_rmi import FakeRMIController
                r = self.job.cell.robot
                # 외부 장치 흉내: 인덱스 시작 DO -> 완료 DI, 공구 풀기 DO -> 클램프 DI(풀면 OFF)
                self.fake_ctl = FakeRMIController(
                    r.joint_limits_deg, r.max_joint_speed_deg_s, time_scale=self.sim_scale.value(),
                    din_rules={cfg.index_start_do: (cfg.index_done_di, 3.0)},
                    ext_limits=self.job.cell.positioner.limits_deg if cfg.index_mode == "ext_axis" else None).start()
                self.client = RMIClient("127.0.0.1", self.fake_ctl.port)
            elif kind == "rmi":
                self.client = RMIClient(self.robot_ip.text().strip(), self.rmi_port.value())
            else:
                QtWidgets.QMessageBox.warning(self, "통신 방식", "자동 운전은 RMI 또는 모의 제어기로만 됩니다.")
                return
            self.client.connect()
            steps = build_steps(self.job, cfg)
            self.runner = JobRunner(self.client, steps, cfg,
                                    on_event=lambda k, d: self.ev.runner.emit(k, d))
            self.progress.setRange(0, len(steps))
            self.progress.setValue(0)
            self.banner.setVisible(False)
            self.runner.start()
            self.live_timer.start(100)
            self.print(f"자동 운전 시작 ({'모의 제어기' if kind == 'simulated' else self.robot_ip.text()}), {len(steps)}단계")
        except Exception as e:  # noqa: BLE001
            self._show_alarm(f"로봇 연결 실패: {e}")

    def _run_config(self) -> RunConfig:
        angs = sorted({float(rp.toolpath.positioner_deg) for rp in self.job.robot_paths}) if self.job else []
        return RunConfig(tool_change=self.tool_change_combo.currentData(), override_pct=self.override.value(),
                         index_mode=self.index_mode.currentData(), spindle_do=self.spindle_do.value(),
                         index_angles=angs or [0, 90, 180, 270])

    def on_pause(self, on):
        if not self.runner:
            return
        (self.runner.pause if on else self.runner.resume)()
        self.btn_pause.setText("계속" if on else "일시정지")

    def on_stop(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
        if self.runner:
            self.runner.stop()

    def on_confirm(self):
        if self.runner:
            self.runner.confirm()
            self.btn_confirm.setEnabled(False)

    def on_fake_fault(self):
        if self.fake_ctl:
            self.fake_ctl.estop("SRVO-050 Collision Detect Alarm (G:1 A:3)")
        else:
            self.print("모의 제어기로 운전 중일 때만 시험할 수 있습니다")

    def _on_runner_event(self, kind, data):
        if kind == "progress":
            self.progress.setValue(data["done"])
            s = self.runner.steps[data["step"]]
            if s.op_index >= 0 and s.point_index >= 0:
                rp = self.job.robot_paths[s.op_index]
                self.pose_label.setText(f"운전: {rp.toolpath.name} 점 #{s.point_index}  "
                                        f"({data['done']}/{data['total']})")
        elif kind == "state":
            st = data["state"]
            self.st_robot.setText(f"{st.value}  {data.get('message', '')}")
            color = {RunState.ALARM: "#c62828", RunState.DONE: "#2e7d32", RunState.WAIT_OPERATOR: "#ef6c00"}
            self.st_robot.setStyleSheet(f"color:{color.get(st, '#000')};font-weight:bold;")
            self.print(f"로봇 상태: {st.value} {data.get('message', '')}")
            if st == RunState.RUNNING and self.banner.text().startswith("작업자 확인"):
                self.banner.setVisible(False)   # 작업자가 '계속' 을 눌러 다시 운전 중
                self.btn_confirm.setEnabled(False)
            if st in (RunState.DONE, RunState.STOPPED, RunState.ALARM):
                self.live_timer.stop()
                self._live_tick()
                self.btn_pause.setChecked(False)
                self.btn_confirm.setEnabled(False)
                if st == RunState.DONE:
                    self.progress.setValue(self.progress.maximum())
                self._close_client()
        elif kind == "operator":
            self.btn_confirm.setEnabled(True)
            self.banner.setStyleSheet("background:#ef6c00;color:white;font-size:16px;font-weight:bold;padding:8px;")
            self.banner.setText("작업자 확인: " + data["text"])
            self.banner.setVisible(True)
        elif kind == "alarm":
            where = ""
            if data.get("op_index", -1) >= 0:
                rp = self.job.robot_paths[data["op_index"]]
                where = f"\n위치: {rp.toolpath.name}, 점 #{data.get('point_index')}"
                if data.get("point_index", -1) >= 0:
                    self._jump_to(data["op_index"], data["point_index"])
            self._show_alarm(f"{data['text']}{where}\n({data.get('detail', '')})")

    def _show_alarm(self, text):
        self.print("ALARM: " + text.replace("\n", " "))
        self.banner.setStyleSheet("background:#c62828;color:white;font-size:16px;font-weight:bold;padding:8px;")
        self.banner.setText("⚠ 알람 — 로봇 정지\n" + text)
        self.banner.setVisible(True)
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, "로봇 알람 — 정지됨",
                                    "로봇이 정지했습니다.\n\n" + text +
                                    "\n\n원인을 확인하고 티치펜던트에서 알람을 해제(RESET)한 뒤 다시 시작하세요.",
                                    QtWidgets.QMessageBox.Ok, self)
        box.setModal(False)
        box.show()
        self._alarm_box = box

    def _close_client(self):
        try:
            if self.client:
                self.client.close()
        except Exception:  # noqa: BLE001
            pass

    def _live_tick(self):
        if not self.client or not self.job:
            return
        ext_on = self.runner is not None and self.runner.cfg.index_mode == "ext_axis"
        try:
            q = self.client.joints(7 if ext_on else 6)
        except Exception:  # noqa: BLE001
            if self.fake_ctl is not None:
                q = np.r_[self.fake_ctl.q, self.fake_ctl.ext]
            else:
                return
        s = self.runner.steps[self.runner.current_step] if self.runner and self.runner.current_step >= 0 else None
        tool, pdeg = None, None
        if s is not None and s.op_index >= 0:
            rp = self.job.robot_paths[s.op_index]
            tool = self.job.tools.get(rp.toolpath.tool_number)
            pdeg = rp.toolpath.positioner_deg
        if ext_on and len(q) > 6:
            pdeg = float(q[6])        # 인덱스 실제 각도 (확장축 J7)
        self.show_robot_q(q[:6], tool, positioner_deg=pdeg)
        self.vtk_widget.GetRenderWindow().Render()

    def on_export(self):
        if not self.job or not self.job.robot_paths:
            self.print("먼저 경로를 생성하세요")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "LS 출력 폴더", str(self.job_dir))
        if d:
            from robotcam.run.tp_helpers import write_helpers
            for f in self.job.export(d) + write_helpers(d, self._run_config()):
                self.print(f"출력: {f}")

    # ================================================================ 표시
    def print(self, s: str):
        self.log.appendPlainText(s)

    def refresh_scene(self, reset=False):
        job = self.job
        if job is None:
            return
        cell = job.cell
        chk = job.check
        self.scene.show_positioner(cell.positioner.table(0.0), square_half=chk.get("table_half_size"),
                                   riser_height=float(cell.workpiece_on_table[2, 3]),
                                   riser_radius=float(chk.get("riser_radius", 25)))
        if job.mesh is not None:
            W = cell.world_from_workpiece(0.0)
            self.scene.show_part(job.mesh.transformed(W))
            self.scene.show_stock(W, job.stock)
        paths = []
        for tp in job.toolpaths:
            W = cell.world_from_workpiece(tp.positioner_deg)
            P = np.array([m.pos for m in tp.moves if m.type != MoveType.RAPID]) if tp.moves else np.zeros((0, 3))
            paths.append(P @ W[:3, :3].T + W[:3, 3] if len(P) else P)
        self.scene.show_toolpaths(paths)
        self.show_robot_q(np.array([0, 0, 0, 0, -90, 0], float), None)
        if reset:
            self.scene.reset_camera()
            T = cell.positioner.base
            cam = self.ren.GetActiveCamera()
            cam.SetFocalPoint(T[0, 3] * 0.6, T[1, 3] * 0.6, 0)
            reach = cell.robot.reach_mm
            cam.SetPosition(T[0, 3] * 0.6 - reach * 0.9, T[1, 3] * 0.6 - reach * 2.2, reach * 1.2)
            self.ren.ResetCameraClippingRange()
        self.vtk_widget.GetRenderWindow().Render()

    def show_robot_q(self, q, tool=None, positioner_deg=None):
        cell = self.job.cell
        if self.visual is None or self.visual.kin is not cell.kin:
            self.visual = RobotVisual.for_robot(cell.kin)
        if positioner_deg is not None and self.job.mesh is not None and not self.play_timer.isActive():
            W = cell.world_from_workpiece(positioner_deg)
            self.scene.show_part(self.job.mesh.transformed(W))
            self.scene.show_stock(W, self.job.stock)
        chk = self.job.check
        stickout = tool.stickout if tool else 60.0
        if self.visual is not None:
            self.scene.show_robot_model(self.visual, q, cell.robot_base, cell.flange_to_spindle, stickout,
                                        tool.diameter if tool else 10.0,
                                        spindle_diameter=float(chk.get("spindle_diameter", 100)),
                                        spindle_length=chk.get("spindle_length"),
                                        holder_diameter=tool.holder_diameter if tool else 46.0,
                                        holder_length=tool.holder_length if tool else 50.0)

    def on_scrub(self, idx):
        if not self.job or not self.job.robot_paths:
            return
        for rp in self.job.robot_paths:
            if idx < len(rp.points):
                pt = rp.points[idx]
                if pt.q is not None:
                    tool = self.job.tools.get(rp.toolpath.tool_number)
                    self.show_robot_q(pt.q, tool, positioner_deg=rp.toolpath.positioner_deg)
                    x, y, z, w, p, r = tf_to_xyzwpr(inv_tf(self.job.cell.robot_base) @ pt.T_tcp_world)
                    self.pose_label.setText(f"{rp.toolpath.name} #{idx}  J=[{', '.join(f'{v:.1f}' for v in pt.q)}]  "
                                            f"TCP=({x:.1f}, {y:.1f}, {z:.1f})  인덱스 {rp.toolpath.positioner_deg:g}°")
                    self.vtk_widget.GetRenderWindow().Render()
                return
            idx -= len(rp.points)

    def closeEvent(self, e):
        self.play_timer.stop()
        if self.runner:
            self.runner.stop()
        self._close_client()
        if self.fake_ctl:
            self.fake_ctl.stop()
        super().closeEvent(e)


def make_tf_rot_x90():
    return np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    app = QtWidgets.QApplication(argv)
    app.setFont(QtGui.QFont(app.font().family(), 10))
    w = MainWindow(argv[1] if len(argv) > 1 else None)
    w.show()
    w.vtk_widget.Initialize()
    w.hand_vtk.Initialize()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
