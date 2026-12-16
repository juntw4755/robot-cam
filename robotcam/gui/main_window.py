"""RobotCAM 메인 화면 (PySide6 + VTK).

실행: python -m robotcam.gui.main_window [job.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

import vtk
from robotcam.cam.toolpath import MoveType
from robotcam.connect import available as available_connections
from robotcam.connect import create_connection
from robotcam.core.geometry import tf_to_xyzwpr
from robotcam.gui.settings_dialog import SettingsDialog
from robotcam.gui.viewer import SceneBuilder
from robotcam.job import OP_TYPES, Job
from robotcam.robots.model import list_robots, load_robot
from robotcam.robots.visual import RobotVisual

TOOL_COLS = [("number", "번호", int), ("name", "이름", str), ("type", "형상(flat/ball/bull)", str),
             ("diameter", "직경", float), ("corner_radius", "코너R", float), ("stickout", "돌출길이", float),
             ("spindle_rpm", "회전수(rpm)", float), ("feed_mm_min", "이송(mm/min)", float),
             ("plunge_mm_min", "진입이송", float), ("stepdown", "절입(ap)", float), ("stepover", "스텝오버(ae)", float)]
OP_COLS = [("type", "공정", str), ("tool", "공구번호", int), ("allowance", "남길여유", float),
           ("positioner_deg", "포지셔너각", float)]
OP_LABEL = {"roughing": "황삭", "semi_finishing": "중삭", "finishing_5axis": "정삭(5축 법선)",
            "rest_finishing_5axis": "잔삭(5축 법선)"}

DEFAULT_JOB = Path(__file__).resolve().parents[2] / "examples" / "dome_job.json"


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, job_path: str | None = None):
        super().__init__()
        self.setWindowTitle("RobotCAM - 로봇 가공 CAM")
        self.resize(1500, 900)
        self.job_dict: dict = {}
        self.job_dir = Path.cwd()
        self.job: Job | None = None
        self.conn = None
        self.visual: RobotVisual | None = None

        # --- 3D 뷰
        self.vtk_widget = QVTKRenderWindowInteractor(self)
        self.ren = vtk.vtkRenderer()
        self.vtk_widget.GetRenderWindow().AddRenderer(self.ren)
        self.scene = SceneBuilder(self.ren)
        center = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(center)
        cl.addWidget(self.vtk_widget, 1)
        sl = QtWidgets.QHBoxLayout()
        sl.addWidget(QtWidgets.QLabel("경로 재생"))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.valueChanged.connect(self.on_scrub)
        sl.addWidget(self.slider, 1)
        self.pose_label = QtWidgets.QLabel("-")
        sl.addWidget(self.pose_label)
        cl.addLayout(sl)
        self.setCentralWidget(center)

        # --- 왼쪽 설정 패널
        dock = QtWidgets.QDockWidget("작업 설정", self)
        panel = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(panel)

        g = QtWidgets.QGroupBox("셀")
        gl = QtWidgets.QFormLayout(g)
        self.part_label = QtWidgets.QLabel("(없음)")
        btn_part = QtWidgets.QPushButton("STEP 불러오기…")
        btn_part.clicked.connect(self.on_open_step)
        gl.addRow("형상", self.part_label)
        gl.addRow("", btn_part)
        self.robot_combo = QtWidgets.QComboBox()
        for rid in list_robots():
            self.robot_combo.addItem(load_robot(rid).name, rid)
        gl.addRow("로봇", self.robot_combo)
        self.tool_change_combo = QtWidgets.QComboBox()
        self.tool_change_combo.addItem("수동 공구 교환", "manual")
        self.tool_change_combo.addItem("자동 공구 교환(ATC)", "auto")
        gl.addRow("공구 교환", self.tool_change_combo)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox("공구 라이브러리 / 가공 조건")
        gl2 = QtWidgets.QVBoxLayout(g)
        self.tool_table = QtWidgets.QTableWidget(0, len(TOOL_COLS))
        self.tool_table.setHorizontalHeaderLabels([c[1] for c in TOOL_COLS])
        gl2.addWidget(self.tool_table)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("공구 추가", self.add_tool_row), ("삭제", lambda: self._del_row(self.tool_table))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        gl2.addLayout(row)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox("공정 (위에서부터 순서대로)")
        gl3 = QtWidgets.QVBoxLayout(g)
        self.op_table = QtWidgets.QTableWidget(0, len(OP_COLS))
        self.op_table.setHorizontalHeaderLabels([c[1] for c in OP_COLS])
        gl3.addWidget(self.op_table)
        row = QtWidgets.QHBoxLayout()
        for text, fn in (("공정 추가", lambda: self.add_op_row({"type": "roughing", "tool": 1})),
                         ("삭제", lambda: self._del_row(self.op_table))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        gl3.addLayout(row)
        pl.addWidget(g)

        g = QtWidgets.QGroupBox("로봇 실시간 연결")
        gl4 = QtWidgets.QFormLayout(g)
        self.conn_combo = QtWidgets.QComboBox()
        self.conn_combo.addItems(available_connections())
        self.conn_combo.setCurrentText("stream_motion")
        self.conn_host = QtWidgets.QLineEdit("192.168.0.10")
        self.conn_btn = QtWidgets.QPushButton("연결")
        self.conn_btn.setCheckable(True)
        self.conn_btn.toggled.connect(self.on_connect)
        gl4.addRow("방식", self.conn_combo)
        gl4.addRow("컨트롤러 IP", self.conn_host)
        gl4.addRow("", self.conn_btn)
        pl.addWidget(g)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        pl.addWidget(self.log, 1)
        dock.setWidget(panel)
        dock.setMinimumWidth(560)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

        # --- 툴바
        tb = self.addToolBar("main")
        for text, fn in (("작업 열기", self.on_open_job), ("작업 저장", self.on_save_job), ("설정", self.on_settings),
                         ("경로 생성", self.on_generate), ("충돌·특이점 검사", self.on_verify),
                         ("LS 내보내기", self.on_export)):
            act = tb.addAction(text)
            act.triggered.connect(fn)

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.on_live_tick)

        self.load_job_file(job_path or (DEFAULT_JOB if DEFAULT_JOB.exists() else None))

    # ---------------------------------------------------------------- 표 편집
    def _del_row(self, table):
        r = table.currentRow()
        if r >= 0:
            table.removeRow(r)

    def add_tool_row(self, d: dict | None = None):
        d = d or {"number": self.tool_table.rowCount() + 1, "name": "새 공구", "type": "flat", "diameter": 10,
                  "corner_radius": 0, "stickout": 60, "spindle_rpm": 18000, "feed_mm_min": 3000,
                  "plunge_mm_min": 1000, "stepdown": 5, "stepover": 5}
        r = self.tool_table.rowCount()
        self.tool_table.insertRow(r)
        for c, (key, _, _) in enumerate(TOOL_COLS):
            self.tool_table.setItem(r, c, QtWidgets.QTableWidgetItem(str(d.get(key, ""))))

    def add_op_row(self, d: dict):
        r = self.op_table.rowCount()
        self.op_table.insertRow(r)
        combo = QtWidgets.QComboBox()
        for k in OP_TYPES:
            combo.addItem(OP_LABEL.get(k, k), k)
        combo.setCurrentIndex(list(OP_TYPES).index(d.get("type", "roughing")))
        self.op_table.setCellWidget(r, 0, combo)
        for c, (key, _, _) in enumerate(OP_COLS[1:], 1):
            self.op_table.setItem(r, c, QtWidgets.QTableWidgetItem(str(d.get(key, 0))))
        # 표에 없는 세부 파라미터는 행에 보관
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

    # ---------------------------------------------------------------- 작업 파일
    def load_job_file(self, path):
        if not path:
            return
        path = Path(path)
        self.job_dir = path.parent
        self.job_dict = json.loads(path.read_text(encoding="utf-8"))
        self.part_label.setText(str(self.job_dict.get("part", "(없음)")))
        rid = self.job_dict.get("cell", {}).get("robot")
        i = self.robot_combo.findData(rid)
        if i >= 0:
            self.robot_combo.setCurrentIndex(i)
        mode = self.job_dict.get("post", {}).get("tool_change", "manual")
        self.tool_change_combo.setCurrentIndex(self.tool_change_combo.findData(mode))
        self.tool_table.setRowCount(0)
        for t in self.job_dict.get("tools", []):
            self.add_tool_row(t)
        self.op_table.setRowCount(0)
        for op in self.job_dict.get("operations", []):
            self.add_op_row(op)
        self.print(f"작업 불러옴: {path}")
        self.rebuild_job(load_part=True)

    def collect_job_dict(self) -> dict:
        d = dict(self.job_dict)
        d.setdefault("cell", {})["robot"] = self.robot_combo.currentData()
        d.setdefault("post", {})["tool_change"] = self.tool_change_combo.currentData()
        d["tools"] = self._table_tools()
        d["operations"] = self._table_ops()
        return d

    def rebuild_job(self, load_part=False):
        self.job = Job.from_dict(self.collect_job_dict(), self.job_dir)
        if load_part and self.job.part_path and self.job.part_path.exists():
            self.job.load_part()
            self.print(f"형상: 삼각형 {len(self.job.mesh.faces)}개, 소재 {self.job.stock}")
        self.refresh_scene(reset=True)

    def on_open_job(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "작업 열기", str(self.job_dir), "Job (*.json)")
        if p:
            self.load_job_file(p)

    def on_save_job(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "작업 저장", str(self.job_dir / "job.json"), "Job (*.json)")
        if p:
            d = self.collect_job_dict()
            if self.job and self.job.part_path:
                d["part"] = str(self.job.part_path)
            Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            self.print(f"저장: {p}")

    def on_open_step(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "형상 불러오기", str(self.job_dir),
                                                     "CAD (*.step *.stp *.STEP *.STP *.stl)")
        if p:
            self.job_dict["part"] = str(Path(p).resolve())
            self.part_label.setText(Path(p).name)
            self.rebuild_job(load_part=True)

    def on_settings(self):
        conn = {"type": self.conn_combo.currentText(), "host": self.conn_host.text(),
                **self.job_dict.get("connection", {})}
        dlg = SettingsDialog(self.collect_job_dict(), conn, self)
        if dlg.exec():
            d, conn = dlg.result_dicts()
            d["connection"] = conn
            self.job_dict = d
            self.robot_combo.setCurrentIndex(max(self.robot_combo.findData(d["cell"]["robot"]), 0))
            self.tool_change_combo.setCurrentIndex(self.tool_change_combo.findData(d["post"]["tool_change"]))
            self.conn_combo.setCurrentText(conn["type"])
            self.conn_host.setText(conn["host"])
            self.print("설정 변경됨")
            self.rebuild_job(load_part=True)

    # ---------------------------------------------------------------- 계산
    def on_generate(self):
        try:
            self.rebuild_job(load_part=True)
            if self.job.mesh is None:
                raise RuntimeError("형상(STEP)을 먼저 불러오세요")

            def prog(i, n, name):
                self.print(f"[{i}/{n}] {name} 생성 완료")
                QtWidgets.QApplication.processEvents()

            self.job.generate_toolpaths(prog)
            for tp in self.job.toolpaths:
                self.print(f"  {tp.name}: {len(tp.moves)}점, 예상 {tp.estimated_time_min():.1f}분")
                for w in tp.warnings:
                    self.print(f"    경고: {w}")
            self.print("로봇 관절각 계산 중 (특이점 자동 회피)…")
            QtWidgets.QApplication.processEvents()

            def log(s):
                self.print(s)
                QtWidgets.QApplication.processEvents()

            self.job.solve_robot(auto_avoid=True, log=log)
            for rp in self.job.robot_paths:
                if rp.unreachable:
                    self.print(f"  경고: {rp.toolpath.name} 도달 불가 {len(rp.unreachable)}점")
                d = rp.discontinuities()
                if d:
                    self.print(f"  경고: {rp.toolpath.name} 절삭 중 자세 급변 {len(d)}곳")
            n = sum(len(rp.points) for rp in self.job.robot_paths)
            self.slider.setRange(0, max(n - 1, 0))
            self.refresh_scene()
            self.on_scrub(0)
        except Exception as e:  # noqa: BLE001
            self.print(f"오류: {e}")

    def on_verify(self):
        if not self.job or not self.job.robot_paths:
            self.print("먼저 경로를 생성하세요")
            return
        self.print("충돌·특이점 검사 중 (툴홀더·스핀들·로봇 vs 깎이는 소재·포지셔너 테이블)…")
        QtWidgets.QApplication.processEvents()
        try:
            def log(s):
                self.print(s)
                QtWidgets.QApplication.processEvents()

            reps = self.job.verify(1.0, log=log)
            bad = [r.name for r in reps if r.collisions]
            self.print("검사 결과: " + ("충돌 있음 -> " + ", ".join(bad) if bad else "충돌 없음"))
        except Exception as e:  # noqa: BLE001
            self.print(f"오류: {e}")

    def on_export(self):
        if not self.job or not self.job.robot_paths:
            self.print("먼저 경로를 생성하세요")
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "LS 출력 폴더", str(self.job_dir))
        if d:
            try:
                for f in self.job.export(d):
                    self.print(f"출력: {f}")
            except Exception as e:  # noqa: BLE001
                self.print(f"오류: {e}")

    # ---------------------------------------------------------------- 표시
    def print(self, s: str):
        self.log.appendPlainText(s)

    def refresh_scene(self, reset=False):
        job = self.job
        if job is None:
            return
        cell = job.cell
        self.scene.show_positioner(cell.positioner.table(0.0))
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
        self.vtk_widget.GetRenderWindow().Render()

    def show_robot_q(self, q, stickout, tool_diameter=10.0):
        cell = self.job.cell
        if self.visual is None or self.visual.kin is not cell.kin:
            self.visual = RobotVisual.for_robot(cell.kin)
        if self.visual is not None:
            self.scene.show_robot_model(self.visual, q, cell.robot_base, cell.flange_to_spindle,
                                        stickout if stickout is not None else 60.0, tool_diameter)
            return
        pts = cell.kin.link_points(q)
        pts = pts @ cell.robot_base[:3, :3].T + cell.robot_base[:3, 3]
        Tf = cell.robot_base @ cell.kin.fk(q)
        so = stickout if stickout is not None else 60.0
        tcp = Tf @ cell.flange_to_tcp(so)
        spindle = Tf @ cell.flange_to_spindle
        self.scene.show_robot(pts, np.array([Tf[:3, 3], spindle[:3, 3], tcp[:3, 3]]))

    def on_scrub(self, idx):
        if not self.job or not self.job.robot_paths:
            return
        for rp in self.job.robot_paths:
            if idx < len(rp.points):
                pt = rp.points[idx]
                if pt.q is not None:
                    tool = self.job.tools.get(rp.toolpath.tool_number)
                    self.show_robot_q(pt.q, tool.stickout, tool.diameter)
                    x, y, z, w, p, r = tf_to_xyzwpr(pt.T_tcp_world)
                    self.pose_label.setText(f"{rp.toolpath.name}  J=[{', '.join(f'{v:.1f}' for v in pt.q)}]  "
                                            f"TCP=({x:.1f}, {y:.1f}, {z:.1f})")
                    self.vtk_widget.GetRenderWindow().Render()
                return
            idx -= len(rp.points)

    # ---------------------------------------------------------------- 실시간 연결
    def on_connect(self, on: bool):
        if on:
            try:
                kind = self.conn_combo.currentText()
                if kind == "simulated":
                    seq = [p.q for rp in (self.job.robot_paths if self.job else []) for p in rp.points if p.q is not None]
                    self.conn = create_connection({"type": kind, "joint_seq": seq or [np.zeros(6)]})
                else:
                    port = int(self.job_dict.get("connection", {}).get("port", 60015))
                    self.conn = create_connection({"type": kind, "host": self.conn_host.text(), "port": port})
                self.conn.start()
                self.timer.start(33)
                self.conn_btn.setText("연결 해제")
                self.print(f"로봇 연결 시작 ({kind})")
            except Exception as e:  # noqa: BLE001
                self.print(f"연결 오류: {e}")
                self.conn_btn.setChecked(False)
        else:
            self.timer.stop()
            if self.conn:
                self.conn.stop()
                self.conn = None
            self.conn_btn.setText("연결")
            self.print("로봇 연결 종료")

    def on_live_tick(self):
        if not self.conn or not self.job:
            return
        st = self.conn.latest()
        if st is None:
            if self.conn.error:
                self.pose_label.setText(f"연결 오류: {self.conn.error}")
            return
        self.show_robot_q(st.joints_deg, None)
        self.pose_label.setText("실시간 J=[" + ", ".join(f"{v:.1f}" for v in st.joints_deg) + "]"
                                + ("  동작중" if st.in_motion else ""))
        self.vtk_widget.GetRenderWindow().Render()

    def closeEvent(self, e):
        if self.conn:
            self.conn.stop()
        super().closeEvent(e)


def main(argv=None):
    argv = argv if argv is not None else sys.argv
    app = QtWidgets.QApplication(argv)
    w = MainWindow(argv[1] if len(argv) > 1 else None)
    w.show()
    w.vtk_widget.Initialize()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
