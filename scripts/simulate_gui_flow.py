"""화면 전체 흐름 시뮬레이션 (실제 로봇 없이): 초기 설정 -> 가공 설정 -> 경로 생성 -> 간섭 확인 -> 영상 -> 운전 -> 알람.

Linux 에서: xvfb-run -a -s "-screen 0 1920x1080x24" python scripts/simulate_gui_flow.py <job.json> <out_dir> [robot_id ...]
각 단계 화면을 PNG 로 저장하고, 결과 요약을 summary.json 에 쓴다.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6 import QtWidgets  # noqa: E402

from robotcam.gui.main_window import MainWindow  # noqa: E402
from robotcam.run.executor import RunState  # noqa: E402

ROBOT_CELLS = {
    # 로봇 -> (바닥 기준 로봇 하단 z, 인덱스 중심 x, 인덱스 윗면 z, 인덱스 판 한 변, 받침대 높이)
    "fanuc_r2000ic_165f": (35, 2100, 636, 1300, 400),
    "fanuc_m20id_25": (0, 1150, 450, 600, 250),
    "fanuc_lrmate200id": (0, 480, 150, 300, 120),
}


def main():
    job_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    robots = sys.argv[3:] or ["fanuc_r2000ic_165f"]
    out.mkdir(parents=True, exist_ok=True)
    app = QtWidgets.QApplication(sys.argv[:1])
    w = MainWindow(None)
    w.resize(1900, 1060)
    w.show()
    w.auto_confirm = True
    summary = {}
    modal_log = []

    def close_modals():
        # 경고창(모달)이 뜨면 화면을 찍고 닫는다 - 스크립트가 멈추지 않게
        for mb in app.topLevelWidgets():
            if isinstance(mb, QtWidgets.QMessageBox) and mb.isVisible() and mb.isModal():
                name = f"modal_{len(modal_log):02d}"
                app.primaryScreen().grabWindow(0).save(str(out / f"{name}.png"))
                modal_log.append((mb.windowTitle(), mb.text()))
                print("MODAL", mb.windowTitle(), mb.text().replace("\n", " "), flush=True)
                mb.done(QtWidgets.QMessageBox.Ok)

    from PySide6.QtCore import QTimer
    mt = QTimer()
    mt.timeout.connect(close_modals)
    mt.start(300)

    def pump(sec=0.0):
        end = time.time() + sec
        while True:
            app.processEvents()
            if time.time() >= end:
                break
            time.sleep(0.01)

    def shot(name):
        w.vtk_widget.GetRenderWindow().Render()
        w.hand_vtk.GetRenderWindow().Render()
        pump(0.05)
        app.primaryScreen().grabWindow(0).copy(w.frameGeometry()).save(str(out / f"{name}.png"))

    def scroll_to(widget):
        sa = w.tabs.currentWidget()
        sa.ensureWidgetVisible(widget, 0, 20)
        pump(0.05)

    base = json.loads(job_path.read_text(encoding="utf-8"))
    for ri, rid in enumerate(robots):
        tag = rid.replace("fanuc_", "")
        rz, ix, iz, isz, riser = ROBOT_CELLS[rid]
        d = json.loads(json.dumps(base))
        d["part"] = str((job_path.parent / d["part"]).resolve())
        d["cell"]["robot"] = rid
        d["cell"]["layout"] = {"robot_base_floor": {"x": 0, "y": 0, "z": rz, "r": 0},
                               "index_center_floor": {"x": ix, "y": 0, "z": iz, "r": 0}}
        d["cell"]["workpiece_on_table"] = {"z": riser}
        d["check"]["table_half_size"] = isz / 2
        d["connection"] = {"type": "simulated", "host": "192.168.0.10", "port": 16001}
        d.pop("setup_done", None)
        if rid == "fanuc_lrmate200id":
            # LR Mate(가반 7kg): 소형 직각 스핀들 예 Ø50×150
            d["cell"]["flange_to_spindle"] = {"x": -80, "z": 60, "p": -90}
            d["check"].update(spindle_diameter=50, spindle_length=150)
        elif rid != "fanuc_r2000ic_165f":
            # 작은 로봇: 직각 스핀들은 같은 형식으로 작게 (예: 소형 스핀들 Ø80×250)
            d["cell"]["flange_to_spindle"] = {"x": -150, "z": 100, "p": -90}
            d["check"].update(spindle_diameter=80, spindle_length=250)
        w.load_job_dict(d)
        w.tabs.setCurrentIndex(0)
        pump(0.3)
        shot(f"{tag}_01_초기설정_로봇_배치")
        scroll_to(w.hand_vtk)
        shot(f"{tag}_02_초기설정_핸드연결")
        w.on_setup_done()
        pump(0.2)
        scroll_to(w.setup_btn)
        shot(f"{tag}_03_초기설정_완료")
        w.tabs.setCurrentIndex(1)
        pump(0.2)
        shot(f"{tag}_04_가공설정")
        w.tabs.setCurrentIndex(2)
        t0 = time.time()
        w.on_generate()
        res = {"generate_s": round(time.time() - t0), "path": w.st_path.text()}
        shot(f"{tag}_05_경로생성")
        t0 = time.time()
        w.on_verify()
        res.update(verify_s=round(time.time() - t0), check=w.st_check.text())
        shot(f"{tag}_06_간섭확인")
        # 영상
        w.play_speed.setCurrentIndex(4 if ri == 0 else 3)
        frames = out / f"{tag}_frames"
        frames.mkdir(exist_ok=True)
        w.on_play()
        k = 0
        t0 = time.time()
        while w.play_timer.isActive() and time.time() - t0 < 240:
            pump(0.03)
            if k % 2 == 0:
                w.vtk_widget.GetRenderWindow().Render()
                img = app.primaryScreen().grabWindow(0).copy(w.geometry().x() + w.centralWidget().x(),
                                                             w.geometry().y() + w.centralWidget().y(),
                                                             w.centralWidget().width(), w.centralWidget().height())
                img.save(str(frames / f"{k // 2:05d}.jpg"), "JPG", 85)
            if k == 120:
                shot(f"{tag}_07_가공영상_재생중")
            k += 1
        if w.play_timer.isActive():
            w.on_play()
        shot(f"{tag}_08_가공영상_끝")
        mp4 = out / f"{tag}_가공영상.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", str(frames / "%05d.jpg"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(mp4)], check=False)
        res["video"] = mp4.name
        # 자동 운전 (모의 제어기)
        w.sim_scale.setValue(3000)
        w.override.setValue(100)
        w.runner = None
        w.on_run()
        if w.runner is None:
            res["run_state"] = "운전 거부 (간섭 확인 결과 때문)"
            summary[rid] = res
            print(rid, json.dumps(res, ensure_ascii=False), flush=True)
            continue
        t0 = time.time()
        seen_op = False
        mid_shot = False
        while time.time() - t0 < 900:
            pump(0.05)
            st = w.runner.state if w.runner else None
            if st == RunState.WAIT_OPERATOR:
                if not seen_op:
                    shot(f"{tag}_09_공구교환_작업자확인")
                    seen_op = True
                w.on_confirm()
            if not mid_shot and w.progress.value() > w.progress.maximum() * 0.4:
                shot(f"{tag}_10_자동운전중")
                mid_shot = True
            if st in (RunState.DONE, RunState.ALARM, RunState.STOPPED):
                break
        pump(0.3)
        res.update(run_state=w.runner.state.value, run_s=round(time.time() - t0),
                   steps=len(w.runner.steps), done=w.runner.done)
        shot(f"{tag}_11_자동운전_완료")
        w.banner.setVisible(False)
        # 알람 시험: 다시 운전 -> 진행 중 충돌 감지 알람
        w.sim_scale.setValue(300)
        w.on_run()
        t0 = time.time()
        faulted = False
        while time.time() - t0 < 120:
            pump(0.05)
            st = w.runner.state
            if st == RunState.WAIT_OPERATOR:
                w.on_confirm()
            if not faulted and w.progress.value() > w.progress.maximum() * 0.15:
                w.on_fake_fault()
                faulted = True
            if st in (RunState.ALARM, RunState.DONE, RunState.STOPPED):
                break
        pump(0.5)
        res.update(alarm_state=w.runner.state.value, alarm_text=w.runner.alarm_text,
                   alarm_at_step=w.runner.current_step)
        shot(f"{tag}_12_알람_정지")
        if getattr(w, "_alarm_box", None):
            w._alarm_box.close()
        w.banner.setVisible(False)
        if w.fake_ctl:
            w.fake_ctl.stop()
            w.fake_ctl = None
        summary[rid] = res
        print(rid, json.dumps(res, ensure_ascii=False), flush=True)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    w.close()


if __name__ == "__main__":
    main()
