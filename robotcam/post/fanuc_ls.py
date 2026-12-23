"""FANUC TP 프로그램(.LS ASCII) 포스트 프로세서.

생성물:
  <PREFIX>MAIN.LS        : 공구 교환/스핀들 제어 + 하위 프로그램 CALL
  <PREFIX>O<op>_<k>.LS   : 공정별 동작 프로그램 (max_points 단위로 분할)

.LS 는 컨트롤러에 ASCII Upload 옵션이 있으면 바로 로드되고, 없으면 ROBOGUIDE 에서
TP 로 변환해서 사용한다. 스핀들/공구교환 명령은 셀마다 다르므로 템플릿으로 설정한다.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from robotcam.cam.toolpath import MoveType
from robotcam.cell.cell import Cell
from robotcam.cell.solver import RobotPath, fanuc_config, world_to_uframe
from robotcam.core.geometry import tf_to_xyzwpr


@dataclass
class FanucPostConfig:
    prefix: str = "RC"
    max_points: int = 1500
    rapid_speed_mm_s: float = 500.0
    joint_speed_pct: int = 20
    rapid_joint_threshold_deg: float = 30.0   # 이보다 관절 변화가 큰 비절삭 이동은 J 동작
    cut_cnt: int = 100
    tool_change: str = "manual"                # manual | auto
    tool_change_prog: str = "TOOL_CHG"         # auto 모드에서 CALL TOOL_CHG(공구번호)
    home_prog: str = ""                        # 공구 교환 전 홈 이동 프로그램 (선택)
    spindle_on: list[str] = field(default_factory=lambda: ["GO[1]={rpm}", "DO[1]=ON", "WAIT 3.00(sec)"])
    spindle_off: list[str] = field(default_factory=lambda: ["DO[1]=OFF", "WAIT 2.00(sec)"])
    positioner_in_group: bool = True           # 포지셔너를 별도 모션 그룹(GP2)으로 출력
    utool_per_tool: bool = False               # True: UTOOL 번호 = 공구 번호 (공구마다 길이가 다를 때)

    @classmethod
    def from_dict(cls, d: dict | None) -> "FanucPostConfig":
        return cls(**(d or {}))


def _header(name: str, comment: str, n_lines: int, two_groups: bool) -> list[str]:
    now = _dt.datetime.now()
    d = now.strftime("%y-%m-%d")
    t = now.strftime("%H:%M:%S")
    grp = "1,1,*,*,*" if two_groups else "1,*,*,*,*"
    return [
        f"/PROG  {name}",
        "/ATTR",
        "OWNER\t\t= MNEDITOR;",
        f'COMMENT\t\t= "{comment[:16]}";',
        "PROG_SIZE\t= 0;",
        f"CREATE\t\t= DATE {d}  TIME {t};",
        f"MODIFIED\t= DATE {d}  TIME {t};",
        "FILE_NAME\t= ;",
        "VERSION\t\t= 0;",
        f"LINE_COUNT\t= {n_lines};",
        "MEMORY_SIZE\t= 0;",
        "PROTECT\t\t= READ_WRITE;",
        "TCD:  STACK_SIZE\t= 0,",
        "      TASK_PRIORITY\t= 50,",
        "      TIME_SLICE\t= 0,",
        "      BUSY_LAMP_OFF\t= 0,",
        "      ABORT_REQUEST\t= 0,",
        "      PAUSE_REQUEST\t= 0;",
        f"DEFAULT_GROUP\t= {grp};",
        "CONTROL_CODE\t= 00000000 00000000;",
        "/MN",
    ]


def _mn(lines: list[str]) -> list[str]:
    return [f"{i:4d}:  {ln} ;" for i, ln in enumerate(lines, 1)]


def _pos_block(idx: int, cell: Cell, pt, cfg: FanucPostConfig, ut: int) -> list[str]:
    x, y, z, w, p, r = tf_to_xyzwpr(world_to_uframe(cell, pt.T_tcp_world))
    conf = fanuc_config(cell, pt.q) if pt.q is not None else "N U T, 0, 0, 0"
    out = [
        f"P[{idx}]{{",
        "   GP1:",
        f"\tUF : {cell.uframe_num}, UT : {ut},\t\tCONFIG : '{conf}',",
        f"\tX = {x:10.3f}  mm,\tY = {y:10.3f}  mm,\tZ = {z:10.3f}  mm,",
        f"\tW = {w:10.3f} deg,\tP = {p:10.3f} deg,\tR = {r:10.3f} deg",
    ]
    if cfg.positioner_in_group:
        out += [
            "   GP2:",
            f"\tUF : {cell.uframe_num}, UT : {ut},",
            f"\tJ1 = {pt.positioner_deg:10.3f} deg",
        ]
    out.append("};")
    return out


def motion_program(name: str, cell: Cell, rpath: RobotPath, idx: list[int], cfg: FanucPostConfig) -> str:
    mn, pos = [], []
    tp = rpath.toolpath
    mn.append(f"UFRAME_NUM={cell.uframe_num}")
    ut = tp.tool_number if cfg.utool_per_tool else cell.utool_num
    mn.append(f"UTOOL_NUM={ut}")
    for k, i in enumerate(idx, 1):
        mv = tp.moves[i]
        pt = rpath.points[i]
        prev_q = rpath.points[i - 1].q if i > 0 else None
        reconf = (
            prev_q is not None and pt.q is not None
            and (fanuc_config(cell, prev_q)[:5] != fanuc_config(cell, pt.q)[:5]
                 or float(np.max(np.abs(pt.q - prev_q))) > cfg.rapid_joint_threshold_deg)
        )
        if k == 1:
            mn.append(f"J P[{k}] {cfg.joint_speed_pct}% FINE")
        elif mv.type == MoveType.RAPID and reconf:
            # 자세 전환이 필요한 비절삭 이동은 관절 보간 (직선 보간은 CONFIG 변경 불가)
            mn.append(f"J P[{k}] {cfg.joint_speed_pct}% FINE")
        elif mv.type == MoveType.RAPID:
            mn.append(f"L P[{k}] {cfg.rapid_speed_mm_s:.0f}mm/sec CNT50")
        elif mv.type == MoveType.CUT:
            mn.append(f"L P[{k}] {max(mv.feed / 60.0, 0.1):.1f}mm/sec CNT{cfg.cut_cnt}")
        else:  # plunge / retract
            mn.append(f"L P[{k}] {max(mv.feed / 60.0, 0.1):.1f}mm/sec CNT10")
        pos += _pos_block(k, cell, pt, cfg, ut)
    lines = _header(name, tp.name, len(mn), cfg.positioner_in_group) + _mn(mn) + ["/POS"] + pos + ["/END"]
    return "\n".join(lines) + "\n"


def post_job(cell: Cell, rpaths: list[RobotPath], out_dir: str | Path, cfg: FanucPostConfig) -> list[Path]:
    """여러 공정(RobotPath)을 .LS 파일들로 출력. 도달 불가 점이 있으면 예외."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    main: list[str] = []
    cur_tool = None
    for op_i, rp in enumerate(rpaths, 1):
        if rp.unreachable:
            raise ValueError(f"{rp.toolpath.name}: 도달 불가 점 {len(rp.unreachable)}개 (첫 번째 #{rp.unreachable[0]})")
        tp = rp.toolpath
        if tp.tool_number != cur_tool:
            if cur_tool is not None:
                main += [s for s in cfg.spindle_off]
            if cfg.home_prog:
                main.append(f"CALL {cfg.home_prog}")
            if cfg.tool_change == "auto":
                main.append(f"CALL {cfg.tool_change_prog}({tp.tool_number})")
            else:
                main.append(f"MESSAGE[MOUNT TOOL T{tp.tool_number}]")
                main.append("PAUSE")
            main += [s.format(rpm=int(tp.spindle_rpm)) for s in cfg.spindle_on]
            cur_tool = tp.tool_number
        main.append(f"! {tp.name}")
        n = len(tp.moves)
        for k, start in enumerate(range(0, n, cfg.max_points), 1):
            idx = list(range(start, min(start + cfg.max_points, n)))
            name = f"{cfg.prefix}O{op_i:02d}_{k:03d}"
            path = out_dir / f"{name}.LS"
            path.write_text(motion_program(name, cell, rp, idx, cfg), encoding="ascii", errors="replace")
            files.append(path)
            main.append(f"CALL {name}")
    if cur_tool is not None:
        main += list(cfg.spindle_off)
    if cfg.home_prog:
        main.append(f"CALL {cfg.home_prog}")
    main_name = f"{cfg.prefix}MAIN"
    text = "\n".join(_header(main_name, "RobotCAM main", len(main), False) + _mn(main) + ["/POS", "/END"]) + "\n"
    p = out_dir / f"{main_name}.LS"
    p.write_text(text, encoding="ascii", errors="replace")
    return [p, *files]
