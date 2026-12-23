"""RMI 자동 운전에 필요한 로봇 쪽 보조 TP 프로그램(LS) 생성. 로봇에 한 번 올려 두면 된다."""
from __future__ import annotations

from pathlib import Path

from robotcam.run.executor import RunConfig


def _ls(name: str, comment: str, group: str, lines: list[str]) -> str:
    mn = "\n".join(f"{i:4d}:  {ln} ;" for i, ln in enumerate(lines, 1))
    return f"""/PROG  {name}
/ATTR
COMMENT\t\t= "{comment}";
PROTECT\t\t= READ_WRITE;
/APPL
/MN
{mn}
/POS
/END
""".replace("/APPL", f"DEFAULT_GROUP\t= {group};\n/APPL")


def write_helpers(out_dir: str | Path, cfg: RunConfig | None = None) -> list[Path]:
    cfg = cfg or RunConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        f"{cfg.index_program}.LS": _ls(cfg.index_program, "RobotCAM index", "*,1,*,*,*", [
            f"!R[{cfg.reg_index}] 각도로 인덱스 회전",
            f"PR[GP2:{cfg.reg_index},1]=R[{cfg.reg_index}]",
            f"J PR[{cfg.reg_index}] 30% FINE",
        ]),
        f"{cfg.tool_program}.LS": _ls(cfg.tool_program, "RobotCAM ATC", "1,*,*,*,*", [
            f"!R[{cfg.reg_tool}] 번 공구로 자동 교환",
            f"DO[{cfg.spindle_do}]=OFF",
            "!현장 ATC 시퀀스(매거진 위치, 클램프 해제 I/O)를 여기에 작성",
            "!공구 매거진 위치는 셀 설정의 tool_rack 값 참고",
        ]),
    }
    paths = []
    for name, text in files.items():
        p = out / name
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths
