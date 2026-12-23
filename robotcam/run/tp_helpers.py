"""RMI 자동 운전용 로봇 쪽 준비 사항 정리 파일 생성 (I/O 배치, 인덱스 방식, 확인 항목).

RMI(매뉴얼 B-84184EN/01)에는 TP 프로그램 호출·숫자 레지스터 쓰기가 없고 1그룹만 지원하므로,
예전의 보조 TP 프로그램(RCINDEX/RCTOOL) 대신 I/O 와 확장축으로 처리한다. 이 파일은 현장 배선·설정용 표다.
"""
from __future__ import annotations

from pathlib import Path

from robotcam.run.executor import RunConfig

INDEX_MODE_TEXT = {
    "ext_axis": "인덱스를 로봇 1그룹 확장축(J7)으로 연결. 동작 명령의 JointAngle J7 = 인덱스 각도",
    "io": "인덱스는 외부 서보/PLC 가 회전. 각도 번호 DO + 시작 DO -> 완료 DI 대기",
    "operator": "작업자가 인덱스를 돌리고 화면에서 '계속'",
}


def write_helpers(out_dir, cfg: RunConfig | None = None) -> list[Path]:
    cfg = cfg or RunConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = [
        "RobotCAM — RMI 자동 운전 준비표 (R-30iB Plus, 옵션 R912 Remote Motion Interface)",
        "",
        "[통신] 로봇 제어기 기본 이더넷 포트, TCP 16001 (접속 후 컨트롤러가 알려 주는 두 번째 포트 사용)",
        "  - 티치펜던트 OFF, AUTO 모드, 알람 없음, 선택 프로그램이 RMI_MOVE 가 아닐 것 (매뉴얼 2.3.1)",
        "  - Hot Start 는 RMI 가 끔. PLC Motion Interface(R892) 와 함께 설치 불가",
        "",
        f"[인덱스] {cfg.index_mode}: {INDEX_MODE_TEXT.get(cfg.index_mode, '')}",
    ]
    if cfg.index_mode == "io":
        lines += [f"  - 각도 번호 DO: {cfg.index_angle_do} (2진수, 첫 번째가 1의 자리)",
                  f"  - 번호 -> 각도: " + ", ".join(f"{i}={a}°" for i, a in enumerate(cfg.index_angles)),
                  f"  - 회전 시작 DO[{cfg.index_start_do}] ON -> 완료 DI[{cfg.index_done_di}] ON 대기 -> 시작 DO OFF"]
    lines += [
        "",
        f"[스핀들] DO[{cfg.spindle_do}] = 회전 (인버터 운전). 회전수는 인버터에서 설정 (RMI 로 숫자 레지스터를 쓸 수 없음)",
        f"  - 정속 도달 DI: {cfg.spindle_ready_di or '없음 (' + str(cfg.spindle_wait_s) + '초 대기)'}",
        "  - 알람·비상정지 시 스핀들이 서도록 컨트롤러 쪽에서도 배선/설정할 것 (PC 정지는 보조 수단)",
        "",
        f"[공구 교환] {cfg.tool_change}"
        + ("" if cfg.tool_change != "auto" else f" — 풀기 DO[{cfg.atc_unclamp_do}], 클램프 확인 DI[{cfg.atc_clamped_di}]"),
        "",
        "[실기에서 확인할 것]",
        "  - FRC_WaitDIN 의 이름/필드 (매뉴얼 표에는 FRC_WaitDIN, 예시에는 FRC_WaitDin)",
        "  - 확장축(J7) 사용 시 Extended Axis Control 옵션과 RMI J7 동작",
        "  - 40 ms 보다 짧은 동작은 컨트롤러가 40 ms 로 늘림 (매뉴얼 1.4.4)",
    ]
    p = out / "RMI_준비표.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [p]
