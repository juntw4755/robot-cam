"""명령줄 실행: python -m robotcam.cli job.json -o out/"""
from __future__ import annotations

import argparse

from robotcam.job import Job


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RobotCAM: 작업 파일(.json)로 로봇 가공 프로그램 생성")
    ap.add_argument("job")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--no-avoid", action="store_true", help="특이점 자동 회피 끄기 (포지셔너 각도 탐색/볼 기울임/공중 자세 전환)")
    ap.add_argument("--no-verify", action="store_true", help="충돌·특이점 검사 생략")
    ap.add_argument("--verify-res", type=float, default=1.0, help="충돌 검사용 소재 복셀 크기 mm")
    a = ap.parse_args(argv)
    job = Job.load(a.job)
    job.load_part()
    print(f"형상: {len(job.mesh.faces)} 삼각형, 소재: {job.stock}")
    job.generate_toolpaths(lambda i, n, name: print(f"[{i}/{n}] {name} 경로 생성"))
    for tp in job.toolpaths:
        print(f"  {tp.name}: {len(tp.moves)} 점, 절삭길이 {tp.cut_length():.0f} mm, "
              f"예상 {tp.estimated_time_min():.1f} 분")
        for w in tp.warnings:
            print(f"    경고: {w}")
    job.solve_robot(auto_avoid=not a.no_avoid, log=print)
    for tp in job.toolpaths:
        for w in tp.warnings:
            if w.startswith("특이점 회피"):
                print(f"  {tp.name}: {w}")
    for rp in job.robot_paths:
        disc = rp.discontinuities()
        if disc:
            print(f"  경고: {rp.toolpath.name} 절삭 중 로봇 자세 급변 {len(disc)}곳 (손목 특이점 근처). "
                  "포지셔너 각도/스핀들 장착각 조정 검토")
    bad = [(rp.toolpath.name, len(rp.unreachable)) for rp in job.robot_paths if rp.unreachable]
    if bad:
        print("로봇 도달 불가:", bad)
        return 2
    collided = False
    if not a.no_verify:
        print("충돌·특이점 검사 (공정 순서대로 소재를 깎으며):")
        for rep in job.verify(a.verify_res, log=print):
            collided |= bool(rep.collisions)
    for f in job.export(a.out):
        print("출력:", f)
    if collided:
        print("경고: 충돌이 있습니다. 위 보고를 확인하세요 (LS 는 출력했지만 로봇에서 실행하기 전 반드시 수정).")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
