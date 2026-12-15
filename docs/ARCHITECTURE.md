# RobotCAM 아키텍처와 개발 계획

## 1. 목표

- 외부에서 받은 STEP 형상을 화면에 배치하고, 로봇(FANUC R-2000iC) + 스핀들 + 엔드밀로 목재/플라스틱을 가공한다.
- 머시닝센터 CAM 처럼 공구를 여러 개 고르고 공구별 조건을 입력하면 **황삭 → 중삭 → 정삭** 순서로 STEP 형상을 만든다.
- 정삭은 **공구축이 항상 가공면 법선과 일치**한다.
- 로봇 기종을 선택할 수 있고, 나중에 다른 로봇을 추가할 수 있다.
- 공구 교환은 수동/자동 모두 지원한다.
- 실제 로봇과 연결해 화면에서 실시간으로 자세를 본다 (Stream Motion, 나중에 다른 방식으로 교체 가능).

## 2. 기술 스택

| 항목 | 선택 | 이유 |
|---|---|---|
| 언어 | Python 3.11+ | 수치 계산(numpy), CAD 커널, GUI 를 모두 무료 라이브러리로 사용 |
| CAD 커널 | OpenCASCADE (`cadquery-ocp`) | STEP 읽기, 테셀레이션, 이후 B-rep 면 기반 경로 |
| GUI | PySide6 (Qt) | Windows 데스크톱 표준, 라이선스 LGPL |
| 3D | VTK | 대용량 메시/경로 표시, Qt 통합 |
| 배포 | PyInstaller (예정) | Windows 실행파일(.exe)로 배포 |

## 3. 모듈 구조

```
robotcam/
├─ core/        geometry.py (4x4 변환, FANUC W/P/R), mesh.py (삼각형 메시, 법선)
├─ io/          loaders.py (STEP/STL 불러오기)
├─ robots/      model.py (로봇 레지스트리), kinematics.py (OPW 해석적 IK), data/*.json (로봇 정의)
├─ cell/        cell.py (로봇·스핀들·포지셔너·좌표계), solver.py (공구경로 -> 관절각, 여유자유도)
├─ tools/       library.py (공구 + 가공 조건)
├─ cam/         zmap.py (높이맵, 드롭커터), operations.py (황삭/중삭/정삭), toolpath.py
├─ post/        fanuc_ls.py (FANUC .LS 출력)
├─ connect/     base.py (연결 인터페이스), stream_motion.py (J519), __init__.py (레지스트리)
├─ gui/         main_window.py (Qt 화면), viewer.py (VTK 장면)
├─ job.py       작업 파일(JSON) 과 전체 파이프라인
└─ cli.py       명령줄 실행
```

### 데이터 흐름

```
STEP ──► Mesh ──► (배치) WORKPIECE 좌표 ──► Z-map
                                              │
     공구 라이브러리 + 공정 목록 ──────────────►│ 황삭 / 중삭 / 5축 정삭
                                              ▼
                                         Toolpath (위치 + 공구축, WORKPIECE 좌표)
                                              │  포지셔너 각도, 셀 좌표계
                                              ▼
                              PathSolver (IK + 공구축 회전 자유도 최적화)
                                              ▼
                                  RobotPath (관절각, TCP 포즈)
                                              ▼
                                 FANUC 포스트 → MAIN.LS + 서브프로그램
```

## 4. 좌표계

| 이름 | 정의 |
|---|---|
| WORLD | 로봇 컨트롤러 WORLD (R-2000iC 는 원점이 J2 축 높이) |
| POSITIONER | 포지셔너 베이스, 회전축 = 로컬 Z |
| TABLE(θ) | POSITIONER · Rz(θ) |
| WORKPIECE | TABLE · workpiece_on_table — **CAM 경로는 이 좌표계에서 계산** |
| UFRAME | TP 프로그램 사용자 좌표계 (UF 번호) |
| SPINDLE / TCP | 플랜지 · flange_to_spindle · Tz(공구 돌출길이). TCP 의 +Z 는 공구가 소재로 향하는 방향 |

## 5. 로봇 모델 (교체/추가)

- `robotcam/robots/data/` 에 JSON 하나를 추가하면 GUI 로봇 목록에 나타난다.
- 기구학은 OPW(Ortho-Parallel + 구면 손목) 파라미터 7개로 표현한다. FANUC, ABB, KUKA, Yaskawa 대부분의 6축 로봇이 해당된다.
- FANUC 의 J2/J3 커플링, 월드 원점 높이, 플랜지 방향 보정을 JSON 에서 설정한다.
- 3D 형상: JSON 의 `visual` 항목에 링크별 메시(URDF 방식 관절 원점/축)를 지정한다. R-2000iC/165F 는 ROS-Industrial `fanuc_r2000ic_support`(BSD) 메시를 사용하며, 테스트로 화면 링크 체인의 플랜지가 IK/FK 모델과 일치함을 검증한다. FANUC 공식 CAD 를 링크별 STL 로 나눠 넣으면 더 정밀하게 표시된다.
- **검증 필요:** R-2000iC/165F 파라미터는 ROS-Industrial 공개값이다. 실제 사용 전 ROBOGUIDE 에서 몇 개 자세의 관절각 ↔ 좌표를 비교해 맞춰야 한다 (영점 자세 페이스플레이트 = X 1807, Z 1300 기준).

## 6. 가공 공정

| 공정 | 방식 | 주요 파라미터 |
|---|---|---|
| 황삭 | Z 레벨 지그재그. 층마다 드롭커터 높이 + 여유 아래로 내려가지 않음. 안전한 경우 리트랙트 없이 연결 | 절입(ap), 스텝오버(ae), 남길여유 |
| 중삭 | 3축 래스터. 공구 형상(평/볼/불노즈)별 드롭커터로 형상을 따라감 | 스텝오버, 남길여유 |
| 정삭 | **5축 법선**: 접촉점마다 공구축 = 면 법선, 공구 끝 = 접촉점 + 여유·법선. 볼/플랫 모두 적용 | 스텝오버 또는 스캘럽 높이, 최대 기울기, 리드각 |

- 정삭 가우지 검사: 각 점에서 주변 형상이 공구 내부(공구 날 길이 범위)로 들어오면 그 점을 건너뛰고 경고한다.
- 볼엔드밀을 법선 방향으로 세우면 공구 중심(절삭속도 0)으로 깎게 된다. 표면 품질이 나쁘면 `lead_deg` 를 5~15° 로 주는 것을 권장한다 (기본 0 = 요청대로 정확히 법선).
- 현재 Z-map 은 위에서 보이는 면만 표현하므로, 경사 `max_tilt_deg` 를 넘는 측벽은 포지셔너를 돌린 공정을 추가해서 가공한다 (공정마다 `positioner_deg` 지정).

## 7. 로봇 경로 계산 (PathSolver)

- 5축 경로는 공구축 둘레 회전(spin) 1자유도가 남는다. 점마다 이전 spin 을 먼저 시도하고, 관절 변화가 크면 spin 을 10° 간격으로 탐색해 관절 이동량 + 손목 특이점 + 자세(Flip/Up/Toward) 변경 비용이 최소인 해를 고른다.
- 결과에 도달 불가 점, 절삭 중 자세 급변 지점을 경고로 표시한다.
- **설계 참고:** 스핀들이 플랜지와 동축이면 spin 은 J6 만 바꾸므로 J5≈0 (손목 특이점)을 피할 수 없다.
- 관절 한계 15° 안쪽 자세에는 비용을 주고, J4/J6 은 ±360° 표현 중 한계에서 먼 쪽을 고른다.

### 특이점 자동 회피 (`Job.solve_robot(auto_avoid=True)`, `robotcam/cell/avoid.py`)

1. **포지셔너 각도 탐색:** 공정마다 base + 0, ±15 … ±60° 를 시도. 점수 = 도달 불가×1000 + 테이블·받침대 충돌×500 + 절삭 중 자세 급변×20 + 손목 특이점 근접×0.05. 공구경로는 공작물 기준이라 그대로이고, 로봇이 공구를 잡는 방향만 바뀐다.
2. **볼엔드밀 미소 기울임:** |J5| < 10° 구간만 공구축을 최대 12° 기울였다가 되돌린다 (앞뒤 15점 램프). 볼 중심을 고정하므로 깎이는 면은 같다. 평엔드밀에는 쓰지 않는다.
3. **공중 자세 전환:** 그래도 남은 절삭 중 자세 급변은 그 점에서 후퇴 → 공중 J 동작으로 자세 전환 → 재진입으로 바꾼다.

### 충돌·특이점 검사 (`Job.verify()`, `robotcam/sim/`)

- `StockSim`: SDF 복셀 소재. 공정 순서대로 깎아 가며 그때 남은 소재로 검사한다.
- `CollisionChecker`: 툴홀더(원통), 스핀들(원통, 지름 `CheckSettings.spindle_diameter`), 로봇 링크 1~6(3D 메시 정점)을 소재·포지셔너 테이블(원판)·받침대(원기둥, 높이 = `workpiece_on_table` Z)와 비교한다. 점 단위 검사이므로 점 사이 J 동작의 궤적은 ROBOGUIDE 로 확인한다.
- `kinematic_report`: 도달 불가, 자세 급변, 손목(|J5|<10°)·팔꿈치·어깨 특이점 근접, 관절 한계 근접 수.

## 8. FANUC 출력

- `RCMAIN.LS`: 공구 교환(수동: MESSAGE + PAUSE / 자동: `CALL TOOL_CHG(n)`), 스핀들 ON/OFF(I/O 템플릿), 서브프로그램 CALL.
- `RCOxx_yyy.LS`: 공정별 동작, `max_points`(기본 1500) 단위로 분할. 절삭 `L ... mm/sec CNT100`, 자세 전환이 필요한 비절삭 이동은 `J`.
- 포지셔너는 모션 그룹 2(GP2 J1)로 출력한다. 현재는 공정마다 각도 고정(인덱싱).
- CONFIG 문자열(F/N, U/D, T/B, 턴 수)은 근사 계산이다. ROBOGUIDE 에서 검증 필요.
- 컨트롤러에 ASCII Upload 옵션이 없으면 ROBOGUIDE 에서 .LS → .TP 로 변환한다.

## 9. 실시간 로봇 연동

- `connect/base.py` 의 `RobotConnection` 인터페이스: 백그라운드 스레드가 최신 `RobotState`(관절각, TCP, 부가축, 동작 여부)를 유지하고 화면은 30Hz 로 읽는다.
- 연결 방식은 레지스트리(`connect/__init__.py`)에서 이름으로 선택한다. 현재 `stream_motion`, `simulated`.
- 다른 방식(RMI, Socket Messaging, SNPX, 타사 로봇) 추가 = `RobotConnection` 상속 클래스 1개 + `register()` 1줄. 화면 코드는 바꾸지 않는다.
- Stream Motion(J519): UDP 60015, Start 패킷 후 상태 패킷(132 bytes) 수신. 컨트롤러에서 `IBGN start[*]` 를 포함한 TP 프로그램이 실행 중이어야 한다. **1단계는 상태 수신만** 하며 위치 명령은 보내지 않는다. 패킷 버전/동작은 실제 컨트롤러에서 검증해야 한다.
- PC 에서 로봇을 직접 움직이는 스트리밍 가공은 속도·가속도 제한, 통신 워치독, 비상정지 연동 등 안전 설계 후 별도 단계로 진행한다.

## 10. 개발 단계

| 단계 | 내용 | 상태 |
|---|---|---|
| 1 | 골격: STEP, 로봇 모델/IK, 공구 라이브러리, 황삭·중삭·5축 법선 정삭, FANUC LS, 3D 화면, Stream Motion 모니터링 | **이번 PR** |
| 2 | 로봇 실측 검증(ROBOGUIDE), 셀 캘리브레이션(UF/UT/포지셔너), CONFIG 검증, 실기 시험 가공 | 다음 |
| 3 | B-rep 면 기반 정삭(측벽·언더컷), 포지셔너 각도 자동 최적화/동시 제어, 특이점 회피 강화 | |
| 4 | 소재 제거 시뮬레이션(가공 후 형상과 STEP 비교), 공구·홀더·로봇 충돌 검사 | |
| 5 | 공구 진입(램프/헬리컬), 트로코이드 황삭, 잔삭(Rest machining), 가공 시간 최적화 | |
| 6 | Stream Motion 기반 PC 동작 제어(선택), Windows 설치 파일 | |

## 11. 확인이 필요한 정보 (현장)

- 로봇 정확한 모델 (165F / 210F / 기타)과 컨트롤러 버전 (R-30iB Plus 등), ASCII Upload 옵션 유무
- 스핀들 사양 (출력, 최대 rpm, 무게, 공구 홀더 규격), 플랜지 장착 치수와 각도
- 스핀들 ON/OFF·회전수 지령 I/O 번호, 자동 공구 교환 순서(TP 프로그램)
- 포지셔너 모델과 로봇 대비 설치 위치, 회전축 방향
- 주 가공 소재(목재 종류, 플라스틱 종류)와 크기
