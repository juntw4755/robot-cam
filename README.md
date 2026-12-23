# RobotCAM

산업용 로봇(FANUC R-2000iC) 끝단에 스핀들과 엔드밀을 달고, 1축 포지셔너 위의 목재·플라스틱을
가공하기 위한 CAM 소프트웨어입니다. STEP 형상을 불러와 **황삭 → 중삭 → 정삭(공구축 = 가공면 법선)**
경로를 만들고, 로봇 관절각을 계산해 **FANUC TP 프로그램(.LS)** 으로 출력합니다.

![3D 화면](docs/images/viewer.png)

![설정 화면](docs/images/settings_cell.png)

## 설치 (Windows)

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 실행

```bat
:: 화면(GUI)
python -m robotcam.gui.main_window examples\dome_job.json

:: 명령줄: 작업 파일 -> .LS 프로그램
python -m robotcam.cli examples\dome_job.json -o out
```

GUI 사용 순서: `설정`(로봇·포지셔너·스핀들 배치, FANUC 출력, 로봇 연결) → `STEP 불러오기` → 로봇 선택 → 공구 표에 공구와 가공 조건 입력 → 공정 표에서 황삭/중삭/정삭과 공구 지정
→ `경로 생성`(특이점 자동 회피 포함) → `충돌·특이점 검사` → 아래 슬라이더로 로봇 동작 확인 → `LS 내보내기`.

명령줄은 기본으로 자동 회피와 충돌 검사를 함께 한다 (`--no-avoid`, `--no-verify`, `--verify-res 0.5`). 충돌이 있으면 종료 코드 3.

## 화면 흐름 (3단계)

1. **① 초기 설정** — 로봇 선택(R-2000iC/165F, M-20iD/25, LR Mate 200iD), 바닥 기준 로봇 하단 중심과 인덱스(회전 테이블) 윗면 중심 위치, 이 PC 의 IP 확인과 로봇 제어기 IP, 로봇 핸드(스핀들)가 6축 플랜지에 붙는 위치·각도(직각 90° 등) 미리보기. "초기 설정 완료" 를 누르면 `~/.robotcam/initial_setup.json` 에 저장.
2. **② 가공 설정** — 소재 크기·받침대 높이, 3D 모델(STEP/STL), 공구 데이터, 공정.
3. **③ 경로 생성·가공** — 1 경로 생성(테이블·받침대 충돌과 특이점 자동 회피) → 2 간섭 확인 → 3 빠른 가공 영상 → 4 동작(자동 운전). 알람·통신 끊김·티치펜던트 모드 전환 시 즉시 정지하고 경고창을 띄움.

### 로봇 통신: Remote Motion Interface (RMI, 옵션 R912)
- R-30iB Plus 기본 이더넷 포트로 TCP 16001 에 접속(추가 보드 없음). 최대 8개 동작 명령을 미리 보냄.
- 컨트롤러 쪽에 `RCINDEX` (인덱스 각도 이동), `RCTOOL` (자동 공구 교환) TP 프로그램이 필요. "LS 내보내기" 에서 함께 만들어짐 (`robotcam/run/tp_helpers.py`).
- 실제 로봇 없이 시험: 통신 방식 "모의 제어기" (`robotcam/connect/fake_rmi.py`).
- 화면 전체 흐름 자동 시험: `xvfb-run python scripts/simulate_gui_flow.py <job.json> <출력폴더> [로봇 id ...]`

## 주요 기능 (1단계)

| 영역 | 내용 |
|---|---|
| 형상 | STEP(.step/.stp, OpenCASCADE), STL 불러오기 |
| 로봇 | 실제 형상 3D 모델(링크별 메시, 실시간 자세 반영). 로봇 모델을 JSON 으로 등록 (`robotcam/robots/data/`). R-2000iC/165F, 210F 포함. OPW 해석적 역기구학 |
| 셀 | 스핀들 장착 위치, 1축 포지셔너, 공작물 배치, 사용자 좌표계(UF/UT) |
| 공구 | 공구 번호, 형상(평/볼/불노즈), 직경, 돌출길이, 회전수, 이송, 절입, 스텝오버 |
| 공정 | Z레벨 황삭, 3축 래스터 중삭, **5축 법선 정삭**(공구축 = 면 법선, 가우지 검사) |
| 로봇 경로 | 공구축 회전 여유자유도를 이용한 관절 연속성, **특이점 자동 회피**(포지셔너 각도 탐색, 볼엔드밀 미소 기울임, 공중 자세 전환) |
| 검사 | 소재 제거 시뮬레이션 + 툴홀더·스핀들·로봇 링크 vs 소재·테이블·받침대 충돌, 관절 한계·특이점 보고 |
| 출력 | FANUC .LS (메인 + 분할 서브프로그램, 수동/자동 공구 교환, 스핀들 I/O 템플릿) |
| 실시간 연동 | 교체 가능한 연결 계층. FANUC **Stream Motion(J519)** 상태 수신, 가상 연결 |

자세한 구조와 개발 계획: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 테스트

```bat
python -m pytest
```
