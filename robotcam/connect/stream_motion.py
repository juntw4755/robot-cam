"""FANUC Stream Motion (J519 옵션) UDP 클라이언트 — 1단계: 상태 수신(모니터링) 전용.

프로토콜 요약 (빅엔디언, 기본 포트 60015):
  PC -> 로봇  Start   : u32 type=0, u32 version
  PC -> 로봇  Stop    : u32 type=2, u32 version
  PC -> 로봇  Command : u32 type=1, u32 version, u32 seq, u8 last, u8 rd_io_type, u16 rd_io_idx,
                        u16 rd_io_mask, u8 data_style(0=cart,1=joint), u8 wr_io_type, u16 wr_io_idx,
                        u16 wr_io_mask, u16 wr_io_val, u16 unused, f32 x9
  로봇 -> PC  State   : u32 type, u32 version, u32 seq, u8 status, u8 rd_io_type, u16 rd_io_idx,
                        u16 rd_io_mask, u16 rd_io_val, u32 timestamp, f32 cart x9, f32 joint x9, f32 current x9
  status 비트: 0=명령 수신 준비, 1=명령 수신됨, 2=SYSRDY, 3=로봇 동작 중

주의:
  * 컨트롤러 측에서 IBGN start[*] 를 포함한 TP 프로그램이 실행 중이어야 상태 패킷이 주기적으로 온다.
  * 펌웨어/옵션 버전에 따라 패킷 버전과 동작이 다를 수 있다. 실제 컨트롤러에서 검증할 것.
  * 이 모듈은 위치 명령을 보내지 않는다. PC 에서 로봇을 직접 움직이는 기능은
    별도의 안전 설계(속도/가속도 제한, 워치독, 비상정지 연동) 후에 추가한다.
"""
from __future__ import annotations

import socket
import struct
import time

import numpy as np

from robotcam.connect.base import RobotConnection, RobotState

DEFAULT_PORT = 60015
STATE_FMT = ">IIIBBHHHI9f9f9f"
STATE_SIZE = struct.calcsize(STATE_FMT)  # 132


def pack_start(version: int = 1) -> bytes:
    return struct.pack(">II", 0, version)


def pack_stop(version: int = 1) -> bytes:
    return struct.pack(">II", 2, version)


def parse_state(data: bytes) -> RobotState:
    if len(data) < STATE_SIZE:
        raise ValueError(f"상태 패킷 길이 오류: {len(data)} < {STATE_SIZE}")
    v = struct.unpack(STATE_FMT, data[:STATE_SIZE])
    status = v[3]
    cart = np.array(v[9:18], dtype=float)
    joint = np.array(v[18:27], dtype=float)
    return RobotState(
        timestamp=time.time(),
        joints_deg=joint[:6],
        tcp_xyzwpr=cart[:6],
        extra_axes_deg=joint[6:9],
        in_motion=bool(status & 0x08),
        raw_status=status,
    )


class StreamMotionConnection(RobotConnection):
    def __init__(self, host: str, port: int = DEFAULT_PORT, version: int = 1, timeout: float = 0.5):
        super().__init__()
        self.addr = (host, port)
        self.version = version
        self.timeout = timeout
        self.sock: socket.socket | None = None
        self.last_seq = None

    def _open(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(self.timeout)
        self.sock.sendto(pack_start(self.version), self.addr)

    def _close(self) -> None:
        if self.sock:
            try:
                self.sock.sendto(pack_stop(self.version), self.addr)
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    def _read(self) -> RobotState | None:
        try:
            data, _ = self.sock.recvfrom(1024)
        except socket.timeout:
            return None
        st = parse_state(data)
        self.last_seq = struct.unpack(">I", data[8:12])[0]
        return st
