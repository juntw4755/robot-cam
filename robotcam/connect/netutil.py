"""네트워크 확인: 이 PC 의 IP 주소 목록, 로봇 포트 접속 시험."""
from __future__ import annotations

import socket


def local_ips() -> list[str]:
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    # 기본 경로로 나가는 주소 (실제 패킷은 보내지 않음)
    for probe in ("192.168.0.1", "10.255.255.255"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((probe, 1))
            ip = s.getsockname()[0]
            s.close()
            if ip not in ips:
                ips.append(ip)
        except OSError:
            pass
    return [ip for ip in ips if not ip.startswith("127.")] or ["127.0.0.1"]


def same_subnet(a: str, b: str, prefix: int = 24) -> bool:
    def n(ip):
        p = [int(x) for x in ip.split(".")]
        return (p[0] << 24) | (p[1] << 16) | (p[2] << 8) | p[3]
    try:
        mask = (0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF
        return (n(a) & mask) == (n(b) & mask)
    except (ValueError, IndexError):
        return False


def check_tcp(host: str, port: int, timeout: float = 1.5) -> tuple[bool, str]:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, f"{host}:{port} 접속 성공"
    except OSError as e:
        return False, f"{host}:{port} 접속 실패 ({e})"
