"""Минимальный читатель/писатель PCAP без внешних зависимостей (Ethernet + IPv4 + TCP/UDP).

Поддерживается запись файлов, открываемых в Wireshark, и чтение обычных .pcap
(включая nano-секундный формат и оба порядка байтов), чтобы можно было
загрузить реальный дамп трафика в приложение.
"""

from __future__ import annotations

import ipaddress
import struct
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class Packet:
    ts: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int  # 6 = TCP, 17 = UDP
    flags: int = 0  # биты TCP: 0x02 SYN, 0x04 RST, 0x10 ACK, 0x08 PSH, 0x01 FIN
    payload: bytes = b""
    flow_id: int | None = field(default=None, repr=False, compare=False)


# --- запись PCAP -------------------------------------------------------------

def _checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        total += (data[i] << 8) + data[i + 1]
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return (~total) & 0xFFFF


def _ip_checksum(header: bytes) -> int:
    return _checksum(header)


def _transport_checksum(src_ip: str, dst_ip: str, proto: int, segment: bytes) -> int:
    pseudo = (
        ipaddress.IPv4Address(src_ip).packed
        + ipaddress.IPv4Address(dst_ip).packed
        + struct.pack("!BBH", 0, proto, len(segment))
    )
    return _checksum(pseudo + segment)


def build_ethernet_frame(pkt: Packet, src_mac: bytes = b"\x02\x00\x00\x00\x00\x01",
                         dst_mac: bytes = b"\x02\x00\x00\x00\x00\x02") -> bytes:
    """Собирает полный кадр Ethernet для одного пакета."""
    src = ipaddress.IPv4Address(pkt.src_ip).packed
    dst = ipaddress.IPv4Address(pkt.dst_ip).packed

    if pkt.proto == 6:
        segment = struct.pack(
            "!HHIIBBHHH",
            pkt.src_port,
            pkt.dst_port,
            1000 + (pkt.flow_id or 0),
            2000 + (pkt.flow_id or 0),
            0x50,  # data offset = 5 слов (20 байт)
            pkt.flags & 0xFF,
            65535,
            0,
            0,
        ) + pkt.payload
        csum = _transport_checksum(pkt.src_ip, pkt.dst_ip, 6, segment)
        segment = segment[:16] + struct.pack("!H", csum) + segment[18:]
    elif pkt.proto == 17:
        udp = struct.pack("!HHHH", pkt.src_port, pkt.dst_port, 8 + len(pkt.payload), 0)
        csum = _transport_checksum(pkt.src_ip, pkt.dst_ip, 17, udp + pkt.payload)
        udp = udp[:6] + struct.pack("!H", csum or 0xFFFF)
        segment = udp + pkt.payload
    else:
        raise ValueError(f"Неподдерживаемый протокол: {pkt.proto}")

    total_len = 20 + len(segment)
    ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, total_len, 1, 0, 64, pkt.proto, 0, src, dst)
    ip = ip[:10] + struct.pack("!H", _ip_checksum(ip)) + ip[12:]
    return dst_mac + src_mac + b"\x08\x00" + ip + segment


def pcap_bytes(packets: list[Packet]) -> bytes:
    """Возвращает содержимое .pcap в памяти (little-endian, microsecond, Ethernet)."""
    import io

    buf = io.BytesIO()
    buf.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
    for pkt in sorted(packets, key=lambda p: p.ts):
        frame = build_ethernet_frame(pkt)
        sec = int(pkt.ts)
        usec = int(round((pkt.ts - sec) * 1_000_000))
        if usec >= 1_000_000:
            sec += 1
            usec -= 1_000_000
        buf.write(struct.pack("<IIII", sec, usec, len(frame), len(frame)))
        buf.write(frame)
    return buf.getvalue()


def write_pcap(path: str, packets: list[Packet]) -> int:
    """Записывает пакеты в .pcap (little-endian, microsecond, Ethernet)."""
    packets = sorted(packets, key=lambda p: p.ts)
    with open(path, "wb") as f:
        f.write(pcap_bytes(packets))
    return len(packets)


# --- чтение PCAP -------------------------------------------------------------

def read_pcap(path: str, max_packets: int = 100_000) -> Iterator[Packet]:
    """Поточно читает .pcap и отдаёт распакованные TCP/UDP-пакеты."""
    with open(path, "rb") as f:
        gh = f.read(24)
        if len(gh) < 24:
            raise ValueError("Файл слишком короткий для заголовка PCAP")
        magic_le = gh[:4]
        endian = "<" if magic_le == b"\xd4\xc3\xb2\xa1" else ">"
        if magic_le not in (b"\xd4\xc3\xb2\xa1", b"\xa1\xb2\xc3\xd4",
                            b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d"):
            raise ValueError("Не похоже на PCAP (ожидался magic 0xa1b2c3d4)")
        nano = magic_le in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        _, _, _, _, _, _, linktype = struct.unpack(endian + "IHHiIII", gh)
        if linktype != 1:
            raise ValueError(f"Поддерживается только Ethernet (linktype=1), получен {linktype}")
        div = 1_000_000_000.0 if nano else 1_000_000.0

        count = 0
        while count < max_packets:
            rec = f.read(16)
            if len(rec) < 16:
                break
            ts_sec, ts_sub, incl_len, orig_len = struct.unpack(endian + "IIII", rec)
            data = f.read(incl_len)
            if len(data) < incl_len:
                break
            ts = ts_sec + ts_sub / div
            pkt = _parse_frame(data, ts)
            if pkt is not None:
                yield pkt
                count += 1


def _parse_frame(frame: bytes, ts: float) -> Packet | None:
    if len(frame) < 14:
        return None
    ethertype = struct.unpack("!H", frame[12:14])[0]
    offset = 14
    if ethertype == 0x8100:  # VLAN tag
        if len(frame) < 18:
            return None
        ethertype = struct.unpack("!H", frame[16:18])[0]
        offset = 18
    if ethertype != 0x0800 or len(frame) < offset + 20:
        return None

    ip = frame[offset:]
    ihl = (ip[0] & 0x0F) * 4
    if ihl < 20 or len(ip) < ihl:
        return None
    proto = ip[9]
    total_len = struct.unpack("!H", ip[2:4])[0]
    src_ip = str(ipaddress.IPv4Address(ip[12:16]))
    dst_ip = str(ipaddress.IPv4Address(ip[16:20]))
    l4 = ip[ihl:min(total_len, len(ip))]
    if proto == 6 and len(l4) >= 20:
        src_port, dst_port, _, _, off_flags, flags = struct.unpack("!HHIIBB", l4[:14])
        data_off = (off_flags >> 4) * 4
        return Packet(ts, src_ip, dst_ip, src_port, dst_port, 6, flags,
                      l4[data_off:])
    if proto == 17 and len(l4) >= 8:
        src_port, dst_port, length, _ = struct.unpack("!HHHH", l4[:8])
        return Packet(ts, src_ip, dst_ip, src_port, dst_port, 17, 0,
                      l4[8:min(length, len(l4))])
    return None
