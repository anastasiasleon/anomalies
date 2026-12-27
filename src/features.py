"""Группировка пакетов в двунаправленные потоки и расчёт признаков уровня потока.

Признаки построены по логике CICFlowMeter (объёмные, временные, флаги TCP,
энтропия полезной нагрузки), но дополнены контекстом АСУ ТП: роль узла и
код функции Modbus. Это позволяет связывать сетевую аномалию с конкретным
оборудованием котельной (насос, горелка, датчик).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from .pcap import Packet

# Карта узлов учебного стенда котельной
ROLE_BY_IP: dict[str, str] = {
    "192.168.10.2": "plc",
    "192.168.10.10": "hmi",
    "192.168.10.11": "scada",
    "192.168.10.21": "pump",
    "192.168.10.22": "pump",
    "192.168.10.31": "burner",
    "192.168.10.41": "sensor",
    "192.168.10.42": "sensor",
    "192.168.10.43": "sensor",
    "192.168.10.1": "gateway",
    "192.168.10.99": "unknown",
    "185.220.101.44": "external",
}

ROLE_CODE: dict[str, int] = {
    "plc": 0, "hmi": 1, "scada": 2, "pump": 3, "burner": 4,
    "sensor": 5, "gateway": 6, "unknown": 7, "external": 8,
}

FEATURE_COLUMNS: list[str] = [
    "flow_duration",
    "fwd_packets",
    "bwd_packets",
    "fwd_bytes",
    "bwd_bytes",
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "fwd_pkt_len_mean",
    "bwd_pkt_len_mean",
    "iat_mean",
    "iat_std",
    "dst_port",
    "protocol",
    "modbus_fc",
    "syn_flags",
    "rst_flags",
    "ack_flags",
    "payload_entropy",
    "src_role",
    "dst_role",
]

RU_FEATURE_NAMES: dict[str, str] = {
    "flow_duration": "Длительность потока, с",
    "fwd_packets": "Пакетов напрямую",
    "bwd_packets": "Пакетов обратно",
    "fwd_bytes": "Байт напрямую",
    "bwd_bytes": "Байт обратно",
    "flow_bytes_per_s": "Байт/с",
    "flow_packets_per_s": "Пакетов/с",
    "fwd_pkt_len_mean": "Средняя длина прямого пакета",
    "bwd_pkt_len_mean": "Средняя длина обратного пакета",
    "iat_mean": "Средний интервал между пакетами, с",
    "iat_std": "Стандарт отклонения интервала, с",
    "dst_port": "Порт назначения",
    "protocol": "Протокол (6=TCP, 17=UDP)",
    "modbus_fc": "Код функции Modbus (0 — не Modbus)",
    "syn_flags": "Число флагов SYN",
    "rst_flags": "Число флагов RST",
    "ack_flags": "Число флагов ACK",
    "payload_entropy": "Энтропия полезной нагрузки",
    "src_role": "Роль источника",
    "dst_role": "Роль получателя",
}


@dataclass
class LabeledFlow:
    """Поток с разметкой (для генератора и для демонстрации)."""
    packets: list[Packet]
    label: int = 0
    attack_type: str = "normal"
    asset: str = ""
    recommendation: str = ""
    flow_id: int = field(default=0)


def role_of(ip: str) -> int:
    return ROLE_CODE.get(ROLE_BY_IP.get(ip, "unknown"), ROLE_CODE["unknown"])


def _entropy(data: bytes) -> float:
    if not data:
        return 0.0
    sample = data[:512]
    counts = Counter(sample)
    n = len(sample)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _modbus_fc(payload: bytes, dst_port: int) -> int:
    """Извлекает код функции из MBAP/PDU Modbus TCP, иначе 0."""
    if dst_port != 502 or len(payload) < 8:
        return 0
    # MBAP: transaction(2), protocol(2), length(2), unit(1), затем FC
    if payload[2:4] != b"\x00\x00":
        return 0
    return payload[7]


def compute_flow_features(packets: list[Packet]) -> dict[str, float]:
    """Считает вектор признаков по списку пакетов одного двунаправленного потока."""
    if not packets:
        raise ValueError("Пустой поток")
    ordered = sorted(packets, key=lambda p: p.ts)
    first = ordered[0]
    five = (first.src_ip, first.dst_ip, first.src_port, first.dst_port, first.proto)
    fwd = [p for p in ordered if (p.src_ip, p.dst_ip, p.src_port, p.dst_port, p.proto) == five]
    fwd_ids = {id(p) for p in fwd}
    bwd = [p for p in ordered if id(p) not in fwd_ids]

    ts = [p.ts for p in ordered]
    duration = max(ts) - min(ts)
    iats = [b - a for a, b in zip(ts, ts[1:])]
    fwd_bytes = sum(len(p.payload) for p in fwd)
    bwd_bytes = sum(len(p.payload) for p in bwd)
    n_packets = len(ordered)
    all_payload = b"".join(p.payload for p in ordered)
    fcs = [_modbus_fc(p.payload, p.dst_port) for p in ordered]
    modbus_fc = next((fc for fc in fcs if fc > 0), 0)

    return {
        "flow_duration": round(duration, 6),
        "fwd_packets": len(fwd),
        "bwd_packets": len(bwd),
        "fwd_bytes": fwd_bytes,
        "bwd_bytes": bwd_bytes,
        "flow_bytes_per_s": round((fwd_bytes + bwd_bytes) / (duration + 0.001), 3),
        "flow_packets_per_s": round(n_packets / (duration + 0.001), 3),
        "fwd_pkt_len_mean": round(fwd_bytes / max(len(fwd), 1), 3),
        "bwd_pkt_len_mean": round(bwd_bytes / max(len(bwd), 1), 3),
        "iat_mean": round(sum(iats) / max(len(iats), 1), 6),
        "iat_std": round(
            (sum((x - sum(iats) / max(len(iats), 1)) ** 2 for x in iats) / max(len(iats), 1)) ** 0.5, 6
        ),
        "dst_port": first.dst_port,
        "protocol": first.proto,
        "modbus_fc": modbus_fc,
        "syn_flags": sum(bool(p.flags & 0x02) for p in ordered),
        "rst_flags": sum(bool(p.flags & 0x04) for p in ordered),
        "ack_flags": sum(bool(p.flags & 0x10) for p in ordered),
        "payload_entropy": round(_entropy(all_payload), 4),
        "src_role": role_of(first.src_ip),
        "dst_role": role_of(first.dst_ip),
    }


def flows_from_packets(packets: list[Packet], idle_timeout: float = 3.0) -> list[list[Packet]]:
    """Группирует пакеты в двунаправленные потоки по 5-кортежу и таймауту неактивности."""
    buckets: dict[tuple, list[Packet]] = {}
    ordered = sorted(packets, key=lambda p: p.ts)
    for pkt in ordered:
        a = (pkt.src_ip, pkt.dst_ip, pkt.src_port, pkt.dst_port, pkt.proto)
        b = (pkt.dst_ip, pkt.src_ip, pkt.dst_port, pkt.src_port, pkt.proto)
        key = min(a, b)
        group = buckets.setdefault(key, [])
        if group and pkt.ts - group[-1].ts > idle_timeout:
            # начинаем новый поток с тем же ключом
            yield group
            group = []
            buckets[key] = group
        group.append(pkt)
    for group in buckets.values():
        if group:
            yield group


def labeled_flows_to_dataframe(flows: list[LabeledFlow]) -> pd.DataFrame:
    """Превращает размеченные потоки в таблицу признаков + метаданные."""
    rows = []
    for fl in flows:
        row = compute_flow_features(fl.packets)
        row.update({
            "flow_id": fl.flow_id,
            "ts": min(p.ts for p in fl.packets),
            "src_ip": fl.packets[0].src_ip,
            "dst_ip": fl.packets[0].dst_ip,
            "label": fl.label,
            "attack_type": fl.attack_type,
            "asset": fl.asset,
            "recommendation": fl.recommendation,
        })
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("ts").reset_index(drop=True)


def pcap_to_dataframe(path: str, idle_timeout: float = 3.0) -> pd.DataFrame:
    """Извлекает признаки потоков из пользовательского .pcap (аналог CICFlowMeter)."""
    from .pcap import read_pcap

    packets = list(read_pcap(path))
    rows = []
    for i, group in enumerate(flows_from_packets(packets, idle_timeout=idle_timeout)):
        row = compute_flow_features(group)
        row.update({
            "flow_id": i,
            "ts": min(p.ts for p in group),
            "src_ip": group[0].src_ip,
            "dst_ip": group[0].dst_ip,
            "label": -1,
            "attack_type": "unlabeled",
            "asset": "",
            "recommendation": "",
        })
        rows.append(row)
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
