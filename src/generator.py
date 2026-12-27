"""Генератор синтетического сетевого трафика контура АСУ ТП котельной.

Генерируются пакеты (не «готовые» строки CSV):-normal-опросы Modbus TCP и
пять типов атак. Затем к тем же пакетам применяется общий конвейер
features.compute_flow_features, поэтому CSV, PCAP и обучение ML используют
идентичные признаки.
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass

from .features import LabeledFlow
from .pcap import Packet

PLC = "192.168.10.2"
HMI = "192.168.10.10"
SCADA = "192.168.10.11"
GATEWAY = "192.168.10.1"
ROGUE = "192.168.10.99"
EXTERNAL = "185.220.101.44"

DEVICES = [
    ("pump-1", "192.168.10.21"),
    ("pump-2", "192.168.10.22"),
    ("burner-1", "192.168.10.31"),
    ("sensor-temp-1", "192.168.10.41"),
    ("sensor-press-1", "192.168.10.42"),
    ("sensor-flow-1", "192.168.10.43"),
]

PORT_MODBUS = 502


@dataclass(frozen=True)
class ScenarioInfo:
    key: str
    name: str
    description: str
    priority: str
    recommendation: str


SCENARIOS: dict[str, ScenarioInfo] = {
    "normal": ScenarioInfo(
        "normal", "Фоновый трафик",
        "Периодический опрос Modbus TCP: SCADA → ПЛК → насосы, горелка, датчики.",
        "—", "Действий не требуется."),
    "scan": ScenarioInfo(
        "scan", "Сканирование сети",
        "Много коротких SYN-запросов на разные порты с хоста 192.168.10.99.",
        "Средний", "Проверить источник 192.168.10.99, ограничить доступ к ПЛК по ACL."),
    "dos_flood": ScenarioInfo(
        "dos_flood", "DoS / флуд запросов к ПЛК",
        "Поток с высокой частотой пакетов на порт 502 ПЛК, возможна потеря опросов датчиков.",
        "Высокий", "Ограничить частоту запросов на ПЛК, отключить подозрительный хост."),
    "sensor_spoof": ScenarioInfo(
        "sensor_spoof", "Подмена показаний датчика",
        "Несанкционированная запись регистров датчика/ПЛК (Modbus FC 6/16): подмена телеметрии.",
        "Критический", "Сверить показания с резервным датчиком, проверить журнал записи регистров."),
    "unauthorized_control": ScenarioInfo(
        "unauthorized_control", "Несанкционированное управление",
        "Команда STOP/изменение уставки горелки или насоса с неавторизованного узла.",
        "Критический", "Проверить состояние горелки/насоса, перевести контур в безопасный режим."),
    "exfiltration": ScenarioInfo(
        "exfiltration", "Утечка данных из ПЛК",
        "Необычно большой исходящий поток с ПЛК на внешний адрес:443.",
        "Высокий", "Заблокировать исходящее соединение, проверить конфигурацию ПЛК."),
}

ATTACK_TYPES = [k for k in SCENARIOS if k != "normal"]


def _modbus_read_request(rng: random.Random, fc: int = 3) -> bytes:
    return struct.pack("!HHHBBHH", rng.randint(1, 65535), 0, 6, 1, fc,
                       rng.randint(0, 40), rng.randint(2, 10))


def _modbus_read_response(rng: random.Random, fc: int = 3, n: int = 6) -> bytes:
    values = bytes(rng.choice([0, 1, 2, 3, 12, 24, 48, 64, 100, 128]) for _ in range(2 * n))
    return struct.pack("!HHHBBB", rng.randint(1, 65535), 0, 3 + 2 * n, 1, fc, 2 * n) + values


def _modbus_write(rng: random.Random, fc: int = 6, noisy: bool = False) -> bytes:
    if fc in (5, 6):
        body = struct.pack("!HHHBBHH", rng.randint(1, 65535), 0, 6, 1, fc,
                           rng.randint(0, 120), rng.randint(0, 1) if fc == 5 else rng.randint(0, 500))
    else:  # fc 15 / 16
        n = rng.randint(2, 6)
        vals = bytes(rng.randint(0, 255 if noisy else 30) for _ in range(2 * n))
        body = struct.pack("!HHHBBHHB", rng.randint(1, 65535), 0, 7 + 2 * n, 1, fc,
                           rng.randint(0, 100), n, 2 * n) + vals
    if noisy:
        body += bytes(rng.randint(0, 255) for _ in range(rng.randint(2, 8)))
    return body


def _tcp(ts: float, src: str, dst: str, sport: int, dport: int,
         flags: int, payload: bytes = b"", flow_id: int = 0) -> Packet:
    return Packet(ts, src, dst, sport, dport, 6, flags, payload, flow_id)


def _udp(ts: float, src: str, dst: str, sport: int, dport: int,
         payload: bytes, flow_id: int = 0) -> Packet:
    return Packet(ts, src, dst, sport, dport, 17, 0, payload, flow_id)


def _poll_flow(ts: float, src: str, dst: str, sport: int, dport: int,
               fc: int, rng: random.Random, flow_id: int,
               asset: str = "") -> LabeledFlow:
    """Один нормальный запрос/ответ Modbus TCP."""
    delay = rng.uniform(0.015, 0.055)
    req = _modbus_read_request(rng, fc) if dport == PORT_MODBUS or dst == PLC else b""
    resp = _modbus_read_response(rng, fc) if req else b""
    packets = [
        _tcp(ts, src, dst, sport, dport, 0x18, req, flow_id),
        _tcp(ts + delay, dst, src, dport, sport, 0x18, resp, flow_id),
    ]
    return LabeledFlow(packets, 0, "normal", asset, "", flow_id)


def normal_flows(start_ts: float, end_ts: float, rng: random.Random,
                 flow_id_start: int = 0) -> list[LabeledFlow]:
    """Фоновый трафик котельной за интервал [start_ts, end_ts)."""
    flows: list[LabeledFlow] = []
    fid = flow_id_start

    # SCADA периодически читает сводные регистры ПЛК
    t = start_ts + rng.uniform(0.05, 0.6)
    while t < end_ts:
        flows.append(_poll_flow(t, SCADA, PLC, rng.randint(49152, 60000),
                                PORT_MODBUS, 3, rng, fid, "plc"))
        fid += 1
        t += rng.uniform(1.6, 2.4)

    # ПЛК по кругу опрашивает насосы, горелку и датчики
    t = start_ts + rng.uniform(0.1, 0.5)
    idx = 0
    while t < end_ts:
        asset, ip = DEVICES[idx % len(DEVICES)]
        flows.append(_poll_flow(t, PLC, ip, rng.randint(49152, 60000),
                                PORT_MODBUS, 4, rng, fid, asset))
        fid += 1
        idx += 1
        t += rng.uniform(0.55, 0.85)

    # Редкие санкционированные записи уставки с HMI (легитимная активность)
    t = start_ts + rng.uniform(8, 20)
    while t < end_ts:
        sport = rng.randint(49152, 60000)
        req = _modbus_write(rng, 6, noisy=False)
        resp = req[:12]
        flows.append(LabeledFlow([
            _tcp(t, HMI, PLC, sport, PORT_MODBUS, 0x18, req, fid),
            _tcp(t + rng.uniform(0.02, 0.05), PLC, HMI, PORT_MODBUS, sport, 0x18, resp, fid),
        ], 0, "normal", "plc", "", fid))
        fid += 1
        t += rng.uniform(55, 80)

    # Небольшой «шум» нормального режима: ретрансляции и пакетная запись уставок
    t = start_ts + rng.uniform(1.0, 3.0)
    while t < end_ts:
        asset, ip = rng.choice(DEVICES)
        sport = rng.randint(49152, 60000)
        if rng.random() < 0.5:
            # повторный опрос при задержке ответа (3 пакета за короткое время)
            req = _modbus_read_request(rng, 4)
            resp = _modbus_read_response(rng, 4)
            flows.append(LabeledFlow([
                _tcp(t, PLC, ip, sport, PORT_MODBUS, 0x18, req, fid),
                _tcp(t + 0.008, PLC, ip, sport, PORT_MODBUS, 0x18, req, fid),
                _tcp(t + 0.025, ip, PLC, PORT_MODBUS, sport, 0x18, resp, fid),
            ], 0, "normal", asset, "", fid))
        else:
            req = _modbus_write(rng, 16, noisy=False)
            resp = req[:12]
            flows.append(LabeledFlow([
                _tcp(t, HMI, PLC, sport, PORT_MODBUS, 0x18, req, fid),
                _tcp(t + rng.uniform(0.02, 0.06), PLC, HMI, PORT_MODBUS, sport, 0x18, resp, fid),
            ], 0, "normal", "plc", "", fid))
        fid += 1
        t += rng.uniform(12, 25)

    return flows


def attack_flows(scenario: str, start_ts: float, rng: random.Random,
                 flow_id_start: int = 0, intensity: int = 1) -> list[LabeledFlow]:
    """Генерирует всплеск атак заданного типа."""
    if scenario not in ATTACK_TYPES:
        raise ValueError(f"Неизвестный сценарий атаки: {scenario}")
    info = SCENARIOS[scenario]
    flows: list[LabeledFlow] = []
    fid = flow_id_start
    t = start_ts

    if scenario == "scan":
        for i in range(8 * intensity):
            dport = rng.choice([22, 80, 443, 502, 3389, 8080, 502, 502])
            dst = rng.choice([PLC, DEVICES[0][1], DEVICES[2][1], GATEWAY])
            flows.append(LabeledFlow([
                _tcp(t, ROGUE, dst, rng.randint(40000, 65000), dport, 0x02, b"", fid)
            ], 1, scenario, "plc" if dst == PLC else "network",
               info.recommendation, fid))
            fid += 1
            # часть сканирования идёт «медленно», маскируясь под фоновые запросы
            t += rng.uniform(0.4, 1.2) if rng.random() < 0.25 else rng.uniform(0.01, 0.05)

    elif scenario == "dos_flood":
        # Один долгий высокочастотный поток + серия коротких SYN
        sport = rng.randint(49152, 60000)
        pkts = []
        low_rate = rng.random() < 0.2
        n = rng.randint(14, 24) * intensity if low_rate else rng.randint(35, 55) * intensity
        req = _modbus_write(rng, 3)
        step = rng.uniform(0.025, 0.04) if low_rate else rng.uniform(0.002, 0.004)
        for i in range(n):
            pkts.append(_tcp(t + i * step, ROGUE, PLC,
                             sport, PORT_MODBUS, 0x18 if i % 3 else 0x02, req, fid))
        flows.append(LabeledFlow(pkts, 1, scenario, "plc", info.recommendation, fid))
        fid += 1
        t += 0.1
        for _ in range(4 * intensity):
            flows.append(LabeledFlow([
                _tcp(t, ROGUE, PLC, rng.randint(40000, 65000), PORT_MODBUS, 0x02, b"", fid)
            ], 1, scenario, "plc", info.recommendation, fid))
            fid += 1
            t += rng.uniform(0.01, 0.03)

    elif scenario == "sensor_spoof":
        for _ in range(6 * intensity):
            asset, ip = rng.choice([DEVICES[3], DEVICES[4], DEVICES[5]])
            sport = rng.randint(49152, 60000)
            stealth = rng.random() < 0.3  # запись с «доверенного» HMI, маскировка под уставку
            indistinguishable = rng.random() < 0.18  # на уровне flow-признаков неотличима от уставки
            src = HMI if (stealth or indistinguishable) else ROGUE
            fc = 16 if indistinguishable else (6 if stealth else rng.choice([6, 16, 16]))
            req = _modbus_write(rng, fc, noisy=not (stealth or indistinguishable))
            resp = _modbus_write(rng, fc, noisy=False)[:12]
            target = PLC if indistinguishable else (ip if stealth or rng.random() < 0.5 else PLC)
            flows.append(LabeledFlow([
                _tcp(t, src, target, sport, PORT_MODBUS, 0x18, req, fid),
                _tcp(t + rng.uniform(0.01, 0.04),
                     target, src, PORT_MODBUS, sport, 0x18, resp, fid),
            ], 1, scenario, asset, info.recommendation, fid))
            fid += 1
            t += rng.uniform(0.15, 0.45)

    elif scenario == "unauthorized_control":
        for _ in range(5 * intensity):
            asset, ip = rng.choice([DEVICES[0], DEVICES[1], DEVICES[2], DEVICES[2]])
            sport = rng.randint(49152, 60000)
            fc = rng.choice([5, 6, 16])
            req = _modbus_write(rng, fc, noisy=False)
            resp = req[:12]
            flows.append(LabeledFlow([
                _tcp(t, ROGUE, ip, sport, PORT_MODBUS, 0x18, req, fid),
                _tcp(t + rng.uniform(0.015, 0.05), ip, ROGUE,
                     PORT_MODBUS, sport, 0x18, resp, fid),
            ], 1, scenario, asset, info.recommendation, fid))
            fid += 1
            t += rng.uniform(0.2, 0.6)

    elif scenario == "exfiltration":
        for _ in range(3 * intensity):
            sport = rng.randint(49152, 60000)
            dport = rng.choice([443, 8080])
            pkts = []
            for i in range(rng.randint(6, 12)):
                payload = bytes(rng.randint(0, 255) for _ in range(rng.randint(250, 700)))
                pkts.append(_tcp(t + i * rng.uniform(0.15, 0.45), PLC, EXTERNAL,
                                 sport, dport, 0x18, payload, fid))
            flows.append(LabeledFlow(pkts, 1, scenario, "plc", info.recommendation, fid))
            fid += 1
            t += rng.uniform(0.5, 1.5)

    return flows


def generate_dataset(seed: int = 42, duration: float = 600.0,
                     intensity: int = 1) -> list[LabeledFlow]:
    """Формирует учебный датасет: ~10 мин фона + 3 кампании, в каждой — все 5 атак.

    Повтор всех типов атак в каждой кампании нужен, чтобы при разбиении по времени
    в тестовой выборке присутствовали все классы (как требует US-2.1 диплома).
    """
    rng = random.Random(seed)
    base = 1_700_000_000.0
    flows = normal_flows(base, base + duration, rng, 1)
    next_id = len(flows) + 1

    for campaign_start in (0.05, 0.42, 0.78):
        order = ATTACK_TYPES.copy()
        rng.shuffle(order)
        for i, scenario in enumerate(order):
            offset = (campaign_start + 0.14 * (i + 0.5) / len(order)) * duration
            waves = attack_flows(scenario, base + offset, rng, next_id, intensity)
            flows.extend(waves)
            next_id += len(waves)

    flows.sort(key=lambda f: min(p.ts for p in f.packets))
    return flows


def all_packets(flows: list[LabeledFlow]) -> list[Packet]:
    return [p for f in flows for p in f.packets]
