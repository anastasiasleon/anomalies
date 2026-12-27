"""CLI: сгенерировать демонстрационные CSV и PCAP для Wireshark.

Запуск: python data/make_demo_data.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import labeled_flows_to_dataframe
from src.generator import all_packets, generate_dataset
from src.pcap import write_pcap

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    flows = generate_dataset(seed=42, duration=600.0)
    df = labeled_flows_to_dataframe(flows)
    csv_path = os.path.join(HERE, "demo_traffic.csv")
    pcap_path = os.path.join(HERE, "demo_traffic.pcap")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    n = write_pcap(pcap_path, all_packets(flows))
    print(f"Потоков: {len(df)} (норма: {(df.label == 0).sum()}, атаки: {(df.label == 1).sum()})")
    print(f"Пакетов в PCAP: {n}")
    print(f"CSV: {csv_path}")
    print(f"PCAP: {pcap_path}  -> открыть в Wireshark")


if __name__ == "__main__":
    main()
