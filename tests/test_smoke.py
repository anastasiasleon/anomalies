"""Быстрая проверка всего конвейера: генерация -> PCAP -> признаки -> модели."""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import labeled_flows_to_dataframe, pcap_to_dataframe
from src.generator import all_packets, generate_dataset
from src.maintenance import simulate_impact
from src.models import MODEL_KEYS, predict_flows, train_model
from src.pcap import read_pcap, write_pcap


def main() -> None:
    flows = generate_dataset(seed=42, duration=600.0, intensity=1)
    df = labeled_flows_to_dataframe(flows)
    print(f"flows={len(df)} normal={(df.label == 0).sum()} attack={(df.label == 1).sum()}")
    print(df.groupby("attack_type").size().to_string())

    with tempfile.TemporaryDirectory() as tmp:
        pcap = os.path.join(tmp, "test.pcap")
        n = write_pcap(pcap, all_packets(flows))
        parsed = list(read_pcap(pcap))
        assert n == len(parsed), (n, len(parsed))
        df_pcap = pcap_to_dataframe(pcap)
        print(f"pcap packets={len(parsed)} parsed flows={len(df_pcap)}")

    for key in MODEL_KEYS:
        res = train_model(df, key, contamination=0.04)
        print(f"\n{key}: { {k: round(v, 3) for k, v in res.metrics.items()} }")
        print("  per-class:", {k: round(v, 2) for k, v in res.per_class_detection.items()})
        print("  top-3:", list(res.feature_importance["feature"].head(3)))
        preds = predict_flows(res, df.iloc[-30:])
        assert len(preds) == 30
        from src.models import explain_flow
        assert len(explain_flow(res, preds.iloc[-1])) <= 5

    for sc in ["sensor_spoof", "unauthorized_control", "dos_flood", "scan", "normal"]:
        m = simulate_impact(sc)
        print(f"impact {sc}: true={m['true_risk']} observed={m['observed_risk']} verdict={m['verdict']}")


if __name__ == "__main__":
    main()
