"""BoilerNetGuard — учебный прототип обнаружения сетевых аномалий в АСУ ТП котельной.

Запуск:  streamlit run app.py
"""

from __future__ import annotations

import io
import os
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.features import FEATURE_COLUMNS, RU_FEATURE_NAMES, labeled_flows_to_dataframe, pcap_to_dataframe
from src.generator import (
    ATTACK_TYPES,
    SCENARIOS,
    all_packets,
    attack_flows,
    generate_dataset,
    normal_flows,
)
from src.models import MODEL_KEYS, MODEL_TITLES, explain_flow, predict_flows, train_model
from src.pcap import pcap_bytes

st.set_page_config(
    page_title="BoilerNetGuard — обнаружение сетевых аномалий котельной",
    page_icon="🛡️",
    layout="wide",
)

ATK_COLORS = {
    "scan": "#f59e0b",
    "dos_flood": "#ef4444",
    "sensor_spoof": "#a855f7",
    "unauthorized_control": "#ec4899",
    "exfiltration": "#06b6d4",
}

ROLE_LABELS = {
    0: "ПЛК", 1: "HMI", 2: "SCADA", 3: "Насос", 4: "Горелка",
    5: "Датчик", 6: "Шлюз", 7: "Неизвестный хост", 8: "Внешний адрес",
}


# --- кэширование датасета и моделей -----------------------------------------

@st.cache_resource(show_spinner="Генерируем трафик и обучаем модели…")
def get_bundle(seed: int, duration: float, intensity: int, contamination: float):
    flows = generate_dataset(seed=seed, duration=duration, intensity=intensity)
    df = labeled_flows_to_dataframe(flows)
    results = {
        key: train_model(df, key, contamination=contamination)
        for key in MODEL_KEYS
    }
    preds = {key: predict_flows(res, df) for key, res in results.items()}
    return flows, df, results, preds


def _fmt_time(ts: float, t0: float) -> str:
    return f"{(ts - t0) / 60:05.2f} мин"


def _alerts_table(df_pred: pd.DataFrame, max_rows: int = 20) -> pd.DataFrame:
    t0 = df_pred["ts"].min()
    alerts = df_pred[df_pred["anomaly"] == 1].sort_values("anomaly_score", ascending=False)
    cols = ["ts", "src_ip", "dst_ip", "dst_port", "modbus_fc", "attack_type",
            "predicted_class", "anomaly_score", "asset", "recommendation"]
    out = alerts[cols].head(max_rows).copy()
    out["ts"] = out["ts"].map(lambda x: _fmt_time(x, t0))
    out.columns = ["Время", "Источник", "Получатель", "Порт", "FC Modbus",
                   "Тип (истина)", "Класс модели", "Оценка", "Узел", "Рекомендация"]
    return out


def _plot_timeline(df_pred: pd.DataFrame, model_title: str, t0: float | None = None):
    fig, ax = plt.subplots(figsize=(13, 3.6), dpi=110)
    t0 = df_pred["ts"].min() if t0 is None else t0
    x = (df_pred["ts"] - t0) / 60.0
    y = np.clip(df_pred["anomaly_score"], 0, 1.02)

    normal = df_pred["label"] == 0
    ax.scatter(x[normal], y[normal], s=7, alpha=0.22, color="#94a3b8", label="Норма")
    for atk in ATTACK_TYPES:
        m = df_pred["attack_type"] == atk
        if m.any():
            ax.scatter(x[m], y[m], s=22, alpha=0.9, color=ATK_COLORS[atk], label=SCENARIOS[atk].name)
    ax.axhline(0.5, color="#dc2626", linestyle="--", linewidth=1, label="условный порог 0.5")
    ax.set_xlabel("Время от начала записи, мин")
    ax.set_ylabel("Оценка аномальности")
    ax.set_title(f"Оценка аномальности потоков во времени — {model_title}")
    ax.set_ylim(-0.03, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, ncol=2, framealpha=0.9)
    fig.tight_layout()
    return fig


def _plot_confusion(cm: np.ndarray):
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=110)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, color="white" if cm[i, j] > cm.max() / 2 else "#0f172a")
    ax.set_xticks([0, 1], ["Норма", "Атака"])
    ax.set_yticks([0, 1], ["Норма", "Атака"])
    ax.set_xlabel("Предсказание модели")
    ax.set_ylabel("Истина")
    ax.set_title("Матрица ошибок (тест)")
    fig.tight_layout()
    return fig


def _plot_feature_importance(imp: pd.DataFrame, title: str):
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=110)
    ax.barh([RU_FEATURE_NAMES.get(f, f) for f in top["feature"]], top["importance"],
            color="#2563eb")
    ax.set_xlabel("Относительный вклад")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_detection_by_type(per_class: dict[str, float]):
    fig, ax = plt.subplots(figsize=(7, 3.3), dpi=110)
    names = [SCENARIOS[k].name for k in ATTACK_TYPES]
    vals = [per_class.get(k, float("nan")) * 100 for k in ATTACK_TYPES]
    bars = ax.bar(names, vals, color=[ATK_COLORS[k] for k in ATTACK_TYPES])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Доля обнаруженных атак, %")
    ax.set_title("Полнота обнаружения по типам атак (тестовая выборка)")
    ax.grid(axis="y", alpha=0.25)
    for bar, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.0f}%",
                    ha="center", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    return fig


# --- сайдбар -----------------------------------------------------------------

st.sidebar.title("🛡️ BoilerNetGuard")
st.sidebar.caption("Обнаружение сетевых аномалий в контуре АСУ ТП котельной")
st.sidebar.divider()

st.sidebar.subheader("Настройки эксперимента")
model_key = st.sidebar.selectbox(
    "Модель обнаружения", MODEL_KEYS, format_func=lambda k: MODEL_TITLES[k], index=1
)
contamination = st.sidebar.slider(
    "Isolation Forest: доля аномалий (contamination)",
    0.01, 0.20, 0.04, 0.01,
    help="Чем выше значение, тем больше потоков помечается аномалиями (больше полнота, ниже точность).",
)
seed = st.sidebar.number_input("Seed (воспроизводимость)", 1, 9999, 42)
duration = st.sidebar.slider("Длительность записи, с", 300, 1200, 600, 60)
intensity = st.sidebar.slider("Интенсивность атак", 1, 3, 1)

flows, df, results, preds = get_bundle(seed, duration, intensity, contamination)
res = results[model_key]
df_pred = preds[model_key]
t0 = df_pred["ts"].min()

tabs = st.tabs([
    "📊 Обзор и алерты",
    "🎮 Живой поток",
    "🧠 Модели и метрики",
    "📦 PCAP / Wireshark",
])


# --- 1. Обзор ----------------------------------------------------------------

with tabs[0]:
    st.header("Обзор обнаружения аномалий")
    st.caption("Синтетический трафик котельной: SCADA → ПЛК → насосы, горелка, датчики (Modbus TCP, порт 502).")

    a, b, c, d = st.columns(4)
    a.metric("Всего потоков", len(df_pred))
    b.metric("Аномалий по модели", int(df_pred["anomaly"].sum()))
    c.metric("Атак в разметке", int((df_pred["label"] == 1).sum()))
    d.metric(f"F1 ({MODEL_TITLES[model_key].split(' (')[0]})", f"{res.metrics['f1']:.3f}")

    st.pyplot(_plot_timeline(df_pred, res.title), width="stretch")

    col1, col2 = st.columns([1.35, 1])
    with col1:
        st.subheader("Последние алерты (по оценке аномальности)")
        st.dataframe(_alerts_table(df_pred), width="stretch", hide_index=True)
    with col2:
        st.subheader("Полнота по типам атак")
        st.pyplot(_plot_detection_by_type(res.per_class_detection), width="stretch")
        st.info(
            "Изменение порога/модели в сайдбаре мгновенно обновляет все графики. "
            "Для разбора конкретного потока перейдите на вкладку «Живой поток»."
        )


# --- 2. Живой поток ----------------------------------------------------------

with tabs[1]:
    st.header("Живой поток: внедряем атаки и смотрим реакцию модели")
    st.caption(
        "Каждая кнопка добавляет новые пакеты в буфер. Модель пересчитывает оценку по всем потокам. "
        "Здесь хорошо видно, какие атаки модель ловит, а какие проходят незамеченными."
    )

    if "live_rng_state" not in st.session_state:
        st.session_state.live_rng_state = 777
        st.session_state.live_flows = []
        st.session_state.live_clock = 0.0
        st.session_state.live_fid = 100000

    def _append_live(scenario: str):
        import random
        rng = random.Random(st.session_state.live_rng_state)
        st.session_state.live_rng_state += 1
        fid = st.session_state.live_fid
        t = st.session_state.live_clock
        if scenario == "normal":
            new = normal_flows(t, t + 6.0, rng, fid)
            st.session_state.live_clock += 6.0
        else:
            new = attack_flows(scenario, t, rng, fid, intensity=1)
            st.session_state.live_clock += 2.0
        st.session_state.live_fid += len(new) + 10
        st.session_state.live_flows.extend(new)

    btn_cols = st.columns(6)
    with btn_cols[0]:
        if st.button("▶ Фон (6 с)", width="stretch"):
            _append_live("normal")
    for col, atk in zip(btn_cols[1:], ATTACK_TYPES):
        with col:
            if st.button(SCENARIOS[atk].name.split(" /")[0], width="stretch"):
                _append_live(atk)
    if st.button("🧹 Сбросить буфер"):
        st.session_state.live_flows = []
        st.session_state.live_clock = 0.0
        st.session_state.live_fid = 100000
        st.rerun()

    if st.session_state.live_flows:
        live_df = labeled_flows_to_dataframe(st.session_state.live_flows)
        live_pred = predict_flows(res, live_df)
        lt0 = live_pred["ts"].min()

        k1, k2, k3 = st.columns(3)
        k1.metric("Потоков в буфере", len(live_pred))
        k2.metric("Обнаружено аномалий", int(live_pred["anomaly"].sum()))
        k3.metric("Реально атак", int((live_pred["label"] == 1).sum()))
        st.pyplot(_plot_timeline(live_pred, res.title, t0=lt0), width="stretch")

        st.subheader("Журнал событий")
        view = live_pred[["ts", "src_ip", "dst_ip", "dst_port", "modbus_fc",
                          "attack_type", "anomaly", "anomaly_score", "predicted_class",
                          "asset", "recommendation"]].copy()
        view["ts"] = view["ts"].map(lambda x: f"{x - lt0:06.2f} с")
        view["anomaly"] = view["anomaly"].map(lambda x: "🚨 АНОМАЛИЯ" if x else "✅ норма")
        view.columns = ["Время", "Источник", "Получатель", "Порт", "FC", "Тип (истина)",
                        "Решение", "Оценка", "Класс", "Узел", "Рекомендация"]
        st.dataframe(view.sort_values("Время"), width="stretch", hide_index=True, height=320)

        st.subheader("Почему модель так решила? (разбор одного потока)")
        idx = st.selectbox(
            "Выберите поток",
            options=list(range(len(live_pred))),
            format_func=lambda i: (
                f"#{i}  {live_pred.iloc[i]['src_ip']}→{live_pred.iloc[i]['dst_ip']}  "
                f"порт {int(live_pred.iloc[i]['dst_port'])}  "
                f"[{live_pred.iloc[i]['attack_type']}]  "
                f"оценка {live_pred.iloc[i]['anomaly_score']:.2f}"
            ),
        )
        row = live_pred.iloc[idx]
        st.markdown(
            f"**Решение:** {'🚨 АНОМАЛИЯ' if row['anomaly'] else '✅ Норма'}  |  "
            f"**Оценка:** {row['anomaly_score']:.3f}  |  "
            f"**Узел:** {row['asset'] or '—'}  |  "
            f"**Рекомендация:** {row['recommendation'] or '—'}"
        )
        expl = explain_flow(res, row)
        st.dataframe(
            expl[["name", "value", "normal_mean", "z", "share_pct"]].rename(columns={
                "name": "Признак", "value": "Значение", "normal_mean": "Норма (среднее)",
                "z": "Отклонение, σ", "share_pct": "Вклад, %",
            }),
            width="stretch", hide_index=True,
        )
        st.caption("Вклад признаков — приближённая интерпретация (отклонение от нормы × важность модели); "
                   "полный SHAP заявлен в US-2.4 диплома как следующий шаг.")
    else:
        st.info("Нажмите «▶ Фон», затем любую кнопку атаки — и посмотрите, что поймает модель.")

    st.divider()
    st.subheader("Ручной конструктор потока")
    st.caption("Покрутите параметры вручную и посмотрите, при каком сочетании модель выдаёт аномалию.")

    base = df[df["label"] == 0][FEATURE_COLUMNS].mean().to_dict()
    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        port = st.selectbox("Порт назначения", [502, 443, 8080, 22, 3389], index=0)
        fc = st.selectbox("Код функции Modbus (0 = не Modbus)", [0, 3, 4, 5, 6, 16], index=1)
        src_role = st.selectbox("Роль источника", list(ROLE_LABELS.keys()),
                                format_func=lambda x: ROLE_LABELS[x], index=1)
    with mc2:
        rate = st.slider("Пакетов/с", 5.0, 350.0, float(base["flow_packets_per_s"]), 1.0)
        entropy = st.slider("Энтропия нагрузки", 0.0, 8.0, float(base["payload_entropy"]), 0.1)
        duration_s = st.slider("Длительность, с", 0.001, 5.0, float(base["flow_duration"]), 0.005)
    with mc3:
        fwd_pkts = st.slider("Пакетов напрямую", 1, 120, 1)
        bwd_bytes = st.slider("Байт обратно", 0, 4000, int(base["bwd_bytes"]), 10)
        syn = st.slider("Флагов SYN", 0, 20, 0)

    overrides = {
        "dst_port": port, "modbus_fc": fc, "src_role": src_role,
        "flow_packets_per_s": rate, "payload_entropy": entropy,
        "flow_duration": duration_s, "fwd_packets": fwd_pkts,
        "bwd_bytes": bwd_bytes, "syn_flags": syn,
    }
    manual_row = pd.DataFrame([{**base, **overrides, "ts": 0.0, "label": -1,
                                "attack_type": "manual", "asset": "—", "recommendation": ""}])
    manual_pred = predict_flows(res, manual_row).iloc[0]
    verdict = "🚨 АНОМАЛИЯ" if manual_pred["anomaly"] else "✅ Норма"
    st.markdown(f"### Решение: {verdict}  (оценка {manual_pred['anomaly_score']:.3f})")
    st.dataframe(
        explain_flow(res, manual_pred)[["name", "value", "normal_mean", "share_pct"]].rename(columns={
            "name": "Признак", "value": "Значение", "normal_mean": "Норма (среднее)", "share_pct": "Вклад, %",
        }),
        width="stretch", hide_index=True,
    )


# --- 3. Модели ---------------------------------------------------------------

with tabs[2]:
    st.header("Сравнение моделей и метрики")
    st.caption(
        "Разделение train/test строго по времени (первые 75% — обучение, последние 25% — тест), "
        f"fixed seed = {seed}. Это соответствует пользовательской истории US-2.1 диплома."
    )

    rows = []
    for key in MODEL_KEYS:
        m = results[key].metrics
        rows.append({
            "Модель": MODEL_TITLES[key],
            "Accuracy": m["accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "ROC-AUC": m["roc_auc"],
        })
    metrics_df = pd.DataFrame(rows)
    st.dataframe(
        metrics_df.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}),
        width="stretch", hide_index=True,
    )

    c1, c2 = st.columns([0.9, 1.35])
    with c1:
        st.pyplot(_plot_confusion(res.confusion), width="stretch")
        tn, fp, fn, tp = res.confusion.ravel()
        st.markdown(
            f"**TN** (норма → норма): {tn}  ·  **FP** (ложная тревога): {fp}  \n"
            f"**FN** (пропущенная атака): {fn}  ·  **TP** (атака обнаружена): {tp}"
        )
        for note in res.notes:
            st.caption("• " + note)
    with c2:
        st.pyplot(_plot_feature_importance(res.feature_importance, f"Важность признаков — {res.title}"),
                  width="stretch")

    st.subheader("Полнота обнаружения по каждому типу атаки")
    st.pyplot(_plot_detection_by_type(res.per_class_detection), width="stretch")

    st.subheader("Воспроизводимость")
    st.code(
        f"python data/make_demo_data.py\n"
        f"python tests/test_smoke.py\n"
        f"streamlit run app.py\n\n"
        f"seed={seed}, duration={duration}, intensity={intensity}, "
        f"contamination={contamination}, train={len(res.train_df)}, test={len(res.test_df)}",
        language="bash",
    )


# --- 4. PCAP / Wireshark -----------------------------------------------------

with tabs[3]:
    st.header("PCAP и признаки потоков (аналог CICFlowMeter)")
    st.markdown(
        "Генератор создаёт **настоящие пакеты** (Ethernet + IPv4 + TCP/UDP + Modbus TCP), "
        "а модуль `src/features.py` группирует их в двунаправленные потоки и считает "
        "объёмные, временные признаки, флаги TCP, энтропию нагрузки, роль узла и код функции Modbus. "
        "Тот же конвейер используется при загрузке вашего собственного `.pcap`."
    )

    pcap_data = pcap_bytes(all_packets(flows))
    csv_data = df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("⬇ Скачать демонстрационный .pcap (открыть в Wireshark)",
                           pcap_data, "boiler_traffic.pcap", "application/vnd.tcpdump.pcap",
                           width="stretch")
    with d2:
        st.download_button("⬇ Скачать размеченный .csv потоков",
                           csv_data, "boiler_traffic.csv", "text/csv",
                           width="stretch")

    st.caption(
        "В Wireshark полезно посмотреть: `tcp.port == 502` (опросы Modbus), "
        "`ip.addr == 192.168.10.99` (неавторизованный хост), "
        "Statistic → Conversations → TCP (длительность, байты, пакеты)."
    )

    st.divider()
    st.subheader("Загрузить свой PCAP или CSV потоков")
    uploaded = st.file_uploader("Файл .pcap или .csv", type=["pcap", "cap", "csv"])
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                up_df = pd.read_csv(io.BytesIO(uploaded.getvalue()), encoding="utf-8-sig")
                missing = [c for c in FEATURE_COLUMNS if c not in up_df.columns]
                if missing:
                    st.error(f"В CSV не хватает колонок признаков: {missing[:8]}")
                    up_df = None
                else:
                    up_df["ts"] = up_df.get("ts", np.arange(len(up_df)))
                    up_df["src_ip"] = up_df.get("src_ip", "—")
                    up_df["dst_ip"] = up_df.get("dst_ip", "—")
                    up_df["label"] = -1
                    up_df["attack_type"] = "unlabeled"
            else:
                with tempfile.NamedTemporaryFile(suffix=".pcap", delete=False) as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name
                try:
                    up_df = pcap_to_dataframe(tmp_path)
                finally:
                    os.unlink(tmp_path)

            if up_df is not None:
                up_pred = predict_flows(res, up_df)
                st.success(f"Разобрано потоков: {len(up_pred)}, аномалий: {int(up_pred['anomaly'].sum())}")
                st.dataframe(
                    up_pred[["ts", "src_ip", "dst_ip", "dst_port", "modbus_fc",
                             "anomaly", "anomaly_score", "predicted_class"]].head(100),
                    width="stretch", hide_index=True,
                )
                st.download_button("⬇ Скачать результаты анализа",
                                   up_pred.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                                   "pcap_analysis.csv", "text/csv")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Не удалось разобрать файл: {exc}")

    with st.expander("Пример первых пакетов сгенерированного PCAP"):
        preview = pd.DataFrame([{
            "Время, с": round(p.ts - t0, 4),
            "Откуда": p.src_ip,
            "Куда": p.dst_ip,
            "Порт": p.dst_port,
            "Протокол": "TCP" if p.proto == 6 else "UDP",
            "Флаги": f"{p.flags:#04x}",
            "Байт нагрузки": len(p.payload),
        } for p in sorted(all_packets(flows), key=lambda x: x.ts)[:12]])
        st.dataframe(preview, width="stretch", hide_index=True)


