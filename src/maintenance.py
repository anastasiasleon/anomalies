"""Мост между сетевой безопасностью и темой диплома.

Показывает, как атака на контур АСУ ТП искажает телеметрию, на которой
работает модель прогнозирования отказов оборудования котельной
(насосы, горелки, датчики). Все значения учебные/демонстрационные.
"""

from __future__ import annotations

import math

BASELINE_TELEMETRY = {
    "pump-1": {"vibration_rms": 2.1, "bearing_temp": 54.0, "motor_current": 18.5},
    "pump-2": {"vibration_rms": 2.4, "bearing_temp": 56.0, "motor_current": 19.2},
    "burner-1": {"flame_ionization": 42.0, "fuel_pressure": 1.8, "flue_temp": 145.0},
    "sensor-temp-1": {"reading": 78.0, "redundant_reading": 78.5},
    "sensor-press-1": {"reading": 2.4, "redundant_reading": 2.41},
    "sensor-flow-1": {"reading": 36.0, "redundant_reading": 36.2},
}

UNITS = {
    "vibration_rms": "мм/с",
    "bearing_temp": "°C",
    "motor_current": "А",
    "flame_ionization": "мкА",
    "fuel_pressure": "бар",
    "flue_temp": "°C",
    "reading": "ед.",
    "redundant_reading": "ед.",
}

RU_PARAMS = {
    "vibration_rms": "Вибрация (RMS)",
    "bearing_temp": "Температура подшипника",
    "motor_current": "Ток двигателя",
    "flame_ionization": "Ионный ток пламени",
    "fuel_pressure": "Давление топлива",
    "flue_temp": "Температура уходящих газов",
    "reading": "Показание датчика",
    "redundant_reading": "Резервный датчик",
}


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))


def failure_risk(asset: str, telemetry: dict[str, float]) -> float:
    """Учебная логистическая модель риска отказа по телеметрии оборудования."""
    if asset.startswith("pump"):
        z = (-8.0
             + 1.35 * (telemetry.get("vibration_rms", 2.1) - 2.0)
             + 0.11 * (telemetry.get("bearing_temp", 54.0) - 50.0)
             + 0.20 * (telemetry.get("motor_current", 18.5) - 18.0))
    elif asset.startswith("burner"):
        z = (-6.0
             - 0.22 * (telemetry.get("flame_ionization", 42.0) - 40.0)
             + 2.5 * abs(telemetry.get("fuel_pressure", 1.8) - 1.8)
             + 0.035 * (telemetry.get("flue_temp", 145.0) - 140.0))
    else:  # sensor
        drift = abs(telemetry.get("reading", 78.0) - telemetry.get("redundant_reading", 78.5))
        z = -7.0 + 2.2 * drift
    return round(_sigmoid(z), 3)


def simulate_impact(scenario: str) -> dict:
    """Возвращает сравнение «истинного» и «наблюдаемого» риска отказа при атаке."""
    if scenario == "sensor_spoof":
        asset = "pump-1"
        true_t = {**BASELINE_TELEMETRY[asset],
                  "vibration_rms": 6.1, "bearing_temp": 79.0, "motor_current": 22.8}
        observed_t = BASELINE_TELEMETRY[asset].copy()  # подменённые «нормальные» значения
        return _pack(
            scenario, asset, true_t, observed_t,
            verdict="Скрытая деградация: прогноз отказов не видит развивающийся отказ",
            explanation=(
                "Атакующий записывает в регистры ПЛК подменённые показания вибрации и "
                "температуры подшипника насоса. Модель прогнозирования отказов получает "
                "нормальные значения и не выдаёт предупреждение, хотя реально подшипник "
                "перегревается и вибрация превысила порог."
            ),
            recommendation=(
                "Сверить каналы с резервным датчиком/ручным замером, заблокировать запись "
                "Modbus FC 6/16 с узла 192.168.10.99, только после этого доверять прогнозу."
            ),
        )

    if scenario == "unauthorized_control":
        asset = "burner-1"
        true_t = BASELINE_TELEMETRY[asset].copy()  # горелка физически исправна
        observed_t = {**true_t, "flame_ionization": 0.0, "fuel_pressure": 0.2, "flue_temp": 62.0}
        return _pack(
            scenario, asset, true_t, observed_t,
            verdict="Ложный прогноз отказа исправной горелки",
            explanation=(
                "Несанкционированная команда STOP с неавторизованного узла погасила горелку. "
                "В телеметрии ионный ток пламени упал до нуля, и дипломная модель трактует "
                "это как неисправность горелки, а не как кибератаку."
            ),
            recommendation=(
                "Проверить журнал команд управления и источник записи, восстановить режим "
                "горения, разделить аварийные и кибер-события в журнале алертов."
            ),
        )

    if scenario == "dos_flood":
        asset = "sensor-temp-1"
        true_t = BASELINE_TELEMETRY[asset].copy()
        observed_t = {**true_t, "reading": 96.0, "redundant_reading": 78.5}
        return _pack(
            scenario, asset, true_t, observed_t,
            verdict="Потеря достоверности телеметрии (пропуски опросов)",
            explanation=(
                "Флуд на порт 502 ПЛК вызывает таймауты опросов. В временном ряду появляются "
                "пропуски и «залипшие» значения; модель прогноза отказов деградирует или "
                "выдаёт сработку на ложный скачок после восстановления связи."
            ),
            recommendation=(
                "Валидировать пропуски перед подачей в ML-модель (US-1.2), ограничить "
                "частоту запросов к ПЛК и фиксировать факт DoS в журнале."
            ),
        )

    if scenario in ("scan", "exfiltration"):
        asset = "plc"
        true_t = {"reading": 78.0, "redundant_reading": 78.5}
        observed_t = true_t.copy()
        return _pack(
            scenario, asset, true_t, observed_t,
            verdict="Подготовка / разведка: прямого искажения телеметрии пока нет",
            explanation=(
                "Сканирование или несанкционированная передача данных сами по себе не "
                "меняют показания датчиков, но предшествуют подмене регистров или "
                "вмешательству в управление. Это ранний сигнал для дежурного инженера."
            ),
            recommendation=(
                "Проверить ACL межсетевого экрана между IT- и OT-сетью, отключить "
                "неиспользуемые порты и вести журнал подключений к ПЛК."
            ),
        )

    # normal
    asset = "pump-1"
    true_t = BASELINE_TELEMETRY[asset].copy()
    return _pack(
        "normal", asset, true_t, true_t.copy(),
        verdict="Фоновый режим: телеметрия достоверна",
        explanation="Сетевых аномалий не обнаружено, прогноз отказов работает на корректных данных.",
        recommendation="Действий не требуется.",
    )


def _pack(scenario, asset, true_t, observed_t, verdict, explanation, recommendation) -> dict:
    real_risk = failure_risk(asset, true_t)
    obs_risk = failure_risk(asset, observed_t)
    params = []
    for key in true_t:
        if key in ("redundant_reading",):
            continue
        params.append({
            "parameter": RU_PARAMS.get(key, key),
            "true": true_t[key],
            "observed": observed_t.get(key, true_t[key]),
            "unit": UNITS.get(key, ""),
            "differs": abs(true_t[key] - observed_t.get(key, true_t[key])) > 1e-6,
        })
    return {
        "scenario": scenario,
        "asset": asset,
        "true_risk": real_risk,
        "observed_risk": obs_risk,
        "gap": round(abs(real_risk - obs_risk), 3),
        "params": params,
        "verdict": verdict,
        "explanation": explanation,
        "recommendation": recommendation,
    }
