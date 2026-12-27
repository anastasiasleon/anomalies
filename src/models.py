"""Обучение и оценка моделей обнаружения сетевых аномалий.

Сравниваются четыре подхода, соответствующие статье и дипломной работе:
  1. Сигнатурно-пороговый baseline;
  2. Isolation Forest (обучение без учителя на эталоне нормального трафика);
  3. Random Forest (ансамбль с учителем);
  4. Градиентный бустинг (лёгкий аналог XGBoost из sklearn).

Разделение train/test строго по времени (без перемешивания), seed фиксирован.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS, RU_FEATURE_NAMES
from .generator import ATTACK_TYPES

MODEL_KEYS = ["isolation_forest", "random_forest", "gradient_boosting", "signature"]

MODEL_TITLES = {
    "isolation_forest": "Isolation Forest (без учителя)",
    "random_forest": "Random Forest (с учителем)",
    "gradient_boosting": "Градиентный бустинг (аналог XGBoost)",
    "signature": "Сигнатурно-пороговый baseline",
}

SEED = 42


@dataclass
class ModelResult:
    key: str
    title: str
    model: object
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    y_pred: np.ndarray
    y_score: np.ndarray
    predicted_class: np.ndarray | None
    metrics: dict[str, float]
    per_class_detection: dict[str, float]
    confusion: np.ndarray
    feature_importance: pd.DataFrame
    normal_stats: dict[str, tuple[float, float]]
    train_frac: float
    contamination: float
    notes: list[str] = field(default_factory=list)


def signature_predict(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Простое пороговое правило: высокая частота или запись с неизвестного узла."""
    high_rate = df["flow_packets_per_s"].to_numpy() > 120.0
    rogue_write = ((df["modbus_fc"].to_numpy() >= 5) & (df["src_role"].to_numpy() == 7))
    syn_flood = df["syn_flags"].to_numpy() > 5
    pred = (high_rate | rogue_write | syn_flood).astype(int)
    score = high_rate.astype(float) + rogue_write.astype(float) + syn_flood.astype(float)
    return pred, score


def _auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _per_class_detection(df: pd.DataFrame, y_pred: np.ndarray) -> dict[str, float]:
    out = {}
    for cls in ATTACK_TYPES:
        mask = (df["attack_type"].to_numpy() == cls)
        out[cls] = float(y_pred[mask].mean()) if mask.any() else float("nan")
    return out


def _normal_stats(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    normal = df[df["label"] == 0] if (df["label"] == 0).any() else df
    return {
        c: (float(normal[c].mean()), float(normal[c].std() + 1e-6))
        for c in FEATURE_COLUMNS
    }


def _importance_from_permutation(estimator, X_test: pd.DataFrame, y_test: np.ndarray,
                                 pred_fn, n_repeats: int = 5) -> pd.DataFrame:
    """Важность признаков через падение F1 при перемешивании значения признака."""
    X = X_test.copy()
    base = f1_score(y_test, pred_fn(estimator, X), zero_division=0)
    rng = np.random.default_rng(SEED)
    vals = []
    for col in FEATURE_COLUMNS:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops.append(max(0.0, base - f1_score(y_test, pred_fn(estimator, Xp), zero_division=0)))
        vals.append(float(np.mean(drops)))
    vals = np.array(vals)
    total = vals.sum()
    if total > 0:
        vals = vals / total
    return pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": vals,
    }).sort_values("importance", ascending=False).reset_index(drop=True)


def train_model(df: pd.DataFrame, key: str, contamination: float = 0.04,
                train_frac: float = 0.75, if_train_on: str = "normal_only") -> ModelResult:
    """Обучает выбранную модель на первых train_frac по времени, оценивает на остатке."""
    if key not in MODEL_KEYS:
        raise ValueError(f"Неизвестная модель: {key}")
    df = df.sort_values("ts").reset_index(drop=True)
    split = max(10, int(len(df) * train_frac))
    train_df, test_df = df.iloc[:split].copy(), df.iloc[split:].copy()
    X_train, X_test = train_df[FEATURE_COLUMNS], test_df[FEATURE_COLUMNS]
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()
    notes: list[str] = []

    if key == "signature":
        y_pred, y_score = signature_predict(test_df)
        model = None
        imp = pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": 0.0})
        predicted_class = None
        notes.append("Простые правила не видят новые типы атак и чувствительны к порогам.")

    elif key == "isolation_forest":
        fit_df = train_df[train_df["label"] == 0] if (if_train_on == "normal_only" and (y_train == 0).any()) else train_df
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(
                n_estimators=200,
                contamination=contamination,
                random_state=SEED,
                n_jobs=-1,
            )),
        ])
        pipe.fit(fit_df[FEATURE_COLUMNS])
        raw = -pipe.decision_function(X_test)  # больше = аномальнее
        y_pred = (raw > 0).astype(int)
        y_score = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20) * 2.0))
        model = pipe
        predicted_class = None
        imp = _importance_from_permutation(
            pipe, X_test, y_test,
            lambda est, X: (-est.decision_function(X) > 0).astype(int),
        )
        notes.append(
            f"Обучена без учителя на {len(fit_df)} потоках эталонного поведения; "
            f"доля аномалий (contamination) = {contamination:.2f}."
        )
        notes.append("Оценка аномальности не является калиброванной вероятностью.")

    elif key == "random_forest":
        model = RandomForestClassifier(
            n_estimators=180,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(X_train, train_df["attack_type"].to_numpy())
        proba = model.predict_proba(X_test)
        classes = list(model.classes_)
        normal_idx = classes.index("normal") if "normal" in classes else 0
        y_score = 1.0 - proba[:, normal_idx]
        predicted_class = model.predict(X_test)
        y_pred = (predicted_class != "normal").astype(int)
        imp = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True)
        notes.append("Обучена на размеченных потоках, предсказывает тип атаки (мультикласс).")

    else:  # gradient_boosting
        model = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.09, max_depth=5, random_state=SEED
        )
        model.fit(X_train, train_df["attack_type"].to_numpy())
        proba = model.predict_proba(X_test)
        classes = list(model.classes_)
        normal_idx = classes.index("normal") if "normal" in classes else 0
        y_score = 1.0 - proba[:, normal_idx]
        predicted_class = model.predict(X_test)
        y_pred = (predicted_class != "normal").astype(int)
        imp = _importance_from_permutation(
            model, X_test, y_test,
            lambda est, X: est.predict(X) != "normal",
        )
        notes.append("Быстрая реализация градиентного бустинга из scikit-learn (аналог XGBoost).")

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _auc(y_test, y_score),
    }
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    if cm.shape != (2, 2):
        cm = np.pad(cm, ((0, 2 - cm.shape[0]), (0, 2 - cm.shape[1])))

    return ModelResult(
        key=key,
        title=MODEL_TITLES[key],
        model=model,
        train_df=train_df,
        test_df=test_df,
        y_pred=y_pred,
        y_score=y_score,
        predicted_class=predicted_class,
        metrics=metrics,
        per_class_detection=_per_class_detection(test_df, y_pred),
        confusion=cm,
        feature_importance=imp,
        normal_stats=_normal_stats(train_df),
        train_frac=train_frac,
        contamination=contamination,
        notes=notes,
    )


def predict_flows(result: ModelResult, df: pd.DataFrame) -> pd.DataFrame:
    """Применяет обученную модель к новым потокам (включая неразмеченный .pcap)."""
    out = df.copy()
    X = out[FEATURE_COLUMNS].fillna(0)
    label_col = "label" if "label" in out.columns else None

    if result.key == "signature":
        pred, score = signature_predict(out)
        cls = np.array(["—"] * len(out))
    elif result.key == "isolation_forest":
        raw = -result.model.decision_function(X)
        pred = (raw > 0).astype(int)
        score = 1.0 / (1.0 + np.exp(-np.clip(raw, -20, 20) * 2.0))
        cls = np.array(["—"] * len(out))
    else:
        proba = result.model.predict_proba(X)
        classes = list(result.model.classes_)
        normal_idx = classes.index("normal") if "normal" in classes else 0
        score = 1.0 - proba[:, normal_idx]
        cls = result.model.predict(X)
        pred = (cls != "normal").astype(int)

    out["anomaly"] = pred
    out["anomaly_score"] = np.round(score, 4)
    out["predicted_class"] = cls
    if label_col and (out[label_col] >= 0).any():
        out["match"] = np.where(out[label_col] < 0, "—",
                                np.where(out[label_col] == pred, "верно", "ошибка"))
    else:
        out["match"] = "—"
    return out


def explain_flow(result: ModelResult, row: pd.Series, top_n: int = 5) -> pd.DataFrame:
    """Приближённый локальный вклад признаков: отклонение от нормы × важность модели.

    Это прозрачная замена SHAP для учебного прототипа (полный SHAP — следующий шаг,
    см. пользовательскую историю US-2.4 диплома).
    """
    imp = dict(zip(result.feature_importance["feature"],
                   result.feature_importance["importance"]))
    total_imp = sum(imp.values()) or 1.0
    rows = []
    for feat in FEATURE_COLUMNS:
        mean, std = result.normal_stats.get(feat, (0.0, 1.0))
        val = float(row.get(feat, 0.0))
        z = abs(val - mean) / max(std, 1e-6)
        weight = imp.get(feat, 0.0) / total_imp
        contrib = z * (weight ** 0.5)
        rows.append({
            "feature": feat,
            "name": RU_FEATURE_NAMES[feat],
            "value": round(val, 3),
            "normal_mean": round(mean, 3),
            "z": round(z, 2),
            "contribution": contrib,
        })
    df = pd.DataFrame(rows).sort_values("contribution", ascending=False).head(top_n)
    tot = df["contribution"].sum() or 1.0
    df["share_pct"] = (100 * df["contribution"] / tot).round(1)
    return df.reset_index(drop=True)
