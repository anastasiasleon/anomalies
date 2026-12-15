import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler
logger = logging.getLogger(__name__)

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]
TARGET_COL = "label"

NUMERIC_COLS = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
def preprocess_network_data(train_df, test_df):
    combined = pd.concat([train_df, test_df], ignore_index=True)
    train_len = len(train_df)
    for col in combined.columns:
        if combined[col].isnull().sum() > 0:
            if col in CATEGORICAL_COLS or col == TARGET_COL:
                mode_val = combined[col].mode()[0]
                combined[col].fillna(mode_val, inplace=True)
            else:
                median_val = combined[col].median()
                combined[col].fillna(median_val, inplace=True)
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        label_encoders[col] = le
    combined[TARGET_COL] = (combined[TARGET_COL] != "normal").astype(int)
    processed_train = combined.iloc[:train_len].copy()
    processed_test = combined.iloc[train_len:].copy()
    feature_cols = [c for c in processed_train.columns if c != TARGET_COL]
    scaler = StandardScaler()
    processed_train[NUMERIC_COLS] = scaler.fit_transform(processed_train[NUMERIC_COLS])
    processed_test[NUMERIC_COLS] = scaler.transform(processed_test[NUMERIC_COLS])
    logger.info(
        f"После обработки - Train: {processed_train.shape}, Test: {processed_test.shape}, "
        f"Признаков: {len(feature_cols)}"
    )

    return processed_train, processed_test, label_encoders, scaler, feature_cols
