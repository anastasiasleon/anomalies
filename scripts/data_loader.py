import pandas as pd
import os
import logging
from kaggle.api.kaggle_api_extended import KaggleApi
logger = logging.getLogger(__name__)

TRAIN_FILE = "KDDTrain+.txt"
TEST_FILE = "KDDTest+.txt"

COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty_level",
]
def download_network_data(dataset_name="kddcup99", download_path="/tmp/network_data"):
    try:
        api = KaggleApi()
        api.authenticate()
        logger.info(f"Скачивание датасета {dataset_name} с Kaggle...")
        api.dataset_download_files(dataset_name, path=download_path, unzip=True)
        train_path = os.path.join(download_path, TRAIN_FILE)
        test_path = os.path.join(download_path, TEST_FILE)

        if not os.path.exists(train_path):
            txt_files = sorted([
                f for f in os.listdir(download_path) if f.endswith(".txt")
            ])
            if len(txt_files) >= 2:
                train_path = os.path.join(download_path, txt_files[0])
                test_path = os.path.join(download_path, txt_files[1])
            else:
                raise FileNotFoundError(...)
        train_df = pd.read_csv(train_path, header=None, names=COLUMN_NAMES)
        test_df = pd.read_csv(test_path, header=None, names=COLUMN_NAMES)
        if "difficulty_level" in train_df.columns:
            train_df = train_df.drop(columns=["difficulty_level"])
        if "difficulty_level" in test_df.columns:
            test_df = test_df.drop(columns=["difficulty_level"])
        logger.info(
            f"Данные загружены. Train shape: {train_df.shape}, Test shape: {test_df.shape}"
        )
        logger.info(f"Распределение меток (train): {train_df['label'].value_counts().to_dict()}")

        return train_df, test_df
    except Exception as e:
        logger.error(f"Ошибка при загрузке данных: {e}")
        raise
def save_data_locally(train_df, test_df, path="/tmp/network_processed"):
    os.makedirs(path, exist_ok=True)
    train_df.to_csv(os.path.join(path, "train.csv"), index=False)
    test_df.to_csv(os.path.join(path, "test.csv"), index=False)
    logger.info(f"Данные сохранены в {path}")
def load_data_from_local(path="/tmp/network_processed"):
    train_df = pd.read_csv(os.path.join(path, "train.csv"))
    test_df = pd.read_csv(os.path.join(path, "test.csv"))
    logger.info(f"Данные загружены из {path}. Train: {train_df.shape}, Test: {test_df.shape}")
    return train_df, test_df
