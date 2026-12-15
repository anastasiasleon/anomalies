from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import mlflow
import logging
import sys
import os

sys.path.append('/opt/airflow/scripts')

from data_loader import download_network_data, save_data_locally, load_data_from_local
from data_preprocessor import preprocess_network_data
mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.set_experiment("network_anomaly_pipeline")
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}
DATASET_NAME = "kddcup99"
DATASET_SOURCE = "kaggle"
DATASET_DISPLAY_NAME = "nsl_kdd"
def download_and_log_data():
    with mlflow.start_run(run_name="data_download"):
        train_df, test_df = download_network_data(dataset_name=DATASET_NAME)

        mlflow.log_param("dataset", DATASET_DISPLAY_NAME)
        mlflow.log_param("source", DATASET_SOURCE)
        mlflow.log_param("dataset_slug", DATASET_NAME)
        mlflow.log_metric("train_samples", len(train_df))
        mlflow.log_metric("test_samples", len(test_df))
        mlflow.log_metric("total_features", train_df.shape[1] - 1)
        mlflow.log_metric("train_attack_share", float((train_df['label'] != 'normal').mean()))
        mlflow.log_metric("test_attack_share", float((test_df['label'] != 'normal').mean()))

        mlflow.log_text(str(train_df.info()), "data_info.txt")
        mlflow.log_text(str(train_df['label'].value_counts()), "label_distribution.txt")

        save_data_locally(train_df, test_df)

        logging.info(
            f"Данные загружены и залогированы в MLflow. "
            f"Train: {train_df.shape}, Test: {test_df.shape}"
        )
def preprocess_and_log_data():
    with mlflow.start_run(run_name="data_preprocessing"):
        train_df, test_df = load_data_from_local()

        processed_train, processed_test, encoders, scaler, feature_cols = preprocess_network_data(
            train_df, test_df
        )

        mlflow.log_param("missing_value_strategy", "median/mode")
        mlflow.log_param("categorical_encoding", "label_encoding")
        mlflow.log_param("categorical_cols", str(["protocol_type", "service", "flag"]))
        mlflow.log_param("target_binarization", "normal=0, attack=1")
        mlflow.log_param("scaling", "standard_scaler")
        mlflow.log_param("feature_count", len(feature_cols))

        mlflow.log_metric("processed_train_samples", len(processed_train))
        mlflow.log_metric("processed_test_samples", len(processed_test))
        mlflow.log_metric("processed_features", processed_train.shape[1] - 1)
        mlflow.log_metric("processed_train_attack_share", float(processed_train['label'].mean()))
        mlflow.log_metric("processed_test_attack_share", float(processed_test['label'].mean()))

        save_data_locally(processed_train, processed_test, "/tmp/network_processed_final")

        sample_data = processed_train.head(10).to_string()
        mlflow.log_text(sample_data, "processed_data_sample.txt")

        logging.info(
            f"Данные обработаны и залогированы. Train: {processed_train.shape}, "
            f"Test: {processed_test.shape}"
        )
def log_dataset_summary():
    with mlflow.start_run(run_name="dataset_summary"):
        train_df, test_df = load_data_from_local("/tmp/network_processed_final")

        feature_cols = [c for c in train_df.columns if c != 'label']
        summary = {
            "total_samples": len(train_df) + len(test_df),
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "features_count": len(feature_cols),
            "train_attack_share": float(train_df['label'].mean()),
            "test_attack_share": float(test_df['label'].mean()),
            "memory_usage_mb": train_df.memory_usage(deep=True).sum() / 1024 ** 2,
        }

        for key, value in summary.items():
            mlflow.log_metric(key, value)

        mlflow.log_param("features_list", str(feature_cols))
        mlflow.log_param("target_classes", "0=normal, 1=attack")

        logging.info(f"Сводка по сетевому датасету залоггирована: {summary}")
with DAG(
    'network_anomaly_pipeline',
    default_args=default_args,
    description='Базовый пайплайн для обнаружения сетевых аномалий (NSL-KDD / KDD Cup 99)',
    schedule_interval=None,
    catchup=False,
    tags=['network-anomaly', 'mlflow', 'kaggle', 'intrusion-detection'],
) as dag:
    download_task = PythonOperator(
        task_id='download_network_data',
        python_callable=download_and_log_data,
    )

    preprocess_task = PythonOperator(
        task_id='preprocess_network_data',
        python_callable=preprocess_and_log_data,
    )

    summary_task = PythonOperator(
        task_id='log_dataset_summary',
        python_callable=log_dataset_summary,
    )
    download_task >> preprocess_task >> summary_task
