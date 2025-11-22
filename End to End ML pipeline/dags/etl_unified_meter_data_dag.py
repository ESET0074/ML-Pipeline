from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pandas as pd
from sqlalchemy import create_engine, text
import logging
import os
import numpy as np
import pickle
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# DB_URL is retrieved from environment variables defined in docker-compose for this service
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://postgres:aniket123@postgres:5432/energy_db"
)

# This path is correct as it points to the host's ./include/data/raw via a volume mount
CSV_PATH = "/opt/airflow/include/data/raw/meter_data_partA.csv"


# ----------------------------------
# EXTRACT
# ----------------------------------
def extract_data(**kwargs):
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    csv_df = pd.read_csv(CSV_PATH, parse_dates=["datetime"])
    engine = create_engine(DB_URL)

    with engine.connect() as conn:
        # if tables don't exist this will raise, which is desirable so the DAG fails visibly
        energy_df = pd.read_sql(text("SELECT * FROM meter_energy"), conn, parse_dates=["datetime"])
        location_df = pd.read_sql(text("SELECT * FROM meter_location"), conn)

    db_df = energy_df.merge(location_df, on="meter_id", how="inner")

    ti = kwargs["ti"]
    ti.xcom_push("csv_df", csv_df.to_json(orient="records", date_format="iso"))
    ti.xcom_push("db_df", db_df.to_json(orient="records", date_format="iso"))

    logger.info("Extract complete — pushed csv_df and db_df to XComs.")


# ----------------------------------
# TRANSFORM
# ----------------------------------
def transform_data(**kwargs):
    ti = kwargs["ti"]
    csv_df_json = ti.xcom_pull(task_ids="extract_data", key="csv_df")
    db_df_json = ti.xcom_pull(task_ids="extract_data", key="db_df")

    if csv_df_json is None or db_df_json is None:
        raise ValueError("extract_data did not push XCom values")

    csv_df = pd.read_json(csv_df_json, convert_dates=["datetime"])
    db_df = pd.read_json(db_df_json, convert_dates=["datetime"])

    unified = pd.concat([csv_df, db_df], ignore_index=True)

    # safe clipping and fillna to avoid divide-by-zero later
    for col in ["energy_supplied", "energy_consumed", "energy_billed"]:
        if col in unified.columns:
            unified[col] = unified[col].fillna(0).clip(lower=0)
        else:
            unified[col] = 0.0

    unified["billing_efficiency"] = (
        unified["energy_billed"] /
        unified["energy_consumed"].replace(0, 1)
    ).round(3)

    # keep only required columns (guard against missing columns)
    cols = [
        "meter_id", "datetime",
        "energy_supplied", "energy_consumed", "energy_billed",
        "billing_efficiency", "location", "region"
    ]
    for c in cols:
        if c not in unified.columns:
            unified[c] = None

    unified = unified[cols]

    ti.xcom_push("unified_df", unified.to_json(orient="records", date_format="iso"))
    logger.info("Transform complete — pushed unified_df to XComs.")


# ----------------------------------
# LOAD
# ----------------------------------
def load_data(**kwargs):
    ti = kwargs["ti"]

    df_json = ti.xcom_pull(task_ids="transform_data", key="unified_df")
    if df_json is None:
        raise ValueError("No unified_df received from transform task")

    df = pd.read_json(df_json, convert_dates=["datetime"])
    engine = create_engine(DB_URL)

    create_sql = text("""
        CREATE TABLE IF NOT EXISTS unified_meter_data (
            meter_id TEXT,
            datetime TIMESTAMP,
            energy_supplied DOUBLE PRECISION,
            energy_consumed DOUBLE PRECISION,
            energy_billed DOUBLE PRECISION,
            billing_efficiency DOUBLE PRECISION,
            location TEXT,
            region TEXT
        );
    """)

    with engine.begin() as conn:
        conn.execute(create_sql)
        # replace the table contents with the fresh dataset
        conn.execute(text("DELETE FROM unified_meter_data"))

    # write to sql (append into the table that we've just cleaned)
    df.to_sql("unified_meter_data", engine, if_exists="append", index=False)
    logger.info("✨ Table cleaned and fresh data loaded into unified_meter_data.")


# ----------------------------------
# TRAIN MODEL (Saves Model and Metrics to shared volume)
# ----------------------------------
def train_forecast_model(**kwargs):
    engine = create_engine(DB_URL)

    df = pd.read_sql("""
        SELECT datetime, energy_consumed
        FROM unified_meter_data
        ORDER BY datetime
    """, engine, parse_dates=["datetime"])

    if df.empty:
        raise ValueError("No data found in unified_meter_data. Aborting training.")

    df = df.sort_values("datetime").reset_index(drop=True)
    df["t"] = np.arange(len(df))

    X = df[["t"]]
    y = df["energy_consumed"]

    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    # safe mape (avoid division by 0)
    mape = np.mean(np.abs((y_test - preds) / y_test.replace(0, np.nan).fillna(1))) * 100

    # The model directory is the volume mount point for shared artifacts
    model_dir = "/opt/airflow/include/models"
    os.makedirs(model_dir, exist_ok=True)

    # Use stable filenames expected by MLflow and FastAPI
    model_path = os.path.join(model_dir, "load_forecasting_model.pkl")
    metrics_path = os.path.join(model_dir, "metrics.json")
    metadata_path = os.path.join(model_dir, "metadata.pkl")

    # Save the model atomically (write to temp then rename)
    tmp_model_path = model_path + ".tmp"
    with open(tmp_model_path, "wb") as f:
        pickle.dump(model, f)
    os.replace(tmp_model_path, model_path)

    # Save the metrics file for external evaluation/logging
    metrics = {"MAE": float(mae), "RMSE": float(rmse), "MAPE": float(mape)}
    with open(metrics_path + ".tmp", "w") as f:
        json.dump(metrics, f, indent=4)
    os.replace(metrics_path + ".tmp", metrics_path)

    # Save metadata needed by FastAPI (start timestamp and frequency)
    # infer frequency from first two rows if possible (fallback to 900 sec = 15min)
    # --- SAFE METADATA BLOCK (NO CRASHES) ---
    if len(df) == 0:
        raise ValueError("No data found in unified_meter_data — cannot compute metadata.")

    # Always set start_ts
    start_ts = float(df["datetime"].iloc[0].timestamp())

    # Compute frequency safely
    if len(df) >= 2:
        freq_sec = (df["datetime"].iloc[1] - df["datetime"].iloc[0]).total_seconds()

        # If timestamps are identical or wrong
        if freq_sec <= 0:
            freq_sec = 900  # default 15 min
    else:
        freq_sec = 900  # default when single-row dataset

    # Now safely create metadata
    metadata = {
        "start_timestamp": start_ts,
        "frequency_seconds": float(freq_sec),
        "n_samples": int(len(df))
    }

    # Write metadata atomically
    tmp_meta = metadata_path + ".tmp"
    with open(tmp_meta, "wb") as f:
        pickle.dump(metadata, f)
    os.replace(tmp_meta, metadata_path)


    logger.info(f"📦 Model saved at: {model_path}")
    logger.info(f"📊 Metrics saved at: {metrics_path}")
    logger.info(f"📝 Metadata saved at: {metadata_path}")
    # Optionally push metadata to XCom for downstream tasks or monitoring
    ti = kwargs.get("ti")
    if ti:
        ti.xcom_push(key="model_path", value=model_path)
        ti.xcom_push(key="metrics", value=metrics)
        ti.xcom_push(key="metadata", value=metadata)


# ----------------------------------
# DAG
# ----------------------------------
default_args = {
    "owner": "mlops",
    "start_date": datetime(2023, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}

with DAG(
    dag_id="etl_unified_meter_data",
    default_args=default_args,
    schedule="*/15 * * * *",
    catchup=False,
) as dag:

    extract_task = PythonOperator(task_id="extract_data", python_callable=extract_data)
    transform_task = PythonOperator(task_id="transform_data", python_callable=transform_data)
    load_task = PythonOperator(task_id="load_data", python_callable=load_data)
    train_task = PythonOperator(task_id="train_forecast_model", python_callable=train_forecast_model)
    evaluate_task = PythonOperator(
        task_id="evaluate_model",
        python_callable=lambda **kwargs: None
    )

    extract_task >> transform_task >> load_task >> train_task >> evaluate_task
