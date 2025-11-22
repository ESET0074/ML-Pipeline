import mlflow
import json
import pickle
import os
import time

# --- Configuration from Environment Variables ---
# The ARTIFACTS_DIR is set in docker-compose.yml to /app/include/models
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "/app/include/models")
# The MLFLOW_TRACKING_URI is set to the Postgres database in docker-compose.yml
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI") 

MODEL_FILENAME = "load_forecasting_model.pkl"
METRICS_FILENAME = "metrics.json"

MODEL_PATH = os.path.join(ARTIFACTS_DIR, MODEL_FILENAME)
METRICS_PATH = os.path.join(ARTIFACTS_DIR, METRICS_FILENAME)

# --- MLflow Setup ---
# The client must connect to the same tracking store URI as the server
if MLFLOW_TRACKING_URI:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("meter_forecasting")


def run_evaluation_and_log():
    """
    Checks for new artifacts, logs them to MLflow, and cleans up the files.
    Returns True if logging/cleanup was attempted, False otherwise.
    """
    # Check if both files exist (Airflow DAG finished)
    if not (os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH)):
        return False

    print(f"--- Artifacts found in {ARTIFACTS_DIR}! Starting MLflow logging. ---")

    try:
        # 1. Verify and Load Metrics
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
            
        print(f"Metrics found: {metrics}")

        # 2. Log to MLflow
        with mlflow.start_run():
            for k, v in metrics.items():
                # Log metrics
                mlflow.log_metric(k, v)

            # Log the files as artifacts (they are copied to /mlruns/...)
            mlflow.log_artifact(MODEL_PATH, "model_pickle")
            mlflow.log_artifact(METRICS_PATH, "metrics_json")
            
            print(f"Successfully logged run_id: {mlflow.last_active_run().info.run_id}")

        # 3. Cleanup: Delete the files so the script knows when the *next* DAG run is complete
        os.remove(MODEL_PATH)
        os.remove(METRICS_PATH)
        print("Cleanup complete. Artifacts moved to MLflow storage.")
        return True

    except Exception as e:
        print(f"Error during MLflow logging or file access: {e}")
        # If logging fails, we delete the files anyway to prevent infinite re-triggering
        # on corrupted files or transient errors.
        if os.path.exists(MODEL_PATH): os.remove(MODEL_PATH)
        if os.path.exists(METRICS_PATH): os.remove(METRICS_PATH)
        return True 

def monitor_artifacts():
    """Continuously monitors the artifacts directory for new model and metrics files."""
    print(f"MLflow Monitoring Service started. Checking directory: {ARTIFACTS_DIR}")
    
    # Run once at startup to clear any existing files
    run_evaluation_and_log()
    
    while True:
        try:
            # If a run was processed, wait longer before checking again
            if run_evaluation_and_log():
                time.sleep(60) # Wait 1 minute after a successful log
            else:
                # If no run was processed, check more frequently
                time.sleep(30) # Wait 30 seconds
        except Exception as e:
            print(f"Monitor loop encountered an error: {e}")
            time.sleep(60)


if __name__ == "__main__":
    run_evaluation_and_log()