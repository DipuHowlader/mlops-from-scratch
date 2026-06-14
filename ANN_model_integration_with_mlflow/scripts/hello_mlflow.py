# scripts/hello_mlflow.py
"""
The simplest possible MLflow example.

Purpose: Verify MLflow is installed and working correctly.
This script:
  1. Creates an experiment
  2. Starts a run
  3. Logs some parameters and metrics
  4. Ends the run
  5. Shows you where the data was saved
"""

import mlflow
import math
from pathlib import Path

print("=" * 60)
print("MLflow Hello World")
print("=" * 60)

# ─── Step 1: Set tracking URI ────────────────────────────────
# For this simple test, use local filesystem
# MLflow will create ./mlruns/ directory
mlflow.set_tracking_uri("./mlruns")
print(f"\n1. Tracking URI: {mlflow.get_tracking_uri()}")

# ─── Step 2: Create/set experiment ───────────────────────────
# An experiment groups related runs
# If "hello_mlflow_experiment" doesn't exist, MLflow creates it
mlflow.set_experiment("hello_mlflow_experiment")
print(f"2. Experiment: 'hello_mlflow_experiment'")

# ─── Step 3: Start a run ─────────────────────────────────────
# Everything between start_run() and end_run() is one "run"
# run_name is optional but makes the UI readable
with mlflow.start_run(run_name="first_run") as run:
    
    print(f"\n3. Run started!")
    print(f"   Run ID: {run.info.run_id}")
    print(f"   Run Name: {run.info.run_name}")
    
    # ─── Step 4: Log parameters ──────────────────────────────
    # Parameters are your input settings
    # log_param(key, value) — log a single parameter
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("epochs", 100)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("architecture", "3-layer-ann")
    
    # log_params(dict) — log multiple parameters at once
    mlflow.log_params({
        "optimizer": "adam",
        "dropout_rate": 0.3,
        "dataset": "telco_churn"
    })
    
    print("\n4. Parameters logged:")
    print("   learning_rate=0.001, epochs=100, batch_size=32, ...")
    
    # ─── Step 5: Log metrics ─────────────────────────────────
    # Metrics are numerical outcomes of your experiment
    # log_metric(key, value, step=None)
    # The 'step' parameter creates time-series data
    
    # Simulate training — pretend we trained for 5 epochs
    # In reality, these numbers come from model.fit()
    fake_training_history = {
        "loss":     [0.6931, 0.5843, 0.4921, 0.4215, 0.3847],
        "accuracy": [0.6500, 0.7234, 0.7891, 0.8102, 0.8234],
        "val_loss": [0.7100, 0.6200, 0.5400, 0.4900, 0.4750],
        "val_accuracy": [0.6200, 0.6900, 0.7600, 0.7900, 0.8100]
    }
    
    # Log metrics at each epoch (step)
    for epoch in range(5):
        mlflow.log_metric("train_loss", fake_training_history["loss"][epoch], step=epoch)
        mlflow.log_metric("train_accuracy", fake_training_history["accuracy"][epoch], step=epoch)
        mlflow.log_metric("val_loss", fake_training_history["val_loss"][epoch], step=epoch)
        mlflow.log_metric("val_accuracy", fake_training_history["val_accuracy"][epoch], step=epoch)
    
    # Log final summary metrics (no step — just the final value)
    mlflow.log_metric("final_accuracy", 0.8234)
    mlflow.log_metric("final_auc", 0.8901)
    
    print("\n5. Metrics logged (5 epochs of training + validation):")
    print("   train_loss, train_accuracy, val_loss, val_accuracy at each step")
    
    # ─── Step 6: Log artifacts ───────────────────────────────
    # Artifacts are files — plots, models, reports, anything
    # First we need to create a file, then log it
    
    # Create a simple text report as a demonstration
    report_content = """
    Training Report
    ===============
    Model: 3-layer ANN
    Dataset: Telco Customer Churn
    
    Final Results:
      Training Accuracy:   82.34%
      Validation Accuracy: 81.00%
      Final AUC:           89.01%
    
    This is our first MLflow experiment.
    In later phases, this will include full model evaluation.
    """
    
    # Save the report to a temporary file
    report_path = Path("artifacts/reports/training_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_content)
    
    # Log the file as an artifact
    # MLflow copies this file into the artifact store
    mlflow.log_artifact(str(report_path))
    
    print("\n6. Artifact logged: training_report.txt")
    
    # ─── Step 7: Set tags ─────────────────────────────────────
    # Tags are metadata — non-numerical information about the run
    # Great for filtering runs in the UI
    mlflow.set_tag("developer", "your_name")
    mlflow.set_tag("model_type", "ANN")
    mlflow.set_tag("dataset_version", "v1.0")
    mlflow.set_tag("status", "experimental")
    
    print("\n7. Tags set: developer, model_type, dataset_version, status")

# ─── After the 'with' block, run is automatically ended ──────
print("\n" + "=" * 60)
print("Run completed!")
print("=" * 60)

# ─── Step 8: Query the run we just created ───────────────────
# This shows you how to programmatically retrieve run data
client = mlflow.tracking.MlflowClient()

# Get the run by ID
completed_run = client.get_run(run.info.run_id)

print(f"\n8. Run Summary:")
print(f"   Run ID:    {completed_run.info.run_id}")
print(f"   Status:    {completed_run.info.status}")
print(f"   Start:     {completed_run.info.start_time}")
print(f"   End:       {completed_run.info.end_time}")
print(f"\n   Parameters logged: {len(completed_run.data.params)}")
print(f"   Metrics logged:    {len(completed_run.data.metrics)}")
print(f"   Tags logged:       {len(completed_run.data.tags)}")

# ─── Step 9: Tell user where to find data ────────────────────
print(f"\n9. Data saved to: ./mlruns/")
print(f"   Structure:")
print(f"   mlruns/")
print(f"   └── <experiment_id>/")
print(f"       └── {run.info.run_id[:8]}.../ (run directory)")
print(f"           ├── meta.yaml       ← run metadata")
print(f"           ├── params/         ← parameter files")
print(f"           ├── metrics/        ← metric files")
print(f"           ├── tags/           ← tag files")
print(f"           └── artifacts/      ← artifact files")

print(f"\n{'=' * 60}")
print("To view in MLflow UI, run:")
print("  mlflow ui --backend-store-uri ./mlruns")
print("Then open: http://localhost:5000")
print("=" * 60)