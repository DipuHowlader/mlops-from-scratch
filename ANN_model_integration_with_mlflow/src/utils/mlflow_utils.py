# src/utils/mlflow_utils.py
"""
MLflow helper utilities.

This module centralizes all MLflow boilerplate so other modules
don't need to repeat the same setup code.
"""

import os
import mlflow
import yaml
from pathlib import Path
from dotenv import load_dotenv
from src.utils.logger import get_logger

logger = get_logger(__name__)


def setup_mlflow(config_path: str = "configs/mlflow_config.yaml") -> str:
    """
    Configure MLflow tracking URI and experiment.
    
    This function should be called once at the start of any
    training script before logging anything.
    
    Args:
        config_path: Path to MLflow configuration YAML file
    
    Returns:
        experiment_id: The ID of the experiment that was set up
    
    What this function does:
        1. Loads .env file for environment variables
        2. Reads MLflow config from YAML
        3. Sets the tracking URI (where logs go)
        4. Creates experiment if it doesn't exist
        5. Sets default tags for all runs
    """
    # Load environment variables from .env file
    # This makes MLFLOW_TRACKING_URI, etc. available via os.getenv()
    load_dotenv()
    
    # Load MLflow config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    mlflow_config = config['mlflow']
    
    # ─── Set Tracking URI ─────────────────────────────────────
    # Priority: environment variable > config file > default (./mlruns)
    tracking_uri = os.getenv(
        'MLFLOW_TRACKING_URI',
        mlflow_config.get('tracking_uri', './mlruns')
    )
    
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI: {tracking_uri}")
    
    # ─── Set/Create Experiment ────────────────────────────────
    experiment_name = os.getenv(
        'MLFLOW_EXPERIMENT_NAME',
        mlflow_config.get('experiment_name', 'default')
    )
    
    # get_or_create_experiment:
    #   If experiment exists → returns existing experiment ID
    #   If experiment doesn't exist → creates it, returns new ID
    experiment = mlflow.get_experiment_by_name(experiment_name)
    
    if experiment is None:
        # Create new experiment
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            tags=mlflow_config.get('default_tags', {})
        )
        logger.info(f"Created new experiment: '{experiment_name}' (ID: {experiment_id})")
    else:
        experiment_id = experiment.experiment_id
        logger.info(f"Using existing experiment: '{experiment_name}' (ID: {experiment_id})")
    
    # Set as active experiment
    mlflow.set_experiment(experiment_name)
    
    return experiment_id


def get_or_create_run(run_name: str = None, tags: dict = None):
    """
    Context manager for MLflow runs with automatic error handling.
    
    Usage:
        with get_or_create_run("baseline_model") as run:
            mlflow.log_param("lr", 0.001)
            # ... training code ...
        # Run is automatically ended, even if an exception occurs
    """
    return mlflow.start_run(run_name=run_name, tags=tags or {})