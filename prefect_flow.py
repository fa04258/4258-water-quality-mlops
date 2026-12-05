
import subprocess
import sys
from prefect import flow, task


@task
def preprocessing():
    print("Starting preprocessing...")
    subprocess.run(
        [sys.executable, "src/preprocessing.py"],
        check=True
    )
    print("Preprocessing completed!")


@task
def model_training():
    print("Starting model training...")
    subprocess.run(
        [sys.executable, "train.py"],
        check=True
    )
    print("Model training completed!")


@task
def mlflow_tracking():
    print("Starting MLflow tracking...")
    subprocess.run(
        [sys.executable, "mlflow_tracking.py"],
        check=True
    )
    print("MLflow tracking completed!")


@flow(name="Water Quality MLOps Pipeline")
def water_quality_pipeline():
    preprocessing()
    model_training()
    mlflow_tracking()


if __name__ == "__main__":
    water_quality_pipeline()
