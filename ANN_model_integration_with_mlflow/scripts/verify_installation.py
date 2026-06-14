import sys


print(f"python version: {sys.version}")
print("=" *60)

packages_to_check = {
    "numpy": "numpy",
    "pandas": "pandas",
    "tensorflow": "TensorFlow",
    "sklearn": "sklearn",
    "mlflow": "mlflow",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "optuna" : "optuna",
    "fastapi" : "fastapi",
    "dotenv" : "python-dotenv",
    "yaml" : "pyyaml",
    "imblearn" : "Imbalanced-learn",
}

all_good = True

for import_name, package_name in packages_to_check.items():
    try:
        module = __import__(import_name)
        version = getattr(module, "__version__", "version unknown")
        print(f"{package_name} is installed.")
    except ImportError:
        print(f"{package_name} is NOT installed.")
        all_good = False

print("=" *60)


#special check for tensorflow-gpu

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
print(f"TensorFlow detected {len(gpus)} GPU(s).")

if gpus:
    print("GPU devices:")
    for gpu in gpus:
        print(f" - {gpu}")
else:
    print("No GPU devices detected. TensorFlow will run on CPU.")

import mlflow
print(f"mlflow tracking uri: {mlflow.get_tracking_uri()}")
print("this is where mlflow will log experiments and artifacts. Make sure this is correct. \n")


print("=" *60)

if all_good:
    print("All required packages are installed. Your environment is ready for the project!")
else:
    print("Some packages are missing. Please install the missing packages and try again.")