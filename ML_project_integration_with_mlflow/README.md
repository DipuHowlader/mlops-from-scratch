# 🏠 House Price Prediction with MLflow

A machine learning project that predicts house prices using Scikit-Learn and tracks experiments using MLflow.

This project demonstrates an end-to-end machine learning workflow including:

- Data preprocessing
- Model training
- Model evaluation
- Experiment tracking with MLflow
- Model packaging and reproducibility
- Artifact management
- Prediction visualization

---

## 📌 Project Overview

The objective of this project is to build a regression model capable of predicting house prices based on various housing features.

The project follows a complete machine learning lifecycle:

```text
Data Collection
      │
      ▼
Data Cleaning & Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
MLflow Experiment Tracking
      │
      ▼
Model Packaging & Deployment
```

---

## 🚀 Technologies Used

- Python
- Scikit-Learn
- Pandas
- NumPy
- MLflow
- Matplotlib
- SciPy

---

## 📂 Project Structure

```text
house-price-prediction-mlflow/
│
├── model.pkl
├── MLmodel
├── conda.yaml
├── python_env.yaml
├── requirements.txt
│
├── prediction.png
│
├── notebooks/
│   └── model_training.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
└── README.md
```

---

## ⚙️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/house-price-prediction-mlflow.git

cd house-price-prediction-mlflow
```

### Create Virtual Environment

```bash
python -m venv venv
```

Linux / macOS:

```bash
source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Model Training

Train the regression model:

```bash
python train.py
```

During training, MLflow logs:

- Parameters
- Metrics
- Model artifacts
- Trained model
- Evaluation results

---

## 🔍 Experiment Tracking with MLflow

Launch the MLflow UI:

```bash
mlflow ui
```

Open your browser and visit:

```text
http://localhost:5000
```

Track:

- Experiment Runs
- Parameters
- Metrics
- Artifacts
- Model Versions

---

## 📈 Model Performance

The model's performance is visualized using an Actual vs Predicted scatter plot.

### Interpretation

- Strong positive correlation between actual and predicted prices.
- The model captures overall market trends effectively.
- Some variance exists for higher-priced properties.
- Most predictions closely follow actual values.

A perfect model would place all points on the diagonal line:

```text
Predicted = Actual
```

---

## 🧠 Evaluation Metrics

The following regression metrics can be used to evaluate performance:

### R² Score

Measures how well the model explains variance in the target variable.

### MAE (Mean Absolute Error)

Average absolute prediction error.

### MSE (Mean Squared Error)

Average squared prediction error.

### RMSE (Root Mean Squared Error)

Square root of MSE and expressed in target units.

Example:

```python
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
```

---

## 📦 MLflow Artifacts

This project stores and manages:

| Artifact | Description |
|-----------|-------------|
| model.pkl | Serialized trained model |
| MLmodel | MLflow model configuration |
| conda.yaml | Conda environment definition |
| python_env.yaml | Python environment metadata |
| requirements.txt | Python dependencies |

Benefits:

- Reproducibility
- Version control
- Easy deployment
- Environment consistency

---

## 🔮 Making Predictions

Load the trained model:

```python
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

prediction = model.predict(new_data)
```

---

## 🎯 Key Features

✅ End-to-End Regression Pipeline

✅ Experiment Tracking with MLflow

✅ Model Serialization

✅ Reproducible Environment

✅ Performance Visualization

✅ MLOps-Oriented Workflow

---

## 🚧 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature selection
- Model Registry integration
- Docker containerization
- FastAPI deployment
- CI/CD pipelines
- Cloud deployment
- Monitoring and drift detection
- Automated retraining

---

## 📚 Learning Outcomes

This project demonstrates practical experience with:

- Machine Learning Regression
- Feature Engineering
- Data Preprocessing
- Scikit-Learn Workflows
- MLflow Experiment Tracking
- Model Packaging
- Reproducibility
- MLOps Fundamentals

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a pull request

---

## ⭐ Support

If you found this project useful, consider giving it a star.

It helps others discover the project and motivates future improvements.

---

## 📜 License

This project is licensed under the MIT License.