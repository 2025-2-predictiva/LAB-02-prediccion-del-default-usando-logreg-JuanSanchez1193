import os
import gzip
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score, recall_score, f1_score, balanced_accuracy_score,
    confusion_matrix
)

# ============================================================
# Paso 1. Cargar datos
# ============================================================
test_data = pd.read_csv(
    "files/input/test_data.csv.zip",
    index_col=False,
    compression="zip",
)
train_data = pd.read_csv(
    "files/input/train_data.csv.zip",
    index_col=False,
    compression="zip",
)

# Renombrar columna target
test_data = test_data.rename(columns={'default payment next month': 'default'})
train_data = train_data.rename(columns={'default payment next month': 'default'})

# Remover columna ID
test_data = test_data.drop(columns=['ID'])
train_data = train_data.drop(columns=['ID'])

# ============================================================
# Paso 2. Limpieza de datos
# ============================================================
# Eliminar valores no válidos en MARRIAGE y EDUCATION
train_data = train_data.loc[train_data["MARRIAGE"] != 0]
train_data = train_data.loc[train_data["EDUCATION"] != 0]

test_data = test_data.loc[test_data["MARRIAGE"] != 0]
test_data = test_data.loc[test_data["EDUCATION"] != 0]

# Para EDUCATION, valores > 4 se agrupan como nivel 4
train_data["EDUCATION"] = train_data["EDUCATION"].apply(lambda x: 4 if x > 4 else x)
test_data["EDUCATION"] = test_data["EDUCATION"].apply(lambda x: 4 if x > 4 else x)

# ============================================================
# Paso 3. División en variables predictoras y target
# ============================================================
x_train = train_data.drop(columns="default")
y_train = train_data["default"]

x_test = test_data.drop(columns="default")
y_test = test_data["default"]

# ============================================================
# Paso 4. Definición del pipeline
# ============================================================
categorical_features = ["SEX", "EDUCATION", "MARRIAGE"]
numerical_features = [col for col in x_train.columns if col not in categorical_features]

# Preprocesamiento
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(), categorical_features),
        ("scaler", MinMaxScaler(), numerical_features),
    ],
    remainder="passthrough"
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_classif)),
    ("classifier", LogisticRegression(random_state=42)),
])

# ============================================================
# Paso 5. Optimización de hiperparámetros con GridSearchCV
# ============================================================
param_grid = {
    "feature_selection__k": range(1, 11),
    "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
    "classifier__penalty": ["l1", "l2"],
    "classifier__solver": ["liblinear"],
    "classifier__max_iter": [100, 200],
}

model = GridSearchCV(
    pipeline,
    param_grid,
    cv=10,
    scoring="balanced_accuracy",
    n_jobs=-1,
    refit=True,
)

model.fit(x_train, y_train)

# ============================================================
# Paso 6. Guardar el modelo entrenado
# ============================================================
models_dir = "files/models"
os.makedirs(models_dir, exist_ok=True)

compressed_model_path = os.path.join(models_dir, "model.pkl.gz")
with gzip.open(compressed_model_path, "wb") as file:
    pickle.dump(model, file)

# ============================================================
# Paso 7. Calcular y guardar métricas
# ============================================================
def calculate_and_save_metrics(model, X_train, X_test, y_train, y_test):
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    metrics_train = {
        "type": "metrics",
        "dataset": "train",
        "precision": precision_score(y_train, y_train_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_train, y_train_pred),
        "recall": recall_score(y_train, y_train_pred, zero_division=0),
        "f1_score": f1_score(y_train, y_train_pred, zero_division=0),
    }

    metrics_test = {
        "type": "metrics",
        "dataset": "test",
        "precision": precision_score(y_test, y_test_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_test_pred),
        "recall": recall_score(y_test, y_test_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_test_pred, zero_division=0),
    }

    output_dir = "files/output"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "metrics.json")

    with open(output_path, "w") as f:
        f.write(json.dumps(metrics_train) + "\n")
        f.write(json.dumps(metrics_test) + "\n")

# ============================================================
# Paso 8. Calcular y guardar matrices de confusión
# ============================================================
def calculate_and_save_confusion_matrices(model, X_train, X_test, y_train, y_test):
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    cm_train = confusion_matrix(y_train, y_train_pred)
    cm_test = confusion_matrix(y_test, y_test_pred)

    def format_confusion_matrix(cm, dataset_type):
        return {
            "type": "cm_matrix",
            "dataset": dataset_type,
            "true_0": {"predicted_0": int(cm[0, 0]), "predicted_1": int(cm[0, 1])},
            "true_1": {"predicted_0": int(cm[1, 0]), "predicted_1": int(cm[1, 1])},
        }

    metrics = [
        format_confusion_matrix(cm_train, "train"),
        format_confusion_matrix(cm_test, "test"),
    ]

    output_path = "files/output/metrics.json"
    with open(output_path, "a") as f:
        for metric in metrics:
            f.write(json.dumps(metric) + "\n")

# ============================================================
# Paso 9. Ejecución principal
# ============================================================
def main(model, X_train, X_test, y_train, y_test):
    os.makedirs("files/output", exist_ok=True)
    calculate_and_save_metrics(model, X_train, X_test, y_train, y_test)
    calculate_and_save_confusion_matrices(model, X_train, X_test, y_train, y_test)

# Ejecutar
main(model, x_train, x_test, y_train, y_test)
