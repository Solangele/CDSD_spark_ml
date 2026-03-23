import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")

df = pd.read_csv("crop_yield.csv")

print("Exploration du dataset")

print(f"Dimensions : {df.shape[0]} lignes x {df.shape[1]} colonnes")
print("Types de colonnes :")
print(df.dtypes)

print("Valeurs manquantes :")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"count": missing, "pct": missing_pct})
print(missing_df[missing_df["count"] > 0])

print("Statistiques descriptives :")
print(df.describe())

# Distribution du rendement
plt.figure(figsize=(8, 4))
plt.hist(df["hg/ha_yield"], bins=50, edgecolor="k", color="steelblue")
plt.xlabel("Rendement (hg/ha)")
plt.ylabel("Fréquence")
plt.title("Distribution du rendement hg/ha_yield")
plt.tight_layout()
plt.savefig("sklearn_distribution_yield.png", dpi=100)
plt.show()

top_items = df.groupby("Item")["hg/ha_yield"].mean().sort_values(ascending=False).head(10)
print("Top 10 cultures (rendement moyen) :")
print(top_items)

plt.figure(figsize=(10, 5))
top_items.sort_values().plot(kind="barh", color="coral")
plt.xlabel("Rendement moyen (hg/ha)")
plt.title("Top 10 cultures — rendement moyen")
plt.tight_layout()
plt.savefig("sklearn_top10_cultures.png", dpi=100)
plt.show()

# Top 10 pays
top_areas = df.groupby("Area")["hg/ha_yield"].mean().sort_values(ascending=False).head(10)
print("Top 10 pays (rendement moyen) :")
print(top_areas)

print("A.2 — Préparation des données")

# Création de la cible classification
median_yield = df["hg/ha_yield"].median()
df["high_yield"] = (df["hg/ha_yield"] > median_yield).astype(int)
print(f"Médiane du rendement : {median_yield:.0f} hg/ha")
print(df["high_yield"].value_counts())

# Features
numeric_features = ["Year", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
categorical_features = ["Area", "Item"]

# Cibles
target_reg = "hg/ha_yield"
target_clf = "high_yield"

X = df[numeric_features + categorical_features]
y_reg = df[target_reg]
y_clf = df[target_clf]

X_train, X_test, y_reg_train, y_reg_test = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

X_train, X_test, y_clf_train, y_clf_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

print("Construction des pipelines")

# Preprocesseur commun
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# Pipeline Régression
pipeline_reg = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
])

# Pipeline Classification
pipeline_clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])

print("Entraînement")

# Régression
start = time.time()
pipeline_reg.fit(X_train, y_reg_train)
time_reg = time.time() - start
print(f"Temps entraînement Régression : {time_reg:.2f} s")

# Classification
start = time.time()
pipeline_clf.fit(X_train, y_clf_train)
time_clf = time.time() - start
print(f"Temps entraînement Classification : {time_clf:.2f} s")

print("Évaluation")

y_reg_pred = pipeline_reg.predict(X_test)

mae_reg  = mean_absolute_error(y_reg_test, y_reg_pred)
rmse_reg = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
r2_reg   = r2_score(y_reg_test, y_reg_pred)

print("Régression")
print(f"  MAE  : {mae_reg:,.0f} hg/ha")
print(f"  RMSE : {rmse_reg:,.0f} hg/ha")
print(f"  R²   : {r2_reg:.4f}")

# Classification 
y_clf_pred = pipeline_clf.predict(X_test)

acc_clf = accuracy_score(y_clf_test, y_clf_pred)
f1_clf  = f1_score(y_clf_test, y_clf_pred)
cm_clf  = confusion_matrix(y_clf_test, y_clf_pred)

print("Classification")
print(f"  Accuracy : {acc_clf:.4f}")
print(f"  F1-score : {f1_clf:.4f}")
print("  Matrice de confusion :")
print(cm_clf)

disp = ConfusionMatrixDisplay(confusion_matrix=cm_clf, display_labels=["low_yield", "high_yield"])
disp.plot(cmap="Blues")
plt.title("Matrice de confusion — Classification Sklearn")
plt.tight_layout()
plt.savefig("sklearn_confusion_matrix.png", dpi=100)
plt.show()


print("Feature Importances")

def get_feature_names(pipeline):
    ct = pipeline.named_steps["preprocessor"]
    num_names = numeric_features
    ohe = ct.named_transformers_["cat"].named_steps["ohe"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    return num_names + cat_names

feature_names = get_feature_names(pipeline_reg)

# Régression — Feature importances
importances_reg = pipeline_reg.named_steps["model"].feature_importances_
fi_reg = pd.Series(importances_reg, index=feature_names).sort_values(ascending=False)
print("Top 10 features — Régression :")
print(fi_reg.head(10))

plt.figure(figsize=(10, 5))
fi_reg.head(10).sort_values().plot(kind="barh", color="steelblue")
plt.xlabel("Importance")
plt.title("Top 10 Features — Régression (Sklearn)")
plt.tight_layout()
plt.savefig("sklearn_feature_importance_reg.png", dpi=100)
plt.show()

# Classification — Feature importances
importances_clf = pipeline_clf.named_steps["model"].feature_importances_
fi_clf = pd.Series(importances_clf, index=feature_names).sort_values(ascending=False)
print("Top 10 features — Classification :")
print(fi_clf.head(10))

plt.figure(figsize=(10, 5))
fi_clf.head(10).sort_values().plot(kind="barh", color="coral")
plt.xlabel("Importance")
plt.title("Top 10 Features — Classification (Sklearn)")
plt.tight_layout()
plt.savefig("sklearn_feature_importance_clf.png", dpi=100)
plt.show()

print("Sauvegarde")

joblib.dump(pipeline_reg, "sklearn_pipeline_regression.pkl")
joblib.dump(pipeline_clf, "sklearn_pipeline_classification.pkl")

sklearn_results = {
    "regression": {
        "time":  time_reg,
        "mae":   mae_reg,
        "rmse":  rmse_reg,
        "r2":    r2_reg
    },
    "classification": {
        "time":     time_clf,
        "accuracy": acc_clf,
        "f1":       f1_clf
    },
}

import json
with open("sklearn_results.json", "w") as f:
    json.dump(sklearn_results, f, indent=2)
