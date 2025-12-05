# -*- coding: utf-8 -*-
"""
Stack 3 – Distribución / Ventas
Importancia de modelos base en el meta-modelo XGBoost

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import XGBRegressor

# =========================================
# 1️⃣ Cargar predicciones de TRAIN
# =========================================
df = pd.read_csv("predictions/pred_stack3_train.csv")

cols_needed = [
    "Ventas_true",
    "pred_gbm",
    "pred_svr",
    "pred_mlp",
]
for c in cols_needed:
    if c not in df.columns:
        raise ValueError(
            f"Falta la columna '{c}' en predictions/pred_stack3_train.csv "
            "(ejecuta primero pipeline_stack3_full.py y asegúrate de que guarde el CSV de train)."
        )

y = df["Ventas_true"].values
X = df[["pred_gbm", "pred_svr", "pred_mlp"]].values

print(f"✅ Datos para meta-importancia cargados: {len(df)} filas")

# =========================================
# 2️⃣ Entrenar XGBoost meta (solo para análisis)
#     Features = predicciones GBM, SVR, MLP
# =========================================
meta = XGBRegressor(
    n_estimators=400,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
)

meta.fit(X, y)

importances = meta.feature_importances_
feat_names = ["GBM", "SVR", "MLP"]

# Normalizamos a porcentaje
importances_pct = 100.0 * importances / np.sum(importances)

print("\nImportancia relativa de cada modelo base en el meta-modelo:")
for name, imp in zip(feat_names, importances_pct):
    print(f"- {name}: {imp:.2f} %")

# =========================================
# 3️⃣ Gráfico de barras – Importancia de modelos base
# =========================================
Path("plots").mkdir(exist_ok=True)

plt.figure(figsize=(6, 4))
plt.bar(feat_names, importances_pct)
plt.ylabel("Importancia relativa (%)")
plt.title("Stack 3 – Importancia de modelos base en el meta-modelo XGBoost")

for i, v in enumerate(importances_pct):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)

plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/stack3_meta_importance.png", dpi=150)
plt.close()

print("📊 Gráfico guardado en: plots/stack3_meta_importance.png")
