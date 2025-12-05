# -*- coding: utf-8 -*-
"""
Stack 1 – Abastecimiento
Importancia de modelos base en el meta-modelo XGBoost

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import XGBRegressor

# =========================================
# 1️⃣ Cargar predicciones de TRAIN (OOF reentrenado)
# =========================================
df = pd.read_csv("predictions/pred_stack1_train.csv")

cols_needed = [
    "Pedido_Emitido_true",
    "pred_rf",
    "pred_gbr",
    "pred_svr",
]
for c in cols_needed:
    if c not in df.columns:
        raise ValueError(f"Falta la columna '{c}' en predictions/pred_stack1_train.csv")

y = df["Pedido_Emitido_true"].values
X = df[["pred_rf", "pred_gbr", "pred_svr"]].values

print(f"✅ Datos para meta-importancia cargados: {len(df)} filas")

# =========================================
# 2️⃣ Entrenar XGBoost meta (solo para análisis)
#     Features = predicciones RF, GBR, SVR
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
feat_names = ["RF", "GBR", "SVR"]

# Normalizamos a porcentaje
importances_pct = 100.0 * importances / np.sum(importances)

for name, imp in zip(feat_names, importances_pct):
    print(f"- {name}: {imp:.2f} % de importancia")

# =========================================
# 3️⃣ Gráfico de barras – Importancia de modelos base
# =========================================
Path("plots").mkdir(exist_ok=True)

colors = ["#ff7f0e", "#2ca02c", "#d62728"]  # RF = naranja, GBR = verde, SVR = rojo

plt.figure(figsize=(9, 6))
plt.bar(feat_names, importances_pct, color=colors)
plt.ylabel("Importancia relativa (%)")
plt.title("Stack 1 – Importancia de modelos base en el meta-modelo XGBoost")
for i, v in enumerate(importances_pct):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
plt.grid(axis="y", linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/stack1_meta_importance.png", dpi=150)
plt.close()

print("📊 Gráfico guardado en: plots/stack1_meta_importance.png")
