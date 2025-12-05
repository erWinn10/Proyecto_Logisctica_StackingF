# -*- coding: utf-8 -*-
"""
Script de Tuning Meta-Modelo Stack 3 - VENTAS.
Arquitectura: [GBM + SVR + ExtraTrees] -> [XGBoost LINEAR].

"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
N_ITER_RANDOM = 50000 
# ---------------------

# ========= FEATURE ENGINEERING (Igual al Pipeline) =========
def make_lags_rolling(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    
    # 1. Lags Simples
    for c in cols:
        for L in lags:
            if c in d.columns:
                d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
    
    # 2. Rolling Stats
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
        d['Ventas_Roll_Std_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
    
    return d

def make_date_features(df, date_col="Fecha"):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    return df

# ========= MODELOS BASE (Resultados Tuning) =========
def GBM():
    # RMSE: 7.1018
    return GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.01999301582833818,
        max_depth=3,
        min_samples_leaf=12,
        n_estimators=180,
        subsample=0.706712405710114
    )

def SVR_base():
    # RMSE: 7.8616
    return Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('svr', SVR(
            kernel='rbf',
            C=2.5081156860452323,
            epsilon=0.2671172192068058,
            gamma='scale' # Default
        ))
    ])

def ET():
    # RMSE: 7.0816
    return ExtraTreesRegressor(
        random_state=42, n_jobs=-1,
        max_depth=21,
        max_features=0.7323592099410596,
        min_samples_leaf=9,
        n_estimators=161,
        bootstrap=True # Asumido por defecto o del tuning
    )

# ========= Utilidades =========
def oof_predictions(model_builder, X, y, tscv):
    print(f"Generando OOF para: {model_builder.__name__}...")
    start_time = time.time()
    oof = np.full(len(X), np.nan, dtype=float)
    for tr_idx, va_idx in tscv.split(X):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        m = model_builder()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    end_time = time.time()
    print(f"Listo en {end_time - start_time:.2f}s")
    return oof

def main():
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. FEATURE ENGINEERING CIENTÍFICO ---
    print("Generando Features Avanzadas...")
    df = make_date_features(df, date_col="Fecha")
    # Generar Lags para Ventas y Stock
    df = make_lags_rolling(df, cols=["Ventas", "Stock_Actual"], key="ID_Producto", date_col="Fecha")

    # --- 2. DEFINICIÓN DE COLUMNAS ---
    target = "Ventas"
    
    base_features = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion",
        "Descuento", "Costo_Transporte", "Feriado",
        "Categoria", "Proveedor", "Canal_Venta"
    ]
    
    eng_features = [
        "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
        "Stock_Actual_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos"
    ]
    
    features = [c for c in base_features + eng_features if c in df.columns]
    needed = features + [target]
    
    # Codificación Categóricas (Numérica para todos)
    print("Codificando categóricas a números...")
    for col in ["Categoria", "Proveedor", "Canal_Venta"]:
        if col in df.columns:
            df[col] = df[col].fillna("Desconocido").astype("category").cat.codes

    # Limpieza y Split
    data = df.dropna(subset=needed).copy().reset_index(drop=True)
    
    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]

    train = data.loc[data["Fecha"] <= cutoff_date].reset_index(drop=True)
    X_tr, y_tr = train[features], train[target]
    
    print(f"Datos de entrenamiento: {len(X_tr)} filas.")
    print(f"Features Totales: {len(features)}")
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    # PASO 1: Generar OOF
    print("\n--- [INICIO] Generando OOF (GBM + SVR + ET) ---")
    oof_gbm = oof_predictions(GBM, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)
    oof_et  = oof_predictions(ET, X_tr, y_tr, tscv)

    Z_tr = pd.DataFrame({
        "gbm": oof_gbm, 
        "svr": oof_svr, 
        "et": oof_et
    }, index=X_tr.index)
    
    print("Filtrando datos sin historial...")
    valid_idx = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_idx]
    y_tr_clean = y_tr.loc[valid_idx]
    
    print(f"Muestras válidas para Meta-Modelo: {len(Z_tr_clean)}")
    
    # PASO 2: Tunear Meta-Modelo (Modo GBLINEAR)
    print("\n--- [INICIO] Afinando Meta-XGBoost (Modo Linear) ---")
    
    meta_estimator = XGBRegressor(
        random_state=42, 
        n_jobs=-1,
        booster='gblinear'
    )
    
    param_dist_xgb = {
        'reg_lambda': uniform(0.0, 15.0),
        'reg_alpha': uniform(0.0, 10.0),
        'learning_rate': uniform(0.01, 0.5), # Entre 0.01 y 0.51
        'feature_selector': ['cyclic', 'shuffle'],
        'updater': ['shotgun', 'coord_descent']
    }
    
    search = RandomizedSearchCV(
        estimator=meta_estimator,
        param_distributions=param_dist_xgb,
        n_iter=N_ITER_RANDOM, 
        cv=tscv, 
        scoring='neg_root_mean_squared_error',
        n_jobs=-1, 
        random_state=42, 
        verbose=1
    )
    
    print(f"Ejecutando RandomizedSearchCV... ({N_ITER_RANDOM} iteraciones)")
    start_time = time.time()
    search.fit(Z_tr_clean, y_tr_clean)
    end_time = time.time()
    
    print(f"Búsqueda completada en {end_time - start_time:.2f} segundos.")
    
    print("\n=== RESULTADOS META (XGBoost Linear) ===")
    print(f"Mejor RMSE: {-search.best_score_:.4f}")
    print("def META():\n    return XGBRegressor(")
    print("        random_state=42, n_jobs=-1,")
    print("        booster='gblinear',")
    for p, v in search.best_params_.items():
        val = f"'{v}'" if isinstance(v, str) else str(v)
        print(f"        {p}={val},")
    print("    )\n")
    
    # Opcional: Ver qué pesos asignó
    if hasattr(search.best_estimator_, 'coef_'):
        print("Pesos aproximados del modelo lineal:", search.best_estimator_.coef_)

if __name__ == "__main__":
    main()