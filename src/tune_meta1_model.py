# -*- coding: utf-8 -*-
"""
Script de Búsqueda de Hiperparámetros para el META-MODELO (STACK 1).
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
N_ITER_RANDOM = 10000  # 100 es suficiente para XGBoost (es rápido), sube a 500 si quieres
# ---------------------

# ========= UTILIDADES =========

def make_lags(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    """Genera lags para asegurar que existan las features t-1, t-2..."""
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    for c in cols:
        for L in lags:
            d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
    return d

def make_date_features(df, date_col="Fecha"):
    """Genera características temporales cíclicas."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    return df

def make_logistics_features(df):
    """Genera ratios de negocio clave."""
    df = df.copy()
    epsilon = 1e-6
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
    if 'Stock_Actual_t-1' in df.columns and 'Precio_Unitario' in df.columns:
        df['Inventory_Value'] = df['Stock_Actual_t-1'] * df['Precio_Unitario']
    return df

def oof_predictions(model_builder, X, y, tscv):
    """Genera predicciones OOF honestas. Deja NaNs al inicio."""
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
    print(f"OOF para {model_builder.__name__} completado en {end_time - start_time:.2f}s")
    return oof

# ========= Model Builders Base (ACTUALIZADOS CON TUS RESULTADOS) =========

def RF():
    # TUS PARÁMETROS NUEVOS (RMSE ~17.82)
    return RandomForestRegressor(
        random_state=42, n_jobs=-1,
        max_depth=23,
        max_features=0.4942132374212118,
        min_samples_leaf=2,
        n_estimators=656,
    )

def GBR():
    # TUS PARÁMETROS NUEVOS (RMSE ~17.81)
    return GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.018577145790987095,
        max_depth=7,
        min_samples_leaf=14,
        n_estimators=602,
        subsample=0.6256042394981304,
    )

def SVR_base():
    # TUS PARÁMETROS NUEVOS (RMSE ~19.22)
    return Pipeline(
        steps=[
            ('scaler', StandardScaler(with_mean=True, with_std=True)),
            ('svr', SVR(
                kernel='rbf', gamma='scale',
                C=129.8695128633439,
                epsilon=0.05242344384136116,
            ))
        ]
    )

# ========= Pipeline principal de tuning (Meta) =========
def main():
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 1. Feature Engineering (IGUAL AL TUNE_STACK Y PIPELINE)
    # A. Fechas
    df = make_date_features(df)

    # B. Lags
    base_cols_for_lags = [c for c in ["Ventas", "Stock_Actual", "Pedido_Emitido"] if c in df.columns]
    df = make_lags(df, cols=base_cols_for_lags, key="ID_Producto", date_col="Fecha")

    # C. Rolling Features
    df['Ventas_Roll_Mean_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
    df['Ventas_Roll_Mean_12'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    df['Ventas_Roll_Std_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())

    # D. Logistics
    df = make_logistics_features(df)

    # E. Product Identity
    df['Product_Base_Demand'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).expanding().mean())

    # 3. Features CIENTÍFICAS
    features = [
        c for c in [
            # Estáticas / Costos
            "Lead_Time", "MOQ", "Costo_Transporte", "Precio_Unitario", "Fill_Rate", 
            
            # Lags (Pasado)
            "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
            "Stock_Actual_t-1", 
            "Pedido_Emitido_t-1",
            
            # Rolling (Tendencias)
            "Ventas_Roll_Mean_4", 
            "Ventas_Roll_Mean_12",
            "Ventas_Roll_Std_4",
            
            # NUEVAS (Fechas, Ratios, Identidad)
            "Month_sin", "Month_cos", "Week_sin", "Week_cos",
            "Weeks_of_Supply", "Inventory_Value",
            "Product_Base_Demand"
        ] if c in df.columns
    ]
    
    target = "Pedido_Emitido"
    needed = features + [target]
    data = df.dropna(subset=needed).copy()

    # Split
    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]

    train_mask = data["Fecha"] <= cutoff_date
    train = data.loc[train_mask].sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)

    X_tr, y_tr = train[features], train[target]

    print(f"Datos de entrenamiento cargados: {len(X_tr)} filas.")
    print(f"Features usadas: {len(features)}")
    
    tscv = TimeSeriesSplit(n_splits=5)

    # ===================================================
    # PASO 1: Generar dataset de Nivel 1 (Z_tr) HONESTO
    # ===================================================
    print("\n--- [INICIO] PASO 1: Generando dataset OOF (Z_tr) con modelos optimizados ---")
    
    oof_rf = oof_predictions(RF, X_tr, y_tr, tscv)
    oof_gbr = oof_predictions(GBR, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)

    Z_tr = pd.DataFrame({
        "rf": oof_rf, 
        "gbr": oof_gbr, 
        "svr": oof_svr
    }, index=X_tr.index)
    
    # Limpieza de NaNs iniciales (Honestidad temporal)
    print("Filtrando filas iniciales con NaN...")
    valid_indices = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_indices]
    y_tr_clean = y_tr.loc[valid_indices]
    
    print(f"Muestras para Meta-Tuning: {len(Z_tr)} -> {len(Z_tr_clean)}")
    print("--- [FIN] PASO 1: Z_tr limpio creado ---")

    # ===================================================
    # PASO 2: Tunear el Meta-Modelo (XGBoost)
    # ===================================================
    print("\n--- [INICIO] PASO 2: Afinando el Meta-Modelo (XGBoost) ---")
    
    meta_estimator = XGBRegressor(random_state=42, n_jobs=-1, monotone_constraints='(1, 1, 1)')
    
    param_dist_meta = {
        'n_estimators': randint(50, 500),
        'max_depth': randint(2, 6),          # Poca profundidad para meta-modelos
        'learning_rate': uniform(0.01, 0.1),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'reg_alpha': uniform(0.0, 5.0),
        'reg_lambda': uniform(0.5, 5.0)
    }

    random_search = RandomizedSearchCV(
        estimator=meta_estimator,
        param_distributions=param_dist_meta,
        n_iter=N_ITER_RANDOM,
        cv=tscv, 
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    print(f"Ejecutando RandomizedSearchCV... ({N_ITER_RANDOM} iteraciones)")
    start_time = time.time()
    random_search.fit(Z_tr_clean, y_tr_clean)
    end_time = time.time()
    
    print(f"Búsqueda completada en {end_time - start_time:.2f} segundos.")

    # ================================================
    # 3. Resumen Final
    # ================================================
    best_score_meta = -random_search.best_score_
    best_params_meta = random_search.best_params_
    
    print("\n\n=======================================================")
    print("      META-TUNING CIENTÍFICO COMPLETADO       ")
    print("=======================================================")
    print("Copia y pega estos parámetros en tu 'pipeline_stack1_full.py' final\n")
    
    print("--- META (XGBoost) ---")
    print(f"Mejor RMSE del Meta (CV): {best_score_meta:.4f}")
    print("meta = XGBRegressor(")
    print("    random_state=42, n_jobs=-1,")
    print("    monotone_constraints='(1, 1, 1)',")
    for p, v in best_params_meta.items():
        print(f"    {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print(")\n")


if __name__ == "__main__":
    main()