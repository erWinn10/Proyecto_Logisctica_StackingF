# -*- coding: utf-8 -*-
"""
Script de Tuning Stack 3 (Ventas)
Busca hiperparámetros para GBM, SVR y ExtraTrees usando features avanzadas.

"""

import time
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
N_ITER = 100  # Iteraciones de búsqueda
# ---------------------

def make_complete_features(df):
    df = df.copy()
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    
    # 1. Fechas
    df['Month'] = df["Fecha"].dt.month
    df['Week'] = df["Fecha"].dt.isocalendar().week.astype(int)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    
    # 2. Lags & Rolling (ID_Producto)
    key = "ID_Producto"
    for col in ["Ventas", "Stock_Actual"]:
        if col in df.columns:
            for L in [1, 2, 3, 4]:
                df[f"{col}_t-{L}"] = df.groupby(key)[col].shift(L)
    
    if "Ventas" in df.columns:
        df['Ventas_Roll_Mean_4'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        df['Ventas_Roll_Mean_12'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
        df['Ventas_Roll_Std_4'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
        
    return df

def run_search(estimator, param_dist, X, y, cv, n_iter=20):
    print(f"Tuneando {estimator.__class__.__name__}...")
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=1,
        random_state=42
    )
    search.fit(X, y)
    return -search.best_score_, search.best_params_

def main():
    print(f"Cargando: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)
    
    # Feature Engineering
    df = make_complete_features(df)
    
    target = "Ventas"
    
    feats_num = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion", "Descuento", "Costo_Transporte", "Feriado",
        "Ventas_t-1", "Ventas_t-2", "Ventas_t-3", "Stock_Actual_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos"
    ]
    feats_cat = ["Categoria", "Proveedor", "Canal_Venta"]
    
    # Codificación simple para todos (GBM y ET de sklearn no aceptan strings)
    for c in feats_cat:
        if c in df.columns:
            df[c] = df[c].fillna("Desconocido").astype("category").cat.codes
    
    all_cols = feats_num + feats_cat + [target]
    df = df.dropna(subset=[c for c in all_cols if c in df.columns]).reset_index(drop=True)
    
    # Split
    unique_dates = np.sort(df["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    train = df[df["Fecha"] <= cutoff_date].copy()
    X = train[feats_num + feats_cat]
    y = train[target]
    
    print(f"Train size: {len(train)}")
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}
    
    # ============================================
    # 1. Gradient Boosting (GBM)
    # ============================================
    params_gbm = {
        'n_estimators': randint(100, 500),
        'learning_rate': loguniform(0.01, 0.1),
        'max_depth': randint(3, 10),
        'min_samples_leaf': randint(5, 20),
        'subsample': uniform(0.6, 0.4)
    }
    score_gbm, best_gbm = run_search(
        GradientBoostingRegressor(random_state=42),
        params_gbm, X, y, tscv, n_iter=N_ITER
    )
    results['GBM'] = (score_gbm, best_gbm)
    
    # ============================================
    # 2. Extra Trees (ET)
    # ============================================
    params_et = {
        'n_estimators': randint(100, 500),
        'max_depth': randint(10, 30),
        'min_samples_leaf': randint(2, 10),
        'max_features': uniform(0.6, 0.4)
    }
    score_et, best_et = run_search(
        ExtraTreesRegressor(random_state=42, n_jobs=-1),
        params_et, X, y, tscv, n_iter=N_ITER
    )
    results['ET'] = (score_et, best_et)
    
    # ============================================
    # 3. SVR (Pipeline)
    # ============================================
    params_svr = {
        'svr__C': loguniform(1, 100),
        'svr__epsilon': uniform(0.01, 0.5)
    }
    pipe_svr = Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf'))])
    
    score_svr, best_svr = run_search(
        pipe_svr, params_svr, X, y, tscv, n_iter=20
    )
    results['SVR'] = (score_svr, best_svr)
    
    # ============================================
    # RESUMEN
    # ============================================
    print("\n" + "="*50)
    print(" RESULTADOS TUNING STACK 3")
    print("="*50)
    
    print(f"GBM RMSE: {results['GBM'][0]:.4f}")
    print(f"def GBM(): return GradientBoostingRegressor(random_state=42, **{results['GBM'][1]})")
    print("-" * 30)
    
    print(f"ET RMSE: {results['ET'][0]:.4f}")
    print(f"def ET(): return ExtraTreesRegressor(random_state=42, n_jobs=-1, **{results['ET'][1]})")
    print("-" * 30)
    
    # SVR params cleaning
    svr_c = results['SVR'][1]['svr__C']
    svr_eps = results['SVR'][1]['svr__epsilon']
    print(f"SVR RMSE: {results['SVR'][0]:.4f}")
    print(f"def SVR_base(): return Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf', C={svr_c}, epsilon={svr_eps}))])")

if __name__ == "__main__":
    main()