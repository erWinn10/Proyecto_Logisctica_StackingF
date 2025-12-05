# -*- coding: utf-8 -*-
"""
Script de Búsqueda de Hiperparámetros (Tuning) - VERSIÓN CIENTÍFICA (INTENSIVA).
OBJETIVO: Encontrar parámetros óptimos con búsqueda profunda (50 iteraciones).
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

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
# ---------------------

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
    """Genera características temporales cíclicas (Igual que en el pipeline)."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    # Transformación Cíclica
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    return df

def make_logistics_features(df):
    """Genera ratios de negocio clave (Igual que en el pipeline)."""
    df = df.copy()
    epsilon = 1e-6
    # Requiere que existan las columnas base creadas previamente
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
    if 'Stock_Actual_t-1' in df.columns and 'Precio_Unitario' in df.columns:
        df['Inventory_Value'] = df['Stock_Actual_t-1'] * df['Precio_Unitario']
    return df

def run_search(estimator, param_dist, X, y, cv, n_iter=100):
    """Función auxiliar para ejecutar RandomizedSearchCV"""
    random_search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    start_time = time.time()
    random_search.fit(X, y)
    end_time = time.time()
    
    print(f"Búsqueda completada en {end_time - start_time:.2f} segundos.")
    
    best_score = -random_search.best_score_
    best_params = random_search.best_params_
    
    return best_score, best_params


def main():
    # --- Carga y preparación ---
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. Feature Engineering (IGUAL AL PIPELINE) ---
    
    # A. Fechas
    df = make_date_features(df)

    # B. Lags
    base_cols_for_lags = [c for c in ["Ventas", "Stock_Actual", "Pedido_Emitido"] if c in df.columns]
    df = make_lags(df, cols=base_cols_for_lags, key="ID_Producto", date_col="Fecha")

    # C. Rolling Stats (Tendencias)
    df['Ventas_Roll_Mean_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
    df['Ventas_Roll_Mean_12'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    df['Ventas_Roll_Std_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())

    # D. Features Logísticas (Ratios)
    df = make_logistics_features(df)

    # E. Identidad del Producto (Expanding Mean)
    df['Product_Base_Demand'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).expanding().mean())

    # --- DEFINICIÓN DE FEATURES ACTUALIZADA ---
    features = [
        c
        for c in [
            # Variables Fijas
            "Lead_Time", "MOQ", "Costo_Transporte", "Precio_Unitario", "Fill_Rate",
            
            # Lags Simples
            "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
            "Stock_Actual_t-1", 
            "Pedido_Emitido_t-1",
            
            # Rolling Stats
            "Ventas_Roll_Mean_4", 
            "Ventas_Roll_Mean_12",
            "Ventas_Roll_Std_4",
            
            # NUEVAS FEATURES (Del Paper/Pipeline)
            "Month_sin", "Month_cos", "Week_sin", "Week_cos",
            "Weeks_of_Supply", "Inventory_Value",
            "Product_Base_Demand"
        ]
        if c in df.columns
    ]
    
    target = "Pedido_Emitido"
    needed = features + [target]
    data = df.dropna(subset=needed).copy()

    # --- Split ---
    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_idx = max(1, min(cutoff_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[cutoff_idx - 1]

    train_mask = data["Fecha"] <= cutoff_date
    train = data.loc[train_mask].sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)

    X_tr, y_tr = train[features], train[target]

    print(f"Datos de entrenamiento cargados: {len(X_tr)} filas.")
    print(f"Total features para Tuning: {len(features)}")

    # --- Validación Cruzada Temporal ---
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    # ================================================
    # 1. Afinando Gradient Boosting (GBR) - 50 Iteraciones
    # ================================================
    print("\n--- [INICIO] 1/3: Afinando Gradient Boosting (GBR) ---")
    param_dist_gbr = {
        'n_estimators': randint(500, 1500),     
        'learning_rate': uniform(0.005, 0.05),
        'max_depth': randint(4, 8),             
        'subsample': uniform(0.6, 0.3),
        'min_samples_leaf': randint(10, 30)
    }
    gbr = GradientBoostingRegressor(random_state=42)
    # AQUI CAMBIAMOS A n_iter=50
    score_gbr, params_gbr = run_search(gbr, param_dist_gbr, X_tr, y_tr, tscv, n_iter=100)
    results['GBR'] = (score_gbr, params_gbr)
    print("--- [FIN] 1/3: GBR ---")


    # ================================================
    # 2. Afinando Random Forest (RF) - 50 Iteraciones
    # ================================================
    print("\n--- [INICIO] 2/3: Afinando Random Forest (RF) ---")
    param_dist_rf = {
        'n_estimators': randint(500, 1000),
        'max_depth': randint(12, 25),          
        'min_samples_leaf': randint(2, 10),
        'max_features': uniform(0.25, 0.45)    
    }
    rf = RandomForestRegressor(random_state=42, n_jobs=1) 
    # AQUI CAMBIAMOS A n_iter=50
    score_rf, params_rf = run_search(rf, param_dist_rf, X_tr, y_tr, tscv, n_iter=100)
    results['RF'] = (score_rf, params_rf)
    print("--- [FIN] 2/3: RF ---")


    # ================================================
    # 3. Afinando SVR (con Pipeline) - 50 Iteraciones
    # ================================================
    print("\n--- [INICIO] 3/3: Afinando SVR (con Pipeline) ---")
    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf', gamma='scale'))
    ])
    
    param_dist_svr = {
        'svr__C': uniform(50.0, 400.0),        
        'svr__epsilon': uniform(0.001, 0.1)
    }
    
    # AQUI CAMBIAMOS A n_iter=50
    score_svr, params_svr = run_search(svr_pipe, param_dist_svr, X_tr, y_tr, tscv, n_iter=100)
    results['SVR'] = (score_svr, params_svr)
    print("--- [FIN] 3/3: SVR ---")


    # ================================================
    # 4. Resumen Final
    # ================================================
    print("\n\n=======================================================")
    print("      BÚSQUEDA EXTENSA COMPLETADA    ")
    print("=======================================================")
    print("Copia y pega estos parámetros en 'pipeline_stack1_full.py'\n")

    # --- RF ---
    print("--- RF ---")
    print(f"Mejor RMSE (CV): {results['RF'][0]:.4f}")
    print("def RF():\n    return RandomForestRegressor(")
    print("        random_state=42, n_jobs=-1,")
    for p, v in results['RF'][1].items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")

    # --- GBR ---
    print("--- GBR ---")
    print(f"Mejor RMSE (CV): {results['GBR'][0]:.4f}")
    print("def GBR():\n    return GradientBoostingRegressor(")
    print("        random_state=42,")
    for p, v in results['GBR'][1].items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")

    # --- SVR ---
    print("--- SVR ---")
    print(f"Mejor RMSE (CV): {results['SVR'][0]:.4f}")
    print("def SVR_base():\n    return Pipeline(")
    print("        steps=[")
    print("            ('scaler', StandardScaler(with_mean=True, with_std=True)),")
    print("            ('svr', SVR(")
    print("                kernel='rbf', gamma='scale',")
    for p, v in results['SVR'][1].items():
        param_name = p.split('__')[1]
        print(f"                {param_name}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("            ))")
    print("        ]")
    print("    )\n")


if __name__ == "__main__":
    main()