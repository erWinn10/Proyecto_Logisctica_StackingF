# -*- coding: utf-8 -*-
"""
Script de Búsqueda de Hiperparámetros (Tuning) para el STACK 2 (Inventario)
USA RandomizedSearchCV sobre features enriquecidas (Fechas, Ratios, Rolling).

Encuentra la mejor combinación de hiperparámetros para:
1. RandomForestRegressor (RF)
2. LightGBM (LGBM)
3. CatBoostRegressor (CAT)

"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
N_ITER_FAST = 50 # RF/LGBM (Ajustado para no tardar tanto con más features)
N_ITER_SLOW = 30 # CatBoost
# ---------------------

# ========= FEATURE ENGINEERING (Igual al Pipeline) =========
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
    
    # 2. Lags & Rolling
    # (Simplificado para tuning: generamos todo de una vez)
    key = "ID_Producto"
    
    # Lags de Stock y Ventas
    for col in ["Stock_Actual", "Ventas"]:
        if col in df.columns:
            for L in [1, 2, 3, 4]:
                df[f"{col}_t-{L}"] = df.groupby(key)[col].shift(L)
    
    # Rolling de Ventas
    if "Ventas" in df.columns:
        df['Ventas_Roll_Mean_4'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        df['Ventas_Roll_Mean_12'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    
    # 3. Ratios Logísticos
    epsilon = 1e-6
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
        df['Turnover_Ratio'] = df['Ventas_Roll_Mean_4'] / (df['Stock_Actual_t-1'] + epsilon)
        
    return df

def run_search(estimator, param_dist, X, y, cv, n_iter=20, fit_params={}):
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
    
    print(f"Iniciando búsqueda con {n_iter} iteraciones para {estimator.__class__.__name__}...")
    start_time = time.time()
    
    random_search.fit(X, y, **fit_params)
    
    end_time = time.time()
    
    print(f"Búsqueda completada en {end_time - start_time:.2f} segundos.")
    
    best_score = -random_search.best_score_
    best_params = random_search.best_params_
    
    return best_score, best_params


def main():
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. Generar Features CIENTÍFICAS ---
    print("Generando features avanzadas...")
    df = make_complete_features(df)

    # --- 2. Definir Features y Target ---
    target = "Stock_Actual"
    
    # Base original + Nuevas generadas
    feats_num = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion", "Descuento", "Costo_Transporte", "Feriado",
        "Stock_Actual_t-1", "Ventas_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos",
        "Weeks_of_Supply", "Turnover_Ratio"
    ]
    feats_cat = ["Categoria", "Proveedor", "Canal_Venta"]
    
    all_cols = feats_num + feats_cat + [target]
    
    # Limpieza
    df = df.dropna(subset=[c for c in all_cols if c in df.columns]).reset_index(drop=True)
    
    # --- 3. Split (Solo Train para Tuning) ---
    unique_dates = np.sort(df["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    train = df[df["Fecha"] <= cutoff_date].copy()
    print(f"Datos de entrenamiento para tuning: {len(train)} filas.")

    # --- 4. Preparación de Datasets (RF vs Boosters) ---
    
    # Dataset RF (Todo numérico)
    train_rf = train.copy()
    for c in feats_cat:
        if c in train_rf.columns:
            train_rf[c] = train_rf[c].astype('category').cat.codes
    
    X_rf = train_rf[[c for c in feats_num + feats_cat if c in train_rf.columns]]
    y_rf = train_rf[target]
    
    # Dataset Boosters (Categóricas nativas)
    train_boost = train.copy()
    cat_feat_names = []
    for c in feats_cat:
        if c in train_boost.columns:
            train_boost[c] = train_boost[c].astype('category')
            cat_feat_names.append(c)
            
    X_boost = train_boost[X_rf.columns] # Mismo orden de columnas
    y_boost = train_boost[target]

    # --- 5. Tuning ---
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    # RF
    print("\n--- [INICIO] 1/3: Afinando Random Forest (RF) ---")
    param_dist_rf = {
        'n_estimators': randint(100, 400),
        'max_depth': randint(15, 30), # Profundidad alta para capturar stock
        'min_samples_leaf': randint(2, 10),
        'max_features': uniform(0.4, 0.6)
    }
    rf = RandomForestRegressor(random_state=42, n_jobs=-1) 
    score_rf, params_rf = run_search(rf, param_dist_rf, X_rf, y_rf, tscv, n_iter=N_ITER_FAST)
    results['RF'] = (score_rf, params_rf)

    # LGBM
    print("\n--- [INICIO] 2/3: Afinando LightGBM (LGBM) ---")
    param_dist_lgbm = {
        'n_estimators': randint(200, 600),
        'learning_rate': loguniform(0.01, 0.1),
        'num_leaves': randint(20, 100),
        'max_depth': randint(5, 20),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4)
    }
    lgbm = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
    # fit_params para categóricas
    fit_params_lgbm = {'categorical_feature': cat_feat_names}
    
    score_lgbm, params_lgbm = run_search(
        lgbm, param_dist_lgbm, X_boost, y_boost, tscv, n_iter=N_ITER_FAST, fit_params=fit_params_lgbm
    )
    results['LGBM'] = (score_lgbm, params_lgbm)

    # CAT
    print("\n--- [INICIO] 3/3: Afinando CatBoost (CAT) ---")
    param_dist_cat = {
        'n_estimators': randint(300, 800),
        'learning_rate': loguniform(0.01, 0.1),
        'depth': randint(4, 10),
        'l2_leaf_reg': uniform(1, 10)
    }
    cat = CatBoostRegressor(random_state=42, loss_function='RMSE', verbose=False, allow_writing_files=False)
    fit_params_cat = {'cat_features': cat_feat_names}
    
    score_cat, params_cat = run_search(cat, param_dist_cat, X_boost, y_boost, tscv, n_iter=N_ITER_SLOW, fit_params=fit_params_cat)
    results['CAT'] = (score_cat, params_cat)

    # Resumen
    print("\n\n=======================================================")
    print("      BÚSQUEDA STACK 2 COMPLETADA      ")
    print("=======================================================")
    
    print("--- RF ---")
    print(f"Mejor RMSE (CV): {results['RF'][0]:.4f}")
    print("def RF():\n    return RandomForestRegressor(")
    print("        random_state=42, n_jobs=-1,")
    for p, v in results['RF'][1].items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")

    print("--- LGBM ---")
    print(f"Mejor RMSE (CV): {results['LGBM'][0]:.4f}")
    print("def LGBM():\n    return LGBMRegressor(")
    print("        random_state=42, n_jobs=-1, verbose=-1,")
    for p, v in results['LGBM'][1].items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")

    print("--- CAT ---")
    print(f"Mejor RMSE (CV): {results['CAT'][0]:.4f}")
    print("def CAT():\n    return CatBoostRegressor(")
    print("        random_state=42, loss_function='RMSE', verbose=False, allow_writing_files=False,")
    for p, v in results['CAT'][1].items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")


if __name__ == "__main__":
    main()