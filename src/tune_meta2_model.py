# -*- coding: utf-8 -*-
"""
Script de Búsqueda de Hiperparámetros (Tuning) para el META-MODELO del STACK 2 .
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

# --- Valores Fijos ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
N_ITER_RANDOM = 3000  # Iteraciones para el Meta (XGBoost es rápido)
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
    key = "ID_Producto"
    for col in ["Stock_Actual", "Ventas"]:
        if col in df.columns:
            for L in [1, 2, 3, 4]:
                df[f"{col}_t-{L}"] = df.groupby(key)[col].shift(L)
    
    if "Ventas" in df.columns:
        df['Ventas_Roll_Mean_4'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        df['Ventas_Roll_Mean_12'] = df.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    
    # 3. Ratios
    epsilon = 1e-6
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
        df['Turnover_Ratio'] = df['Ventas_Roll_Mean_4'] / (df['Stock_Actual_t-1'] + epsilon)
        
    return df

# ========= Model Builders Base (TUS PARÁMETROS CIENTÍFICOS) =========
def RF():
    return RandomForestRegressor(
        random_state=42, n_jobs=-1,
        # Resultado Tuning 
        max_depth=29,
        max_features=0.9781719862535517,
        min_samples_leaf=2,
        n_estimators=215,
    )

def LGBM():
    return LGBMRegressor(
        random_state=42, n_jobs=-1, verbose=-1,
        # Resultado Tuning 
        colsample_bytree=0.8783896824374792,
        learning_rate=0.025642061910321017,
        max_depth=14,
        n_estimators=321,
        num_leaves=20,
        subsample=0.7769408918924418,
    )

def CAT():
    return CatBoostRegressor(
        random_state=42, loss_function='RMSE', verbose=False, allow_writing_files=False,
        # Resultado Tuning 
        depth=4,
        l2_leaf_reg=7.059599747810114,
        learning_rate=0.08439192211522155,
        n_estimators=340,
    )

# ========= Utilidades (OOF Honesto) =========
def oof_predictions(model_builder, X, y, tscv, fit_params={}):
    print(f"Generando OOF para: {model_builder.__name__}...")
    start_time = time.time()
    oof = np.full(len(X), np.nan, dtype=float)
    
    is_catboost = "CatBoost" in str(model_builder)
    
    for i, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        if is_catboost and (i == 0): print(f"      ... Fold 1/{tscv.get_n_splits()}")
        
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        
        m = model_builder()
        m.fit(Xtr, ytr, **fit_params) 
        oof[va_idx] = m.predict(Xva)
        
    end_time = time.time()
    print(f"OOF completado en {end_time - start_time:.2f}s")
    return oof

def main():
    print(f"Cargando datos: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 1. Feature Engineering
    print("Generando Features Científicas...")
    df = make_complete_features(df)

    # 2. Definir Features y Target
    target = "Stock_Actual"
    feats_num = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion", "Descuento", "Costo_Transporte", "Feriado",
        "Stock_Actual_t-1", "Ventas_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos",
        "Weeks_of_Supply", "Turnover_Ratio"
    ]
    feats_cat = ["Categoria", "Proveedor", "Canal_Venta"]
    all_cols = feats_num + feats_cat + [target]
    
    df = df.dropna(subset=[c for c in all_cols if c in df.columns]).reset_index(drop=True)
    
    # 3. Split
    unique_dates = np.sort(df["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    train = df[df["Fecha"] <= cutoff_date].copy()
    
    # 4. Datasets (RF vs Boosters)
    train_rf = train.copy()
    for c in feats_cat:
        if c in train_rf.columns:
            train_rf[c] = train_rf[c].astype('category').cat.codes
            
    X_rf = train_rf[[c for c in feats_num + feats_cat if c in train_rf.columns]]
    y_rf = train_rf[target]
    
    train_boost = train.copy()
    cat_feat_names = []
    for c in feats_cat:
        if c in train_boost.columns:
            train_boost[c] = train_boost[c].astype('category')
            cat_feat_names.append(c)
    X_boost = train_boost[X_rf.columns]
    y_boost = train_boost[target]

    print(f"Train size: {len(train)} filas.")
    tscv = TimeSeriesSplit(n_splits=5)
    
    # PASO 1: OOF
    print("\n--- [PASO 1] Generando OOF (Nivel 1) ---")
    fit_params_lgbm = {'categorical_feature': cat_feat_names}
    fit_params_cat = {'cat_features': cat_feat_names}
    
    oof_rf = oof_predictions(RF, X_rf, y_rf, tscv)
    oof_lgbm = oof_predictions(LGBM, X_boost, y_boost, tscv, fit_params=fit_params_lgbm)
    oof_cat = oof_predictions(CAT, X_boost, y_boost, tscv, fit_params=fit_params_cat)

    Z_tr = pd.DataFrame({"rf": oof_rf, "lgbm": oof_lgbm, "cat": oof_cat}, index=X_rf.index)
    
    # Filtro Honestidad
    valid_idx = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_idx]
    y_tr_clean = y_rf.loc[valid_idx]
    
    print(f"Datos Meta-Tuning: {len(Z_tr)} -> {len(Z_tr_clean)}")
    
    # PASO 2: Tuning Meta (XGBoost)
    print("\n--- [PASO 2] Afinando Meta-Modelo (XGBoost) ---")
    # Truco: monotone_constraints para forzar coeficientes positivos (tipo Stacking real)
    meta_estimator = XGBRegressor(random_state=42, n_jobs=-1, monotone_constraints='(1, 1, 1)')
    
    param_dist_xgb = {
        'n_estimators': randint(50, 300),
        'learning_rate': uniform(0.01, 0.1),
        'max_depth': randint(2, 5), # Poca profundidad para evitar overfitting sobre los modelos base
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'reg_alpha': uniform(0.0, 5.0),
        'reg_lambda': uniform(0.5, 5.0)
    }
    
    random_search = RandomizedSearchCV(
        estimator=meta_estimator,
        param_distributions=param_dist_xgb,
        n_iter=N_ITER_RANDOM,
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    start_time = time.time()
    random_search.fit(Z_tr_clean, y_tr_clean)
    end_time = time.time()
    
    print(f"Búsqueda completada en {end_time - start_time:.2f} s")

    # Resumen
    best_score = -random_search.best_score_
    best_params = random_search.best_params_
    
    print("\n" + "="*50)
    print(" RESULTADO TUNING META (STACK 2)")
    print("="*50)
    print(f"Mejor RMSE Meta (CV): {best_score:.4f}")
    print("def get_meta_model():\n    return XGBRegressor(")
    print("        random_state=42, n_jobs=-1,")
    print("        monotone_constraints='(1, 1, 1)',")
    for p, v in best_params.items():
        print(f"        {p}=" + (f"'{v}'" if isinstance(v, str) else str(v)) + ",")
    print("    )\n")

if __name__ == "__main__":
    main()