# -*- coding: utf-8 -*-
"""
Script de Diagnóstico: Curvas de Aprendizaje (R2) para STACK 2 (Inventario) MULTI-IDIOMA.

"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

# --- Constantes ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
# Directorio base para guardar las carpetas de idiomas
BASE_PLOTS_DIR = Path("plots") / "aprendizaje_stack2_scientific"
# ------------------

def set_plot_style():
    """Configuración visual profesional."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 2.5,
        'lines.markersize': 7,
        'figure.figsize': (9, 6),
        'figure.dpi': 150, 
        'axes.grid': True,
        'grid.alpha': 0.3
    })

# ========= FEATURE ENGINEERING (Igual al Pipeline) =========
def make_lags_rolling(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    for c in cols:
        for L in lags:
            if c in d.columns:
                d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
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

def make_logistics_features(df):
    df = df.copy()
    epsilon = 1e-6
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Turnover_Ratio'] = df['Ventas_Roll_Mean_4'] / (df['Stock_Actual_t-1'] + epsilon)
    return df

# ========= Modelos (Stack 2 - OPTIMIZADOS =========
def RF():
    return RandomForestRegressor(
        random_state=42, n_jobs=-1,
        max_depth=29,
        max_features=0.9781719862535517,
        min_samples_leaf=2,
        n_estimators=215,
    )

def LGBM():
    return LGBMRegressor(
        random_state=42, n_jobs=-1, verbose=-1,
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
        depth=4,
        l2_leaf_reg=7.059599747810114,
        learning_rate=0.08439192211522155,
        n_estimators=340,
    )

def META():
    return XGBRegressor(
        random_state=42, n_jobs=-1,
        monotone_constraints='(1, 1, 1)',
        colsample_bytree=0.9458855851501209,
        learning_rate=0.016706765154028892,
        max_depth=2,
        n_estimators=209,
        reg_alpha=0.6004535328577559,
        reg_lambda=0.5283150026289836,
        subsample=0.620713377577227,
    )

# ========= Utilidades (CORREGIDA) =========
def oof_predictions(model_builder, X, y, tscv, fit_params={}):
    """Genera predicciones OOF honestas (sin rellenar futuro)."""
    # print(f"Generando OOF para: {model_builder.__name__}...") # Comentado para limpiar output
    oof = np.full(len(X), np.nan, dtype=float)
    
    is_catboost = "CatBoost" in str(model_builder)

    for i, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        if is_catboost and (i % 2 == 0): pass # print(f"   Fold {i+1}...")
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        
        m = model_builder()
        m.fit(Xtr, ytr, **fit_params)
        oof[va_idx] = m.predict(Xva)
        
    return oof

def plot_learning_curve(
    estimator,
    title,
    xlabel, ylabel, train_legend, val_legend, # Nuevos argumentos de texto
    X,
    y,
    cv,
    scoring="r2",
    train_sizes=np.linspace(0.1, 1.0, 10), 
    out_path=None,
    fit_params=None
):
    # print(f"Calculando curva para: {title}...") # Comentado para limpiar output
    
    try:
        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            train_sizes=train_sizes, shuffle=False,
            fit_params=fit_params
        )
    except Exception as e:
        print(f"Advertencia ({title}): {e}. Reintentando con menos puntos...")
        train_sizes = np.linspace(0.2, 1.0, 5)
        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            train_sizes=train_sizes, shuffle=False,
            fit_params=fit_params
        )

    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(9, 6))
    plt.title(title, fontweight='bold', pad=15)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    
    plt.xlim(left=0, right=train_sizes_abs[-1] * 1.05)
    
    min_score = min(np.min(train_scores_mean), np.min(test_scores_mean))
    bottom_lim = -0.2 if min_score < 0 else 0.4
    plt.ylim(bottom=bottom_lim, top=1.05)

    color_train = "#B22222"
    color_test = "#006400"

    plt.plot(train_sizes_abs, train_scores_mean, 'o-', color=color_train, 
             label=train_legend, markeredgecolor='white', markeredgewidth=1.5)
    plt.fill_between(train_sizes_abs, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.15, color=color_train)

    plt.plot(train_sizes_abs, test_scores_mean, 's-', color=color_test, 
             label=val_legend, markeredgecolor='white', markeredgewidth=1.5)
    plt.fill_between(train_sizes_abs, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.15, color=color_test)
    
    plt.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5)
    plt.axhline(y=0.0, color='black', linewidth=1, linestyle='-')
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor='gray')
    plt.tight_layout()

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150) 
        # print(f"Guardando gráfico en: {out_path}")
    plt.close()


def main():
    set_plot_style()
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. GENERAR FEATURES (Científicas) ---
    print("Generando Features Avanzadas...")
    df = make_date_features(df, date_col="Fecha")
    lag_candidates = ["Stock_Actual", "Ventas"]
    df = make_lags_rolling(df, cols=lag_candidates, key="ID_Producto", date_col="Fecha")
    df = make_logistics_features(df)

    # --- 2. DEFINIR FEATURES ---
    target = "Stock_Actual"
    base_features = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion",
        "Descuento", "Costo_Transporte", "Feriado",
        "Categoria", "Proveedor", "Canal_Venta"
    ]
    eng_features = [
        "Stock_Actual_t-1", "Ventas_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos",
        "Weeks_of_Supply", "Turnover_Ratio"
    ]
    features = [c for c in base_features + eng_features if c in df.columns]
    needed = features + [target]
    
    print("Preparando datos (Numéricos y Categóricos)...")
    categorical_cols = ["Categoria", "Proveedor", "Canal_Venta"]
    cat_features_names = [c for c in categorical_cols if c in features]
    
    # Versión Boosters
    for col in cat_features_names:
        df[col] = df[col].fillna("Desconocido")
        df[col] = df[col].astype('category')
    
    # Versión RF
    df_rf = df.copy()
    for col in cat_features_names:
        df_rf[col] = df_rf[col].cat.codes

    # Split
    data_rf = df_rf.dropna(subset=needed).copy().reset_index(drop=True)
    data_boosters = df.dropna(subset=needed).copy().reset_index(drop=True)

    unique_dates = np.sort(data_rf["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    # Datos entrenamiento
    train_rf = data_rf.loc[data_rf["Fecha"] <= cutoff_date].reset_index(drop=True)
    X_tr_rf, y_tr_rf = train_rf[features], train_rf[target]

    train_boost = data_boosters.loc[data_boosters["Fecha"] <= cutoff_date].reset_index(drop=True)
    X_tr_boost, y_tr_boost = train_boost[features], train_boost[target]

    print(f"Datos de entrenamiento cargados: {len(X_tr_rf)} filas.")
    print(f"Features: {len(features)}")
    
    tscv = TimeSeriesSplit(n_splits=5)
    fit_params_boosters = {'categorical_feature': cat_features_names}
    fit_params_catboost = {'cat_features': cat_features_names}

    # -----------------------------------------------------------
    # PRE-CÁLCULO DE OOF (Para no repetir en cada idioma)
    # -----------------------------------------------------------
    print("\n--- Calculando OOF Predictions para el Meta-Modelo (Espere...) ---")
    oof_rf = oof_predictions(RF, X_tr_rf, y_tr_rf, tscv)
    oof_lgbm = oof_predictions(LGBM, X_tr_boost, y_tr_boost, tscv, fit_params=fit_params_boosters)
    oof_cat = oof_predictions(CAT, X_tr_boost, y_tr_boost, tscv, fit_params=fit_params_catboost)

    Z_tr = pd.DataFrame({"rf": oof_rf, "lgbm": oof_lgbm, "cat": oof_cat}, index=X_tr_rf.index)
    
    # Filtrado Honesto
    valid_idx = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_idx]
    y_tr_clean = y_tr_rf.loc[valid_idx]
    print(f"Datos OOF listos: {len(Z_tr)} -> {len(Z_tr_clean)}")

    # -----------------------------------------------------------
    # CONFIGURACIÓN DE IDIOMAS
    # -----------------------------------------------------------
    configs = [
        {
            "lang": "Espanol",
            "folder": BASE_PLOTS_DIR / "espanol",
            "xlabel": "Tamaño del Conjunto de Entrenamiento",
            "ylabel": "Score $R^2$",
            "train_legend": "R2 (Entrenamiento)",
            "val_legend": "R2 (Validación Cruzada)",
            "titles": {
                "rf": "Curva de Aprendizaje: Random Forest",
                "lgbm": "Curva de Aprendizaje: LightGBM",
                "cat": "Curva de Aprendizaje: CatBoost",
                "stack": "Curva de Aprendizaje: Stacking Ensemble"
            }
        },
        {
            "lang": "English",
            "folder": BASE_PLOTS_DIR / "english",
            "xlabel": "Training Set Size",
            "ylabel": "$R^2$ Score",
            "train_legend": "R2 (Training)",
            "val_legend": "R2 (Cross-Validation)",
            "titles": {
                "rf": "Learning Curve: Random Forest",
                "lgbm": "Learning Curve: LightGBM",
                "cat": "Learning Curve: CatBoost",
                "stack": "Learning Curve: Stacking Ensemble"
            }
        }
    ]

    # -----------------------------------------------------------
    # BUCLE DE GENERACIÓN DE GRÁFICOS
    # -----------------------------------------------------------
    for cfg in configs:
        print(f"\nGenerando gráficos en: {cfg['lang'].upper()}...")
        print(f"Directorio destino: {cfg['folder']}")
        
        # --- 1. RF ---
        plot_learning_curve(
            RF(), cfg["titles"]["rf"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr_rf, y_tr_rf, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_rf.png"
        )
        
        # --- 2. LGBM ---
        plot_learning_curve(
            LGBM(), cfg["titles"]["lgbm"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr_boost, y_tr_boost, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_lgbm.png",
            fit_params=fit_params_boosters
        )
        
        # --- 3. CatBoost ---
        plot_learning_curve(
            CAT(), cfg["titles"]["cat"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr_boost, y_tr_boost, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_cat.png",
            fit_params=fit_params_catboost
        )

        # --- 4. Ensemble (Stacking) ---
        plot_learning_curve(
            META(), cfg["titles"]["stack"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            Z_tr_clean, y_tr_clean, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_ensemble.png"
        )

    print("\n" + "="*50)
    print("✅ ¡PROCESO COMPLETADO!")
    print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")
    print("="*50)

if __name__ == "__main__":
    main()