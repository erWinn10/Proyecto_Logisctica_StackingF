# -*- coding: utf-8 -*-
"""
Script de Diagnóstico: Curvas de Aprendizaje (R2) MULTI-IDIOMA.
Genera carpetas separadas para Español e Inglés.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Constantes ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
# Directorio base
BASE_PLOTS_DIR = Path("plots") / "aprendizaje_stack1_scientific"
# ------------------

def set_plot_style():
    """Configuración visual limpia."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'lines.linewidth': 2,
        'lines.markersize': 6,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'figure.figsize': (9, 6),
        'figure.dpi': 150 
    })

# ========= Funciones de Feature Engineering (INTACTAS) =========

def make_lags(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    for c in cols:
        for L in lags:
            d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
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
    if 'Stock_Actual_t-1' in df.columns and 'Precio_Unitario' in df.columns:
        df['Inventory_Value'] = df['Stock_Actual_t-1'] * df['Precio_Unitario']
    return df

# ========= Modelos (INTACTOS) =========

def RF():
    return RandomForestRegressor(
        random_state=42, n_jobs=-1,
        max_depth=23,
        max_features=0.4942132374212118,
        min_samples_leaf=2,
        n_estimators=656,
    )

def GBR():
    return GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.018577145790987095,
        max_depth=7,
        min_samples_leaf=14,
        n_estimators=602,
        subsample=0.6256042394981304,
    )

def SVR_base():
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

def META():
    return XGBRegressor(
        random_state=42, n_jobs=-1,
        monotone_constraints='(1, 1, 1)',
        colsample_bytree=0.8174242358777879,
        learning_rate=0.01689232213451453,
        max_depth=5,
        n_estimators=215,
        reg_alpha=2.771959891834577,
        reg_lambda=2.139004843210548,
        subsample=0.6882272294547771,
    )

# ========= Utilidades Modificadas para Idioma =========

def oof_predictions(model_builder, X, y, tscv):
    # Solo un print genérico para no ensuciar la consola
    # print(f"Generando OOF para: {model_builder.__name__}...")
    oof = np.full(len(X), np.nan, dtype=float)
    for tr_idx, va_idx in tscv.split(X):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        m = model_builder()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    return oof

def plot_learning_curve(estimator, title, xlabel, ylabel, train_legend, val_legend, 
                        X, y, cv, scoring="r2", out_path=None):
    """
    Función modificada para aceptar etiquetas de texto dinámicas (Español/Inglés).
    """
    try:
        train_sizes = np.linspace(0.05, 1.0, 10)
        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            train_sizes=train_sizes, shuffle=False
        )
    except Exception:
        train_sizes = np.linspace(0.2, 1.0, 5)
        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            train_sizes=train_sizes, shuffle=False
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
    bottom_lim = -0.2 if min_score < 0 else 0.0
    plt.ylim(bottom=bottom_lim, top=1.05)

    color_train = "#B22222"
    color_test = "#006400"

    # Usamos las etiquetas pasadas como argumento
    plt.plot(train_sizes_abs, train_scores_mean, 'o-', color=color_train, label=train_legend)
    plt.fill_between(train_sizes_abs, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.15, color=color_train)
    
    plt.plot(train_sizes_abs, test_scores_mean, 's-', color=color_test, label=val_legend)
    plt.fill_between(train_sizes_abs, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.15, color=color_test)
    
    plt.axhline(y=1.0, color='black', linestyle=':', alpha=0.3, linewidth=1)
    plt.axhline(y=0.0, color='black', linewidth=1, linestyle='-')
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor='gray')
    plt.tight_layout()

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150) 
        print(f"   -> Guardado: {out_path.name}")
    else:
        plt.show()
    plt.close()

def main():
    set_plot_style()
    
    print(f"Cargando datos desde: {DATA_FILE_PATH}")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 1. Feature Engineering (Igual que antes)
    df = make_date_features(df, date_col="Fecha")
    base_cols_for_lags = [c for c in ["Ventas", "Stock_Actual", "Pedido_Emitido"] if c in df.columns]
    df = make_lags(df, cols=base_cols_for_lags, key="ID_Producto", date_col="Fecha")
    
    df['Ventas_Roll_Mean_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
    df['Ventas_Roll_Mean_12'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    df['Ventas_Roll_Std_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
    df = make_logistics_features(df)
    df['Product_Base_Demand'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).expanding().mean())

    features = [
        c for c in [
            "Lead_Time", "MOQ", "Costo_Transporte", "Precio_Unitario", "Fill_Rate",
            "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
            "Stock_Actual_t-1", "Pedido_Emitido_t-1",
            "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
            "Month_sin", "Month_cos", "Week_sin", "Week_cos",
            "Weeks_of_Supply", "Inventory_Value",
            "Product_Base_Demand"
        ] if c in df.columns
    ]
    
    target = "Pedido_Emitido"
    data = df.dropna(subset=features + [target]).copy()

    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    train_mask = data["Fecha"] <= unique_dates[cutoff_idx - 1]
    
    train = data.loc[train_mask].sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)
    X_tr, y_tr = train[features], train[target]

    print(f"Datos base listos: {len(X_tr)} filas.")
    tscv = TimeSeriesSplit(n_splits=5)

    # ----------------------------------------------------
    # PREPARAR DATOS DEL STACKING (Solo se hace una vez)
    # ----------------------------------------------------
    print("--- Calculando OOF Predictions para el Meta-Modelo (Espere...) ---")
    oof_rf = oof_predictions(RF, X_tr, y_tr, tscv)
    oof_gbr = oof_predictions(GBR, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)
    
    Z_tr = pd.DataFrame({"rf": oof_rf, "gbr": oof_gbr, "svr": oof_svr}, index=X_tr.index)
    valid_idx = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_idx]
    y_tr_clean = y_tr.loc[valid_idx]
    print("--- Cálculos OOF terminados ---")

    # ----------------------------------------------------
    # CONFIGURACIÓN DE IDIOMAS
    # ----------------------------------------------------
    configs = [
        {
            "lang": "Espanol",
            "folder": BASE_PLOTS_DIR / "espanol",
            "xlabel": "Tamaño del conjunto de entrenamiento",
            "ylabel": "Score R2",
            "train_legend": "R2 (Entrenamiento)",
            "val_legend": "R2 (Validación Cruzada)",
            "titles": {
                "rf": "Curva de Aprendizaje: Random Forest ",
                "gbr": "Curva de Aprendizaje: Gradient Boosting ",
                "svr": "Curva de Aprendizaje: SVR",
                "stack": "Curva de Aprendizaje: Stacking Ensemble"
            }
        },
        {
            "lang": "English",
            "folder": BASE_PLOTS_DIR / "english",
            "xlabel": "Training Set Size",
            "ylabel": "R2 Score",
            "train_legend": "R2 (Training)",
            "val_legend": "R2 (Cross-Validation)",
            "titles": {
                "rf": "Learning Curve: Random Forest ",
                "gbr": "Learning Curve: Gradient Boosting ",
                "svr": "Learning Curve: SVR ",
                "stack": "Learning Curve: Stacking Ensemble "
            }
        }
    ]

    # ----------------------------------------------------
    # BUCLE DE GENERACIÓN (2 IDIOMAS)
    # ----------------------------------------------------
    for cfg in configs:
        print(f"\nGenerando gráficos en: {cfg['lang'].upper()}...")
        print(f"Directorio destino: {cfg['folder']}")
        
        # 1. RF
        plot_learning_curve(
            RF(), cfg["titles"]["rf"], 
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_rf.png"
        )
        
        # 2. GBR
        plot_learning_curve(
            GBR(), cfg["titles"]["gbr"], 
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_gbr.png"
        )
        
        # 3. SVR
        plot_learning_curve(
            SVR_base(), cfg["titles"]["svr"], 
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_svr.png"
        )

        # 4. Ensemble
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