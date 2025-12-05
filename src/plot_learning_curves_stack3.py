# -*- coding: utf-8 -*-
"""
Script de Diagnóstico: Curvas de Aprendizaje (R2) para STACK 3 (Ventas) MULTI-IDIOMA.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import learning_curve, TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Constantes ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
# Directorio base
BASE_PLOTS_DIR = Path("plots") / "aprendizaje_stack3_scientific"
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

# ========= Modelos (Stack 3 - OPTIMIZADOS =========
def GBM():
    return GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.01999301582833818,
        max_depth=3,
        min_samples_leaf=12,
        n_estimators=180,
        subsample=0.706712405710114,
    )

def SVR_base():
    return Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('svr', SVR(
            kernel='rbf',
            C=2.5081156860452323,
            epsilon=0.2671172192068058,
            gamma='scale',
        ))
    ])

def ET():
    return ExtraTreesRegressor(
        random_state=42, n_jobs=-1,
        bootstrap=True,
        max_depth=21,
        max_features=0.7323592099410596,
        min_samples_leaf=9,
        min_samples_split=9,
        n_estimators=161,
    )

def META():
    # XGBoost Linear Optimizado (COINCIDENCIA EXACTA CON PIPELINE)
    return XGBRegressor(
        random_state=42, n_jobs=-1,
        booster='gblinear',
        feature_selector='shuffle',
        # Tus parámetros exactos:
        learning_rate=0.21497864548077056, 
        reg_alpha=1.3692873122686622,
        reg_lambda=0.611204380217481,
        updater='coord_descent',
    )

# ========= Utilidades (CORREGIDA) =========
def oof_predictions(model_builder, X, y, tscv):
    """Genera predicciones OOF honestas (sin rellenar futuro)."""
    # print(f"Generando OOF para: {model_builder.__name__}...")
    oof = np.full(len(X), np.nan, dtype=float)
    for i, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        m = model_builder()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    return oof

def plot_learning_curve(
    estimator, 
    title, 
    xlabel, ylabel, train_legend, val_legend, # Argumentos de texto dinámicos
    X, 
    y, 
    cv, 
    scoring="r2", 
    train_sizes=np.linspace(0.1, 1.0, 10), 
    out_path=None
):
    # print(f"Calculando curva para: {title}...")
    try:
        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            train_sizes=train_sizes, shuffle=False
        )
    except Exception as e:
        print(f"Advertencia ({title}): {e}. Reintentando con menos puntos...")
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
    
    # --- MODIFICACIÓN: EJES SIEMPRE DESDE 0 (INTACTA) ---
    plt.xlim(left=0, right=train_sizes_abs[-1] * 1.05)
    plt.ylim(bottom=0.0, top=1.05)
    # -----------------------------------------------------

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
    df = make_lags_rolling(df, cols=["Ventas", "Stock_Actual"], key="ID_Producto", date_col="Fecha")

    # --- 2. DEFINIR FEATURES ---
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
    
    print("Codificando categóricas...")
    for col in ["Categoria", "Proveedor", "Canal_Venta"]:
        if col in df.columns:
            df[col] = df[col].fillna("Desconocido").astype("category").cat.codes

    # Split
    data = df.dropna(subset=needed).copy().reset_index(drop=True)
    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    # Datos entrenamiento
    train = data.loc[data["Fecha"] <= cutoff_date].reset_index(drop=True)
    X_tr, y_tr = train[features], train[target]

    print(f"Datos de entrenamiento cargados: {len(X_tr)} filas.")
    print(f"Features: {len(features)}")
    
    tscv = TimeSeriesSplit(n_splits=5)
    
    # ----------------------------------------------------
    # PRE-CÁLCULO OOF (Para Meta-Modelo) - Una sola vez
    # ----------------------------------------------------
    print("\n--- Iniciando diagnóstico del Meta-Modelo (Sin Fuga) ---")
    print("Calculando OOF Predictions (Espere...)...")
    oof_gbm = oof_predictions(GBM, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)
    oof_et  = oof_predictions(ET, X_tr, y_tr, tscv)

    Z_tr = pd.DataFrame({"gbm": oof_gbm, "svr": oof_svr, "et": oof_et}, index=X_tr.index)
    
    print("Filtrando datos iniciales sin historial...")
    valid_idx = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_idx]
    y_tr_clean = y_tr.loc[valid_idx]
    
    print(f"Datos para curva Ensemble: {len(Z_tr)} -> {len(Z_tr_clean)}")

    # ----------------------------------------------------
    # CONFIGURACIÓN DE IDIOMAS
    # ----------------------------------------------------
    configs = [
        {
            "lang": "Espanol",
            "folder": BASE_PLOTS_DIR / "espanol",
            "xlabel": "Tamaño del Conjunto de Entrenamiento",
            "ylabel": "Score $R^2$",
            "train_legend": "R2 (Entrenamiento)",
            "val_legend": "R2 (Validación Cruzada)",
            "titles": {
                "gbm": "Curva de Aprendizaje: Gradient Boosting",
                "svr": "Curva de Aprendizaje: SVR",
                "et": "Curva de Aprendizaje: Extra Trees",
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
                "gbm": "Learning Curve: Gradient Boosting",
                "svr": "Learning Curve: SVR",
                "et": "Learning Curve: Extra Trees",
                "stack": "Learning Curve: Stacking Ensemble"
            }
        }
    ]

    # ----------------------------------------------------
    # BUCLE DE GENERACIÓN DE GRÁFICOS
    # ----------------------------------------------------
    for cfg in configs:
        print(f"\nGenerando gráficos en: {cfg['lang'].upper()}...")
        print(f"Directorio destino: {cfg['folder']}")
        
        # --- 1. GBM ---
        plot_learning_curve(
            GBM(), cfg["titles"]["gbm"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_gbm.png"
        )
        
        # --- 2. SVR ---
        plot_learning_curve(
            SVR_base(), cfg["titles"]["svr"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_svr.png",
        )
        
        # --- 3. Extra Trees ---
        plot_learning_curve(
            ET(), cfg["titles"]["et"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            X_tr, y_tr, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_et.png",
        )

        # --- 4. Ensemble ---
        plot_learning_curve(
            META(), cfg["titles"]["stack"],
            cfg["xlabel"], cfg["ylabel"], cfg["train_legend"], cfg["val_legend"],
            Z_tr_clean, y_tr_clean, cv=tscv,
            out_path=cfg["folder"] / "learning_curve_ensemble.png"
        )

    print("\n" + "="*50)
    print("✅ ¡Gráficos R2 Stack 3 completados!")
    print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")
    print("="*50)

if __name__ == "__main__":
    main()