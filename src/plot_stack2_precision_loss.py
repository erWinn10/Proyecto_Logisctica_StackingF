# -*- coding: utf-8 -*-
"""
Script Maestro de Gráficos (Stack 2): Precisión, Pérdida Real y Comparación.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

# --- Configuración ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
PLOTS_DIR = Path("plots") / "precision_loss_stack2_scientific"

# --- COLORES CONSISTENTES ---
COLORS = {
    "Random Forest": "orange",
    "LightGBM": "#d62728",   # Rojo ladrillo
    "CatBoost": "#bcbd22",   # Dorado/Verde oliva
    "Ensemble": "#1f77b4"    # Azul estándar
}

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'serif', 'figure.dpi': 150})

# ==============================================================================
# 1. DEFINICIÓN DE MODELOS OPTIMIZADOS STACK 2
# ==============================================================================
def get_models():
    # RF Optimizado 
    rf = RandomForestRegressor(
        random_state=42, n_jobs=-1,
        max_depth=29, max_features=0.9781719862535517, min_samples_leaf=2, n_estimators=215
    )
    # LGBM Optimizado 
    lgbm = LGBMRegressor(
        random_state=42, n_jobs=-1, verbose=-1,
        colsample_bytree=0.8783896824374792, learning_rate=0.025642061910321017,
        max_depth=14, n_estimators=321, num_leaves=20, subsample=0.7769408918924418
    )
    # CatBoost Optimizado
    cat = CatBoostRegressor(
        random_state=42, loss_function='RMSE', verbose=False, allow_writing_files=False,
        depth=4, l2_leaf_reg=7.059599747810114, learning_rate=0.08439192211522155, n_estimators=340
    )
    # Ensemble (XGB) Optimizado 
    ens = XGBRegressor(
        random_state=42, n_jobs=-1,
        colsample_bytree=0.9458855851501209, learning_rate=0.016706765154028892,
        max_depth=2, n_estimators=209, reg_alpha=0.6004535328577559,
        reg_lambda=0.5283150026289836, subsample=0.620713377577227,
        monotone_constraints='(1, 1, 1)'
    )
    return rf, lgbm, cat, ens

# ==============================================================================
# 2. PREPARACIÓN DE DATOS (Con Feature Engineering)
# ==============================================================================
def make_complete_features(df):
    """Genera TODAS las features (Lags, Rolling, Date, Logistics)."""
    d = df.copy()
    d["Fecha"] = pd.to_datetime(d["Fecha"])
    key = "ID_Producto"
    
    # A. Fechas
    d['Month'] = d["Fecha"].dt.month
    d['Week'] = d["Fecha"].dt.isocalendar().week.astype(int)
    d['Month_sin'] = np.sin(2 * np.pi * d['Month']/12)
    d['Month_cos'] = np.cos(2 * np.pi * d['Month']/12)
    d['Week_sin'] = np.sin(2 * np.pi * d['Week']/52)
    d['Week_cos'] = np.cos(2 * np.pi * d['Week']/52)

    # B. Lags y Rolling
    for col in ["Stock_Actual", "Ventas"]:
        if col in d.columns:
            for L in [1, 2, 3, 4]:
                d[f"{col}_t-{L}"] = d.groupby(key)[col].shift(L)
    
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    
    # C. Ratios
    epsilon = 1e-6
    # ratio 1
    if 'Stock_Actual_t-1' in d.columns and 'Ventas_Roll_Mean_4' in d.columns:
        d['Weeks_of_Supply'] = d['Stock_Actual_t-1'] / (d['Ventas_Roll_Mean_4'] + epsilon)
    
    # ratio 2 (CORREGIDO: usar 'd' en lugar de 'df')
    if 'Stock_Actual_t-1' in d.columns and 'Ventas_Roll_Mean_4' in d.columns:
        d['Turnover_Ratio'] = d['Ventas_Roll_Mean_4'] / (d['Stock_Actual_t-1'] + epsilon) # <--- CORREGIDO AQUI
    
    return d

def load_and_split_data():
    print("Cargando datos para calcular curvas históricas...")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. Feature Engineering ---
    df = make_complete_features(df)

    # --- 2. Selección de Features ---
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
    
    # Limpieza
    df = df.dropna(subset=[c for c in all_cols if c in df.columns]).reset_index(drop=True)
    
    # --- 3. Preparación de Datasets ---
    
    # Dataset RF (Numérico)
    df_rf = df.copy()
    for c in feats_cat:
        if c in df_rf.columns:
            df_rf[c] = df_rf[c].astype('category').cat.codes
    data_rf = df_rf
            
    # Dataset Boosters (Categórico)
    df_boost = df.copy()
    cat_feat_names = []
    for c in feats_cat:
        if c in df_boost.columns:
            df_boost[c] = df_boost[c].astype('category')
            cat_feat_names.append(c)
    data_boost = df_boost

    # Split Temporal
    unique_dates = np.sort(df["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    features_final = feats_num + feats_cat # Lista completa de columnas de entrada
    
    # Retornamos diccionarios
    data_dict = {
        "RF": {
            "X_tr": data_rf.loc[data_rf["Fecha"] <= cutoff_date, features_final],
            "y_tr": data_rf.loc[data_rf["Fecha"] <= cutoff_date, target],
            "X_te": data_rf.loc[data_rf["Fecha"] > cutoff_date, features_final],
            "y_te": data_rf.loc[data_rf["Fecha"] > cutoff_date, target]
        },
        "BOOST": {
            "X_tr": data_boost.loc[data_boost["Fecha"] <= cutoff_date, features_final],
            "y_tr": data_boost.loc[data_boost["Fecha"] <= cutoff_date, target],
            "X_te": data_boost.loc[data_boost["Fecha"] > cutoff_date, features_final],
            "y_te": data_boost.loc[data_boost["Fecha"] > cutoff_date, target],
            "cat_features": cat_feat_names
        }
    }
    return data_dict

# ==============================================================================
# 3. GENERACIÓN DE GRÁFICOS
# ==============================================================================

def plot_single_scatter(y_real, y_pred, model_name, min_v, max_v):
    """Genera scatter individual limpio."""
    r2 = r2_score(y_real, y_pred)
    color = COLORS.get(model_name, 'blue')
    
    plt.figure(figsize=(9, 6))
    plt.plot([min_v, max_v], [min_v, max_v], 'k--', lw=2, label="Ideal")
    plt.scatter(y_real, y_pred, s=20, alpha=0.5, color=color)
    
    plt.title(f"{model_name}\n$R^2 = {r2:.4f}$", fontsize=16, fontweight='bold')
    plt.xlabel("Stock Real")
    plt.ylabel("Stock Predicho")
    plt.xlim(min_v, max_v)
    plt.ylim(min_v, max_v)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    safe_name = model_name.lower().replace(" ", "_")
    plt.savefig(PLOTS_DIR / f"precision_scatter_{safe_name}.png", dpi=150)
    plt.close()

def plot_single_curve(x, y, model_name, ylabel, title_prefix, filename, direction="down"):
    """Genera curva individual limpia."""
    color = COLORS.get(model_name, 'blue')
    
    plt.figure(figsize=(9, 6))
    plt.plot(x, y, color=color, linewidth=2.5, label=model_name)
    
    plt.title(f"{title_prefix}: {model_name}", fontweight='bold')
    plt.xlabel("Iteraciones / Árboles")
    plt.ylabel(ylabel)
    
    if direction == "up":
        plt.ylim(bottom=0.5, top=1.0)
        plt.legend(loc='lower right')
    else:
        plt.legend(loc='upper right')
        
    plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=150)
    plt.close()

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Guardando gráficos en: {PLOTS_DIR}")

    # --- A. Cargar Predicciones Finales ---
    try:
        df_preds = pd.read_csv("predictions/pred_stack2_combined.csv")
    except FileNotFoundError:
        print("Error: Ejecuta el pipeline stack 2 primero.")
        return

    y_true = df_preds["Stock_Actual_true"]
    preds_dict = {
        "Random Forest": df_preds["pred_rf"],
        "LightGBM": df_preds["pred_lgbm"],
        "CatBoost": df_preds["pred_cat"],
        "Ensemble": df_preds["pred_ens"]
    }

    # 1. GRÁFICOS DE PRECISIÓN (Scatter)
    print("\n1. Generando Gráficos de Dispersión...")
    min_v = 0
    max_v = max(y_true.max(), df_preds["pred_ens"].max()) * 1.05
    
    # Individuales
    for name, pred in preds_dict.items():
        plot_single_scatter(y_true, pred, name, min_v, max_v)
        
    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot([min_v, max_v], [min_v, max_v], 'k--', lw=2, label="Ideal")
    
    for name, pred in preds_dict.items():
        color = COLORS.get(name)
        alpha = 0.6 if "Ensemble" in name else 0.2
        size = 30 if "Ensemble" in name else 15
        marker = 'x' if "Ensemble" in name else 'o'
        plt.scatter(y_true, pred, s=size, alpha=alpha, color=color, marker=marker, label=name)
        
    plt.title("Comparación de Precisión (Scatter)", fontsize=14, fontweight='bold')
    plt.xlabel("Stock Real"); plt.ylabel("Stock Predicho")
    plt.xlim(min_v, max_v); plt.ylim(min_v, max_v)
    plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_combined.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # CÁLCULO DE HISTORIALES
    # ---------------------------------------------------------
    print("\nCalculando historiales de entrenamiento (Paciencia)...")
    data = load_and_split_data()
    rf, lgbm, cat, ens = get_models()
    
    # A. LGBM (Iterativo)
    print("   - Calculando LGBM...")
    lgbm.fit(
        data["BOOST"]["X_tr"], data["BOOST"]["y_tr"], 
        eval_set=[(data["BOOST"]["X_te"], data["BOOST"]["y_te"])],
        eval_metric="rmse", categorical_feature=data["BOOST"]["cat_features"]
    )
    lgbm_rmse = np.sqrt(lgbm.evals_result_['valid_0']['l2'])
    lgbm_iter = np.arange(1, len(lgbm_rmse) + 1)
    var_y = np.var(data["BOOST"]["y_te"])
    lgbm_r2 = [1 - (mse / var_y) for mse in lgbm.evals_result_['valid_0']['l2']]

    # B. CatBoost (Iterativo)
    print("   - Calculando CatBoost...")
    cat.fit(
        data["BOOST"]["X_tr"], data["BOOST"]["y_tr"],
        eval_set=(data["BOOST"]["X_te"], data["BOOST"]["y_te"]),
        cat_features=data["BOOST"]["cat_features"], verbose=False
    )
    cat_rmse = cat.get_evals_result()['validation']['RMSE']
    cat_iter = np.arange(1, len(cat_rmse) + 1)
    cat_r2 = [1 - (val**2 / var_y) for val in cat_rmse]

    # C. Ensemble (Iterativo)
    print("   - Calculando Ensemble...")
    # Generamos predicciones base para el meta
    Z_tr = pd.DataFrame({
        "rf": rf.fit(data["RF"]["X_tr"], data["RF"]["y_tr"]).predict(data["RF"]["X_tr"]),
        "lgbm": lgbm.predict(data["BOOST"]["X_tr"]),
        "cat": cat.predict(data["BOOST"]["X_tr"])
    })
    Z_te = pd.DataFrame({
        "rf": rf.predict(data["RF"]["X_te"]),
        "lgbm": lgbm.predict(data["BOOST"]["X_te"]),
        "cat": cat.predict(data["BOOST"]["X_te"])
    })
    
    ens.fit(Z_tr, data["RF"]["y_tr"], eval_set=[(Z_te, data["RF"]["y_te"])], verbose=False)
    ens_rmse = ens.evals_result()['validation_0']['rmse']
    ens_iter = np.arange(1, len(ens_rmse) + 1)
    ens_r2 = [1 - (val**2 / var_y) for val in ens_rmse]

    # D. Random Forest (Simulado por pasos)
    print("   - Calculando RF (Simulado)...")
    # Hasta 215 (tu n_estimators optimizado)
    rf_sizes = [1, 10, 50, 100, 150, 215]
    rf_rmse = []
    rf_r2 = []
    for n in rf_sizes:
        rf_temp = RandomForestRegressor(
            n_estimators=n, max_depth=29, max_features=0.978, min_samples_leaf=2, 
            random_state=42, n_jobs=-1
        )
        rf_temp.fit(data["RF"]["X_tr"], data["RF"]["y_tr"])
        y_pred = rf_temp.predict(data["RF"]["X_te"])
        rf_rmse.append(np.sqrt(mean_squared_error(data["RF"]["y_te"], y_pred)))
        rf_r2.append(r2_score(data["RF"]["y_te"], y_pred))

    # ---------------------------------------------------------
    # 2. GRÁFICOS DE PÉRDIDA (RMSE)
    # ---------------------------------------------------------
    print("\n2. Generando Curvas de Pérdida...")
    
    # Individuales
    plot_single_curve(lgbm_iter, lgbm_rmse, "LightGBM", "RMSE", "Pérdida Real", "loss_lgbm.png", "down")
    plot_single_curve(cat_iter, cat_rmse, "CatBoost", "RMSE", "Pérdida Real", "loss_cat.png", "down")
    plot_single_curve(ens_iter, ens_rmse, "Ensemble", "RMSE", "Pérdida Real", "loss_ensemble.png", "down")
    
    # RF Individual
    plt.figure(figsize=(9, 6))
    plt.plot(rf_sizes, rf_rmse, color=COLORS["Random Forest"], marker='o', label="Random Forest")
    plt.title("Pérdida Real: Random Forest", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("RMSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_rf.png", dpi=150); plt.close()

    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot(lgbm_iter, lgbm_rmse, label='LightGBM', color=COLORS["LightGBM"])
    plt.plot(cat_iter, cat_rmse, label='CatBoost', color=COLORS["CatBoost"])
    plt.plot(ens_iter, ens_rmse, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.plot(rf_sizes, rf_rmse, label='Random Forest', color=COLORS["Random Forest"], marker='o')
    plt.title("Comparación de Pérdida Real (RMSE)", fontsize=14, fontweight='bold')
    plt.xlabel("Iteraciones / Árboles"); plt.ylabel("RMSE")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_combined.png", dpi=150); plt.close()

    # ---------------------------------------------------------
    # 3. GRÁFICOS DE EVOLUCIÓN (R2)
    # ---------------------------------------------------------
    print("\n3. Generando Curvas de Evolución R2...")

    # Individuales
    plot_single_curve(lgbm_iter, lgbm_r2, "LightGBM", "R2 Score", "Evolución", "r2_evolution_lgbm.png", "up")
    plot_single_curve(cat_iter, cat_r2, "CatBoost", "R2 Score", "Evolución", "r2_evolution_cat.png", "up")
    plot_single_curve(ens_iter, ens_r2, "Ensemble", "R2 Score", "Evolución", "r2_evolution_ensemble.png", "up")

    # RF Individual
    plt.figure(figsize=(9, 6))
    plt.plot(rf_sizes, rf_r2, color=COLORS["Random Forest"], marker='o', label="Random Forest")
    plt.title("Evolución: Random Forest", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("R2 Score"); plt.ylim(0.5, 1.0); plt.grid(True, alpha=0.3); plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "r2_evolution_rf.png", dpi=150); plt.close()

    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot(lgbm_iter, lgbm_r2, label='LightGBM', color=COLORS["LightGBM"])
    plt.plot(cat_iter, cat_r2, label='CatBoost', color=COLORS["CatBoost"])
    plt.plot(ens_iter, ens_r2, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.plot(rf_sizes, rf_r2, label='Random Forest', color=COLORS["Random Forest"], marker='o')
    plt.title("Comparación de Evolución R2", fontsize=14, fontweight='bold')
    plt.ylim(bottom=0.5, top=0.95)
    plt.legend(loc='lower right'); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "r2_evolution_combined.png", dpi=150); plt.close()

    # ---------------------------------------------------------
    # 4. GRÁFICO DE BARRAS (R2)
    # ---------------------------------------------------------
    print("\n4. Generando Gráfico de Barras...")
    r2_scores = [r2_score(y_true, preds_dict[m]) for m in preds_dict.keys()]
    model_names = list(preds_dict.keys())
    bar_colors = [COLORS[m] for m in model_names]

    plt.figure(figsize=(9, 6))
    bars = plt.bar(model_names, r2_scores, color=bar_colors, edgecolor='black', alpha=0.8)
    plt.title("Ranking Final ($R^2$ Score)", fontsize=14, pad=15)
    plt.ylabel("$R^2$ Score")
    plt.ylim(min(r2_scores) * 0.95, max(r2_scores) * 1.01)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.4f}', 
                 ha='center', va='bottom', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "comparison_bar_r2.png", dpi=150)
    plt.close()

    print(f"\n✅ ¡Álbum completo (Stack 2) generado en: {PLOTS_DIR}")

if __name__ == "__main__":
    main()