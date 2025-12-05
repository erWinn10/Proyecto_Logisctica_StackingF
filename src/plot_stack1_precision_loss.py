# -*- coding: utf-8 -*-
"""
Script Maestro de Gráficos (Stack 1) 
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Configuración ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
PLOTS_DIR = Path("plots") / "precision_loss_stack1_scientific"

COLORS = {
    "Random Forest": "orange",
    "Gradient Boosting": "green",
    "SVR": "purple",
    "Ensemble": "#1f77b4"
}

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 12, 'axes.labelsize': 12,
    'axes.titlesize': 14, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 10, 'lines.linewidth': 2.5, 'lines.markersize': 7,
    'figure.figsize': (9, 6), 'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': 0.3
})

# ==============================================================================
# 1. DEFINICIÓN DE MODELOS (ACTUALIZADO A PARÁMETROS FINALES)
# ==============================================================================
def get_meta_model():
    # Parámetros EXACTOS de tu tuneo Meta Final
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

# ==============================================================================
# 2. UTILIDADES (Feature Engineering Completo - Match Pipeline)
# ==============================================================================
def make_complete_features(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    """Genera TODAS las features (Lags, Rolling, Date, Logistics) para simulación."""
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    
    # A. Fechas (Cíclicas)
    d['Month'] = d[date_col].dt.month
    d['Week'] = d[date_col].dt.isocalendar().week.astype(int)
    d['Month_sin'] = np.sin(2 * np.pi * d['Month']/12)
    d['Month_cos'] = np.cos(2 * np.pi * d['Month']/12)
    d['Week_sin'] = np.sin(2 * np.pi * d['Week']/52)
    d['Week_cos'] = np.cos(2 * np.pi * d['Week']/52)

    # B. Lags Simples
    for c in cols:
        for L in lags:
            d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
            
    # C. Rolling Stats (Tendencias)
    # Shift(1) para evitar fuga
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
        d['Ventas_Roll_Std_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
    
    # D. Features Logísticas (Ratios)
    epsilon = 1e-6
    if 'Stock_Actual_t-1' in d.columns and 'Ventas_Roll_Mean_4' in d.columns:
        d['Weeks_of_Supply'] = d['Stock_Actual_t-1'] / (d['Ventas_Roll_Mean_4'] + epsilon)
    
    if 'Stock_Actual_t-1' in d.columns and 'Precio_Unitario' in d.columns:
        d['Inventory_Value'] = d['Stock_Actual_t-1'] * d['Precio_Unitario']

    # E. Identidad del Producto (Expanding Mean)
    if "Ventas" in d.columns:
        d['Product_Base_Demand'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).expanding().mean())
    
    return d

def plot_single_scatter(y_real, y_pred, model_name, min_v, max_v):
    r2 = r2_score(y_real, y_pred)
    color = COLORS.get(model_name, 'blue')
    plt.figure(figsize=(9, 6)) 
    plt.plot([min_v, max_v], [min_v, max_v], 'k--', lw=2, label="Ideal")
    plt.scatter(y_real, y_pred, s=20, alpha=0.5, color=color)
    plt.title(f"{model_name}\n$R^2 = {r2:.4f}$", fontsize=16, fontweight='bold')
    plt.xlabel("Pedidos Reales"); plt.ylabel("Pedidos Predichos")
    plt.xlim(min_v, max_v); plt.ylim(min_v, max_v)
    plt.legend(); plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    plt.savefig(PLOTS_DIR / f"precision_scatter_{safe_name}.png", dpi=150); plt.close()

def plot_single_curve(x, y, model_name, ylabel, title_prefix, filename, direction="down"):
    color = COLORS.get(model_name, 'blue')
    plt.figure(figsize=(9, 6))
    plt.plot(x, y, color=color, linewidth=2.5, label=model_name)
    plt.title(f"{title_prefix}: {model_name}", fontweight='bold')
    plt.xlabel("Iteraciones / Árboles"); plt.ylabel(ylabel)
    if direction == "up": 
        # Ajustamos escala para ver mejor el rango
        plt.ylim(bottom=0.0, top=1.0); plt.legend(loc='lower right')
    else: 
        plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=150); plt.close()

# ==============================================================================
# 3. MAIN
# ==============================================================================
def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Guardando gráficos en: {PLOTS_DIR}")

    # --- A. Cargar CSVs (La verdad absoluta para Scatters) ---
    try:
        df_combined = pd.read_csv("predictions/pred_stack1_combined.csv")
        df_train = pd.read_csv("predictions/pred_stack1_train.csv")
        df_test = pd.read_csv("predictions/pred_stack1_test.csv")
    except FileNotFoundError:
        print("Error: Ejecuta el pipeline científico primero.")
        return

    y_true_comb = df_combined["Pedido_Emitido_true"]
    preds_dict = {
        "Random Forest": df_combined["pred_rf"],
        "Gradient Boosting": df_combined["pred_gbr"],
        "SVR": df_combined["pred_svr"],
        "Ensemble": df_combined["pred_ens"]
    }

    # 1. SCATTERS (DISPERSIÓN) - INDIVIDUALES Y COMBINADO
    print("\n1. Generando Scatters...")
    min_v = 0; max_v = max(y_true_comb.max(), df_combined["pred_ens"].max()) * 1.05
    
    # Individuales
    for name, pred in preds_dict.items():
        plot_single_scatter(y_true_comb, pred, name, min_v, max_v)
    
    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot([min_v, max_v], [min_v, max_v], 'k--', lw=2, label="Ideal")
    for name, pred in preds_dict.items():
        color = COLORS.get(name)
        alpha = 0.6 if "Ensemble" in name else 0.2
        size = 30 if "Ensemble" in name else 15
        marker = 'x' if "Ensemble" in name else 'o'
        plt.scatter(y_true_comb, pred, s=size, alpha=alpha, color=color, marker=marker, label=name)
    plt.title("Comparación de Precisión (Scatter)", fontsize=14, fontweight='bold')
    plt.xlabel("Pedidos Reales"); plt.ylabel("Pedidos Predichos")
    plt.xlim(min_v, max_v); plt.ylim(min_v, max_v); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_combined.png", dpi=150); plt.close()

    # 2. PREPARAR CURVAS HISTÓRICAS (SIMULACIÓN)
    print("\n2. Calculando Historiales (Re-entrenando simulaciones)...")
    
    # Cargar Datos Crudos
    df_raw = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df_raw["Fecha"] = pd.to_datetime(df_raw["Fecha"])
    df_raw = df_raw.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)
    
    # --- Feature Engineering Completo ---
    print("   Generando Features Completas (Lags, Rolling, Fechas, Ratios)...")
    base_cols_for_lags = [c for c in ["Ventas", "Stock_Actual", "Pedido_Emitido"] if c in df_raw.columns]
    df_raw = make_complete_features(df_raw, cols=base_cols_for_lags, key="ID_Producto", date_col="Fecha")
    # ------------------------------------------------------

    # Lista de Features EXACTA de tu pipeline científico FINAL
    feats = [
        "Lead_Time", "MOQ", "Costo_Transporte", "Precio_Unitario", "Fill_Rate",
        "Ventas_t-1", "Ventas_t-2", "Ventas_t-3", "Stock_Actual_t-1", "Pedido_Emitido_t-1",
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos",
        "Weeks_of_Supply", "Inventory_Value", "Product_Base_Demand"
    ]
    
    # Asegurar que existan en df_raw (por si acaso)
    feats = [f for f in feats if f in df_raw.columns]

    data_raw = df_raw.dropna(subset=feats + ["Pedido_Emitido"])
    
    unique_dates = np.sort(data_raw["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * 0.8) 
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    X_tr_raw = data_raw.loc[data_raw["Fecha"] <= cutoff_date, feats]
    y_tr_raw = data_raw.loc[data_raw["Fecha"] <= cutoff_date, "Pedido_Emitido"]
    X_te_raw = data_raw.loc[data_raw["Fecha"] > cutoff_date, feats]
    y_te_raw = data_raw.loc[data_raw["Fecha"] > cutoff_date, "Pedido_Emitido"]

    # A. ENSEMBLE (Simulación sobre predicciones guardadas)
    Z_tr = df_train[["pred_rf", "pred_gbr", "pred_svr"]].rename(columns={"pred_rf":"rf", "pred_gbr":"gbr", "pred_svr":"svr"})
    y_tr_ens = df_train["Pedido_Emitido_true"]
    Z_te = df_test[["pred_rf", "pred_gbr", "pred_svr"]].rename(columns={"pred_rf":"rf", "pred_gbr":"gbr", "pred_svr":"svr"})
    y_te_ens = df_test["Pedido_Emitido_true"]
    
    valid_idx = Z_tr.dropna().index
    ens = get_meta_model()
    ens.fit(Z_tr.loc[valid_idx], y_tr_ens.loc[valid_idx], eval_set=[(Z_te, y_te_ens)], verbose=False)
    ens_rmse = ens.evals_result()['validation_0']['rmse']
    ens_iter = np.arange(1, len(ens_rmse) + 1)
    ens_r2 = [1 - (v**2 / np.var(y_te_ens)) for v in ens_rmse]

    # B. GBR (Simulación con tus parámetros OPTIMIZADOS FINALES)
    print("   Simulando GBR...")
    gbr = GradientBoostingRegressor(
        random_state=42, 
        learning_rate=0.018577145790987095,
        max_depth=7,
        min_samples_leaf=14,
        n_estimators=602,
        subsample=0.6256042394981304,
    )
    gbr.fit(X_tr_raw, y_tr_raw)
    # Tomamos cada paso si son pocos, o saltamos si son muchos. 600 es manejable.
    gbr_iter = np.arange(1, gbr.n_estimators_ + 1)
    gbr_rmse = [np.sqrt(mean_squared_error(y_te_raw, y)) for i, y in enumerate(gbr.staged_predict(X_te_raw))]
    gbr_r2 = [r2_score(y_te_raw, y) for i, y in enumerate(gbr.staged_predict(X_te_raw))]

    # C. RANDOM FOREST (Simulación iterativa con parámetros OPTIMIZADOS FINALES)
    print("   Simulando Random Forest (esto tarda un poco)...")
    # Simulamos hasta tu n_estimators óptimo (656)
    rf_sizes = [1, 10, 50, 100, 200, 400, 656] 
    rf_rmse = []
    rf_r2 = []
    for n in rf_sizes:
        rf_temp = RandomForestRegressor(
            n_estimators=n, 
            max_depth=23,                   # Optimizado
            max_features=0.4942132374212118, # Optimizado
            min_samples_leaf=2, 
            random_state=42, n_jobs=-1
        )
        rf_temp.fit(X_tr_raw, y_tr_raw)
        pred = rf_temp.predict(X_te_raw)
        rf_rmse.append(np.sqrt(mean_squared_error(y_te_raw, pred)))
        rf_r2.append(r2_score(y_te_raw, pred))

    # D. SVR (Valores fijos del CSV)
    svr_rmse_val = np.sqrt(mean_squared_error(y_te_ens, df_test["pred_svr"]))
    svr_r2_val = r2_score(y_te_ens, df_test["pred_svr"])

    # 3. GRAFICAR PÉRDIDA (LOSS) - INDIVIDUALES Y COMBINADO
    print("\n3. Graficando Curvas de Pérdida...")
    plot_single_curve(gbr_iter, gbr_rmse, "Gradient Boosting", "RMSE", "Pérdida Real", "loss_gbr.png")
    plot_single_curve(ens_iter, ens_rmse, "Ensemble", "RMSE", "Pérdida Real", "loss_ensemble.png")
    
    # RF Individual
    plt.figure(figsize=(9, 6))
    plt.plot(rf_sizes, rf_rmse, color=COLORS["Random Forest"], marker='o', label="Random Forest")
    plt.title("Pérdida Real: Random Forest", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("RMSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "loss_rf.png", dpi=150); plt.close()

    # SVR Individual
    plt.figure(figsize=(9, 6))
    plt.axhline(y=svr_rmse_val, color=COLORS["SVR"], linestyle='-', linewidth=2, label="SVR (Constante)")
    plt.title("Pérdida Real: SVR", fontweight='bold')
    plt.xlabel("Iteraciones (N/A)"); plt.ylabel("RMSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "loss_svr.png", dpi=150); plt.close()

    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot(gbr_iter, gbr_rmse, label='Gradient Boosting', color=COLORS["Gradient Boosting"])
    plt.plot(ens_iter, ens_rmse, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.plot(rf_sizes, rf_rmse, label='Random Forest', color=COLORS["Random Forest"], marker='o')
    plt.axhline(y=svr_rmse_val, color=COLORS["SVR"], linestyle='--', label='SVR (Fijo)')
    plt.title("Comparación de Pérdida Real (RMSE)", fontsize=14, fontweight='bold')
    plt.ylabel("RMSE"); plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_combined.png", dpi=150); plt.close()

    # 4. GRAFICAR EVOLUCIÓN (R2) - INDIVIDUALES Y COMBINADO
    print("\n4. Graficando Evolución R2...")
    plot_single_curve(gbr_iter, gbr_r2, "Gradient Boosting", "R2 Score", "Evolución", "r2_evolution_gbr.png", "up")
    plot_single_curve(ens_iter, ens_r2, "Ensemble", "R2 Score", "Evolución", "r2_evolution_ensemble.png", "up")
    
    # RF Individual
    plt.figure(figsize=(9, 6))
    plt.plot(rf_sizes, rf_r2, color=COLORS["Random Forest"], marker='o', label="Random Forest")
    plt.title("Evolución: Random Forest", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("R2 Score"); plt.ylim(bottom=0.0, top=1.0); plt.grid(True, alpha=0.3); plt.legend(loc='lower right')
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "r2_evolution_rf.png", dpi=150); plt.close()

    # SVR Individual
    plt.figure(figsize=(9, 6))
    plt.axhline(y=svr_r2_val, color=COLORS["SVR"], linestyle='-', linewidth=2, label="SVR (Constante)")
    plt.title("Evolución: SVR", fontweight='bold')
    plt.xlabel("Iteraciones (N/A)"); plt.ylabel("R2 Score"); plt.ylim(bottom=0.0, top=1.0); plt.grid(True, alpha=0.3); plt.legend(loc='lower right')
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "r2_evolution_svr.png", dpi=150); plt.close()

    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot(gbr_iter, gbr_r2, label='Gradient Boosting', color=COLORS["Gradient Boosting"])
    plt.plot(ens_iter, ens_r2, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.plot(rf_sizes, rf_r2, label='Random Forest', color=COLORS["Random Forest"], marker='o')
    plt.axhline(y=svr_r2_val, color=COLORS["SVR"], linestyle='--', label='SVR')
    plt.title("Comparación de Evolución R2", fontsize=14, fontweight='bold')
    plt.ylim(bottom=0.0, top=1.0); plt.legend(loc='lower right'); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "r2_evolution_combined.png", dpi=150); plt.close()

    # 5. BARRAS
    print("\n5. Generando Barras...")
    r2_scores = [r2_score(y_true_comb, preds_dict[m]) for m in preds_dict.keys()]
    model_names = list(preds_dict.keys())
    bar_colors = [COLORS[m] for m in model_names]
    plt.figure(figsize=(9, 6))
    bars = plt.bar(model_names, r2_scores, color=bar_colors, edgecolor='black', alpha=0.8)
    plt.title("Ranking Final ($R^2$ Score)", fontsize=14, pad=15)
    plt.ylabel("$R^2$ Score"); plt.ylim(min(r2_scores) * 0.95, max(r2_scores) * 1.01)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
    plt.tight_layout(); plt.savefig(PLOTS_DIR / "comparison_bar_r2.png", dpi=150); plt.close()

    print(f"\n✅ ¡Álbum completo (TODO GENERADO) en: {PLOTS_DIR}")

if __name__ == "__main__":
    main()