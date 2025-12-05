# -*- coding: utf-8 -*-
"""
Script Maestro de Gráficos (Stack 3 VENTAS): Precisión, Pérdida y Comparación.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# --- Configuración ---
DATA_FILE_PATH = "data\\Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
HOLDOUT_RATIO = 0.2
PLOTS_DIR = Path("plots") / "precision_loss_stack3_scientific"

# --- COLORES CONSISTENTES ---
COLORS = {
    "GBM": "#9467bd",          # Púrpura
    "SVR": "#e377c2",          # Rosa/Magenta
    "Extra Trees": "#2ca02c",  # Verde
    "Ensemble": "#1f77b4"      # Azul estándar (Meta)
}

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.family': 'serif', 'figure.dpi': 150})

# ==============================================================================
# 1. DEFINICIÓN DE MODELOS OPTIMIZADOS (STACK 3)
# ==============================================================================
def get_models():
    # GBM Optimizado
    gbm = GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.01999301582833818,
        max_depth=3,
        min_samples_leaf=12,
        n_estimators=180,
        subsample=0.706712405710114,
    )
    # SVR Optimizado (Pipeline)
    svr = Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf',
            C=2.5081156860452323,
            epsilon=0.2671172192068058,
            gamma='scale',
        ))
    ])
    # Extra Trees Optimizado
    et = ExtraTreesRegressor(
        random_state=42, n_jobs=-1,
        bootstrap=True,
        max_depth=21,
        max_features=0.7323592099410596,
        min_samples_leaf=9,
        min_samples_split=9,
        n_estimators=161,
    )
    # Ensemble (XGB Linear) Optimizado
    meta = XGBRegressor(
        random_state=42, n_jobs=-1,
        booster='gblinear',
        feature_selector='shuffle',
        learning_rate=0.21497864548077056,
        reg_alpha=1.3692873122686622,
        reg_lambda=0.611204380217481,
        updater='coord_descent',
    )
    return gbm, svr, et, meta

# ==============================================================================
# 2. PREPARACIÓN DE DATOS (Con Feature Engineering - STACK 3)
# ==============================================================================
def make_complete_features(df):
    """Genera TODAS las features (Lags, Rolling, Date) idéntico al Pipeline 3."""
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

    # B. Lags y Rolling (Ventas y Stock)
    for col in ["Ventas", "Stock_Actual"]:
        if col in d.columns:
            for L in [1, 2, 3, 4]:
                d[f"{col}_t-{L}"] = d.groupby(key)[col].shift(L)
    
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
        d['Ventas_Roll_Std_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
        
    return d

def load_and_split_data():
    print("Cargando datos para calcular curvas históricas...")
    df = pd.read_excel(DATA_FILE_PATH, engine="openpyxl")
    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # --- 1. Feature Engineering ---
    df = make_complete_features(df)

    # --- 2. Selección de Features (Stack 3) ---
    target = "Ventas"
    base_features = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion",
        "Descuento", "Costo_Transporte", "Feriado",
        "Categoria", "Proveedor", "Canal_Venta",
    ]
    eng_features = [
        "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
        "Stock_Actual_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos"
    ]
    
    features = [c for c in base_features + eng_features if c in df.columns]
    needed = features + [target]
    
    # Codificación Categórica (Todos numéricos para este stack)
    for col in ["Categoria", "Proveedor", "Canal_Venta"]:
        if col in df.columns:
            df[col] = df[col].fillna("Desconocido").astype("category").cat.codes

    # Limpieza
    data = df.dropna(subset=needed).copy().reset_index(drop=True)
    
    # Split Temporal
    unique_dates = np.sort(data["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - HOLDOUT_RATIO))
    cutoff_date = unique_dates[cutoff_idx - 1]
    
    # Retornamos datasets directos (todos usan las mismas features codificadas)
    X_tr = data.loc[data["Fecha"] <= cutoff_date, features]
    y_tr = data.loc[data["Fecha"] <= cutoff_date, target]
    X_te = data.loc[data["Fecha"] > cutoff_date, features]
    y_te = data.loc[data["Fecha"] > cutoff_date, target]
    
    return X_tr, y_tr, X_te, y_te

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
    plt.xlabel("Ventas Reales")
    plt.ylabel("Ventas Predichas")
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
        # --- MODIFICACIÓN: ESCALA FIJA ---
        plt.ylim(-0.05, 1.05)
        plt.yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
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
        df_preds = pd.read_csv("predictions/pred_stack3_combined.csv")
    except FileNotFoundError:
        print("Error: Ejecuta el pipeline stack 3 primero para generar predictions/pred_stack3_combined.csv")
        return

    # === CORRECCIÓN CRÍTICA DE NANs ===
    print("Verificando y limpiando NaNs en predicciones...")
    cols_to_check = ["Ventas_true", "pred_gbm", "pred_svr", "pred_et", "pred_ens"]
    original_len = len(df_preds)
    
    # Esto elimina filas vacías por lags
    df_preds = df_preds.dropna(subset=cols_to_check).reset_index(drop=True)
    
    print(f"Filas limpias para graficar: {original_len} -> {len(df_preds)}")
    # ==================================

    y_true = df_preds["Ventas_true"]
    preds_dict = {
        "GBM": df_preds["pred_gbm"],
        "SVR": df_preds["pred_svr"],
        "Extra Trees": df_preds["pred_et"],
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
        
    plt.title("Comparación de Precisión (Scatter) - Stack 3", fontsize=14, fontweight='bold')
    plt.xlabel("Ventas Reales"); plt.ylabel("Ventas Predichas")
    plt.xlim(min_v, max_v); plt.ylim(min_v, max_v)
    plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_combined.png", dpi=150)
    plt.close()

    # ---------------------------------------------------------
    # CÁLCULO DE HISTORIALES
    # ---------------------------------------------------------
    print("\nCalculando historiales de entrenamiento (Paciencia)...")
    X_tr, y_tr, X_te, y_te = load_and_split_data()
    gbm, svr, et, ens = get_models()
    
    var_y = np.var(y_te)

    # A. GBM (Staged Predict - Nativo)
    print("  - Calculando GBM...")
    gbm.fit(X_tr, y_tr)
    # Generador de predicciones por etapa
    gbm_staged_preds = list(gbm.staged_predict(X_te))
    gbm_rmse = [np.sqrt(mean_squared_error(y_te, p)) for p in gbm_staged_preds]
    gbm_iter = np.arange(1, len(gbm_rmse) + 1)
    gbm_r2 = [r2_score(y_te, p) for p in gbm_staged_preds]

    # B. Extra Trees (Simulado por pasos)
    print("  - Calculando Extra Trees (Simulado)...")
    et_sizes = [1, 10, 30, 50, 100, 140, 161]
    et_rmse = []
    et_r2 = []
    for n in et_sizes:
        et_temp = ExtraTreesRegressor(
            n_estimators=n, max_depth=21, max_features=0.732, min_samples_leaf=9, 
            random_state=42, n_jobs=-1
        )
        et_temp.fit(X_tr, y_tr)
        y_pred = et_temp.predict(X_te)
        et_rmse.append(np.sqrt(mean_squared_error(y_te, y_pred)))
        et_r2.append(r2_score(y_te, y_pred))

    # C. SVR (No iterativo - Cálculo estático para referencia)
    print("  - Calculando SVR (Estático)...")
    svr.fit(X_tr, y_tr)
    svr_pred = svr.predict(X_te)
    svr_rmse_val = np.sqrt(mean_squared_error(y_te, svr_pred))
    svr_r2_val = r2_score(y_te, svr_pred)

    # D. Ensemble (Meta - Iterativo gblinear)
    print("  - Calculando Ensemble...")
    # Predicciones base
    et.fit(X_tr, y_tr) # ET completo para el meta
    Z_tr = pd.DataFrame({
        "gbm": gbm.predict(X_tr),
        "svr": svr.predict(X_tr),
        "et": et.predict(X_tr)
    })
    Z_te = pd.DataFrame({
        "gbm": gbm.predict(X_te),
        "svr": svr.predict(X_te),
        "et": et.predict(X_te)
    })
    
    ens.fit(Z_tr, y_tr, eval_set=[(Z_te, y_te)], verbose=False)
    
    if hasattr(ens, 'evals_result') and ens.evals_result():
        ens_rmse = ens.evals_result()['validation_0']['rmse']
        ens_iter = np.arange(1, len(ens_rmse) + 1)
        ens_r2 = [1 - (val**2 / var_y) for val in ens_rmse]
    else:
        final_ens_pred = ens.predict(Z_te)
        final_rmse_ens = np.sqrt(mean_squared_error(y_te, final_ens_pred))
        final_r2_ens = r2_score(y_te, final_ens_pred)
        # Simulamos linea recta
        ens_iter = gbm_iter
        ens_rmse = [final_rmse_ens] * len(gbm_iter)
        ens_r2 = [final_r2_ens] * len(gbm_iter)

    # ---------------------------------------------------------
    # 2. GRÁFICOS DE PÉRDIDA (RMSE)
    # ---------------------------------------------------------
    print("\n2. Generando Curvas de Pérdida...")
    
    plot_single_curve(gbm_iter, gbm_rmse, "GBM", "RMSE", "Pérdida Real", "loss_gbm.png", "down")
    plot_single_curve(ens_iter, ens_rmse, "Ensemble", "RMSE", "Pérdida Real", "loss_ensemble.png", "down")
    
    plt.figure(figsize=(9, 6))
    plt.plot(et_sizes, et_rmse, color=COLORS["Extra Trees"], marker='o', label="Extra Trees")
    plt.title("Pérdida Real: Extra Trees", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("RMSE"); plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_et.png", dpi=150); plt.close()

    plt.figure(figsize=(9, 6))
    plt.plot(gbm_iter, gbm_rmse, label='GBM', color=COLORS["GBM"])
    plt.plot(et_sizes, et_rmse, label='Extra Trees', color=COLORS["Extra Trees"], marker='o')
    plt.plot(ens_iter, ens_rmse, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.axhline(svr_rmse_val, label='SVR (Ref)', color=COLORS["SVR"], linestyle='--', alpha=0.7)
    plt.title("Comparación de Pérdida Real (RMSE) - Stack 3", fontsize=14, fontweight='bold')
    plt.xlabel("Iteraciones / Árboles"); plt.ylabel("RMSE")
    plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "loss_combined.png", dpi=150); plt.close()

    # ---------------------------------------------------------
    # 3. GRÁFICOS DE EVOLUCIÓN (R2) - CON ESCALA FIJA
    # ---------------------------------------------------------
    print("\n3. Generando Curvas de Evolución R2...")

    plot_single_curve(gbm_iter, gbm_r2, "GBM", "R2 Score", "Evolución", "r2_evolution_gbm.png", "up")
    plot_single_curve(ens_iter, ens_r2, "Ensemble", "R2 Score", "Evolución", "r2_evolution_ensemble.png", "up")

    # Extra Trees Individual
    plt.figure(figsize=(9, 6))
    plt.plot(et_sizes, et_r2, color=COLORS["Extra Trees"], marker='o', label="Extra Trees")
    plt.title("Evolución: Extra Trees", fontweight='bold')
    plt.xlabel("Árboles"); plt.ylabel("R2 Score")
    # --- ESCALA FIJA ---
    plt.ylim(-0.05, 1.05); plt.yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    plt.grid(True, alpha=0.3); plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "r2_evolution_et.png", dpi=150); plt.close()

    # Combinado
    plt.figure(figsize=(9, 6))
    plt.plot(gbm_iter, gbm_r2, label='GBM', color=COLORS["GBM"])
    plt.plot(et_sizes, et_r2, label='Extra Trees', color=COLORS["Extra Trees"], marker='o')
    plt.plot(ens_iter, ens_r2, label='Ensemble', color=COLORS["Ensemble"], linewidth=2.5)
    plt.axhline(svr_r2_val, label='SVR (Ref)', color=COLORS["SVR"], linestyle='--', alpha=0.7)
    plt.title("Comparación de Evolución R2 - Stack 3", fontsize=14, fontweight='bold')
    # --- ESCALA FIJA ---
    plt.ylim(-0.05, 1.05); plt.yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    plt.legend(loc='lower right'); plt.grid(True, alpha=0.3); plt.tight_layout()
    plt.savefig(PLOTS_DIR / "r2_evolution_combined.png", dpi=150); plt.close()

    # ---------------------------------------------------------
    # 4. GRÁFICO DE BARRAS (R2) - CON ESCALA FIJA
    # ---------------------------------------------------------
    print("\n4. Generando Gráfico de Barras...")
    r2_scores = [r2_score(y_true, preds_dict[m]) for m in preds_dict.keys()]
    model_names = list(preds_dict.keys())
    bar_colors = [COLORS[m] for m in model_names]

    plt.figure(figsize=(9, 6))
    bars = plt.bar(model_names, r2_scores, color=bar_colors, edgecolor='black', alpha=0.8)
    plt.title("Ranking Final Stack 3 ($R^2$ Score)", fontsize=14, pad=15)
    plt.ylabel("$R^2$ Score")
    # --- ESCALA FIJA ---
    plt.ylim(0, 1.05); plt.yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height, f'{height:.4f}', 
                 ha='center', va='bottom', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "comparison_bar_r2.png", dpi=150)
    plt.close()

    print(f"\n✅ ¡Álbum completo (Stack 3) generado en: {PLOTS_DIR}")

if __name__ == "__main__":
    main()