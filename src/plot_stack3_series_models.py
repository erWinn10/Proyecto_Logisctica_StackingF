# -*- coding: utf-8 -*-
"""
Script de Gráficos de Series de Tiempo (Stack 3 - Ventas) MULTI-IDIOMA.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# --- Configuración Base ---
BASE_PLOTS_DIR = Path("plots") / "realvspredicho_stack3_scientific"

# Colores (Ajustados para Stack 3)
COLORS = {
    "Real": "black",
    "GBM": "#9467bd",          # Púrpura
    "SVR": "#e377c2",          # Rosa/Magenta
    "Extra Trees": "#2ca02c",  # Verde
    "Ensemble": "#1f77b4"      # Azul estándar (Meta)
}

# Estilo Paper (ESTRICTAMENTE IGUAL A STACK 2)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'lines.linewidth': 1.5,
    'figure.figsize': (9, 6),
    'figure.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3
})

def main():
    print("📈 Generando gráficos de Series de Tiempo Stack 3 (Multi-Idioma)...")

    # 1. Cargar predicciones
    pred_path = Path("predictions/pred_stack3_test.csv")
    if not pred_path.exists():
        print(f"🚨 ERROR: No existe {pred_path}")
        return

    df = pd.read_csv(pred_path)
    df["Fecha"] = pd.to_datetime(df["Fecha"])

    # 2. Agregación Semanal
    target_col = "Ventas_true" if "Ventas_true" in df.columns else "Ventas"
    
    agg = (
        df.groupby("Fecha", as_index=False)
        .agg({
            target_col: "sum",
            "pred_gbm": "sum",
            "pred_svr": "sum",
            "pred_et":  "sum",
            "pred_ens": "sum",
        })
        .sort_values("Fecha")
        .reset_index(drop=True)
    )
    
    print(f"✅ Datos agregados: {len(agg)} semanas. Target: {target_col}")

    # =========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # =========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_PLOTS_DIR / "espanol",
            "labels": {
                "real": "Real (Ventas)",
                "pred_prefix": "Predicción",
                "y_sales": "Ventas (Suma Semanal)",
                "y_sales_short": "Ventas",
                "date": "Fecha",
                "error": "Error",
                "title_ind": "Serie de Tiempo: Real vs {} (Holdout)",
                "title_comp": "Comparativa Global de Ventas (Holdout)",
                "title_resid_a": "A. Pronóstico Ventas vs Realidad (Ensemble)",
                "title_resid_b": "B. Error (Predicho - Real)",
                "ens_label": "Ensemble (Stacking)"
            }
        },
        {
            "code": "en",
            "folder": BASE_PLOTS_DIR / "english",
            "labels": {
                "real": "Actual (Sales)",
                "pred_prefix": "Prediction",
                "y_sales": "Sales (Weekly Sum)",
                "y_sales_short": "Sales",
                "date": "Date",
                "error": "Error",
                "title_ind": "Time Series: Actual vs {} (Holdout)",
                "title_comp": "Global Sales Comparison (Holdout)",
                "title_resid_a": "A. Sales Forecast vs Actual (Ensemble)",
                "title_resid_b": "B. Error (Predicted - Actual)",
                "ens_label": "Ensemble (Stacking)"
            }
        }
    ]

    # =========================================================
    # BUCLE DE GENERACIÓN
    # =========================================================
    for lang in languages:
        labels = lang["labels"]
        save_dir = lang["folder"]
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerando gráficos en: {lang['code'].upper()} -> {save_dir}")

        # --- A. GRÁFICOS INDIVIDUALES ---
        def plot_individual(pred_col, model_name, filename):
            plt.figure(figsize=(9, 6))
            
            # Real
            plt.plot(agg["Fecha"], agg[target_col], 
                     label=labels["real"], color="gray", linestyle='--', alpha=0.6)
            
            # Modelo
            plt.plot(agg["Fecha"], agg[pred_col], 
                     label=f"{labels['pred_prefix']} {model_name}", 
                     color=COLORS.get(model_name, 'blue'), linewidth=2)
            
            plt.title(labels["title_ind"].format(model_name), fontweight='bold')
            plt.xlabel(labels["date"])
            plt.ylabel(labels["y_sales"])
            
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
            plt.xticks(rotation=45)
            
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_dir / filename, dpi=300)
            plt.close()

        plot_individual("pred_gbm", "GBM", "stack3_series_gbm.png")
        plot_individual("pred_svr", "SVR", "stack3_series_svr.png")
        plot_individual("pred_et",  "Extra Trees", "stack3_series_et.png")
        plot_individual("pred_ens", "Ensemble", "stack3_series_ens.png")

        # --- B. GRÁFICO COMPARATIVO ---
        plt.figure(figsize=(9, 6))
        
        plt.plot(agg["Fecha"], agg[target_col], label="Real", color="black", linewidth=2.5, alpha=0.3)
        
        plt.plot(agg["Fecha"], agg["pred_gbm"], label="GBM", color=COLORS["GBM"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_svr"], label="SVR", color=COLORS["SVR"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_et"],  label="Extra Trees", color=COLORS["Extra Trees"], linewidth=1.2, alpha=0.7)
        
        plt.plot(agg["Fecha"], agg["pred_ens"], label=labels["ens_label"], color=COLORS["Ensemble"], linewidth=2.0)

        plt.title(labels["title_comp"], fontweight='bold')
        plt.xlabel(labels["date"])
        plt.ylabel(labels["y_sales"])
        
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
        plt.xticks(rotation=45)
        
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir / "stack3_series_all_models.png", dpi=300)
        plt.close()

        # --- C. GRÁFICO PRO (Residuales) ---
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Panel Superior
        ax1.plot(agg["Fecha"], agg[target_col], label="Real", color="black", alpha=0.4)
        ax1.plot(agg["Fecha"], agg["pred_ens"], label="Ensemble", color=COLORS["Ensemble"], linewidth=2)
        ax1.set_title(labels["title_resid_a"], fontweight='bold', loc='left')
        ax1.set_ylabel(labels["y_sales_short"])
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)
        
        # Panel Inferior
        residuals = agg["pred_ens"] - agg[target_col]
        bar_colors = ['red' if x > 0 else 'blue' for x in residuals]
        
        ax2.bar(agg["Fecha"], residuals, color=bar_colors, alpha=0.6, width=5) 
        ax2.axhline(0, color="black", linewidth=1)
        ax2.set_title(labels["title_resid_b"], fontweight='bold', loc='left')
        ax2.set_ylabel(labels["error"])
        ax2.set_xlabel(labels["date"])
        ax2.grid(True, alpha=0.3)
        
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_dir / "stack3_series_analitica_residuales.png", dpi=300)
        plt.close()

    print("="*40)
    print("✅ Gráficos generados correctamente.")
    print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")

if __name__ == "__main__":
    main()