# -*- coding: utf-8 -*-
"""
Script de Gráficos de Series de Tiempo (Stack 2 - Inventario) MULTI-IDIOMA.
ESTILO: Paper Q1 (Serif, 300 DPI, 9x6).

Genera carpetas separadas para Español e Inglés.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# --- Configuración Base ---
BASE_PLOTS_DIR = Path("plots") / "realvspredicho_stack2"

# Colores (Consistentes con Stack 2)
COLORS = {
    "Real": "black",
    "Random Forest": "orange",
    "LightGBM": "#d62728",   # Rojo ladrillo
    "CatBoost": "#bcbd22",   # Dorado/Verde oliva
    "Ensemble": "#1f77b4"    # Azul
}

# Estilo Paper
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
    print("📈 Generando gráficos de Series de Tiempo Stack 2 (Multi-Idioma)...")

    # 1. Cargar predicciones Stack 2
    try:
        df = pd.read_csv("predictions/pred_stack2_test.csv")
    except FileNotFoundError:
        print("🚨 Error: No se encuentra predictions/pred_stack2_test.csv")
        return

    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")

    # 2. Agregación Semanal
    agg = (
        df.groupby("Fecha", as_index=False)
        .agg({
            "Stock_Actual_true": "sum",
            "pred_rf": "sum",
            "pred_lgbm": "sum",
            "pred_cat": "sum",
            "pred_ens": "sum",
        })
        .sort_values("Fecha")
        .reset_index(drop=True)
    )
    
    print(f"✅ Datos agregados: {len(agg)} semanas.")

    # =========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # =========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_PLOTS_DIR / "espanol",
            "labels": {
                "real": "Real (Histórico)",
                "pred_prefix": "Predicción",
                "y_stock": "Stock (Suma Semanal)",
                "date": "Fecha",
                "units": "Unidades",
                "error": "Error",
                "title_ind": "Serie de Tiempo: Real vs {} (Holdout)",
                "title_comp": "Comparativa Global de Stock (Holdout)",
                "title_resid_a": "A. Pronóstico de Stock vs Realidad (Ensemble)",
                "title_resid_b": "B. Error de Stock (Predicho - Real)",
                "ens_label": "Ensemble (Stacking)"
            }
        },
        {
            "code": "en",
            "folder": BASE_PLOTS_DIR / "english",
            "labels": {
                "real": "Actual (Historical)",
                "pred_prefix": "Prediction",
                "y_stock": "Stock (Weekly Sum)",
                "date": "Date",
                "units": "Units",
                "error": "Error",
                "title_ind": "Time Series: Actual vs {} (Holdout)",
                "title_comp": "Global Stock Comparison (Holdout)",
                "title_resid_a": "A. Stock Forecast vs Actual (Ensemble)",
                "title_resid_b": "B. Stock Error (Predicted - Actual)",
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
            plt.plot(agg["Fecha"], agg["Stock_Actual_true"], 
                     label=labels["real"], color="gray", linestyle='--', alpha=0.6)
            
            # Modelo
            plt.plot(agg["Fecha"], agg[pred_col], 
                     label=f"{labels['pred_prefix']} {model_name}", 
                     color=COLORS.get(model_name, 'blue'), linewidth=2)
            
            plt.title(labels["title_ind"].format(model_name), fontweight='bold')
            plt.xlabel(labels["date"])
            plt.ylabel(labels["y_stock"])
            
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
            plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            plt.xticks(rotation=45)
            
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_dir / filename, dpi=300)
            plt.close()

        plot_individual("pred_rf", "Random Forest", "serie_rf.png")
        plot_individual("pred_lgbm", "LightGBM", "serie_lgbm.png")
        plot_individual("pred_cat", "CatBoost", "serie_cat.png")
        plot_individual("pred_ens", "Ensemble", "serie_ensemble.png")

        # --- B. GRÁFICO COMPARATIVO ---
        plt.figure(figsize=(9, 6))
        
        # Real (Fondo)
        plt.plot(agg["Fecha"], agg["Stock_Actual_true"], 
                 label="Real", color="black", linewidth=2.5, alpha=0.3)
        
        # Modelos
        plt.plot(agg["Fecha"], agg["pred_lgbm"], label="LGBM", color=COLORS["LightGBM"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_cat"], label="CatBoost", color=COLORS["CatBoost"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_rf"], label="RF", color=COLORS["Random Forest"], linewidth=1.2, alpha=0.7)
        
        # Ensemble
        plt.plot(agg["Fecha"], agg["pred_ens"], 
                 label=labels["ens_label"], color=COLORS["Ensemble"], linewidth=2.0)

        plt.title(labels["title_comp"], fontweight='bold')
        plt.xlabel(labels["date"])
        plt.ylabel(labels["y_stock"])
        
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
        plt.xticks(rotation=45)
        
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir / "serie_comparativa_all.png", dpi=300)
        plt.close()

        # --- C. GRÁFICO PRO (Residuales) ---
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, 
                                       gridspec_kw={'height_ratios': [3, 1]})
        
        # Panel Superior
        ax1.plot(agg["Fecha"], agg["Stock_Actual_true"], label="Real", color="black", alpha=0.4)
        ax1.plot(agg["Fecha"], agg["pred_ens"], label="Ensemble", color=COLORS["Ensemble"], linewidth=2)
        ax1.set_title(labels["title_resid_a"], fontweight='bold', loc='left')
        ax1.set_ylabel(labels["units"])
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)
        
        # Panel Inferior
        residuals = agg["pred_ens"] - agg["Stock_Actual_true"]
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
        plt.savefig(save_dir / "serie_analitica_residuales.png", dpi=300)
        plt.close()

    print("="*40)
    print("✅ Gráficos generados correctamente.")
    print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")

if __name__ == "__main__":
    main()