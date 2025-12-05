# -*- coding: utf-8 -*-
"""
Script de Gráficos de Series de Tiempo (Stack 1 - Abastecimiento) MULTI-IDIOMA.

"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# --- Configuración Base ---
BASE_PLOTS_DIR = Path("plots") / "realvspredicho"

# Colores consistentes
COLORS = {
    "Real": "black",
    "Random Forest": "orange",
    "Gradient Boosting": "green",
    "SVR": "purple",
    "Ensemble": "#1f77b4" # Azul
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
    print("📈 Generando gráficos de Series de Tiempo (Multi-Idioma)...")

    # 1. Cargar predicciones
    try:
        df = pd.read_csv("predictions/pred_stack1_test.csv")
    except FileNotFoundError:
        print("🚨 Error: No se encuentra predictions/pred_stack1_test.csv")
        return

    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")

    # 2. Agregación Semanal (Suma de todos los SKUs)
    agg = (
        df.groupby("Fecha", as_index=False)
        .agg({
            "Pedido_Emitido_true": "sum",
            "pred_rf": "sum",
            "pred_gbr": "sum",
            "pred_svr": "sum",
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
                "units": "Unidades (Suma Semanal)",
                "date": "Fecha",
                "title_ind": "Serie de Tiempo: Real vs {} (Holdout)",
                "title_comp": "Comparativa Global de Pronósticos (Holdout)",
                "title_resid_a": "A. Pronóstico vs Realidad (Ensemble)",
                "title_resid_b": "B. Error Semanal (Predicho - Real)",
                "ylabel_resid": "Error (Unidades)",
                "ens_label": "Ensemble (Stacking)"
            }
        },
        {
            "code": "en",
            "folder": BASE_PLOTS_DIR / "english",
            "labels": {
                "real": "Actual (Historical)",
                "pred_prefix": "Prediction",
                "units": "Units (Weekly Sum)",
                "date": "Date",
                "title_ind": "Time Series: Actual vs {} (Holdout)",
                "title_comp": "Global Forecast Comparison (Holdout)",
                "title_resid_a": "A. Forecast vs Actual (Ensemble)",
                "title_resid_b": "B. Weekly Error (Predicted - Actual)",
                "ylabel_resid": "Error (Units)",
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
            plt.plot(agg["Fecha"], agg["Pedido_Emitido_true"], 
                     label=labels["real"], color="gray", linestyle='--', alpha=0.6)
            
            # Modelo
            plt.plot(agg["Fecha"], agg[pred_col], 
                     label=f"{labels['pred_prefix']} {model_name}", 
                     color=COLORS.get(model_name, 'blue'), linewidth=2)
            
            plt.title(labels["title_ind"].format(model_name), fontweight='bold')
            plt.xlabel(labels["date"])
            plt.ylabel(labels["units"])
            
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b-%y'))
            plt.gca().xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            plt.xticks(rotation=45)
            
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_dir / filename, dpi=300)
            plt.close()

        plot_individual("pred_rf", "Random Forest", "serie_rf.png")
        plot_individual("pred_gbr", "Gradient Boosting", "serie_gbr.png")
        plot_individual("pred_svr", "SVR", "serie_svr.png")
        plot_individual("pred_ens", "Ensemble", "serie_ensemble.png")

        # --- B. GRÁFICO COMPARATIVO ---
        plt.figure(figsize=(9, 6))
        
        # Real
        plt.plot(agg["Fecha"], agg["Pedido_Emitido_true"], 
                 label="Real", color="black", linewidth=2.5, alpha=0.3)
        
        # Modelos
        plt.plot(agg["Fecha"], agg["pred_svr"], label="SVR", color=COLORS["SVR"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_gbr"], label="GBR", color=COLORS["Gradient Boosting"], linewidth=1.2, alpha=0.7)
        plt.plot(agg["Fecha"], agg["pred_rf"], label="RF", color=COLORS["Random Forest"], linewidth=1.2, alpha=0.7)
        
        # Ensemble
        plt.plot(agg["Fecha"], agg["pred_ens"], 
                 label=labels["ens_label"], color=COLORS["Ensemble"], linewidth=2.0)

        plt.title(labels["title_comp"], fontweight='bold')
        plt.xlabel(labels["date"])
        plt.ylabel(labels["units"])
        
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
        ax1.plot(agg["Fecha"], agg["Pedido_Emitido_true"], label="Real", color="black", alpha=0.4)
        ax1.plot(agg["Fecha"], agg["pred_ens"], label="Ensemble", color=COLORS["Ensemble"], linewidth=2)
        ax1.set_title(labels["title_resid_a"], fontweight='bold', loc='left')
        ax1.set_ylabel(labels["units"]) # Usamos el mismo label de unidades
        ax1.legend(loc="upper right")
        ax1.grid(True, alpha=0.3)
        
        # Panel Inferior
        residuals = agg["pred_ens"] - agg["Pedido_Emitido_true"]
        bar_colors = ['red' if x > 0 else 'blue' for x in residuals]
        
        ax2.bar(agg["Fecha"], residuals, color=bar_colors, alpha=0.6, width=5)
        ax2.axhline(0, color="black", linewidth=1)
        ax2.set_title(labels["title_resid_b"], fontweight='bold', loc='left')
        ax2.set_ylabel(labels["ylabel_resid"])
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