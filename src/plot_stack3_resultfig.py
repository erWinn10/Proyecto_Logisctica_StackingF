import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
import numpy as np
from sklearn.metrics import r2_score
from pathlib import Path
from xgboost import XGBRegressor

# ==========================================
# 1. CONFIGURACIÓN DE RUTAS Y ESTILO
# ==========================================
INPUT_CSV = "predictions/pred_stack3_test.csv"  
INPUT_TRAIN_CSV = "predictions/pred_stack3_train.csv" 

# Ruta base de salida (se crean subcarpetas dentro)
BASE_OUTPUT_DIR = Path("plots/stack3_resultados")

# Estilo Académico
sns.set_style("whitegrid")
plt.rcParams.update({
    'font.family': 'serif',     
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300           
})

# PALETA DE COLORES (Distintiva para Stack 3)
COLORS = {
    "Extra Trees": "#2ca02c",      # Verde
    "Gradient Boosting": "#ff7f0e", # Naranja
    "SVR": "#9467bd",              # Púrpura
    "Ensemble": "#d62728"          # Rojo
}

# Mapeo de columnas
MODEL_MAP = {
    'pred_et': 'Extra Trees',
    'pred_gbm': 'Gradient Boosting',
    'pred_svr': 'SVR',
    'pred_ens': 'Ensemble'
}

def main():
    # --- CARGAR DATOS (Se hace una sola vez) ---
    print(f"Cargando datos de test desde: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"ERROR: No se encuentra {INPUT_CSV}. Ejecuta 'pipeline_stack3_scientific.py'.")
        return

    df['Fecha'] = pd.to_datetime(df['Fecha'])
    
    # Identificar columna target (Ventas_true)
    target_col = [c for c in df.columns if "_true" in c][0]
    print(f"Target detectado: {target_col}")

    # --- EVALUAR MEJOR MODELO BASE ---
    scores = {}
    for col, name in MODEL_MAP.items():
        if col in df.columns:
            scores[name] = r2_score(df[target_col], df[col])
    
    base_scores = {k: v for k, v in scores.items() if k != 'Ensemble'}
    best_base_name = max(base_scores, key=base_scores.get)
    best_base_col = [k for k, v in MODEL_MAP.items() if v == best_base_name][0]
    
    print(f"Mejor Modelo Base: {best_base_name} (R2={base_scores[best_base_name]:.4f})")
    print(f"Stacking Ensemble: (R2={scores['Ensemble']:.4f})")

    # --- PREPARAR DATOS PARA FEATURE IMPORTANCE ---
    print("\nPreparando datos de Pesos del Meta-Modelo Lineal...")
    importances = None
    nice_names = None
    
    try:
        df_train = pd.read_csv(INPUT_TRAIN_CSV)
        raw_cols = ['pred_gbm', 'pred_svr', 'pred_et']
        meta_cols = [c for c in raw_cols if c in df_train.columns]
        
        if meta_cols:
            X_meta = df_train[meta_cols]
            y_meta = df_train[f"{target_col.replace('_true', '')}_true"]

            # Re-entrenar Meta (XGBoost LINEAR)
            meta_model = XGBRegressor(
                random_state=42, n_jobs=-1,
                booster='gblinear',             # <--- CLAVE: Modelo Lineal
                feature_selector='shuffle',
                learning_rate=0.2149,
                reg_alpha=1.369,
                reg_lambda=0.611,
                updater='coord_descent'
            )
            meta_model.fit(X_meta, y_meta)

            # Extraer PESOS (Coefficients)
            importances = meta_model.feature_importances_
            
            # Generar nombres bonitos para la leyenda
            labels_map = {
                'pred_et': 'Extra Trees',
                'pred_gbm': 'Gradient Boosting',
                'pred_svr': 'SVR'
            }
            nice_names = [labels_map.get(c, c) for c in meta_cols]
        else:
             print("No se encontraron columnas de predicciones base para Feature Importance.")

    except FileNotFoundError:
        print(f"⚠️ ADVERTENCIA: No se encontró {INPUT_TRAIN_CSV}.")


    # ========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # ========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_OUTPUT_DIR / "espanol",
            "txt": {
                "fig1_title_a": "(A) Predicción de Demanda Estocástica (Zoom)",
                "fig1_ylabel_a": "Volumen de Ventas",
                "fig1_xlabel_a": "Tiempo (Semanal)",
                "fig1_leg_real": "Ventas Reales",
                "fig1_leg_base": "{} (Base)",
                "fig1_leg_ens": "Stacking (Linear Meta)",
                
                "fig1_title_b": "(B) Dispersión: Real vs. Pronóstico",
                "fig1_xlabel_b": "Ventas Reales",
                "fig1_ylabel_b": "Ventas Pronosticadas",
                "fig1_leg_identity": "Identidad",
                "fig1_leg_ens_scat": "Stacking",
                
                
                "fig2_title": "Contribución de Modelos en Meta-Linear (Stack 3)",
                "fig2_xlabel": "Magnitud del Coeficiente (Influencia en la Predicción)"
            }
        },
        {
            "code": "en",
            "folder": BASE_OUTPUT_DIR / "english",
            "txt": {
                "fig1_title_a": "(A) Stochastic Demand Prediction (Zoom)",
                "fig1_ylabel_a": "Sales Volume",
                "fig1_xlabel_a": "Time (Weekly)",
                "fig1_leg_real": "Actual Sales",
                "fig1_leg_base": "{} (Base)",
                "fig1_leg_ens": "Stacking (Linear Meta)",
                
                "fig1_title_b": "(B) Dispersion: Actual vs. Forecast",
                "fig1_xlabel_b": "Actual Sales",
                "fig1_ylabel_b": "Forecasted Sales",
                "fig1_leg_identity": "Identity",
                "fig1_leg_ens_scat": "Stacking",
                "fig1_annotation": "Robustness against\nstochastic noise",
                
                "fig2_title": "Model Contribution in Meta-Linear (Stack 3)",
                "fig2_xlabel": "Coefficient Magnitude (Prediction Influence)"
            }
        }
    ]

    # ========================================================
    # BUCLE DE GENERACIÓN DE GRÁFICOS
    # ========================================================
    for lang in languages:
        txt = lang["txt"]
        out_dir = lang["folder"]
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerando gráficos en: {lang['code'].upper()} -> {out_dir}")

        # ----------------------------------------------------
        # FIGURA 1: COMPUESTA (ZOOM + SCATTER)
        # ----------------------------------------------------
        fig = plt.figure(figsize=(14, 6), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1]) 

        ax1 = fig.add_subplot(gs[0, 0]) 
        ax2 = fig.add_subplot(gs[0, 1]) 

        # --- PANEL A: ZOOM TEMPORAL ---
        df_agg = df.groupby('Fecha')[[target_col, best_base_col, 'pred_ens']].sum().reset_index()
        
        if len(df_agg) > 40:
            zoom_subset = df_agg.iloc[15:45]
        else:
            zoom_subset = df_agg.head(30)

        ax1.plot(zoom_subset['Fecha'], zoom_subset[target_col], 
                 color='black', linewidth=2.0, label=txt['fig1_leg_real'], zorder=1)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset[best_base_col], 
                 color=COLORS[best_base_name], linestyle='--', linewidth=1.5, marker='^', markersize=4, 
                 label=txt['fig1_leg_base'].format(best_base_name), zorder=2)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset['pred_ens'], 
                 color=COLORS["Ensemble"], linewidth=2.5, marker='o', markersize=4, alpha=0.8,
                 label=txt['fig1_leg_ens'], zorder=3)

        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        ax1.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha="right")

        ax1.set_title(txt['fig1_title_a'], fontweight='bold', loc='left')
        ax1.set_ylabel(txt['fig1_ylabel_a'])
        ax1.set_xlabel(txt['fig1_xlabel_a'])
        ax1.legend(frameon=True, fancybox=True, framealpha=0.9)
        ax1.grid(True, linestyle=':', alpha=0.6)

        # --- PANEL B: SCATTER PLOT ---
        sample_plot = df.sample(n=min(2000, len(df)), random_state=42)
        
        max_val = max(sample_plot[target_col].max(), sample_plot['pred_ens'].max())
        min_val = 0 
        
        ax2.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--', linewidth=1.5, label=txt['fig1_leg_identity'])

        ax2.scatter(sample_plot[target_col], sample_plot[best_base_col], 
                    color=COLORS[best_base_name], alpha=0.4, s=20, edgecolor='none', label=best_base_name)

        ax2.scatter(sample_plot[target_col], sample_plot['pred_ens'], 
                    color=COLORS["Ensemble"], alpha=0.5, s=20, edgecolor='none', label=txt['fig1_leg_ens_scat'])

        ax2.set_title(txt['fig1_title_b'], fontweight='bold', loc='left')
        ax2.set_xlabel(txt['fig1_xlabel_b'])
        ax2.set_ylabel(txt['fig1_ylabel_b'])
        ax2.legend(loc='upper left', frameon=True)
        ax2.grid(True, linestyle=':', alpha=0.6)

        # Anotación traducida
        ax2.text(0.05, 0.90, txt['fig1_annotation'], transform=ax2.transAxes, 
                 fontsize=10, color=COLORS["Ensemble"], verticalalignment='top', 
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        output_file = out_dir / "Figura_Compuesta_Stack3_Publication_Ready.png"
        plt.savefig(output_file, bbox_inches='tight')
        plt.close()

        # ----------------------------------------------------
        # FIGURA 2: FEATURE IMPORTANCE
        # ----------------------------------------------------
        if importances is not None:
            plt.figure(figsize=(8, 5))
            
            df_imp = pd.DataFrame({'Modelo Base': nice_names, 'Peso (Weight)': importances})
            df_imp = df_imp.sort_values('Peso (Weight)', ascending=False)
            
            bar_colors = [COLORS.get(name, 'gray') for name in df_imp['Modelo Base']]

            sns.barplot(x='Peso (Weight)', y='Modelo Base', data=df_imp, palette=bar_colors)
            
            plt.title(txt['fig2_title'], fontweight='bold')
            plt.xlabel(txt['fig2_xlabel'])
            plt.ylabel('')
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            
            output_imp = out_dir / "Feature_Importance_Stack3.png"
            plt.savefig(output_imp, bbox_inches='tight')
            plt.close()

    print("="*40)
    print("✅ Proceso completado.")
    print(f"📁 Español: {BASE_OUTPUT_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_OUTPUT_DIR / 'english'}")

if __name__ == "__main__":
    main()