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
# Rutas de entrada
INPUT_CSV = "predictions/pred_stack2_test.csv"  
INPUT_TRAIN_CSV = "predictions/pred_stack2_train.csv" 

# Ruta base de salida (se crean subcarpetas dentro)
BASE_OUTPUT_DIR = Path("plots/stack2_resultados")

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

# PALETA DE COLORES PERSONALIZADA
COLORS = {
    "Random Forest": "orange",
    "LightGBM": "#d62728",    # Rojo ladrillo
    "CatBoost": "#bcbd22",    # Dorado/Verde oliva
    "Ensemble": "#1f77b4"     # Azul estándar
}

# Mapeo de nombres de columnas a nombres legibles
MODEL_MAP = {
    'pred_rf': 'Random Forest',
    'pred_lgbm': 'LightGBM',
    'pred_cat': 'CatBoost',
    'pred_ens': 'Ensemble'
}

def main():
    # --- CARGAR DATOS (Se hace una sola vez) ---
    print(f"Cargando datos de test desde: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"ERROR: No se encuentra {INPUT_CSV}. Ejecuta 'pipeline_stack2_scientific.py' primero.")
        return

    df['Fecha'] = pd.to_datetime(df['Fecha'])
    
    # Identificar la columna target real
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
    print("\nPreparando datos de Importancia de Variables (Meta-Modelo Stack 2)...")
    importances = None
    nice_names = None
    
    try:
        df_train = pd.read_csv(INPUT_TRAIN_CSV)
        available_cols = [c for c in df_train.columns if 'pred_' in c and 'ens' not in c]
        
        if len(available_cols) >= 2:
            X_meta = df_train[available_cols]
            target_train_col = [c for c in df_train.columns if "_true" in c][0]
            y_meta = df_train[target_train_col]

            # Re-entrenar Meta
            meta_model = XGBRegressor(
                random_state=42, n_jobs=-1,
                monotone_constraints='(1, 1, 1)', 
                colsample_bytree=0.9459,
                learning_rate=0.0167,
                max_depth=2,
                n_estimators=209,
                reg_alpha=0.6005,
                reg_lambda=0.5283,
                subsample=0.6207
            )
            meta_model.fit(X_meta, y_meta)
            importances = meta_model.feature_importances_
            
            # Generar nombres bonitos para la leyenda
            nice_names = []
            for c in available_cols:
                if 'rf' in c: nice_names.append('Random Forest')
                elif 'lgbm' in c: nice_names.append('LightGBM')
                elif 'cat' in c: nice_names.append('CatBoost')
                else: nice_names.append(c)
        else:
            print("⚠️ No se encontraron las columnas de predicciones base en el CSV de train. Se omite Feature Importance.")

    except FileNotFoundError:
        print(f"⚠️ ADVERTENCIA: No se encontró {INPUT_TRAIN_CSV}. Se omite Feature Importance.")


    # ========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # ========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_OUTPUT_DIR / "espanol",
            "txt": {
                "fig1_title_a": "(A) Dinámica de Predicción de Inventario (Zoom 20 Semanas)",
                "fig1_ylabel_a": "Nivel de Stock (Unidades)",
                "fig1_xlabel_a": "Tiempo (Semanal)",
                "fig1_leg_real": "Real (Observado)",
                "fig1_leg_best": "Best Single ({})",
                "fig1_leg_ens": "Stacking Ensemble",
                
                "fig1_title_b": "(B) Análisis de Dispersión: Real vs. Pronóstico",
                "fig1_xlabel_b": "Stock Real",
                "fig1_ylabel_b": "Stock Pronosticado",
                "fig1_leg_identity": "Identidad (y=x)",
                "fig1_leg_ens_scat": "Stacking",
                
                "fig2_title": "Contribución de Modelos al Stacking de Inventario (Stack 2)",
                "fig2_xlabel": "Importancia Relativa (Gain) - Monotonicidad Activada"
            }
        },
        {
            "code": "en",
            "folder": BASE_OUTPUT_DIR / "english",
            "txt": {
                "fig1_title_a": "(A) Inventory Prediction Dynamics (20-Week Zoom)",
                "fig1_ylabel_a": "Stock Level (Units)",
                "fig1_xlabel_a": "Time (Weekly)",
                "fig1_leg_real": "Actual (Observed)",
                "fig1_leg_best": "Best Single ({})",
                "fig1_leg_ens": "Stacking Ensemble",
                
                "fig1_title_b": "(B) Dispersion Analysis: Actual vs. Forecast",
                "fig1_xlabel_b": "Actual Stock",
                "fig1_ylabel_b": "Forecasted Stock",
                "fig1_leg_identity": "Identity (y=x)",
                "fig1_leg_ens_scat": "Stacking",
                "fig1_annotation": "Higher operational\nstability",
                
                "fig2_title": "Model Contribution to Inventory Stacking (Stack 2)",
                "fig2_xlabel": "Relative Importance (Gain) - Monotonicity Enabled"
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
        zoom_subset = df_agg.iloc[25:45]

        ax1.plot(zoom_subset['Fecha'], zoom_subset[target_col], 
                 color='black', linewidth=2.5, label=txt['fig1_leg_real'], zorder=1)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset[best_base_col], 
                 color=COLORS[best_base_name], linestyle='--', linewidth=1.5, marker='o', markersize=4, 
                 label=txt['fig1_leg_best'].format(best_base_name), zorder=2)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset['pred_ens'], 
                 color=COLORS["Ensemble"], linewidth=2, marker='s', markersize=4, 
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
        min_val = min(sample_plot[target_col].min(), sample_plot['pred_ens'].min())
        
        ax2.plot([min_val, max_val], [min_val, max_val], color='black', linestyle='--', linewidth=1.5, label=txt['fig1_leg_identity'])

        ax2.scatter(sample_plot[target_col], sample_plot[best_base_col], 
                    color=COLORS[best_base_name], alpha=0.3, s=20, edgecolor='none', label=best_base_name)

        ax2.scatter(sample_plot[target_col], sample_plot['pred_ens'], 
                    color=COLORS["Ensemble"], alpha=0.5, s=20, edgecolor='none', label=txt['fig1_leg_ens_scat'])

        ax2.set_title(txt['fig1_title_b'], fontweight='bold', loc='left')
        ax2.set_xlabel(txt['fig1_xlabel_b'])
        ax2.set_ylabel(txt['fig1_ylabel_b'])
        ax2.legend(loc='upper left', frameon=True)
        ax2.grid(True, linestyle=':', alpha=0.6)

        # Anotación traducida
        ax2.text(0.05, 0.85, txt['fig1_annotation'], transform=ax2.transAxes, 
                 fontsize=10, color=COLORS["Ensemble"], verticalalignment='top', 
                 bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

        output_file = out_dir / "Figura_Compuesta_Stack2_Publication_Ready.png"
        plt.savefig(output_file, bbox_inches='tight')
        plt.close()

        # ----------------------------------------------------
        # FIGURA 2: FEATURE IMPORTANCE
        # ----------------------------------------------------
        if importances is not None:
            plt.figure(figsize=(8, 5))
            
            df_imp = pd.DataFrame({'Modelo Base': nice_names, 'Importancia': importances})
            df_imp = df_imp.sort_values('Importancia', ascending=False)

            bar_colors = [COLORS[name] for name in df_imp['Modelo Base']]

            sns.barplot(x='Importancia', y='Modelo Base', data=df_imp, palette=bar_colors)
            
            plt.title(txt['fig2_title'], fontweight='bold')
            plt.xlabel(txt['fig2_xlabel'])
            plt.ylabel('')
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            
            output_imp = out_dir / "Feature_Importance_Stack2.png"
            plt.savefig(output_imp, bbox_inches='tight')
            plt.close()

    print("="*40)
    print("✅ Proceso completado.")
    print(f"📁 Español: {BASE_OUTPUT_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_OUTPUT_DIR / 'english'}")

if __name__ == "__main__":
    main()