import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
import numpy as np
from sklearn.metrics import r2_score
from pathlib import Path
from xgboost import XGBRegressor

# ==========================================
# CONFIGURACIÓN DE RUTAS Y ESTILO
# ==========================================
# 1. Definir ruta de entrada
INPUT_CSV = "predictions/pred_stack1_test.csv"  
INPUT_TRAIN_CSV = "predictions/pred_stack1_train.csv" 

# 2. Definir ruta base de salida
BASE_OUTPUT_DIR = Path("plots/stack1_resultados")

# 3. Estilo 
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

# 4. PALETA DE COLORES PERSONALIZADA
COLORS = {
    "Random Forest": "orange",
    "Gradient Boosting": "green",
    "SVR": "purple",
    "Ensemble": "#1f77b4"  # Azul estándar
}

def main():
    # --- CARGAR DATOS (Se hace una sola vez) ---
    print(f"Cargando datos desde: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"ERROR: No se encuentra el archivo {INPUT_CSV}. Ejecuta primero el pipeline.")
        return

    df['Fecha'] = pd.to_datetime(df['Fecha'])
    target_col = 'Pedido_Emitido_true'
    
    # Métricas globales
    r2_ens = r2_score(df[target_col], df['pred_ens'])
    r2_rf = r2_score(df[target_col], df['pred_rf'])

    # --- PREPARAR DATOS PARA FEATURE IMPORTANCE (Se hace una sola vez) ---
    print("Preparando datos de Importancia de Variables...")
    importances = None
    feature_labels = None
    
    try:
        df_train = pd.read_csv(INPUT_TRAIN_CSV)
        meta_features = ['pred_rf', 'pred_gbr', 'pred_svr']
        X_meta = df_train[meta_features]
        # Ajuste nombre columna target si es necesario (asumiendo _true)
        y_meta_col = f"{target_col.replace('_true', '')}_true"
        # Si no existe tal cual, intentamos buscar la correcta o usar la misma si el csv train tiene _true
        if y_meta_col not in df_train.columns and target_col in df_train.columns:
             y_meta_col = target_col
        
        y_meta = df_train[y_meta_col]

        # Re-entrenar Meta (Lógica original)
        meta_model = XGBRegressor(
            random_state=42, n_jobs=-1,
            monotone_constraints='(1, 1, 1)',
            colsample_bytree=0.8174,
            learning_rate=0.0169,
            max_depth=5,
            n_estimators=215,
            reg_alpha=2.772,
            reg_lambda=2.139,
            subsample=0.688
        )
        meta_model.fit(X_meta, y_meta)
        importances = meta_model.feature_importances_
        
        # Mapeo base (independiente del idioma por ahora)
        feature_keys = ['Random Forest', 'Gradient Boosting', 'SVR'] # Orden correspondiente a meta_features
        
    except FileNotFoundError:
        print(f"⚠️ ADVERTENCIA: No se encontró {INPUT_TRAIN_CSV}. Se omitirá el gráfico de Importancia.")

    # ========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # ========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_OUTPUT_DIR / "espanol",
            "txt": {
                "fig1_title_a": "(A) Dinámica de Predicción de Abastecimiento (Zoom 20 Semanas)",
                "fig1_ylabel_a": "Unidades (Pedido Emitido)",
                "fig1_xlabel_a": "Tiempo (Semanal)",
                "fig1_leg_real": "Real (Observado)",
                "fig1_leg_rf": "Best Single (RF)",
                "fig1_leg_ens": "Stacking Ensemble",
                
                "fig1_title_b": "(B) Análisis de Dispersión: Real vs. Pronóstico",
                "fig1_xlabel_b": "Valor Real (Pedido Emitido)",
                "fig1_ylabel_b": "Valor Pronosticado",
                "fig1_leg_identity": "Identidad (y=x)",
                "fig1_leg_rf_scat": "RF Base",
                "fig1_leg_ens_scat": "Stacking",
                
                "fig2_title": "Contribución de Modelos Base al Stacking (Explicabilidad)",
                "fig2_xlabel": "Importancia Relativa (Gain)",
                "model_names": ["Random Forest", "Gradient Boosting", "SVR"]
            }
        },
        {
            "code": "en",
            "folder": BASE_OUTPUT_DIR / "english",
            "txt": {
                "fig1_title_a": "(A) Supply Prediction Dynamics (20-Week Zoom)",
                "fig1_ylabel_a": "Units (Order Issued)",
                "fig1_xlabel_a": "Time (Weekly)",
                "fig1_leg_real": "Actual (Observed)",
                "fig1_leg_rf": "Best Single (RF)",
                "fig1_leg_ens": "Stacking Ensemble",
                
                "fig1_title_b": "(B) Dispersion Analysis: Actual vs. Forecast",
                "fig1_xlabel_b": "Actual Value (Order Issued)",
                "fig1_ylabel_b": "Forecasted Value",
                "fig1_leg_identity": "Identity (y=x)",
                "fig1_leg_rf_scat": "Base RF",
                "fig1_leg_ens_scat": "Stacking",
                
                "fig2_title": "Base Model Contribution to Stacking (Explainability)",
                "fig2_xlabel": "Relative Importance (Gain)",
                "model_names": ["Random Forest", "Gradient Boosting", "SVR"]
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
        df_agg = df.groupby('Fecha')[[target_col, 'pred_rf', 'pred_ens']].sum().reset_index()
        zoom_subset = df_agg.head(20) 

        ax1.plot(zoom_subset['Fecha'], zoom_subset[target_col], 
                 color='black', linewidth=2.5, label=txt['fig1_leg_real'], zorder=1)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset['pred_rf'], 
                 color=COLORS["Random Forest"], linestyle='--', linewidth=1.5, marker='o', markersize=4, 
                 label=f"{txt['fig1_leg_rf']} $R^2$={r2_rf:.2f}", zorder=2)
        
        ax1.plot(zoom_subset['Fecha'], zoom_subset['pred_ens'], 
                 color=COLORS["Ensemble"], linewidth=2, marker='s', markersize=4, 
                 label=f"{txt['fig1_leg_ens']} $R^2$={r2_ens:.2f}", zorder=3)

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

        ax2.scatter(sample_plot[target_col], sample_plot['pred_rf'], 
                    color=COLORS["Random Forest"], alpha=0.3, s=20, edgecolor='none', label=txt['fig1_leg_rf_scat'])

        ax2.scatter(sample_plot[target_col], sample_plot['pred_ens'], 
                    color=COLORS["Ensemble"], alpha=0.5, s=20, edgecolor='none', label=txt['fig1_leg_ens_scat'])

        ax2.set_title(txt['fig1_title_b'], fontweight='bold', loc='left')
        ax2.set_xlabel(txt['fig1_xlabel_b'])
        ax2.set_ylabel(txt['fig1_ylabel_b'])
        ax2.legend(loc='upper left', frameon=True)
        ax2.grid(True, linestyle=':', alpha=0.6)

        output_file = out_dir / "Figura_Compuesta_Stack1_Publication_Ready.png"
        plt.savefig(output_file, bbox_inches='tight')
        plt.close()

        # ----------------------------------------------------
        # FIGURA 2: FEATURE IMPORTANCE
        # ----------------------------------------------------
        if importances is not None:
            plt.figure(figsize=(8, 5))
            
            # Usar nombres traducidos
            current_labels = txt['model_names']
            
            # Crear DF para plot
            df_imp = pd.DataFrame({'Modelo Base': current_labels, 'Importancia': importances})
            df_imp = df_imp.sort_values('Importancia', ascending=False)

            # Mapeo de colores (necesitamos mapear los nombres traducidos a las claves originales en COLORS)
            # Como el orden es fijo [RF, GBR, SVR] en features, hacemos un mapeo manual seguro
            color_map_logic = {
                current_labels[0]: COLORS["Random Forest"],
                current_labels[1]: COLORS["Gradient Boosting"],
                current_labels[2]: COLORS["SVR"]
            }
            bar_colors = [color_map_logic[name] for name in df_imp['Modelo Base']]

            sns.barplot(x='Importancia', y='Modelo Base', data=df_imp, palette=bar_colors)
            
            plt.title(txt['fig2_title'], fontweight='bold')
            plt.xlabel(txt['fig2_xlabel'])
            plt.ylabel('')
            plt.grid(axis='x', linestyle='--', alpha=0.7)
            
            output_imp = out_dir / "Feature_Importance_Stack1.png"
            plt.savefig(output_imp, bbox_inches='tight')
            plt.close() # Importante: close para no acumular figuras
            
    print("="*40)
    print("✅ Proceso finalizado.")
    print(f"📁 Español: {BASE_OUTPUT_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_OUTPUT_DIR / 'english'}")

if __name__ == "__main__":
    main()