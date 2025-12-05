# -*- coding: utf-8 -*-
"""
Script de Calidad de Datos: Matriz de Nulos (Missing Values) 
Demuestra la efectividad de la imputación y limpieza.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- Configuración Visual ---
plt.style.use('seaborn-v0_8-white') # Fondo blanco limpio para matrices
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'figure.dpi': 300,
})

DATA_DIR = Path("data")
# Directorio base de salida
BASE_PLOTS_DIR = Path("plots") / "calidad_datos"

def main():
    print("📊 Generando Matriz de Nulos (Multi-Idioma)...")
    
    # 1. Cargar datos (Solo una vez)
    try:
        df_raw = pd.read_excel(DATA_DIR / "Logistica_AZOO_BOYU_2020_2025-julio.xlsx")
        df_clean = pd.read_excel(DATA_DIR / "Logistica_AZOO_BOYU_2020_2025-julio_limpio.xlsx")
    except FileNotFoundError:
        print("Error: Faltan archivos en la carpeta 'data'.")
        return

    # Seleccionar columnas clave para visualizar
    cols_to_show = [
        "Fecha", "Producto", "Ventas", "Stock_Actual", 
        "Lead_Time", "MOQ", "Precio_Unitario"
    ]
    
    # Filtrar solo si existen en el raw
    cols = [c for c in cols_to_show if c in df_raw.columns]

    # Cálculos de nulos (independiente del idioma)
    nulls_raw = df_raw[cols].isnull().sum().sum()
    nulls_clean = df_clean[cols].isnull().sum().sum()

    # =========================================================
    # CONFIGURACIÓN DE IDIOMAS
    # =========================================================
    languages = [
        {
            "code": "es",
            "folder": BASE_PLOTS_DIR / "espanol",
            "txt": {
                "title_a": f"A. Data Cruda (Nulos: {nulls_raw})",
                "title_b": f"B. Data Limpia (Nulos: {nulls_clean})",
                "xlabel": "Variables",
                "ylabel": "Registros (Filas)",
                "filename": "calidad_datos_nulos.png"
            }
        },
        {
            "code": "en",
            "folder": BASE_PLOTS_DIR / "english",
            "txt": {
                "title_a": f"A. Raw Data (Nulls: {nulls_raw})",
                "title_b": f"B. Clean Data (Nulls: {nulls_clean})",
                "xlabel": "Variables",
                "ylabel": "Records (Rows)",
                "filename": "data_quality_nulls.png"
            }
        }
    ]

    # =========================================================
    # BUCLE DE GENERACIÓN
    # =========================================================
    for lang in languages:
        txt = lang["txt"]
        save_dir = lang["folder"]
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nGenerando gráfico en: {lang['code'].upper()} -> {save_dir}")

        # --- FIGURA: Matriz de Nulos ---
        fig, ax = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

        # 1. Crudo (Raw)
        sns.heatmap(df_raw[cols].isnull(), cbar=False, ax=ax[0], cmap="viridis", yticklabels=False)
        ax[0].set_title(txt["title_a"], fontweight='bold')
        ax[0].set_xlabel(txt["xlabel"])
        ax[0].set_ylabel(txt["ylabel"])
        
        # 2. Limpio (Clean)
        sns.heatmap(df_clean[cols].isnull(), cbar=False, ax=ax[1], cmap="viridis", yticklabels=False)
        ax[1].set_title(txt["title_b"], fontweight='bold')
        ax[1].set_xlabel(txt["xlabel"])
        # No repetimos ylabel en el segundo plot para limpieza visual

        plt.tight_layout()
        
        # Guardar
        out_path = save_dir / txt["filename"]
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()

    print("\n" + "="*40)
    print("✅ Gráficos de calidad generados correctamente.")
    print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
    print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")
    print("="*40)

if __name__ == "__main__":
    main()