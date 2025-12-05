# -*- coding: utf-8 -*-
"""
Script de Comparación de Datasets MULTI-IDIOMA.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'lines.linewidth': 1.5,
    'figure.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3
})

# Directorio base
BASE_PLOTS_DIR = Path("plots") / "comparacion_datasets"

print("📈 Generando gráfico comparativo (Horizontal)...")

#Cargamos los datos (Solo una vez)
try:
    df_raw = pd.read_excel("data/Logistica_AZOO_BOYU_2020_2025-julio.xlsx")
    df_clean = pd.read_excel("data/Logistica_AZOO_BOYU_2020_2025-julio_limpio.xlsx")
    df_proc = pd.read_excel("data/Logistica_AZOO_BOYU_2020_2025_procesado.xlsx")
except FileNotFoundError:
    print("Error: Faltan archivos en la carpeta 'data'.")
    exit()

# Procesamiento (Intacto)
for d in (df_raw, df_clean, df_proc):
    d["Fecha"] = pd.to_datetime(d["Fecha"], errors="coerce")

agg_raw = df_raw.groupby("Fecha")[["Ventas", "Stock_Actual"]].sum().reset_index()
agg_clean = df_clean.groupby("Fecha")[["Ventas", "Stock_Actual"]].sum().reset_index()
agg_proc = df_proc.groupby("Fecha")[["Demanda_Promedio_Movil_t-1", "Stock_Actual"]].sum().reset_index()

# =========================================================
# CONFIGURACIÓN DE IDIOMAS
# =========================================================
languages = [
    {
        "code": "es",
        "folder": BASE_PLOTS_DIR / "espanol",
        "txt": {
            "title_a": "A. Demanda Global (Ventas)",
            "title_b": "B. Inventario Global",
            "ylab": "Unidades",
            "xlab": "Tiempo",
            "leg_raw": "Data Cruda",
            "leg_clean": "Data Limpia",
            "leg_proc_trend": "Procesada (Trend)",
            "leg_proc_input": "Procesada (Input)"
        }
    },
    {
        "code": "en",
        "folder": BASE_PLOTS_DIR / "english",
        "txt": {
            "title_a": "A. Global Demand (Sales)",
            "title_b": "B. Global Inventory",
            "ylab": "Units",
            "xlab": "Time",
            "leg_raw": "Raw Data",
            "leg_clean": "Clean Data",
            "leg_proc_trend": "Processed (Trend)",
            "leg_proc_input": "Processed (Input)"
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
    
    print(f"Generando gráfico en: {lang['code'].upper()} -> {save_dir}")

    # =====================================================
    # FIGURA HORIZONTAL (1 Fila, 2 Columnas)
    # =====================================================
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

    # Colores
    c_raw = "#999999"
    c_clean = "#d62728"
    c_proc = "#1f77b4"

    # --- GRÁFICO 1 (IZQUIERDA): VENTAS ---
    ax[0].plot(agg_raw["Fecha"], agg_raw["Ventas"], label=txt["leg_raw"], color=c_raw, alpha=0.5, linestyle='--')
    ax[0].plot(agg_clean["Fecha"], agg_clean["Ventas"], label=txt["leg_clean"], color=c_clean, linewidth=1.2)
    ax[0].plot(agg_proc["Fecha"], agg_proc["Demanda_Promedio_Movil_t-1"], label=txt["leg_proc_trend"], color=c_proc, linewidth=2)

    ax[0].set_title(txt["title_a"], fontweight='bold')
    ax[0].set_ylabel(txt["ylab"])
    ax[0].set_xlabel(txt["xlab"])

    # Leyenda A: Abajo Derecha
    ax[0].legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor='gray')
    ax[0].grid(True, alpha=0.3)

    # --- GRÁFICO 2 (DERECHA): STOCK ---
    ax[1].plot(agg_raw["Fecha"], agg_raw["Stock_Actual"], label=txt["leg_raw"], color=c_raw, alpha=0.5, linestyle='--')
    ax[1].plot(agg_clean["Fecha"], agg_clean["Stock_Actual"], label=txt["leg_clean"], color=c_clean, linewidth=1.2)
    ax[1].plot(agg_proc["Fecha"], agg_proc["Stock_Actual"], label=txt["leg_proc_input"], color=c_proc, linewidth=2)

    ax[1].set_title(txt["title_b"], fontweight='bold')

    ax[1].set_xlabel(txt["xlab"])

    ax[1].legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor='gray')
    ax[1].grid(True, alpha=0.3)

    # Guardar
    output_path = save_dir / "comparacion_global_horizontal.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

print("\n" + "="*40)
print("✅ Proceso finalizado.")
print(f"📁 Español: {BASE_PLOTS_DIR / 'espanol'}")
print(f"📁 Inglés:  {BASE_PLOTS_DIR / 'english'}")
print("="*40)