# -*- coding: utf-8 -*-
"""
Script de Matriz de Correlación (Stack 1).

"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from pathlib import Path

# =========================================
# 0. CONFIGURACIÓN ESTILO PAPER
# =========================================
plt.style.use('seaborn-v0_8-white')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 300,
})

INPUT_PATH = "data/Logistica_AZOO_BOYU_2020_2025_procesado.xlsx"
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Nombres formales para el Paper
NOMBRES_FORMALES = {
    "Pedido_Emitido": "Pedidos (Target)",
    "Stock_Actual": "Stock Actual",
    "Ventas": "Ventas",
    "Stock_t-1": "Stock (t-1)",
    "Ventas_t-1": "Ventas (t-1)",
    "Media_Movil_4s_t-1": "Media Móvil (4s)",
    "Demanda_Promedio_Movil_t-1": "Demanda Prom. (t-1)",
    "Lead_Time": "Lead Time",
    "MOQ": "MOQ",
    "Precio_Unitario": "Precio Unit.",
    "Stockouts": "Stockouts",
    "Rotacion_Producto": "Rotación",
    "Costo_Transporte": "Costo Transp."
}

def plot_correlation_heatmap(df, title, filename, figsize=(10, 8)):
    """Genera un heatmap cuadrado completo profesional."""
    
    # 1. Calcular correlación
    corr = df.corr(method="pearson")
    
    # 2. Renombrar
    corr = corr.rename(columns=NOMBRES_FORMALES, index=NOMBRES_FORMALES)
    
    # 3. Graficar (Cuadrado completo)
    plt.figure(figsize=figsize)
    
    sns.heatmap(
        corr, 
        annot=True, 
        fmt=".2f", 
        cmap="RdBu_r", 
        center=0,
        vmin=-1, vmax=1,
        square=True, 
        linewidths=.5, 
        cbar_kws={"shrink": .7, "label": "Coeficiente de Pearson (r)"},
        annot_kws={"size": 9}
    )
    
    plt.title(title, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    save_path = PLOTS_DIR / filename
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()
    print(f"✅ Matriz guardada en: {save_path}")

# =========================================
# MAIN
# =========================================
def main():
    print(f"📈 Cargando dataset desde: {INPUT_PATH}")
    try:
        df = pd.read_excel(INPUT_PATH)
    except FileNotFoundError:
        print("🚨 Error: Archivo no encontrado.")
        return

    # --- 1. MATRIZ GLOBAL (El "Grande") ---
    print("... Generando Matriz Global Completa...")
    cols_global = [
        "Pedido_Emitido", "Stock_Actual", "Ventas",
        "Stock_t-1", "Ventas_t-1", "Media_Movil_4s_t-1", "Demanda_Promedio_Movil_t-1",
        "Lead_Time", "MOQ", "Precio_Unitario", "Costo_Transporte",
        "Stockouts", "Rotacion_Producto"
    ]
    # Filtrar las que existen
    cols_existentes_global = [c for c in cols_global if c in df.columns]
    
    plot_correlation_heatmap(
        df[cols_existentes_global], 
        "Matriz de Correlación Global: Sistema Logístico", 
        "stack1_correlation_matrix_full.png",
        figsize=(12, 10)
    )

    # --- 2. MATRIZ FOCO STACK 1 (El "Pequeño") ---
    print("... Generando Matriz Específica (Abastecimiento)...")
    cols_focus = [
        "Pedido_Emitido",              # Target
        "Ventas_t-1",                  # Demanda reciente
        "Demanda_Promedio_Movil_t-1",  # Tendencia suavizada
        "Stock_t-1",                   # Estado del inventario
        "Stockouts",                   # Urgencia
        "Lead_Time",                   # Restricción tiempo
        "MOQ"                          # Restricción cantidad
    ]
    
    cols_existentes_focus = [c for c in cols_focus if c in df.columns]

    plot_correlation_heatmap(
        df[cols_existentes_focus], 
        "Matriz de Correlación: Modelo de Abastecimiento (Pedidos)", 
        "stack1_correlation_matrix_focus.png",
        figsize=(8, 7)
    )

if __name__ == "__main__":
    main()