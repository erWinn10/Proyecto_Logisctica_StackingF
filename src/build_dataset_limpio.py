import pandas as pd
import numpy as np

# =========================================================
# CONFIG
# =========================================================
INPUT_PATH = "data/Logistica_AZOO_BOYU_2020_2025-julio.xlsx" 
OUTPUT_PATH = "data/Logistica_AZOO_BOYU_2020_2025-julio_limpio.xlsx"

# =========================================================
# 1. CARGAR DATA
# =========================================================
df = pd.read_excel(INPUT_PATH)
df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
df = df.sort_values(["Producto", "Fecha"]).reset_index(drop=True)
print(f"📦 Dataset original: {len(df):,} filas")

# =========================================================
# 2. ELIMINAR DUPLICADOS EXACTOS
# =========================================================
df = df.drop_duplicates(keep="first")
print(f"🧹 Después de eliminar duplicados exactos: {len(df):,} filas")

# =========================================================
# 3. ELIMINAR DUPLICADOS POR CLAVE DE NEGOCIO (Producto+Fecha)
# =========================================================
df = df.drop_duplicates(subset=["Producto", "Fecha"], keep="first")
print(f"🧭 Después de eliminar duplicados por Producto+Fecha: {len(df):,} filas")

# =========================================================
# 4. LIMPIAR VALORES FALTANTES CRÍTICOS
# =========================================================
# Si faltan Ventas, asumimos 0 (semana sin ventas)
if "Ventas" in df.columns:
    df["Ventas"] = df["Ventas"].fillna(0)

# Si falta Stock_Actual → usar el valor anterior o siguiente del mismo producto
if "Stock_Actual" in df.columns:
    df["Stock_Actual"] = (
        df.groupby("Producto")["Stock_Actual"]
          .apply(lambda s: s.ffill().bfill())
          .reset_index(level=0, drop=True)
    )

# Lead_Time: usar mediana por categoría o 1 si no hay info
if "Lead_Time" in df.columns:
    if "Categoria" in df.columns:
        df["Lead_Time"] = df.groupby("Categoria")["Lead_Time"].transform(
            lambda s: s.fillna(s.median())
        )
    df["Lead_Time"] = df["Lead_Time"].fillna(df["Lead_Time"].median()).fillna(1)
else:
    df["Lead_Time"] = 1

# MOQ: mismo proceso
if "MOQ" in df.columns:
    if "Categoria" in df.columns:
        df["MOQ"] = df.groupby("Categoria")["MOQ"].transform(
            lambda s: s.fillna(s.median())
        )
    df["MOQ"] = df["MOQ"].fillna(df["MOQ"].median()).fillna(1)
else:
    df["MOQ"] = 1

# Rellenar valores faltantes en precios o costos con la mediana global
for col in ["Costo_Transporte", "Precio_Unitario", "Precio_Venta"]:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = 0.0

# Si falta Pedido_Emitido, asumir 0
if "Pedido_Emitido" in df.columns:
    df["Pedido_Emitido"] = df["Pedido_Emitido"].fillna(0)
else:
    df["Pedido_Emitido"] = 0

# =========================================================
# 5. QUITAR FILAS SIN FECHA NI PRODUCTO
# =========================================================
df = df.dropna(subset=["Producto", "Fecha"])
df = df.reset_index(drop=True)

# =========================================================
# 6. GUARDAR RESULTADO LIMPIO
# =========================================================
df.to_excel(OUTPUT_PATH, index=False)
print(f"✅ Dataset limpio generado: {OUTPUT_PATH}")
print(f"📊 Total final: {len(df):,} filas")
