import pandas as pd
import numpy as np

# =========================================================
# CONFIGURACIÓN
# =========================================================
INPUT_PATH = "data/Logistica_AZOO_BOYU_2020_2025-julio_limpio.xlsx"
OUTPUT_PATH = "data/Logistica_AZOO_BOYU_2020_2025_procesado.xlsx" # Nuevo nombre de salida
COSTO_ALMACEN_PORC = 0.015  # 1.5% del capital inmovilizado

# =========================================================
# 1. CARGA Y ORDEN
# =========================================================
df = pd.read_excel(INPUT_PATH)
df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
df = df.sort_values(["Producto", "Fecha"]).reset_index(drop=True)
print(f"📦 Dataset original limpio: {len(df):,} filas")

# =========================================================
# 2. NORMALIZAR CAMPOS BASE
# =========================================================

# Ventas: si no hay, asumimos 0 (semana sin venta)
if "Ventas" in df.columns:
    df["Ventas"] = df["Ventas"].fillna(0)
else:
    df["Ventas"] = 0

# Stock_Actual: rellenar dentro de cada producto
if "Stock_Actual" in df.columns:
    df["Stock_Actual"] = (
        df.groupby("Producto")["Stock_Actual"]
          .apply(lambda s: s.ffill().bfill())
          .reset_index(level=0, drop=True)
    )
else:
    df["Stock_Actual"] = 0

# Lead_Time: mediana por categoría -> global -> 1
if "Lead_Time" in df.columns:
    if "Categoria" in df.columns:
        df["Lead_Time"] = df.groupby("Categoria")["Lead_Time"].transform(
            lambda s: s.fillna(s.median())
        )
    df["Lead_Time"] = df["Lead_Time"].fillna(df["Lead_Time"].median()).fillna(1)
else:
    df["Lead_Time"] = 1

# MOQ: igual idea
if "MOQ" in df.columns:
    if "Categoria" in df.columns:
        df["MOQ"] = df.groupby("Categoria")["MOQ"].transform(
            lambda s: s.fillna(s.median())
        )
    df["MOQ"] = df["MOQ"].fillna(df["MOQ"].median()).fillna(1)
else:
    df["MOQ"] = 1

# Costo_Transporte, Precio_Unitario, Precio_Venta -> completar con mediana
for col in ["Costo_Transporte", "Precio_Unitario", "Precio_Venta"]:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = 0.0

# Pedido_Emitido: si NO viene en el crudo, lo creamos en 0
if "Pedido_Emitido" not in df.columns:
    df["Pedido_Emitido"] = 0
else:
    df["Pedido_Emitido"] = df["Pedido_Emitido"].fillna(0) # Asegurar no NaN

# =========================================================
# 3. VARIABLES TEMPORALES
# =========================================================
df["Año"] = df["Fecha"].dt.year
df["Mes"] = df["Fecha"].dt.month
df["Semana"] = df["Fecha"].dt.isocalendar().week.astype(int)

# =========================================================
# 4. CALCULAR PEDIDO RECIBIDO SEGÚN LEAD TIME
# =========================================================
def desplazar_pedidos(grp):
    pedidos = grp["Pedido_Emitido"].values
    leads = grp["Lead_Time"].astype(int).values
    recibidos = np.zeros(len(grp), dtype=float)

    for i in range(len(grp)):
        pedido = pedidos[i]
        lt = leads[i]
        llegada = i + lt
        if pedido > 0 and llegada < len(grp):
            recibidos[llegada] += pedido

    grp["Pedido_Recibido"] = recibidos
    return grp

df = df.groupby("Producto", group_keys=False).apply(desplazar_pedidos)

# =========================================================
# 5. RECONSTRUIR STOCK_T-1 (lógica logística)
# =========================================================
# Stock_t-1 = Stock_Actual(t) + Ventas(t) - Pedido_Recibido(t)
df["Stock_t-1"] = df["Stock_Actual"] + df["Ventas"] - df["Pedido_Recibido"]
df["Stock_t-1"] = df["Stock_t-1"].clip(lower=0)
# Rellenar NaN que pudo generar Stock_Actual (aunque se limpió)
df["Stock_t-1"] = df["Stock_t-1"].fillna(0)


# =========================================================
# 6. LAGS Y MEDIAS MÓVILES (CORREGIDO SIN DATA LEAKAGE)
#    Calculamos las features de t-1
# =========================================================
print("🔧 Generando features de t-1 (lags y medias móviles)...")

# --- LAG 1 DE VENTAS ---
df["Ventas_t-1"] = (
    df.groupby("Producto")["Ventas"]
      .shift(1)
      .fillna(0)
)

# --- MEDIA MÓVIL 4 SEMANAS ---
# 1. Calcular la media móvil (que incluye la semana actual t)
df["Media_Movil_4s_raw"] = (
    df.groupby("Producto")["Ventas"]
      .rolling(window=4, min_periods=1)
      .mean()
      .reset_index(level=0, drop=True)
)
# 2. Desplaza la media móvil 1 semana para usarla como feature (t-1)
df["Media_Movil_4s_t-1"] = (
    df.groupby("Producto")["Media_Movil_4s_raw"]
      .shift(1)
      .fillna(0)
)

# --- DEMANDA PROMEDIO 8 SEMANAS (CORREGIDO) ---
# 1. Calcula la media móvil (que incluye la semana actual t)
df["Demanda_Promedio_Movil_raw"] = (
    df.groupby("Producto")["Ventas"]
      .rolling(window=8, min_periods=1)
      .mean()
      .reset_index(level=0, drop=True)
)
# 2. Desplaza la media móvil 1 semana para usarla como feature (t-1)
df["Demanda_Promedio_Movil_t-1"] = (
    df.groupby("Producto")["Demanda_Promedio_Movil_raw"]
      .shift(1)
      .fillna(0)
)


# =========================================================
# 7. MÉTRICAS LOGÍSTICAS (Calculadas en t)
#    (Código idéntico al tuyo, está bien)
#    NO USAR ESTAS COLUMNAS COMO FEATURES (excepto en Stack 1)
# =========================================================
df["Capital_Inmovilizado"] = df["Stock_Actual"] * df["Precio_Unitario"]
df["Costo_Almacenamiento"] = df["Capital_Inmovilizado"] * COSTO_ALMACEN_PORC

df["Stockouts"] = np.where(
    df["Ventas"] > df["Stock_Actual"],
    df["Ventas"] - df["Stock_Actual"],
    0
)

demanda_aprox = df["Ventas"] + df["Stockouts"]
df["Fill_Rate"] = np.where(
    demanda_aprox > 0,
    df["Ventas"] / demanda_aprox,
    1.0  # Si no hay demanda, el Fill Rate es perfecto (100%)
)

stock_prom = (df["Stock_Actual"] + df["Stock_t-1"]) / 2
df["Rotacion_Producto"] = np.where(
    stock_prom > 0,
    df["Ventas"] / stock_prom,
    0
)

# =========================================================
# 8. ELIMINACIÓN DE TARGETS CON LEAKAGE
# =========================================================
# Ya no creamos "Stock_Optimo" ni "Ventas_Proyectadas"
# Los targets reales serán las columnas existentes:
# - "Pedido_Emitido" (para Stack 1)
# - "Stock_Actual" (para Stack 2)
# - "Ventas" (para Stack 3)
print("🗑️ Eliminando targets con data leakage (Stock_Optimo, Ventas_Proyectadas)...")

df["Tipo_registro"] = "historico"

# =========================================================
# 9. ORDENAR COLUMNAS
# =========================================================
cols_order = [
    # IDs y Fechas
    "ID_Producto", "Fecha", "Año", "Mes", "Semana",
    "Producto", "Categoria", "Proveedor",
    
    # --- TARGETS ---
    "Ventas",             # Target de Stack 3
    "Stock_Actual",       # Target de Stack 2
    "Pedido_Emitido",     # Target de Stack 1
    
    # --- FEATURES (t-1) ---
    "Stock_t-1",
    "Ventas_t-1",
    "Media_Movil_4s_t-1",
    "Demanda_Promedio_Movil_t-1",
    
    # --- FEATURES ESTÁTICAS / EXTERNAS (en t) ---
    "Lead_Time", "MOQ", "Costo_Transporte", 
    "Precio_Unitario", "Precio_Venta",
    "Promocion", "Descuento", "Feriado", "Canal_Venta",
    
    # --- MÉTRICAS DE NEGOCIO (calculadas en t, NO USAR COMO FEATURE en Stack 2 y 3) ---
    "Pedido_Recibido",
    "Stockouts",
    "Fill_Rate",
    "Capital_Inmovilizado", 
    "Costo_Almacenamiento",
    "Rotacion_Producto",
    
    # --- Columnas de control ---
    "Media_Movil_4s_raw",             
    "Demanda_Promedio_Movil_raw",     
    "Tipo_registro",
]

# Añadir columnas que podrían no estar en el limpio (ej. Promocion)
for c in cols_order:
    if c not in df.columns:
        print(f"Añadiendo columna faltante: {c}")
        df[c] = np.nan if c not in ["Promocion", "Descuento", "Feriado"] else 0
        
# Filtrar solo a las columnas finales
df_final = df[[col for col in cols_order if col in df.columns]]

# =========================================================
# 10. GUARDAR
# =========================================================
df_final.to_excel(OUTPUT_PATH, index=False)
print(f"✅ Dataset procesado y CORREGIDO generado: {OUTPUT_PATH}")
print(f"📊 Total final: {len(df_final):,} filas")