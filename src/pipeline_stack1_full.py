# -*- coding: utf-8 -*-
"""
Stack 1 – Abastecimiento (RF + GBR + SVR como bases, meta XGBoost)

"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


# ========= utilidades =========
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_lags(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    for c in cols:
        for L in lags:
            d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
    return d


def make_date_features(df, date_col="Fecha"):
    """
    Genera características temporales cíclicas (Seno/Coseno) para capturar 
    estacionalidad sin imponer una magnitud lineal (diciembre cerca de enero).
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Extraer componentes básicos
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    # Transformación Cíclica (Seno/Coseno)
    # Mes (1-12)
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    # Semana (1-52)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    
    return df


def make_logistics_features(df):
    """
    Genera ratios de negocio clave.
    Requiere que existan las columnas de Rolling Mean y Stock laggeado.
    """
    df = df.copy()
    epsilon = 1e-6
    
    # Ratio: Weeks of Supply (Semanas de inventario disponible)
    # Usamos Stock t-1 vs la venta promedio reciente (Roll Mean 4)
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
    
    # Interacción: Valor del Inventario (Capital en riesgo)
    if 'Stock_Actual_t-1' in df.columns and 'Precio_Unitario' in df.columns:
        df['Inventory_Value'] = df['Stock_Actual_t-1'] * df['Precio_Unitario']
        
    return df


def oof_predictions(model_builder, X, y, tscv):
    """
    Genera predicciones OOF (sin fuga temporal) para un builder de modelo.
    NOTA: Las primeras ventanas quedarán como NaN (correcto metodológicamente).
    """
    oof = np.full(len(X), np.nan, dtype=float)
    for tr_idx, va_idx in tscv.split(X):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        m = model_builder()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    
    return oof


def safe_sum(series):
    return float(np.nansum(np.asarray(series, dtype=float)))


def agg_wmape(df_pred, target_true, target_pred):
    """wMAPE agregado por semana sumando sobre SKUs (robusto a muchos ceros)."""
    tmp = df_pred.groupby("Fecha", as_index=False)[[target_true, target_pred]].sum()
    sum_abs_err = np.abs(tmp[target_pred] - tmp[target_true]).sum()
    denom = np.maximum(1e-12, tmp[target_true].sum())
    return float(100.0 * sum_abs_err / denom)


# ========= pipeline =========
def main(args):
    outdir = Path(args.outdir)
    (outdir / "predictions").mkdir(parents=True, exist_ok=True)
    (outdir / "reports").mkdir(parents=True, exist_ok=True)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)

    # 1) Carga y orden
    df = pd.read_excel(args.data, engine="openpyxl")
    if "Fecha" not in df.columns or "ID_Producto" not in df.columns:
        raise ValueError("El dataset debe tener columnas 'Fecha' e 'ID_Producto'.")

    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 2) Feature Engineering AVANZADO
    
    # A. Fechas (Estacionalidad Cíclica) - NUEVO
    df = make_date_features(df, date_col="Fecha")

    # B. Lags y Rolling (Existente + Lógica de negocio)
    base_cols_for_lags = [c for c in ["Ventas", "Stock_Actual", "Pedido_Emitido"] if c in df.columns]
    df = make_lags(df, cols=base_cols_for_lags, key="ID_Producto", date_col="Fecha")

    # Rolling Stats (Tendencias)
    # Shift(1) es vital para evitar fuga (usamos promedio de semanas anteriores, no actual)
    df['Ventas_Roll_Mean_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
    df['Ventas_Roll_Mean_12'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    df['Ventas_Roll_Std_4'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())

    # C. Features Logísticas (Ratios) - NUEVO
    # Se calculan después de los Lags/Rolling porque dependen de ellos
    df = make_logistics_features(df)

    # D. Identidad del Producto (Expanding Mean) - NUEVO
    # Captura el volumen base de cada SKU sin fugar datos futuros (usa solo historia previa)
    df['Product_Base_Demand'] = df.groupby('ID_Producto')['Ventas'].transform(lambda x: x.shift(1).expanding().mean())

    # 3) Features/target (Stack 1 - CIENTÍFICO + ENRIQUECIDO)
    features = [
        c
        for c in [
            # --- Variables Estáticas / Costos ---
            "Lead_Time", "MOQ", "Costo_Transporte", "Precio_Unitario", "Fill_Rate",
            
            # --- Lags (Pasado seguro) ---
            "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
            "Stock_Actual_t-1", 
            "Pedido_Emitido_t-1",
            
            # --- Tendencias (Rolling) ---
            "Ventas_Roll_Mean_4", 
            "Ventas_Roll_Mean_12",
            "Ventas_Roll_Std_4",
            
            # --- NUEVAS FEATURES (Estacionalidad y Lógica) ---
            "Month_sin", "Month_cos", "Week_sin", "Week_cos",  # Clima/Estacionalidad
            "Weeks_of_Supply", "Inventory_Value",              # Estado Logístico
            "Product_Base_Demand"                              # Comportamiento SKU
        ]
        if c in df.columns
    ]
    
    target = "Pedido_Emitido"
    needed = features + [target]
    
    # Eliminamos filas que tengan NaN en las nuevas features (el inicio de la serie)
    data = df.dropna(subset=needed).copy()
    
    print(f"Features seleccionadas para el modelo (Enriquecido): {features}")
    print(f"Total filas disponibles tras generar features: {len(data)}")

    # 4) Split temporal (80/20 por defecto) usando corte de fecha global
    unique_dates = np.sort(data["Fecha"].unique())
    if len(unique_dates) < 10:
        raise ValueError("Muy pocas fechas únicas para realizar un holdout temporal.")
    cutoff_idx = int(len(unique_dates) * (1 - args.holdout_ratio))
    cutoff_idx = max(1, min(cutoff_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[cutoff_idx - 1]

    train_mask = data["Fecha"] <= cutoff_date
    test_mask = data["Fecha"] > cutoff_date

    train = (
        data.loc[train_mask]
        .sort_values(["Fecha", "ID_Producto"])
        .reset_index(drop=True)
    )
    test = (
        data.loc[test_mask].sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)
    )

    if len(test) == 0:
        raise ValueError("El holdout quedó vacío. Sube el 'holdout_ratio' (p. ej., 0.3).")

    X_tr, y_tr = train[features], train[target]
    X_te, y_te = test[features], test[target]

    # 5) Modelos base (TUS HIPERPARÁMETROS OPTIMIZADOS)
    def RF():
        return RandomForestRegressor(
        random_state=42, n_jobs=-1,
        max_depth=23,
        max_features=0.4942132374212118,
        min_samples_leaf=2,
        n_estimators=656,
    )

    def GBR():
        return GradientBoostingRegressor(
        random_state=42,
        learning_rate=0.018577145790987095,
        max_depth=7,
        min_samples_leaf=14,
        n_estimators=602,
        subsample=0.6256042394981304,
    )

    def SVR_base():
        # Escalado dentro del fold para evitar fuga
        return Pipeline(
        steps=[
            ('scaler', StandardScaler(with_mean=True, with_std=True)),
            ('svr', SVR(
                kernel='rbf', gamma='scale',
                C=129.8695128633439,
                epsilon=0.05242344384136116,
            ))
        ]
    )

    # 6) OOF en TRAIN (honesto, con NaNs al inicio)
    print("Iniciando generación de OOF honesto (puede tardar)...")
    tscv = TimeSeriesSplit(n_splits=5)
    oof_rf = oof_predictions(RF, X_tr, y_tr, tscv)
    oof_gbr = oof_predictions(GBR, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)
    print("OOF completado.")

    Z_tr = pd.DataFrame({"rf": oof_rf, "gbr": oof_gbr, "svr": oof_svr}, index=train.index)

    # --- CORRECCIÓN DE FUGA ---
    # Eliminamos filas iniciales sin predicción antes de entrenar Meta
    valid_indices = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_indices]
    y_tr_clean = y_tr.loc[valid_indices]
    
    print(f"Entrenando Meta-Modelo solo con filas válidas: {len(Z_tr)} -> {len(Z_tr_clean)}")

    # 7) Meta-modelo (XGBoost TUNEADO)
    meta = XGBRegressor(
        random_state=42, n_jobs=-1,
    monotone_constraints='(1, 1, 1)',
    colsample_bytree=0.8174242358777879,
    learning_rate=0.01689232213451453,
    max_depth=5,
    n_estimators=215,
    reg_alpha=2.771959891834577,
    reg_lambda=2.139004843210548,
    subsample=0.6882272294547771,
    )
    meta.fit(Z_tr_clean, y_tr_clean)

    # 8) Métricas OOF (train) – sobre la parte limpia
    # Para ser justos, evaluamos RF/GBR/SVR también solo en la parte limpia
    yhat_oof_ens = meta.predict(Z_tr_clean)
    
    # Extraemos subsets limpios para comparación justa en train
    sub_rf = oof_rf[Z_tr.index.isin(valid_indices)]
    sub_gbr = oof_gbr[Z_tr.index.isin(valid_indices)]
    sub_svr = oof_svr[Z_tr.index.isin(valid_indices)]

    print("\n[OOF-TRAIN] (RMSE, MAE, R2) - Calculado sobre ventana validada (sin inicio)")
    print(
        f" - RF       RMSE={rmse(y_tr_clean, sub_rf):.3f}  MAE={mean_absolute_error(y_tr_clean, sub_rf):.3f}  R2={r2_score(y_tr_clean, sub_rf):.3f}"
    )
    print(
        f" - GBR      RMSE={rmse(y_tr_clean, sub_gbr):.3f}  MAE={mean_absolute_error(y_tr_clean, sub_gbr):.3f}  R2={r2_score(y_tr_clean, sub_gbr):.3f}"
    )
    print(
        f" - SVR      RMSE={rmse(y_tr_clean, sub_svr):.3f}  MAE={mean_absolute_error(y_tr_clean, sub_svr):.3f}  R2={r2_score(y_tr_clean, sub_svr):.3f}"
    )
    print(
        f" - Ensemble RMSE={rmse(y_tr_clean, yhat_oof_ens):.3f}  MAE={mean_absolute_error(y_tr_clean, yhat_oof_ens):.3f}  R2={r2_score(y_tr_clean, yhat_oof_ens):.3f}"
    )

    # 9) Reentrenar bases en TODO el train y predecir TRAIN y TEST
    print("\nReentrenando modelos base en todo el set de train...")
    m_rf, m_gbr, m_svr = RF(), GBR(), SVR_base()
    m_rf.fit(X_tr, y_tr)
    m_gbr.fit(X_tr, y_tr)
    m_svr.fit(X_tr, y_tr)

    # Predicciones train (reentrenadas - "in sample")
    Z_tr_full = pd.DataFrame(
        {
            "rf": m_rf.predict(X_tr),
            "gbr": m_gbr.predict(X_tr),
            "svr": m_svr.predict(X_tr),
        },
        index=train.index,
    )

    # Predicciones test (reentrenadas)
    yhat_te_rf = m_rf.predict(X_te)
    yhat_te_gbr = m_gbr.predict(X_te)
    yhat_te_svr = m_svr.predict(X_te)

    # Meta sobre train y sobre test
    # El meta ya está entrenado, entinces solo predecimos
    yhat_tr = meta.predict(Z_tr_full)
    
    Z_te_full = pd.DataFrame(
        {"rf": yhat_te_rf, "gbr": yhat_te_gbr, "svr": yhat_te_svr}, index=test.index
    )
    yhat_te = meta.predict(Z_te_full)

    # 10) Métricas finales (holdout)
    final_rmse = rmse(y_te, yhat_te)
    final_mae = mean_absolute_error(y_te, yhat_te)
    final_r2 = r2_score(y_te, yhat_te)

    # 11) Guardar predicciones
    preds_dir = outdir / "predictions"

    # train
    out_tr = train[["ID_Producto", "Fecha"]].copy()
    out_tr[f"{target}_true"] = y_tr.values
    out_tr["pred_rf"] = Z_tr_full["rf"].values
    out_tr["pred_gbr"] = Z_tr_full["gbr"].values
    out_tr["pred_svr"] = Z_tr_full["svr"].values
    out_tr["pred_ens"] = yhat_tr
    out_tr.to_csv(preds_dir / "pred_stack1_train.csv", index=False)

    # test / holdout
    out_te = test[["ID_Producto", "Fecha"]].copy()
    out_te[f"{target}_true"] = y_te.values
    out_te["pred_rf"] = yhat_te_rf
    out_te["pred_gbr"] = yhat_te_gbr
    out_te["pred_svr"] = yhat_te_svr
    out_te["pred_ens"] = yhat_te
    out_te.to_csv(preds_dir / "pred_stack1_test.csv", index=False)

    # combinado
    combined = (
        pd.concat([out_tr, out_te], ignore_index=True)
        .sort_values(["Fecha", "ID_Producto"])
        .reset_index(drop=True)
    )
    combined.to_csv(preds_dir / "pred_stack1_combined.csv", index=False)
    print(f"Predicciones guardadas en {preds_dir}")

    # 12) Métricas logísticas (en holdout)
    cols_keep = [
        c
        for c in [
            "ID_Producto",
            "Fecha",
            "Ventas",
            "Stock_Actual",
            "Stock_t-1",
            "Precio_Unitario",
            "Fill_Rate",
            "Stockouts",
            "Rotacion_Producto",
            "Capital_Inmovilizado",
        ]
        if c in df.columns
    ]
    raw_sub = df[cols_keep].drop_duplicates(subset=["ID_Producto", "Fecha"])
    te_eval = out_te.merge(
        raw_sub, on=["ID_Producto", "Fecha"], how="left", validate="m:1"
    )

    # Fill rate agregado
    fill_rate_total = None
    if "Ventas" in te_eval.columns and "Stockouts" in te_eval.columns:
        total_demand = safe_sum(
            te_eval["Ventas"].fillna(0) + te_eval["Stockouts"].fillna(0)
        )
        total_served = safe_sum(te_eval["Ventas"].fillna(0))
        fill_rate_total = (
            total_served / total_demand * 100.0
        ) if total_demand > 0 else None

    # Stockouts
    stockout_rows_pct = None
    stockout_units_pct = None
    if "Stockouts" in te_eval.columns:
        stockout_rows_pct = float(
            (te_eval["Stockouts"].fillna(0) > 0).mean() * 100.0
        )
        if "Ventas" in te_eval.columns:
            total_demand2 = safe_sum(
                te_eval["Ventas"].fillna(0) + te_eval["Stockouts"].fillna(0)
            )
            stockout_units_pct = (
                safe_sum(te_eval["Stockouts"].fillna(0)) / total_demand2 * 100.0
            ) if total_demand2 > 0 else None

    # Rotación promedio
    rotation_mean = None
    if "Rotacion_Producto" in te_eval.columns:
        rotation_mean = float(te_eval["Rotacion_Producto"].mean())
    elif (
        "Ventas" in te_eval.columns
        and "Stock_Actual" in te_eval.columns
        and "Stock_t-1" in te_eval.columns
    ):
        avg_stock = (te_eval["Stock_Actual"].fillna(0) + te_eval["Stock_t-1"].fillna(0)) / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            rotation = np.where(
                avg_stock > 0, te_eval["Ventas"].fillna(0) / avg_stock, np.nan
            )
        rotation_mean = float(np.nanmean(rotation))

    # Capital inmovilizado
    capital_total = None
    if "Capital_Inmovilizado" in te_eval.columns:
        capital_total = safe_sum(te_eval["Capital_Inmovilizado"])
    elif "Stock_Actual" in te_eval.columns and "Precio_Unitario" in te_eval.columns:
        capital_total = safe_sum(
            te_eval["Stock_Actual"].fillna(0) * te_eval["Precio_Unitario"].fillna(0)
        )

    # 13) Imprimir resumen final (ensemble)
    print("\n=== RESULTADOS FINALES STACK 1 (HOLDOUT) — ENSEMBLE ===")
    print(f"RMSE = {final_rmse:.4f}")
    print(f"MAE  = {final_mae:.4f}")
    print(f"R2   = {final_r2:.4f}")
    wmape_agg = agg_wmape(
        out_te.rename(
            columns={f"{target}_true": "y_true", "pred_ens": "y_pred"}
        ),
        "y_true",
        "y_pred",
    )
    print(f"wMAPE agregado (suma semanal) = {wmape_agg:.2f}%")
    if fill_rate_total is not None:
        print(f"Fill Rate = {fill_rate_total:.2f} %")
    if stockout_rows_pct is not None and stockout_units_pct is not None:
        print(
            f"Stockouts = {stockout_rows_pct:.2f} % (semanas) / {stockout_units_pct:.2f} % (unidades)"
        )
    if rotation_mean is not None:
        print(f"Rotación ≈ {rotation_mean:.4f}")
    if capital_total is not None:
        print(f"Capital inmovilizado = {capital_total:,.2f}")
    print(
        f"\nCorte temporal (holdout) en fecha: {pd.Timestamp(cutoff_date).date()} (ratio={args.holdout_ratio:.2f})"
    )

    # 14) Comparación en holdout: RF / GBR / SVR / Ensemble
    comp = []
    comp.append(
        (
            "RF",
            rmse(y_te, yhat_te_rf),
            mean_absolute_error(y_te, yhat_te_rf),
            r2_score(y_te, yhat_te_rf),
            agg_wmape(
                pd.DataFrame(
                    {
                        "Fecha": test["Fecha"],
                        "y_true": y_te.values,
                        "y_pred": yhat_te_rf,
                    }
                ),
                "y_true",
                "y_pred",
            ),
        )
    )
    comp.append(
        (
            "GBR",
            rmse(y_te, yhat_te_gbr),
            mean_absolute_error(y_te, yhat_te_gbr),
            r2_score(y_te, yhat_te_gbr),
            agg_wmape(
                pd.DataFrame(
                    {
                        "Fecha": test["Fecha"],
                        "y_true": y_te.values,
                        "y_pred": yhat_te_gbr,
                    }
                ),
                "y_true",
                "y_pred",
            ),
        )
    )
    comp.append(
        (
            "SVR",
            rmse(y_te, yhat_te_svr),
            mean_absolute_error(y_te, yhat_te_svr),
            r2_score(y_te, yhat_te_svr),
            agg_wmape(
                pd.DataFrame(
                    {
                        "Fecha": test["Fecha"],
                        "y_true": y_te.values,
                        "y_pred": yhat_te_svr,
                    }
                ),
                "y_true",
                "y_pred",
            ),
        )
    )
    comp.append(("Ensemble", final_rmse, final_mae, final_r2, wmape_agg))

    comp_df = (
        pd.DataFrame(comp, columns=["Modelo", "RMSE", "MAE", "R2", "wMAPE_agg"])
        .sort_values("RMSE")
        .reset_index(drop=True)
    )
    comp_df.to_csv(outdir / "reports" / "stack1_model_comparison.csv", index=False)

    print("\n=== COMPARACIÓN HOLDOUT (RMSE / MAE / R2 / wMAPE_agg) ===")
    for _, r in comp_df.iterrows():
        print(
            f"{r['Modelo']:<10} RMSE={r['RMSE']:.3f}  MAE={r['MAE']:.3f}  R2={r['R2']:.3f}  wMAPE={r['wMAPE_agg']:.2f}%"
        )
    print(f"Guardado: {outdir / 'reports' / 'stack1_model_comparison.csv'}")

    # 15) GRÁFICOS (holdout)
    # a) Serie semanal agregada (suma por fecha, todos los SKUs)
    weekly = (
        pd.DataFrame(
            {
                "Fecha": test["Fecha"].values,
                f"{target}_true": y_te.values,
                f"{target}_pred": yhat_te,
            }
        )
        .groupby("Fecha", as_index=False)
        .sum()
    )

    plt.figure()
    plt.plot(weekly["Fecha"], weekly[f"{target}_true"], label="Real (suma semanal)")
    plt.plot(weekly["Fecha"], weekly[f"{target}_pred"], label="Predicción (suma semanal)")
    plt.title("Stack 1 - Agregado semanal (holdout)")
    plt.xlabel("Fecha")
    plt.ylabel(target)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "plots" / "stack1_holdout_semana_agg.png", dpi=150)
    plt.close()

    # b) Dispersión real vs pred (holdout)
    plt.figure()
    plt.scatter(y_te, yhat_te, s=8, alpha=0.6)
    maxv = float(np.nanmax([y_te.max(), yhat_te.max(), 1.0]))
    plt.plot([0, maxv], [0, maxv], linestyle="--", linewidth=1)
    plt.title("Stack 1 - Dispersión Real vs Pred (holdout)")
    plt.xlabel("Real")
    plt.ylabel("Predicción")
    plt.tight_layout()
    plt.savefig(outdir / "plots" / "stack1_holdout_scatter.png", dpi=150)
    plt.close()

    # c) Histograma de residuales (holdout)
    residuals = yhat_te - y_te
    plt.figure()
    plt.hist(residuals, bins=40)
    plt.title("Stack 1 - Residuales (holdout)")
    plt.xlabel("Pred - Real")
    plt.ylabel("Frecuencia")
    plt.tight_layout()
    plt.savefig(outdir / "plots" / "stack1_holdout_residuals.png", dpi=150)
    plt.close()

    print("\nGráficos guardados en carpeta 'plots':")
    print(" - plots/stack1_holdout_semana_agg.png")
    print(" - plots/stack1_holdout_scatter.png")
    print(" - plots/stack1_holdout_residuals.png")
    print("\n✅ Pipeline completado.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", required=True, help="Excel fuente (con Fecha e ID_Producto)."
    )
    parser.add_argument(
        "--holdout_ratio",
        type=float,
        default=0.2,
        help="Proporción para test final (0.2 = 80/20).",
    )
    parser.add_argument(
        "--outdir", default=".", help="Directorio base para predictions/reports/plots."
    )
    args = parser.parse_args()
    main(args)