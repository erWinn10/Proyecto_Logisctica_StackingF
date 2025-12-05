# -*- coding: utf-8 -*-
"""
Stack 3 – Distribución (Target = Ventas)
(GBM + SVR + ExtraTrees como bases, meta XGBoost)

"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


# ========= utilidades =========
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_lags_rolling(d, cols, key="ID_Producto", date_col="Fecha", lags=(1, 2, 3, 4)):
    """Genera Lags y Rolling Stats (Tendencias) sin fuga."""
    d = d.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d = d.sort_values([key, date_col]).copy()
    
    # 1. Lags Simples
    for c in cols:
        for L in lags:
            if c in d.columns:
                d[f"{c}_t-{L}"] = d.groupby(key)[c].shift(L)
    
    # 2. Rolling Stats ( shift(1) para no ver semana actual)
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
        d['Ventas_Roll_Std_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).std())
    
    return d


def make_date_features(df, date_col="Fecha"):
    """Estacionalidad Cíclica (Seno/Coseno) - Crítico para Ventas."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    return df


def oof_predictions(model_builder, X, y, tscv):
    """Genera predicciones OOF (sin fuga temporal)."""
    oof = np.full(len(X), np.nan, dtype=float)
    for i, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        m = model_builder()
        m.fit(Xtr, ytr)
        oof[va_idx] = m.predict(Xva)
    return oof


def agg_wmape(df_pred, target_true, target_pred):
    tmp = df_pred.groupby("Fecha", as_index=False)[[target_true, target_pred]].sum()
    sum_abs_err = np.abs(tmp[target_pred] - tmp[target_true]).sum()
    denom = np.maximum(1e-12, tmp[target_true].sum())
    return float(100.0 * sum_abs_err / denom)


# ========= pipeline =========
def main(args):
    outdir = Path(args.outdir)
    (outdir / "predictions").mkdir(parents=True, exist_ok=True)
    (outdir / "reports").mkdir(parents=True, exist_ok=True)

    # 1) Carga y orden
    print(f"Cargando datos desde: {args.data}")
    df = pd.read_excel(args.data, engine="openpyxl")
    if "Fecha" not in df.columns or "ID_Producto" not in df.columns:
        raise ValueError("El dataset debe tener columnas 'Fecha' e 'ID_Producto'.")

    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 2) Feature Engineering AVANZADO 
    print("Generando Features Avanzadas...")
    
    # A. Fechas (Estacionalidad)
    df = make_date_features(df, date_col="Fecha")
    
    # B. Lags y Rolling (Inercia de Ventas)
    # Generamos lags explícitos para Ventas y Stock
    lag_candidates = ["Ventas", "Stock_Actual"]
    df = make_lags_rolling(df, cols=lag_candidates, key="ID_Producto", date_col="Fecha")

    # 3) Features/target (Stack 3 – Ventas)
    target = "Ventas" 

    # Variables base
    base_features = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion",
        "Descuento", "Costo_Transporte", "Feriado",
        "Categoria", "Proveedor", "Canal_Venta",
    ]
    
    # Variables generadas 
    eng_features = [
        "Ventas_t-1", "Ventas_t-2", "Ventas_t-3",
        "Stock_Actual_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12", "Ventas_Roll_Std_4",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos"
    ]

    features = [c for c in base_features + eng_features if c in df.columns]
    needed = features + [target]

    # Codificar categóricas a números (Para GBM y ExtraTrees)
    print("Codificando features categóricas a números...")
    categorical_cols = ["Categoria", "Proveedor", "Canal_Venta"]
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Desconocido")
            df[col] = df[col].astype("category").cat.codes

    # Eliminamos las vacias 
    data = df.dropna(subset=needed).copy().reset_index(drop=True)

    print(f"Dataset listo. {len(data)} filas limpias.")
    print(f"Features Totales: {len(features)}")

    # 4) Split temporal
    unique_dates = np.sort(data["Fecha"].unique())
    if len(unique_dates) < 10:
        raise ValueError("Muy pocas fechas únicas para realizar un holdout temporal.")

    cutoff_idx = int(len(unique_dates) * (1 - args.holdout_ratio))
    cutoff_idx = max(1, min(cutoff_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[cutoff_idx - 1]

    train = data.loc[data["Fecha"] <= cutoff_date].reset_index(drop=True)
    test = data.loc[data["Fecha"] > cutoff_date].reset_index(drop=True)

    X_tr, y_tr = train[features], train[target]
    X_te, y_te = test[features], test[target]

    print(f"Train: {len(train)} filas. Test: {len(test)} filas.")

    # 5) Modelos base
    def GBM():
        # RMSE: 7.1018
        return GradientBoostingRegressor(
            random_state=42,
            learning_rate=0.01999301582833818,
            max_depth=3,
            min_samples_leaf=12,
            n_estimators=180,
            subsample=0.706712405710114,
        )

    def SVR_base():
        # RMSE: 7.8616
        return Pipeline(steps=[
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf',
            C=2.5081156860452323,
            epsilon=0.2671172192068058,
            gamma='scale',
        ))])

    def ET():
        # RMSE: 7.0816
        return ExtraTreesRegressor(
            random_state=42, n_jobs=-1,
            bootstrap=True,
            max_depth=21,
            max_features=0.7323592099410596,
            min_samples_leaf=9,
            min_samples_split=9, 
            n_estimators=161,
        )

    # 6) OOF en TRAIN
    print("Iniciando entrenamiento OOF (Honesto)...")
    tscv = TimeSeriesSplit(n_splits=5)

    oof_gbm = oof_predictions(GBM, X_tr, y_tr, tscv)
    oof_svr = oof_predictions(SVR_base, X_tr, y_tr, tscv)
    oof_et  = oof_predictions(ET, X_tr, y_tr, tscv)

    Z_tr = pd.DataFrame(
        {"gbm": oof_gbm, "svr": oof_svr, "et": oof_et},
        index=train.index,
    )

    # --- CORRECCIÓN DE FUGA: FILTRAR NANs ---
    print("Filtrando filas iniciales sin predicción OOF (para meta-training)...")
    valid_indices = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_indices]
    y_tr_clean = y_tr.loc[valid_indices]
    
    print(f"Datos para Meta-Modelo: {len(Z_tr)} -> {len(Z_tr_clean)}")

    # 7) Meta-modelo 
    print("Entrenando meta-modelo XGBoost (Optimizado)...")
    meta = XGBRegressor(
        random_state=42, n_jobs=-1,
        booster='gblinear',
        feature_selector='shuffle',
        learning_rate=0.21497864548077056,
        reg_alpha=1.3692873122686622,
        reg_lambda=0.611204380217481,
        updater='coord_descent',     
    )
    meta.fit(Z_tr_clean, y_tr_clean)

    # 8) Métricas OOF (Honestas)
    yhat_oof_ens = meta.predict(Z_tr_clean)
    
    print("\n[OOF-TRAIN] (RMSE, MAE, R2) – Calculado sobre ventana válida")
    # Subsets limpios
    oof_gbm_c = Z_tr_clean["gbm"]
    oof_svr_c = Z_tr_clean["svr"]
    oof_et_c  = Z_tr_clean["et"]
    
    print(f" - GBM       RMSE={rmse(y_tr_clean, oof_gbm_c):.3f}  MAE={mean_absolute_error(y_tr_clean, oof_gbm_c):.3f}  R2={r2_score(y_tr_clean, oof_gbm_c):.3f}")
    print(f" - SVR       RMSE={rmse(y_tr_clean, oof_svr_c):.3f}  MAE={mean_absolute_error(y_tr_clean, oof_svr_c):.3f}  R2={r2_score(y_tr_clean, oof_svr_c):.3f}")
    print(f" - ET        RMSE={rmse(y_tr_clean, oof_et_c):.3f}   MAE={mean_absolute_error(y_tr_clean, oof_et_c):.3f}   R2={r2_score(y_tr_clean, oof_et_c):.3f}")
    print(f" - Ensemble  RMSE={rmse(y_tr_clean, yhat_oof_ens):.3f}  MAE={mean_absolute_error(y_tr_clean, yhat_oof_ens):.3f}  R2={r2_score(y_tr_clean, yhat_oof_ens):.3f}")

    # 9) Reentrenar bases FINAL
    print("\nRe-entrenando modelos base FINAL...")
    m_gbm, m_svr, m_et = GBM(), SVR_base(), ET()

    m_gbm.fit(X_tr, y_tr)
    m_svr.fit(X_tr, y_tr)
    m_et.fit(X_tr, y_tr)

    # predicciones train (Full - Optimista)
    Z_tr_full = pd.DataFrame(
        {"gbm": m_gbm.predict(X_tr), "svr": m_svr.predict(X_tr), "et": m_et.predict(X_tr)},
        index=train.index,
    )

    # predicciones test
    print("Generando predicciones en TEST (holdout)...")
    yhat_te_gbm = m_gbm.predict(X_te)
    yhat_te_svr = m_svr.predict(X_te)
    yhat_te_et  = m_et.predict(X_te)

    # meta prediction
    yhat_tr = meta.predict(Z_tr_full)
    Z_te_full = pd.DataFrame(
        {"gbm": yhat_te_gbm, "svr": yhat_te_svr, "et": yhat_te_et},
        index=test.index,
    )
    yhat_te = meta.predict(Z_te_full)

    # 10) Métricas finales
    final_rmse = rmse(y_te, yhat_te)
    final_mae = mean_absolute_error(y_te, yhat_te)
    final_r2 = r2_score(y_te, yhat_te)

    # 11) Guardar predicciones
    preds_dir = outdir / "predictions"
    
    out_tr = train[["ID_Producto", "Fecha"]].copy()
    out_tr[f"{target}_true"] = y_tr.values
    out_tr["pred_gbm"] = Z_tr_full["gbm"].values
    out_tr["pred_svr"] = Z_tr_full["svr"].values
    out_tr["pred_et"] = Z_tr_full["et"].values
    out_tr["pred_ens"] = yhat_tr
    out_tr.to_csv(preds_dir / "pred_stack3_train.csv", index=False)

    out_te = test[["ID_Producto", "Fecha"]].copy()
    out_te[f"{target}_true"] = y_te.values
    out_te["pred_gbm"] = yhat_te_gbm
    out_te["pred_svr"] = yhat_te_svr
    out_te["pred_et"] = yhat_te_et
    out_te["pred_ens"] = yhat_te
    out_te.to_csv(preds_dir / "pred_stack3_test.csv", index=False)

    combined = pd.concat([out_tr, out_te], ignore_index=True).sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)
    combined.to_csv(preds_dir / "pred_stack3_combined.csv", index=False)

    print(f"Predicciones guardadas en: {preds_dir}")

    # 12) Métrica wMAPE
    wmape_agg = agg_wmape(out_te.rename(columns={f"{target}_true": "y_true", "pred_ens": "y_pred"}), "y_true", "y_pred")

    print("\n=== RESULTADOS FINALES STACK 3 (HOLDOUT) — ENSEMBLE ===")
    print(f"RMSE = {final_rmse:.4f}")
    print(f"MAE  = {final_mae:.4f}")
    print(f"R2   = {final_r2:.4f}")
    print(f"wMAPE agregado = {wmape_agg:.2f}%")

    # 13) Comparación
    comp = []
    comp.append(("GBM", rmse(y_te, yhat_te_gbm), mean_absolute_error(y_te, yhat_te_gbm), r2_score(y_te, yhat_te_gbm), 
                 agg_wmape(pd.DataFrame({"Fecha": test["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_gbm}), "y_true", "y_pred")))
    comp.append(("SVR", rmse(y_te, yhat_te_svr), mean_absolute_error(y_te, yhat_te_svr), r2_score(y_te, yhat_te_svr), 
                 agg_wmape(pd.DataFrame({"Fecha": test["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_svr}), "y_true", "y_pred")))
    comp.append(("ET", rmse(y_te, yhat_te_et), mean_absolute_error(y_te, yhat_te_et), r2_score(y_te, yhat_te_et), 
                 agg_wmape(pd.DataFrame({"Fecha": test["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_et}), "y_true", "y_pred")))
    comp.append(("Ensemble", final_rmse, final_mae, final_r2, wmape_agg))

    comp_df = pd.DataFrame(comp, columns=["Modelo", "RMSE", "MAE", "R2", "wMAPE_agg"]).sort_values("RMSE").reset_index(drop=True)
    comp_df.to_csv(outdir / "reports" / "stack3_model_comparison.csv", index=False)

    print("\n=== COMPARACIÓN HOLDOUT STACK 3 (RMSE / MAE / R2 / wMAPE_agg) ===")
    for _, r in comp_df.iterrows():
        print(f"{r['Modelo']:<10} RMSE={r['RMSE']:.3f}  MAE={r['MAE']:.3f}  R2={r['R2']:.3f}  wMAPE_agg={r['wMAPE_agg']:.2f}%")

    print("\n✅ Pipeline Stack 3 (Ventas Científico) completado.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--holdout_ratio", type=float, default=0.2)
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()
    main(args)