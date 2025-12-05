# -*- coding: utf-8 -*-
"""
Stack 2 – Inventario (Target = Stock_Actual)
(RF + LightGBM + CatBoost -> Meta XGBoost)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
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
    
    # 2. Rolling Stats (Vital: shift(1) para no ver semana actual)
    if "Ventas" in d.columns:
        d['Ventas_Roll_Mean_4'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(4).mean())
        d['Ventas_Roll_Mean_12'] = d.groupby(key)['Ventas'].transform(lambda x: x.shift(1).rolling(12).mean())
    
    return d


def make_date_features(df, date_col="Fecha"):
    """Estacionalidad Cíclica (Seno/Coseno)."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    df['Month'] = df[date_col].dt.month
    df['Week'] = df[date_col].dt.isocalendar().week.astype(int)
    
    df['Month_sin'] = np.sin(2 * np.pi * df['Month']/12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month']/12)
    df['Week_sin'] = np.sin(2 * np.pi * df['Week']/52)
    df['Week_cos'] = np.cos(2 * np.pi * df['Week']/52)
    return df


def make_logistics_features(df):
    """Ratios clave de Inventario."""
    df = df.copy()
    epsilon = 1e-6
    
    # Weeks of Supply (Cobertura)
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Weeks_of_Supply'] = df['Stock_Actual_t-1'] / (df['Ventas_Roll_Mean_4'] + epsilon)
        
    # Rotación Teórica Inversa
    if 'Stock_Actual_t-1' in df.columns and 'Ventas_Roll_Mean_4' in df.columns:
        df['Turnover_Ratio'] = df['Ventas_Roll_Mean_4'] / (df['Stock_Actual_t-1'] + epsilon)

    return df


def oof_predictions(model_builder, X, y, tscv, fit_params={}):
    """
    Genera predicciones OOF (Out-of-Fold).
    CORRECCIÓN: NO rellena los NaNs iniciales con fit completo para evitar fuga de datos.
    """
    oof = np.full(len(X), np.nan, dtype=float)
    
    is_catboost = "CatBoost" in str(model_builder)
    if is_catboost:
        print("... Entrenando OOF para CatBoost (puede tardar)...")

    for i, (tr_idx, va_idx) in enumerate(tscv.split(X)):
        if is_catboost and (i % 2 == 0): 
            print(f"      ... Fold {i+1}/{tscv.get_n_splits()}")
            
        Xtr, Xva = X.iloc[tr_idx], X.iloc[va_idx]
        ytr = y.iloc[tr_idx]
        
        m = model_builder()
        m.fit(Xtr, ytr, **fit_params) 
        oof[va_idx] = m.predict(Xva)
        
    return oof


def agg_wmape(df_pred, target_true, target_pred):
    """wMAPE agregado por semana."""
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
    print(f"Cargando datos desde: {args.data}")
    df = pd.read_excel(args.data, engine="openpyxl")
    if "Fecha" not in df.columns or "ID_Producto" not in df.columns:
        raise ValueError("El dataset debe tener columnas 'Fecha' e 'ID_Producto'.")

    df["Fecha"] = pd.to_datetime(df["Fecha"])
    df = df.sort_values(["ID_Producto", "Fecha"]).reset_index(drop=True)

    # 2) Feature Engineering AVANZADO 
    print("Generando Features Avanzadas...")
    
    # A. Fechas
    df = make_date_features(df, date_col="Fecha")
    
    # B. Lags y Rolling
    lag_candidates = ["Stock_Actual", "Ventas"]
    df = make_lags_rolling(df, cols=lag_candidates, key="ID_Producto", date_col="Fecha")
    
    # C. Ratios Logísticos
    df = make_logistics_features(df)

    # 3) Features/target (Stack 2)
    target = "Stock_Actual"

    # Variables base originales
    base_features = [
        "Lead_Time", "MOQ", "Precio_Unitario", "Precio_Venta", "Promocion",
        "Descuento", "Costo_Transporte", "Feriado",
        "Categoria", "Proveedor", "Canal_Venta"
    ]
    
    # Variables generadas (Científicas)
    eng_features = [
        "Stock_Actual_t-1", "Ventas_t-1", 
        "Ventas_Roll_Mean_4", "Ventas_Roll_Mean_12",
        "Month_sin", "Month_cos", "Week_sin", "Week_cos",
        "Weeks_of_Supply", "Turnover_Ratio"
    ]

    features = [c for c in base_features + eng_features if c in df.columns]
    needed = features + [target]
    
    # --- MANEJO DE CATEGÓRICAS ---
    print("Codificando features categóricas...")
    categorical_cols = ["Categoria", "Proveedor", "Canal_Venta"]
    cat_features_names = [c for c in categorical_cols if c in features]
    
    for col in cat_features_names:
        df[col] = df[col].fillna("Desconocido")
        # Convertir a tipo 'category' para boosters
        df[col] = df[col].astype('category') 
    
    # Para Random Forest (numérico)
    df_rf = df.copy()
    for col in cat_features_names:
        df_rf[col] = df_rf[col].cat.codes

    # Eliminar filas vacías
    data_rf = df_rf.dropna(subset=needed).copy().reset_index(drop=True)
    data_boosters = df.dropna(subset=needed).copy().reset_index(drop=True)

    print(f"Dataset listo. {len(data_rf)} filas limpias.")
    print(f"Total Features: {len(features)}")

    # 4) Split temporal
    unique_dates = np.sort(data_rf["Fecha"].unique())
    cutoff_idx = int(len(unique_dates) * (1 - args.holdout_ratio))
    cutoff_idx = max(1, min(cutoff_idx, len(unique_dates) - 1))
    cutoff_date = unique_dates[cutoff_idx - 1]

    # --- Train/Test Split ---
    train_rf = data_rf.loc[data_rf["Fecha"] <= cutoff_date].reset_index(drop=True)
    test_rf = data_rf.loc[data_rf["Fecha"] > cutoff_date].reset_index(drop=True)
    X_tr_rf, y_tr_rf = train_rf[features], train_rf[target]
    X_te_rf, y_te_rf = test_rf[features], test_rf[target]

    train_boost = data_boosters.loc[data_boosters["Fecha"] <= cutoff_date].reset_index(drop=True)
    test_boost = data_boosters.loc[data_boosters["Fecha"] > cutoff_date].reset_index(drop=True)
    X_tr_boost, y_tr_boost = train_boost[features], train_boost[target]
    X_te_boost, y_te_boost = test_boost[features], test_boost[target]
    
    y_te = y_te_rf # Referencia

    if len(test_rf) == 0:
        raise ValueError("El holdout quedó vacío.")

    print(f"Train: {len(train_rf)} filas. Test: {len(test_rf)} filas.")

    # 5) Modelos base
    def RF():
        return RandomForestRegressor(
            random_state=42, n_jobs=-1,
            max_depth=29,
            max_features=0.9781719862535517,
            min_samples_leaf=2,
            n_estimators=215,
        )

    def LGBM():
        return LGBMRegressor(
            random_state=42, n_jobs=-1, verbose=-1,
            colsample_bytree=0.8783896824374792,
            learning_rate=0.025642061910321017,
            max_depth=14,
            n_estimators=321,
            num_leaves=20,
            subsample=0.7769408918924418,
        )

    def CAT():
        return CatBoostRegressor(
            random_state=42, loss_function='RMSE', verbose=False, allow_writing_files=False,
            depth=4,
            l2_leaf_reg=7.059599747810114,
            learning_rate=0.08439192211522155,
            n_estimators=340,
        )

    # 6) OOF en TRAIN
    print("\nIniciando entrenamiento OOF...")
    tscv = TimeSeriesSplit(n_splits=5)
    
    fit_params_boosters = {'categorical_feature': cat_features_names}
    fit_params_catboost = {'cat_features': cat_features_names}
    
    oof_rf = oof_predictions(RF, X_tr_rf, y_tr_rf, tscv)
    oof_lgbm = oof_predictions(LGBM, X_tr_boost, y_tr_boost, tscv, fit_params=fit_params_boosters)
    oof_cat = oof_predictions(CAT, X_tr_boost, y_tr_boost, tscv, fit_params=fit_params_catboost)

    Z_tr = pd.DataFrame({"rf": oof_rf, "lgbm": oof_lgbm, "cat": oof_cat}, index=train_rf.index)

    # --- Filtro de Honestidad ---
    print("Filtrando filas iniciales sin predicción OOF...")
    valid_indices = Z_tr.dropna().index
    Z_tr_clean = Z_tr.loc[valid_indices]
    y_tr_clean = y_tr_rf.loc[valid_indices]
    
    print(f"Datos para Meta-Modelo: {len(Z_tr)} -> {len(Z_tr_clean)}")

    # 7) Meta-modelo(XGBoost - CON LOS PARAMETROS OPTIMIZADOS)
    print("Entrenando meta-modelo XGBoost (Optimizado)...")
    meta = XGBRegressor(
        random_state=42, n_jobs=-1,
        monotone_constraints='(1, 1, 1)',
        colsample_bytree=0.9458855851501209,
        learning_rate=0.016706765154028892,
        max_depth=2,
        n_estimators=209,
        reg_alpha=0.6004535328577559,
        reg_lambda=0.5283150026289836,
        subsample=0.620713377577227,
    )
    meta.fit(Z_tr_clean, y_tr_clean)

    # 8) Métricas OOF (AHORA SÍ IMPRIME TODOS)
    yhat_oof_ens = meta.predict(Z_tr_clean)
    
    # Subsets limpios
    y_tr_report = y_tr_clean
    oof_rf_clean = Z_tr_clean["rf"]
    oof_lgbm_clean = Z_tr_clean["lgbm"]
    oof_cat_clean = Z_tr_clean["cat"]

    print("\n[OOF-TRAIN] (RMSE, MAE, R2) – Calculado sobre ventana válida")
    print(f" - RF        RMSE={rmse(y_tr_report, oof_rf_clean):.3f}  MAE={mean_absolute_error(y_tr_report, oof_rf_clean):.3f}  R2={r2_score(y_tr_report, oof_rf_clean):.3f}")
    print(f" - LGBM      RMSE={rmse(y_tr_report, oof_lgbm_clean):.3f}  MAE={mean_absolute_error(y_tr_report, oof_lgbm_clean):.3f}  R2={r2_score(y_tr_report, oof_lgbm_clean):.3f}")
    print(f" - CatBoost  RMSE={rmse(y_tr_report, oof_cat_clean):.3f}  MAE={mean_absolute_error(y_tr_report, oof_cat_clean):.3f}  R2={r2_score(y_tr_report, oof_cat_clean):.3f}")
    print(f" - Ensemble  RMSE={rmse(y_tr_report, yhat_oof_ens):.3f}  MAE={mean_absolute_error(y_tr_report, yhat_oof_ens):.3f}  R2={r2_score(y_tr_report, yhat_oof_ens):.3f}")

    # 9) Reentrenar bases FINAL
    print("\nRe-entrenando modelos base FINAL...")
    m_rf, m_lgbm, m_cat = RF(), LGBM(), CAT()
    
    m_rf.fit(X_tr_rf, y_tr_rf)
    m_lgbm.fit(X_tr_boost, y_tr_boost, **fit_params_boosters)
    m_cat.fit(X_tr_boost, y_tr_boost, **fit_params_catboost)

    # predicciones train (optimista)
    Z_tr_full = pd.DataFrame(
        {"rf": m_rf.predict(X_tr_rf), "lgbm": m_lgbm.predict(X_tr_boost), "cat": m_cat.predict(X_tr_boost)},
        index=train_rf.index,
    )

    # predicciones test
    print("Generando predicciones en TEST (holdout)...")
    yhat_te_rf = m_rf.predict(X_te_rf)
    yhat_te_lgbm = m_lgbm.predict(X_te_boost)
    yhat_te_cat = m_cat.predict(X_te_boost)

    # Meta sobre train y test
    yhat_tr = meta.predict(Z_tr_full)
    
    Z_te_full = pd.DataFrame(
        {"rf": yhat_te_rf, "lgbm": yhat_te_lgbm, "cat": yhat_te_cat},
        index=test_rf.index,
    )
    yhat_te = meta.predict(Z_te_full)

    # 10) Métricas finales
    final_rmse = rmse(y_te, yhat_te)
    final_mae = mean_absolute_error(y_te, yhat_te)
    final_r2 = r2_score(y_te, yhat_te)

    # 11) Guardar
    preds_dir = outdir / "predictions"
    
    # --- TRAIN (Corregido para incluir modelos base) ---
    out_tr = train_rf[["ID_Producto", "Fecha"]].copy()
    
    # 1. Guardamos el valor REAL (y_tr_rf está bien, es la verdad)
    out_tr[f"{target}_true"] = y_tr_rf.values
    
    # 2. Guardamos las PREDICCIONES de los modelos base (Faltaba esto)
    out_tr["pred_rf"] = Z_tr_full["rf"].values
    out_tr["pred_lgbm"] = Z_tr_full["lgbm"].values
    out_tr["pred_cat"] = Z_tr_full["cat"].values
    
    # 3. Guardamos la PREDICCIÓN del Ensemble
    out_tr["pred_ens"] = yhat_tr
    
    out_tr.to_csv(preds_dir / "pred_stack2_train.csv", index=False)

    out_te = test_rf[["ID_Producto", "Fecha"]].copy()
    out_te[f"{target}_true"] = y_te.values
    out_te["pred_rf"] = yhat_te_rf
    out_te["pred_lgbm"] = yhat_te_lgbm
    out_te["pred_cat"] = yhat_te_cat
    out_te["pred_ens"] = yhat_te
    out_te.to_csv(preds_dir / "pred_stack2_test.csv", index=False)

    combined = pd.concat([out_tr, out_te], ignore_index=True).sort_values(["Fecha", "ID_Producto"]).reset_index(drop=True)
    combined.to_csv(preds_dir / "pred_stack2_combined.csv", index=False)

    # 12) WMAPE
    wmape_agg = agg_wmape(out_te.rename(columns={f"{target}_true": "y_true", "pred_ens": "y_pred"}), "y_true", "y_pred")

    print("\n=== RESULTADOS FINALES STACK 2 (HOLDOUT) — ENSEMBLE ===")
    print(f"RMSE = {final_rmse:.4f}")
    print(f"MAE  = {final_mae:.4f}")
    print(f"R2   = {final_r2:.4f}")
    print(f"wMAPE agregado = {wmape_agg:.2f}%")

    # 13) Comparación
    comp = []
    comp.append(("RF", rmse(y_te, yhat_te_rf), mean_absolute_error(y_te, yhat_te_rf), r2_score(y_te, yhat_te_rf), 
                 agg_wmape(pd.DataFrame({"Fecha": test_rf["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_rf}), "y_true", "y_pred")))
    comp.append(("LGBM", rmse(y_te, yhat_te_lgbm), mean_absolute_error(y_te, yhat_te_lgbm), r2_score(y_te, yhat_te_lgbm), 
                 agg_wmape(pd.DataFrame({"Fecha": test_rf["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_lgbm}), "y_true", "y_pred")))
    comp.append(("CatBoost", rmse(y_te, yhat_te_cat), mean_absolute_error(y_te, yhat_te_cat), r2_score(y_te, yhat_te_cat), 
                 agg_wmape(pd.DataFrame({"Fecha": test_rf["Fecha"], "y_true": y_te.values, "y_pred": yhat_te_cat}), "y_true", "y_pred")))
    comp.append(("Ensemble", final_rmse, final_mae, final_r2, wmape_agg))

    comp_df = pd.DataFrame(comp, columns=["Modelo", "RMSE", "MAE", "R2", "wMAPE_agg"]).sort_values("RMSE").reset_index(drop=True)
    comp_df.to_csv(outdir / "reports" / "stack2_model_comparison.csv", index=False)

    print("\n=== COMPARACIÓN HOLDOUT ===")
    print(comp_df.to_string(index=False))

    # 14) Gráficos
    plots_dir = outdir / "plots"
    weekly = pd.DataFrame({"Fecha": test_rf["Fecha"].values, f"{target}_true": y_te.values, f"{target}_pred": yhat_te}).groupby("Fecha", as_index=False).sum()
    plt.figure(figsize=(12, 6))
    plt.plot(weekly["Fecha"], weekly[f"{target}_true"], label="Real", marker='o')
    plt.plot(weekly["Fecha"], weekly[f"{target}_pred"], label="Predicción", marker='x', linestyle='--')
    plt.title(f"Stack 2 - {target} agregado semanal")
    plt.legend()
    plt.savefig(plots_dir / "stack2_holdout_semana_agg.png", dpi=150)
    plt.close()

    print("\n✅ Pipeline Stack 2 XGBoost Final completado.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--holdout_ratio", type=float, default=0.2)
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()
    main(args)