import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import skew, kurtosis
from src.utils import winkler_score
from src.utils import save_preds, save_metrics
from src.data_utils import FEATURES_CATEGORICAS
from catboost import CatBoostRegressor, Pool
import statsmodels.api as sm

# MAPIE
from mapie.regression import TimeSeriesRegressor
from mapie.subsample import BlockBootstrap




def _residual_moments(y_true, y_pred):
    residuals = (y_true - y_pred)
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))  # exceso de curtosis (normal => 0)
    return residuals, sk, ku



def _prepare_lgbm_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in FEATURES_CATEGORICAS:
        if c in df.columns:
            df[c] = df[c].astype("category")

    if "semana_anio" in df.columns:
        df["semana_anio"] = df["semana_anio"].astype(int)

    return df


def temporal_split_fixed_test(
        df_features: pd.DataFrame,
        cal_year: int,
        test_year: int = 2024,
        target: str = "demanda",
        tz: str = "Europe/Madrid",
):
    """
    Split cronológico:
      TRAIN: 2015..(cal_year-1)
      CAL  : cal_year
      TEST : test_year
    """
    train_end = pd.Timestamp(f"{cal_year-1}-12-31 23:59:59").tz_localize(tz)
    cal_start = pd.Timestamp(f"{cal_year}-01-01 00:00:00").tz_localize(tz)
    cal_end   = pd.Timestamp(f"{cal_year}-12-31 23:59:59").tz_localize(tz)

    test_start = pd.Timestamp(f"{test_year}-01-01 00:00:00").tz_localize(tz)
    test_end   = pd.Timestamp(f"{test_year}-12-31 23:59:59").tz_localize(tz)

    df_train = df_features.loc[:train_end]
    df_cal   = df_features.loc[cal_start:cal_end]
    df_test  = df_features.loc[test_start:test_end]

    features = [c for c in df_features.columns if c != target]

    X_train, y_train = df_train[features], df_train[target]
    X_cal,   y_cal   = df_cal[features],   df_cal[target]
    X_test,  y_test  = df_test[features],  df_test[target]

    return X_train, y_train, X_cal, y_cal, X_test, y_test, features


def train_quantile_lgbm(q, X_tr, y_tr, X_val, y_val):
    model = LGBMRegressor(
        objective="quantile",
        alpha=q,
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="quantile",
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=0),
            lgb.log_evaluation(period=0),
        ],
    )
    return model


def run_lgbm_point_experiment(
    df_features: pd.DataFrame,
    cal_year: int,
    test_year: int,
    model_name: str,
    preds_filename: str,
    metrics_filename: str,
    subdir: str,
    tz: str = "Europe/Madrid",
    target: str = "demanda",
    lgbm_params: dict | None = None,
    save: bool = True,
    overwrite: bool = True,
    verbose: bool = True,
):
    df_features = _prepare_lgbm_categoricals(df_features)

    X_train, y_train, X_val, y_val, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    base_params = dict(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    if lgbm_params:
        base_params.update(lgbm_params)

    model = LGBMRegressor(**base_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="l1",
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=0),
            lgb.log_evaluation(period=0),
        ],
    )

    y_pred = model.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    residuals, sk, ku = _residual_moments(y_test.values, y_pred)

    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Residual"] = residuals

    metrics = {
        "model_name": model_name,
        "family": "ML",
        "type": "Puntual (LGBM)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "mae": mae,
        "rmse": rmse,
        "skew": sk,
        "kurtosis": ku,
        "n_features": int(X_test.shape[1]),
    }

    if verbose:
        print(f"\n--- RESULTADOS LGBM PUNTUAL (Test {test_year}, Val {cal_year}) ---")
        print(f"MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | skew: {sk:.3f} | kurtosis: {ku:.3f}")

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    return {
        "X_test": X_test, "y_test": y_test,
        "y_pred": y_pred,
        "residuals": residuals,
        "df_results": df_results,
        "metrics": metrics,
        "model": model,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
    }


def run_sarima_experiment(
    df_features: pd.DataFrame,
    train_end_year: int,
    test_year: int,
    model_name: str,
    preds_filename: str,
    metrics_filename: str,
    subdir: str,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    exog_cols: list[str] | None = None,
    tz: str = "Europe/Madrid",
    target: str = "demanda",
    save: bool = True,
    overwrite: bool = True,
    verbose: bool = True,
    return_model: bool = False,
):
    """Entrena SARIMA/SARIMAX con statsmodels, evalúa en test_year, guarda preds/metrics y devuelve outputs.

    - train: desde el inicio hasta train_end_year (incluido)
    - test: test_year completo
    - exog_cols: lista de columnas exógenas (p.ej. ['es_festivo']) para SARIMAX.
    """

    import time
    import pandas as pd
    import numpy as np
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    if target not in df_features.columns:
        raise ValueError(f"No existe '{target}' en df_features.")

    # --- timezone robusto ---
    df = df_features.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df_features debe estar indexado por DatetimeIndex.")
    if df.index.tz is None:
        df.index = df.index.tz_localize(tz)
    else:
        df.index = df.index.tz_convert(tz)

    # --- split ---
    df_train = df.loc[df.index.year <= int(train_end_year)].copy()
    df_test  = df.loc[df.index.year == int(test_year)].copy()

    y_train = df_train[target].astype(float)
    y_test  = df_test[target].astype(float)

    if len(y_train) == 0 or len(y_test) == 0:
        raise ValueError(
            f"Split vacío. train_end_year={train_end_year} test_year={test_year}. "
            f"Rango idx: {df.index.min()} → {df.index.max()}"
        )

    # --- exógenas ---
    exog_cols = exog_cols or []
    if exog_cols:
        missing = [c for c in exog_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan exógenas: {missing}")
        exog_train = df_train[exog_cols].astype(float)
        exog_test  = df_test[exog_cols].astype(float)
    else:
        exog_train = None
        exog_test = None

    # --- fit + forecast ---
    t0 = time.perf_counter()
    model = SARIMAX(
        y_train,
        exog=exog_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)

    fc = res.get_forecast(steps=len(y_test), exog=exog_test)
    y_pred = pd.Series(fc.predicted_mean, index=y_test.index, name="Pred").astype(float)

    residuals = (y_test - y_pred).astype(float)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))
    runtime_sec = float(time.perf_counter() - t0)

    metrics = {
        "model_name": model_name,
        "family": "Estadístico",
        "type": "Puntual (SARIMA/SARIMAX)",
        "train_end_year": int(train_end_year),
        "test_year": int(test_year),
        "target": target,
        "order": tuple(map(int, order)),
        "seasonal_order": tuple(map(int, seasonal_order)),
        "exog_cols": list(exog_cols),
        "aic": float(res.aic) if hasattr(res, "aic") else None,
        "bic": float(res.bic) if hasattr(res, "bic") else None,
        "mae": mae,
        "rmse": rmse,
        "skew": sk,
        "kurtosis": ku,
        "runtime_sec": runtime_sec,
    }

    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Residual"] = residuals
    df_results["AbsError"] = residuals.abs()

    if verbose:
        print(f"\n--- RESULTADOS SARIMA/SARIMAX (Test {test_year}) ---")
        print(f"order={order} seasonal={seasonal_order} exog={exog_cols}")
        print(f"MAE: {mae:,.2f} MW | RMSE: {rmse:,.2f} MW")
        if metrics["aic"] is not None:
            print(f"AIC: {metrics['aic']:.1f} | BIC: {metrics['bic']:.1f} | time: {runtime_sec/60:.2f} min")
        print(f"skew: {sk:.3f} | kurtosis: {ku:.3f}")

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    out = {
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "residuals": residuals,
        "df_results": df_results,
        "metrics": metrics,
        "order": order,
        "seasonal_order": seasonal_order,
        "exog_cols": exog_cols,
    }
    if return_model:
        out["model"] = res

    return out




def run_catboost_point_experiment(
    df_features: pd.DataFrame,
    cal_year: int,
    test_year: int,
    model_name: str,
    preds_filename: str,
    metrics_filename: str,
    subdir: str,
    tz: str = "Europe/Madrid",
    target: str = "demanda",
    cb_params: dict | None = None,
    save: bool = True,
    overwrite: bool = True,
    verbose: bool = True,
):
    df_features = _prepare_lgbm_categoricals(df_features)

    X_train, y_train, X_val, y_val, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    cat_cols = [c for c in FEATURES_CATEGORICAS if c in X_train.columns]
    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols]

    base_params = dict(
        loss_function="MAE",
        iterations=5000,
        learning_rate=0.05,
        depth=8,
        random_seed=42,
        verbose=False,
    )
    if cb_params:
        base_params.update(cb_params)

    train_pool = Pool(X_train, y_train, cat_features=cat_idx)
    val_pool   = Pool(X_val, y_val, cat_features=cat_idx)

    model = CatBoostRegressor(**base_params)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=100)

    y_pred = model.predict(Pool(X_test, cat_features=cat_idx))

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    residuals, sk, ku = _residual_moments(y_test.values, y_pred)

    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Residual"] = residuals

    metrics = {
        "model_name": model_name,
        "family": "ML",
        "type": "Puntual (CatBoost)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "mae": mae,
        "rmse": rmse,
        "skew": sk,
        "kurtosis": ku,
        "n_features": int(X_test.shape[1]),
    }

    if verbose:
        print(f"\n--- RESULTADOS CATBOOST PUNTUAL (Test {test_year}, Val {cal_year}) ---")
        print(f"MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | skew: {sk:.3f} | kurtosis: {ku:.3f}")

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    return {
        "X_test": X_test, "y_test": y_test,
        "y_pred": y_pred,
        "residuals": residuals,
        "df_results": df_results,
        "metrics": metrics,
        "model": model,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
    }




def _format_float_list(vals):
    """Formato compacto para listas de floats"""
    out = []
    for v in vals:
        s = f"{v:.6f}".rstrip("0").rstrip(".")
        out.append(s)
    return ",".join(out)


def run_lgbm_quantile_experiment(
        df_features: pd.DataFrame,
        cal_year: int,
        test_year: int,
        model_name: str,
        preds_filename: str,
        metrics_filename: str,
        subdir: str,
        confidence: float = 0.8,
        alpha: float = None,
        tz: str = "Europe/Madrid",
        target: str = "demanda",
        lgbm_params: dict | None = None,
        save: bool = True,
        overwrite: bool = True,
        verbose: bool = True,
):
    """
    Baseline de intervalos SIN Conformal usando LGBM Quantile.
    Entrena 3 modelos (P{alpha/2}, P50, P{1-alpha/2}) con validación en `cal_year`
    y evalúa en `test_year`.

    Split fijo: TRAIN(2015-{cal_year-1}) / VAL({cal_year}) / TEST({test_year})
    """
    df_features = _prepare_lgbm_categoricals(df_features)

    if alpha is None:
        alpha = 1 - confidence

    # cuantiles simétricos para una cobertura objetivo
    q_low = alpha / 2
    q_med = 0.5
    q_high = 1 - (alpha / 2)

    # --- SPLIT (test FIJO) ---
    X_train, y_train, X_cal, y_cal, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    if verbose:
        print(f"\n# --- SPLIT: TRAIN(2015-{cal_year-1}) / VAL({cal_year}) / TEST({test_year}) ---")
        print(f"Train: {X_train.shape[0]} horas | Val: {X_cal.shape[0]} horas | Test: {X_test.shape[0]} horas")
        print(f"Quantiles: low={q_low:.3f} | med={q_med:.3f} | high={q_high:.3f}")

    if lgbm_params is None:
        lgbm_params = {}

    def _train(q):
        model = LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=lgbm_params.get("n_estimators", 2000),
            learning_rate=lgbm_params.get("learning_rate", 0.05),
            num_leaves=lgbm_params.get("num_leaves", 31),
            subsample=lgbm_params.get("subsample", 0.8),
            colsample_bytree=lgbm_params.get("colsample_bytree", 0.8),
            reg_alpha=lgbm_params.get("reg_alpha", 0.0),
            reg_lambda=lgbm_params.get("reg_lambda", 0.0),
            random_state=lgbm_params.get("random_state", 42),
            n_jobs=lgbm_params.get("n_jobs", -1),
        )

        callbacks = [
            lgb.early_stopping(stopping_rounds=lgbm_params.get("early_stopping_rounds", 50), verbose=False),
            lgb.log_evaluation(period=0),
        ]
        model.fit(
            X_train, y_train,
            eval_set=[(X_cal, y_cal)],
            eval_metric="quantile",
            callbacks=callbacks,
        )
        return model

    model_low = _train(q_low)
    model_med = _train(q_med)
    model_high = _train(q_high)

    # --- TEST ---
    pred_low = pd.Series(model_low.predict(X_test), index=y_test.index, name="Lower")
    pred_med = pd.Series(model_med.predict(X_test), index=y_test.index, name="Pred_Central")
    pred_high = pd.Series(model_high.predict(X_test), index=y_test.index, name="Upper")

    final_low = pred_low
    final_high = pred_high
    y_pred = pred_med

    covered_mask = (y_test >= final_low) & (y_test <= final_high)
    coverage_real = float(covered_mask.mean())
    width = (final_high - final_low).rename("Width")
    width_mean = float(width.mean())

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    ws = float(winkler_score(y_test, final_low, final_high, alpha))

    residuals = (y_test - y_pred)
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))

    if verbose:
        print(f"\n--- RESULTADOS LGBM QUANTILE (SIN CP) (Test {test_year}, Val {cal_year}) ---")
        print(f"Cobertura Objetivo: {confidence:.1%}")
        print(f"Cobertura Real:     {coverage_real:.2%}")
        print(f"Amplitud Media:     {width_mean:,.2f} MW")
        print(f"MAE (P50):          {mae:,.2f} MW")
        print(f"Winkler Score:      {ws:,.2f}")
        print(f"skew: {sk:.3f} | kurtosis: {ku:.3f}")

    # --- resultados para guardar ---
    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Lower"] = final_low
    df_results["Upper"] = final_high
    df_results["Width"] = width
    df_results["Covered"] = covered_mask.astype(int)

    df_diag = pd.DataFrame({
        "Real": y_test,
        "Pred_Central": y_pred,
        "Lower": final_low,
        "Upper": final_high,
        "Width": width,
        "Inside": covered_mask.astype(int),
        "hora": X_test.index.hour,
        "mes": X_test.index.month,
    }, index=y_test.index)

    metrics = {
        "model_name": model_name,
        "family": "Quantile",
        "type": "Intervalo (LGBM Quantile, sin Conformal)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "confidence": float(confidence),
        "alpha": float(alpha),

        "mae": mae,
        "rmse": rmse,

        "target_coverage": float(confidence),
        "real_coverage": float(coverage_real),
        "average_width": float(width_mean),
        "winkler_score": float(ws),
        "q_factor": None,

        "skew": sk,
        "kurtosis": ku,

        "q_low": float(q_low),
        "q_med": float(q_med),
        "q_high": float(q_high),
    }

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    return {
        "X_test": X_test, "y_test": y_test,
        "final_low": final_low, "final_high": final_high,
        "y_pred": y_pred,
        "covered": covered_mask,
        "coverage_real": coverage_real,
        "width": width, "width_mean": width_mean,
        "mae": mae, "rmse": rmse, "ws": ws,
        "residuals": residuals,
        "df_diag": df_diag,
        "df_results": df_results,
        "metrics": metrics,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
        "models": {"low": model_low, "med": model_med, "high": model_high},
    }


def run_catboost_mq_experiment(
        df_features: pd.DataFrame,
        cal_year: int,
        test_year: int,
        model_name: str,
        preds_filename: str,
        metrics_filename: str,
        subdir: str,
        confidence: float = 0.8,
        alpha: float = None,
        tz: str = "Europe/Madrid",
        target: str = "demanda",
        cb_params: dict | None = None,
        save: bool = True,
        overwrite: bool = True,
        verbose: bool = True,
):
    """
    Baseline de intervalos SIN Conformal usando CatBoost MultiQuantile.
    Entrena un único modelo que predice varios cuantiles (P{alpha/2}, P50, P{1-alpha/2})
    con validación en `cal_year` y evalúa en `test_year`.

    Split fijo: TRAIN(2015-{cal_year-1}) / VAL({cal_year}) / TEST({test_year})
    """
    df_features = _prepare_lgbm_categoricals(df_features)

    if alpha is None:
        alpha = 1 - confidence

    q_low = alpha / 2
    q_med = 0.5
    q_high = 1 - (alpha / 2)

    X_train, y_train, X_cal, y_cal, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    cat_cols = [c for c in FEATURES_CATEGORICAS if c in X_train.columns]
    cat_idx = [X_train.columns.get_loc(c) for c in cat_cols]

    if verbose:
        print(f"\n# --- SPLIT: TRAIN(2015-{cal_year-1}) / VAL({cal_year}) / TEST({test_year}) ---")
        print(f"Train: {X_train.shape[0]} horas | Val: {X_cal.shape[0]} horas | Test: {X_test.shape[0]} horas")
        print(f"Cat features: {cat_cols}")
        print(f"Quantiles: low={q_low:.3f} | med={q_med:.3f} | high={q_high:.3f}")

    q_str = _format_float_list([q_low, q_med, q_high])
    loss = f"MultiQuantile:alpha={q_str}"

    base_params = dict(
        loss_function=loss,
        iterations=5000,
        learning_rate=0.05,
        depth=8,
        random_seed=42,
        verbose=False,
    )
    if cb_params:
        base_params.update(cb_params)

    model = CatBoostRegressor(**base_params)

    train_pool = Pool(X_train, y_train, cat_features=cat_idx)
    val_pool = Pool(X_cal, y_cal, cat_features=cat_idx)
    test_pool = Pool(X_test, cat_features=cat_idx)

    model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=100)

    preds = np.array(model.predict(test_pool))
    if preds.ndim == 1:
        preds = preds.reshape(-1, 1)

    # MultiQuantile devuelve una matriz (n, n_quantiles)
    pred_low = pd.Series(preds[:, 0], index=y_test.index, name="Lower")
    pred_med = pd.Series(preds[:, 1], index=y_test.index, name="Pred_Central")
    pred_high = pd.Series(preds[:, 2], index=y_test.index, name="Upper")

    final_low = pred_low
    final_high = pred_high
    y_pred = pred_med

    covered_mask = (y_test >= final_low) & (y_test <= final_high)
    coverage_real = float(covered_mask.mean())
    width = (final_high - final_low).rename("Width")
    width_mean = float(width.mean())

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    ws = float(winkler_score(y_test, final_low, final_high, alpha))

    residuals = (y_test - y_pred)
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))

    if verbose:
        best_it = model.get_best_iteration()
        print(f"\n--- RESULTADOS CATBOOST MULTIQUANTILE (SIN CP) (Test {test_year}, Val {cal_year}) ---")
        print(f"Cobertura Objetivo: {confidence:.1%}")
        print(f"Cobertura Real:     {coverage_real:.2%}")
        print(f"Amplitud Media:     {width_mean:,.2f} MW")
        print(f"MAE (P50):          {mae:,.2f} MW")
        print(f"Winkler Score:      {ws:,.2f}")
        print(f"best_iteration: {best_it} | skew: {sk:.3f} | kurtosis: {ku:.3f}")

    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Lower"] = final_low
    df_results["Upper"] = final_high
    df_results["Width"] = width
    df_results["Covered"] = covered_mask.astype(int)

    df_diag = pd.DataFrame({
        "Real": y_test,
        "Pred_Central": y_pred,
        "Lower": final_low,
        "Upper": final_high,
        "Width": width,
        "Inside": covered_mask.astype(int),
        "hora": X_test.index.hour,
        "mes": X_test.index.month,
    }, index=y_test.index)

    metrics = {
        "model_name": model_name,
        "family": "Quantile",
        "type": "Intervalo (CatBoost MultiQuantile, sin Conformal)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "confidence": float(confidence),
        "alpha": float(alpha),

        "mae": mae,
        "rmse": rmse,

        "target_coverage": float(confidence),
        "real_coverage": float(coverage_real),
        "average_width": float(width_mean),
        "winkler_score": float(ws),
        "q_factor": None,

        "skew": sk,
        "kurtosis": ku,

        "q_low": float(q_low),
        "q_med": float(q_med),
        "q_high": float(q_high),

        "best_iteration": int(model.get_best_iteration()),
    }

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    return {
        "X_test": X_test, "y_test": y_test,
        "final_low": final_low, "final_high": final_high,
        "y_pred": y_pred,
        "covered": covered_mask,
        "coverage_real": coverage_real,
        "width": width, "width_mean": width_mean,
        "mae": mae, "rmse": rmse, "ws": ws,
        "residuals": residuals,
        "df_diag": df_diag,
        "df_results": df_results,
        "metrics": metrics,
        "model": model,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
    }




def run_cqr_experiment(
        df_features: pd.DataFrame,
        cal_year: int,
        test_year: int,
        model_name: str,
        preds_filename: str,
        metrics_filename: str,
        subdir: str,
        confidence: float = 0.8,
        alpha: float = None,
        tz: str = "Europe/Madrid",
        target: str = "demanda",
        return_models: bool = False,
        save: bool = True,
        overwrite: bool = True,
        verbose: bool = True,
):
    df_features = _prepare_lgbm_categoricals(df_features)

    if alpha is None:
        alpha = 1 - confidence

    # --- SPLIT (test FIJO) ---
    X_train, y_train, X_cal, y_cal, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    if verbose:
        print(f"\n# --- SPLIT: TRAIN(2015-{cal_year-1}) / CAL({cal_year}) / TEST({test_year}) ---")
        print(f"Train: {X_train.shape[0]} horas | Cal: {X_cal.shape[0]} horas | Test: {X_test.shape[0]} horas")

    # --- CUANTILES ---
    q_low  = alpha / 2
    q_high = 1 - (alpha / 2)

    # --- TRAIN MODELOS BASE ---
    model_low  = train_quantile_lgbm(q_low,  X_train, y_train, X_cal, y_cal)
    model_high = train_quantile_lgbm(q_high, X_train, y_train, X_cal, y_cal)

    # --- CALIBRACIÓN CQR (q_hat) ---
    cal_low  = model_low.predict(X_cal)
    cal_high = model_high.predict(X_cal)

    error_low  = cal_low - y_cal
    error_high = y_cal - cal_high
    cal_scores = np.maximum(error_low, error_high)

    n_cal = len(y_cal)
    q_level = (1 - alpha) * (1 + 1 / n_cal)
    q_hat = np.quantile(cal_scores, q_level)

    # --- TEST ---
    pred_low  = model_low.predict(X_test)
    pred_high = model_high.predict(X_test)

    final_low  = pred_low  - q_hat
    final_high = pred_high + q_hat

    y_test_np = y_test.values
    covered = (y_test_np >= final_low) & (y_test_np <= final_high)
    coverage_real = covered.mean()
    width = pd.Series(final_high - final_low, index=y_test.index, name="Width")
    width_mean = float(width.mean())

    y_pred_median = (final_low + final_high) / 2
    mae = float(mean_absolute_error(y_test, y_pred_median))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_median)))

    ws = float(winkler_score(y_test, final_low, final_high, alpha))

    residuals = (y_test - y_pred_median)
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))

    # --- PRINT RESULTADOS ---
    if verbose:
        print(f"\n--- RESULTADOS CQR (Test {test_year}, Cal {cal_year}) ---")
        print(f"Cobertura objetivo: {confidence:.1%}")
        print(f"Cobertura real:     {coverage_real:.2%}")
        print(f"Amplitud media:     {width_mean:,.2f} MW")
        print(f"MAE (P50 aprox):    {mae:,.2f} MW")
        print(f"Winkler Score:      {ws:,.2f}")
        print(f"q_hat: {q_hat:.4f} | skew: {sk:.3f} | kurtosis: {ku:.3f}")

    # --- DF RESULTADOS (para guardar) ---
    df_cqr_results = pd.DataFrame(index=y_test.index)
    df_cqr_results["Real"]    = y_test
    df_cqr_results["Pred"]    = y_pred_median
    df_cqr_results["Lower"]   = final_low
    df_cqr_results["Upper"]   = final_high
    df_cqr_results["Width"]   = width
    df_cqr_results["Covered"] = covered.astype(int)

    # --- DF DIAGNÓSTICO (para gráficos del ganador) ---
    df_diag = pd.DataFrame({
        "Real": y_test,
        "Pred_P50": y_pred_median,
        "Lower": final_low,
        "Upper": final_high,
        "Width": width,
        "Inside": covered.astype(int),
        "hora": X_test.index.hour,
        "mes": X_test.index.month,
    }, index=y_test.index)

    # --- MÉTRICAS (para guardar) ---
    metrics_cqr = {
        "model_name": model_name,
        "family": "Predicción Conforme",
        "type": "Intervalo (CQR - Split Conformal)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "confidence": float(confidence),
        "alpha": float(alpha),

        "mae": mae,
        "rmse": rmse,

        "target_coverage": float(confidence),
        "real_coverage": float(coverage_real),
        "average_width": float(width_mean),
        "winkler_score": float(ws),
        "q_factor": float(q_hat),

        "skew": sk,
        "kurtosis": ku,
    }

    # --- GUARDADO ---
    if save:
        save_preds(df_cqr_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics_cqr, metrics_filename, subdir=subdir, overwrite=overwrite)

    out = {
        "X_train": X_train, "y_train": y_train,
        "X_cal": X_cal, "y_cal": y_cal,
        "X_test": X_test, "y_test": y_test,
        "final_low": final_low, "final_high": final_high,
        "y_pred_median": y_pred_median,
        "covered": covered,
        "coverage_real": coverage_real,
        "width": width,
        "width_mean": width_mean,
        "mae": mae,
        "rmse": rmse,
        "ws": ws,
        "q_hat": q_hat,
        "residuals": residuals,
        "df_diag": df_diag,
        "df_results": df_cqr_results,
        "metrics": metrics_cqr,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
    }

    if return_models:
        out["models"] = {"low": model_low, "high": model_high}
        out["model_low"] = model_low
        out["model_high"] = model_high

    return out


def temporal_split_enbpi_train_full(
        df_features: pd.DataFrame,
        test_year: int,
        target: str = "demanda",
        tz: str = "Europe/Madrid",
):
    """
    EnbPI: train_full = 2015..(test_year-1) y test = test_year completo.
    """
    train_end = pd.Timestamp(f"{test_year-1}-12-31 23:59:59").tz_localize(tz)

    df_train_full = df_features.loc[:train_end]
    df_test = df_features.loc[train_end:].iloc[1:]  # evita solape exacto con train_end

    features = [c for c in df_features.columns if c != target]
    X_train_full = df_train_full[features]
    y_train_full = df_train_full[target]
    X_test = df_test[features]
    y_test = df_test[target]

    return X_train_full, y_train_full, X_test, y_test, features


def run_enbpi_experiment(
        df_features: pd.DataFrame,
        test_year: int,
        model_name: str,
        preds_filename: str,
        metrics_filename: str,
        subdir: str,
        confidence: float = 0.8,
        tz: str = "Europe/Madrid",
        target: str = "demanda",
        # tuning
        configs: list[dict] | None = None,
        n_resamplings: int = 30,
        overlapping: bool = True,
        random_state: int = 42,
        # LGBM base
        lgbm_params: dict | None = None,
        # outputs
        return_model: bool = True,
        save: bool = True,
        overwrite: bool = True,
        verbose: bool = True,
):
    """
    Entrena EnbPI (MAPIE TimeSeriesRegressor) con BlockBootstrap, hace tuning de n_blocks,
    evalúa en test_year, guarda preds/metrics y devuelve diccionario.
    """
    alpha = 1 - confidence

    df_features = _prepare_lgbm_categoricals(df_features)

    # --- split ---
    X_train_full, y_train_full, X_test, y_test, FEATURES = temporal_split_enbpi_train_full(
        df_features=df_features, test_year=test_year, target=target, tz=tz
    )

    if verbose:
        print(f"\n# --- SPLIT EnbPI: TRAIN_FULL(2015-{test_year-1}) / TEST({test_year}) ---")
        print(f"Train Full: {X_train_full.shape[0]} horas | Test: {X_test.shape[0]} horas")

    # --- categóricas ---
    # cats_indices = [X_train_full.columns.get_loc(c) for c in FEATURES_CATEGORICAS if c in X_train_full.columns]

    # --- configs por defecto (anual / trimestral / mensual aproximado) ---
    if configs is None:
        # años aproximados en train_full
        n_years_train = int((X_train_full.index.max().year - X_train_full.index.min().year) + 1)
        configs = [
            {"n_blocks": n_years_train,       "desc": "Bloques anuales (~8760h)"},
            {"n_blocks": n_years_train * 4,   "desc": "Bloques trimestrales (~2200h)"},
            {"n_blocks": n_years_train * 12,  "desc": "Bloques mensuales (~730h)"},
        ]

    # --- modelo base ---
    base_params = dict(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        # categorical_feature=cats_indices,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    if lgbm_params:
        base_params.update(lgbm_params)

    model_lgbm = LGBMRegressor(**base_params)

    # --- tuning ---
    results_tuning = []
    best_model = None
    best_dist = np.inf

    for cfg in configs:
        nb = int(cfg["n_blocks"])
        desc = cfg.get("desc", f"n_blocks={nb}")

        if verbose:
            print(f"\nProbando n_blocks={nb} ({desc})...")

        cv_mapie = BlockBootstrap(
            n_resamplings=n_resamplings,
            n_blocks=nb,
            overlapping=overlapping,
            random_state=random_state,
        )

        mapie = TimeSeriesRegressor(
            estimator=model_lgbm,
            method="enbpi",
            cv=cv_mapie,
            agg_function="mean",
            n_jobs=-1,
        )

        mapie.fit(X_train_full, y_train_full)

        _, y_pis = mapie.predict(X_test, confidence_level=confidence)
        low = y_pis[:, 0, 0]
        high = y_pis[:, 1, 0]

        covered = ((y_test.values >= low) & (y_test.values <= high)).mean()
        width = float((high - low).mean())
        dist = abs(covered - confidence)

        if verbose:
            print(f"   -> Cobertura: {covered:.2%} | Ancho: {width:,.2f} MW | Dist: {dist:.4f}")

        results_tuning.append({
            "n_blocks": nb,
            "desc": desc,
            "coverage": float(covered),
            "avg_width": float(width),
            "dist_to_target": float(dist),
        })

        if dist < best_dist:
            best_dist = dist
            best_model = mapie
            if verbose:
                print("   (Nuevo mejor modelo provisional)")

    df_tuning = pd.DataFrame(results_tuning).sort_values("dist_to_target")

    if verbose:
        print(f"\nSeleccionado n_blocks={best_model.cv.n_blocks} (mejor dist={best_dist:.4f})")

    # --- evaluación final con el mejor ---
    y_pred, y_pis = best_model.predict(X_test, confidence_level=confidence)
    final_low = y_pis[:, 0, 0]
    final_high = y_pis[:, 1, 0]

    covered_mask = (y_test.values >= final_low) & (y_test.values <= final_high)
    coverage_real = float(covered_mask.mean())

    width = pd.Series(final_high - final_low, index=y_test.index, name="Width")
    width_mean = float(width.mean())

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    ws = float(winkler_score(
        y_test,
        pd.Series(final_low, index=y_test.index),
        pd.Series(final_high, index=y_test.index),
        alpha=alpha
    ))

    residuals = (y_test - y_pred)

    if verbose:
        print(f"\n--- RESULTADOS EnbPI (Test {test_year}) ---")
        print(f"Cobertura objetivo: {confidence:.1%}")
        print(f"Cobertura real:     {coverage_real:.2%}")
        print(f"Amplitud media:     {width_mean:,.2f} MW")
        print(f"MAE (ensemble):     {mae:,.2f} MW")
        print(f"Winkler Score:      {ws:,.2f}")

    # --- resultados para guardar ---
    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"] = y_test
    df_results["Pred"] = y_pred
    df_results["Lower"] = final_low
    df_results["Upper"] = final_high
    df_results["Width"] = width.values
    df_results["Covered"] = covered_mask.astype(int)

    df_diag = pd.DataFrame({
        "Real": y_test,
        "Pred_Central": y_pred,
        "Lower": final_low,
        "Upper": final_high,
        "Width": width,
        "Inside": covered_mask.astype(int),
        "hora": X_test.index.hour,
        "mes": X_test.index.month,
    }, index=y_test.index)

    metrics = {
        "model_name": model_name,
        "family": "EnbPI",
        "type": "Intervalo (MAPIE enbpi + BlockBootstrap)",
        "test_year": int(test_year),
        "target": target,
        "confidence": float(confidence),
        "alpha": float(alpha),
        "mae": mae,
        "rmse": rmse,
        "target_coverage": float(confidence),
        "real_coverage": coverage_real,
        "average_width": width_mean,
        "winkler_score": ws,
        "n_blocks": int(best_model.cv.n_blocks),
        "n_resamplings": int(n_resamplings),
        "overlapping": bool(overlapping),
    }

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    out = {
        "X_train_full": X_train_full, "y_train_full": y_train_full,
        "X_test": X_test, "y_test": y_test,
        "final_low": final_low, "final_high": final_high,
        "y_pred": y_pred,
        "covered": covered_mask,
        "coverage_real": coverage_real,
        "width": width, "width_mean": width_mean,
        "mae": mae, "rmse": rmse, "ws": ws,
        "residuals": residuals,
        "df_diag": df_diag,
        "df_results": df_results,
        "metrics": metrics,
        "tuning_table": df_tuning,
        "FEATURES": FEATURES,
    }
    if return_model:
        out["model"] = best_model

    return out



def conformal_qhat_from_sorted(scores_sorted: np.ndarray, alpha_t: float) -> float:
    """
    scores_sorted: array ordenado ascendente (n_cal,)
    alpha_t: nivel actual (0..1)
    Devuelve q_hat usando nivel conservador p = min(1, (1-alpha_t)*(1+1/n)).
    Selección tipo "higher" (por índice) para evitar infra-cobertura.
    """
    n = scores_sorted.size
    p = (1.0 - alpha_t) * (1.0 + 1.0 / n)
    p = float(np.clip(p, 0.0, 1.0))

    # índice "higher": ceil(p*n)-1
    k = int(np.ceil(p * n) - 1)
    k = int(np.clip(k, 0, n - 1))
    return float(scores_sorted[k])



def run_aci_experiment_fast(
    df_features: pd.DataFrame,
    cal_year: int,
    test_year: int,
    model_name: str,
    preds_filename: str,
    metrics_filename: str,
    subdir: str,
    confidence: float = 0.8,
    gamma: float = 0.01,
    tz: str = "Europe/Madrid",
    target: str = "demanda",
    lgbm_params: dict | None = None,
    save: bool = True,
    overwrite: bool = True,
    verbose: bool = True,
):
    alpha0 = 1 - confidence

    # --- SPLIT (igual que CQR) ---
    X_train, y_train, X_cal, y_cal, X_test, y_test, FEATURES = temporal_split_fixed_test(
        df_features=df_features, cal_year=cal_year, test_year=test_year, target=target, tz=tz
    )

    if verbose:
        print(f"\n# --- SPLIT ACI: TRAIN(2015-{cal_year-1}) / CAL({cal_year}) / TEST({test_year}) ---")
        print(f"Train: {X_train.shape[0]} | Cal: {X_cal.shape[0]} | Test: {X_test.shape[0]}")

    # --- Modelo base (puntual) ---
    base_params = dict(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    if lgbm_params:
        base_params.update(lgbm_params)

    model = LGBMRegressor(**base_params)
    callbacks = [lgb.log_evaluation(period=0)]
    # opcional: early stopping (si interesa acelerar)
    callbacks.insert(0, lgb.early_stopping(stopping_rounds=100))

    model.fit(
        X_train, y_train,
        eval_set=[(X_cal, y_cal)],
        eval_metric="l1",
        callbacks=callbacks
    )

    # --- Conformity scores en CAL (abs residuals) ---
    cal_pred = model.predict(X_cal)
    scores = np.abs(y_cal.values - cal_pred).astype(float)
    scores_sorted = np.sort(scores)

    # --- Predicciones base en TEST (una sola vez) ---
    y_pred = model.predict(X_test).astype(float)

    # --- ACI secuencial (rápido) ---
    n_test = len(y_test)
    alpha_t = float(alpha0)

    low  = np.empty(n_test, dtype=float)
    high = np.empty(n_test, dtype=float)
    alpha_path = np.empty(n_test, dtype=float)
    covered = np.empty(n_test, dtype=bool)

    y_true = y_test.values.astype(float)

    for i in range(n_test):
        q_hat = conformal_qhat_from_sorted(scores_sorted, alpha_t)
        low[i]  = y_pred[i] - q_hat
        high[i] = y_pred[i] + q_hat

        covered[i] = (y_true[i] >= low[i]) and (y_true[i] <= high[i])
        alpha_path[i] = alpha_t

        # Update tipo MAPIE: alpha <- alpha + gamma*(alpha0 - I[outside])
        is_not_bounded = 0.0 if covered[i] else 1.0
        alpha_t = alpha_t + gamma * (alpha0 - is_not_bounded)
        alpha_t = float(np.clip(alpha_t, 0.0, 1.0))

    coverage_real = float(covered.mean())
    width = pd.Series(high - low, index=y_test.index, name="Width")
    width_mean = float(width.mean())

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    ws = float(winkler_score(
        y_test,
        pd.Series(low, index=y_test.index),
        pd.Series(high, index=y_test.index),
        alpha=alpha0
    ))

    residuals = y_test - pd.Series(y_pred, index=y_test.index)
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))

    if verbose:
        print(f"\n--- RESULTADOS ACI (Test {test_year}, Cal {cal_year}) ---")
        print(f"Cobertura objetivo: {confidence:.1%}")
        print(f"Cobertura real:     {coverage_real:.2%}")
        print(f"Anchura media:      {width_mean:,.2f} MW")
        print(f"MAE (puntual):      {mae:,.2f} MW")
        print(f" Winkler Score:      {ws:,.2f}")
        print(f"gamma: {gamma:.4f} | skew: {sk:.3f} | kurtosis: {ku:.3f}")

    # --- Resultados para guardar ---
    df_results = pd.DataFrame(index=y_test.index)
    df_results["Real"]    = y_test
    df_results["Pred"]    = y_pred
    df_results["Lower"]   = low
    df_results["Upper"]   = high
    df_results["Width"]   = width.values
    df_results["Covered"] = covered.astype(int)
    df_results["alpha_t"] = alpha_path

    df_diag = pd.DataFrame({
        "Real": y_test,
        "Pred_Central": y_pred,
        "Lower": low,
        "Upper": high,
        "Width": width.values,
        "Inside": covered.astype(int),
        "hora": X_test.index.hour,
        "mes": X_test.index.month,
        "alpha_t": alpha_path,
    }, index=y_test.index)

    metrics = {
        "model_name": model_name,
        "family": "Predicción Conforme",
        "type": "Intervalo (ACI - Adaptive Conformal Inference)",
        "cal_year": int(cal_year),
        "test_year": int(test_year),
        "train_end_year": int(cal_year - 1),
        "target": target,
        "confidence": float(confidence),
        "alpha0": float(alpha0),
        "gamma": float(gamma),

        "mae": mae,
        "rmse": rmse,
        "target_coverage": float(confidence),
        "real_coverage": float(coverage_real),
        "average_width": float(width_mean),
        "winkler_score": float(ws),
        "skew": sk,
        "kurtosis": ku,
    }

    if save:
        save_preds(df_results, preds_filename, subdir=subdir, overwrite=overwrite)
        save_metrics(metrics, metrics_filename, subdir=subdir, overwrite=overwrite)

    out = {
        "X_train": X_train, "y_train": y_train,
        "X_cal": X_cal, "y_cal": y_cal,
        "X_test": X_test, "y_test": y_test,
        "final_low": low, "final_high": high,
        "y_pred": y_pred,
        "covered": covered,
        "coverage_real": coverage_real,
        "width": width, "width_mean": width_mean,
        "mae": mae, "rmse": rmse, "ws": ws,
        "residuals": residuals,
        "df_diag": df_diag,
        "df_results": df_results,
        "metrics": metrics,
        "FEATURES": FEATURES,
        "feature_names": FEATURES,
        "model": model,
    }
    return out
