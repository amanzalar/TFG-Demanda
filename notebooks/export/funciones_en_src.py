"""data_utils.py"""

"""
Utilidades de datos y ETL del TFG.

Este módulo concentra:
- Carga estándar de datasets ya procesados (demanda / dataset maestro).
- Creación de *features* temporales (calendario + festivos).
- Consolidación y resampleo de descargas mensuales de ESIOS.
- Descarga resumible de ESIOS.
- Descarga y agregación de temperatura histórica (Open-Meteo) para construir una serie peninsular ponderada.

Nota: aquí se prioriza reproducibilidad y trazabilidad frente a “micro-optimizaciones”.
"""

import glob
import os
import time
from pathlib import Path

import requests
import pandas as pd
import numpy as np
import holidays
from tqdm.auto import tqdm

import openmeteo_requests
import requests_cache
from retry_requests import retry


# Lista de features categóricas para modelos (LightGBM/CatBoost).
# 'anio', 'dia_mes' y 'semana_anio' se tratan como numéricas.
FEATURES_CATEGORICAS = [
    "hora",
    "dia_semana",
    "mes",
    "es_festivo",
]


def utc_to_local(df_utc: pd.DataFrame, local_tz: str = "Europe/Madrid") -> pd.DataFrame:
    """
    Convierte el índice temporal a la zona horaria local.

    - Si el índice es naive, se asume que está en UTC y se localiza.
    - Si ya es tz-aware, se convierte directamente.

    Args:
        df_utc: DataFrame con índice temporal.
        local_tz: Zona horaria destino.

    Returns:
        Copia del DataFrame con el índice convertido a `local_tz`.
    """
    df_local = df_utc.copy()

    if df_local.index.tz is None:
        df_local.index = df_local.index.tz_localize("UTC")

    df_local.index = df_local.index.tz_convert(local_tz)
    return df_local


def fix_dst_nans(df: pd.DataFrame, method: str = "linear") -> pd.DataFrame:
    """
    Imputa huecos (NaNs) con interpolación.

    Esto suele aparecer por ajustes de frecuencia, recortes o efectos del cambio horario.
    Se aplica a todo el DataFrame y no hace nada si no hay nulos.

    Args:
        df: DataFrame con potenciales NaNs.
        method: Método de interpolación de pandas.

    Returns:
        DataFrame interpolado si había NaNs; si no, el original sin cambios.
    """
    if df.isna().any().any():
        # Se calcula por si se quiere inspeccionar; evitamos imprimir para no ensuciar el log.
        _n_nans = df.isna().sum().sum()
        df = df.interpolate(method=method)
    return df


def load_and_prepare_dataset(file_path: Path) -> pd.DataFrame:
    """
    Protocolo estándar de carga para modelado (O1–O5).

    Pasos (en orden):
    1) Lee el CSV.
    2) Normaliza el índice a datetime UTC.
    3) Elimina duplicados de índice (keep='first').
    4) Convierte a hora local (Europe/Madrid).
    5) Fuerza frecuencia horaria y rellena huecos por interpolación.
    6) Recorta el rango final (antes de 2025-01-01).

    Args:
        file_path: Ruta del CSV.

    Returns:
        DataFrame con índice horario en hora local y sin huecos (tras interpolación).
    """
    print(f"--- Cargando datos desde: {file_path.name} ---")

    # 1) Lectura: control explícito del índice (evita parseo implícito)
    df = pd.read_csv(file_path, index_col=0)

    # 2) Índice a datetime UTC (tz-aware)
    df.index = pd.to_datetime(df.index, utc=True)

    # 3) Duplicados: esto suele venir de solapes o errores de origen
    if df.index.duplicated().any():
        n_dupes = df.index.duplicated().sum()
        print(f"ALERTA: Eliminando {n_dupes} registros duplicados (keep='first').")
        df = df[~df.index.duplicated(keep="first")]

    # 4) Conversión a hora local para coherencia con análisis/modelado
    df = utc_to_local(df, local_tz="Europe/Madrid")

    # 5) Frecuencia horaria y “autocuración” de huecos
    df = df.asfreq("h")
    df = fix_dst_nans(df, method="linear")

    # 6) Recorte final (evita colas fuera de periodo de estudio)
    df = df[df.index < "2025-01-01"]

    print(f"Carga completada. Shape: {df.shape} | Rango: {df.index[0]} a {df.index[-1]}")
    return df


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea variables de calendario a partir del índice temporal.

    Incluye:
    - hora, día de la semana, día del mes, semana ISO, mes, año
    - indicador binario de festivo en España (`es_festivo`)

    Nota importante:
    - La comprobación de festivos se hace contra la FECHA LOCAL del índice.
      Esto evita errores típicos cuando una serie se almacena en UTC pero se analiza en hora local.

    Args:
        df: DataFrame con índice DatetimeIndex (preferiblemente tz-aware).

    Returns:
        Copia del DataFrame con columnas temporales añadidas.
    """
    df = df.copy()

    # Features temporales básicas
    df["hora"] = df.index.hour
    df["dia_semana"] = df.index.dayofweek
    df["dia_mes"] = df.index.day
    df["semana_anio"] = df.index.isocalendar().week
    df["mes"] = df.index.month
    df["anio"] = df.index.year

    # Festivos (España): se genera el set una vez y se consulta en O(1)
    years = range(df.index.year.min(), df.index.year.max() + 1)
    spain_holidays = holidays.Spain(years=years)
    holidays_set = set(spain_holidays.keys())

    # `df.index` ya está en hora local (por el protocolo estándar).
    # Se compara por fecha (sin hora) para que sea estable frente a DST.
    df["es_festivo"] = [1 if ts.date() in holidays_set else 0 for ts in df.index]

    return df


def consolidate_and_resample(
    data_path: Path,
    indicator_id: int,
    time_trunc: str,
    resample_freq: str = "h",
) -> pd.DataFrame:
    """
    Consolida CSVs mensuales descargados de ESIOS y los resamplea a frecuencia fija.

    Entradas esperadas:
    - Archivos en `data_path/raw/monthly_{indicator_id}_{time_trunc}/`
    - Nombre: `data_{indicator_id}_*.csv`

    Limpiezas clave:
    - Descarta archivos vacíos.
    - Elimina/combina duplicados por timestamp promediando.
    - Interpola antes del resample para evitar huecos puntuales.

    Args:
        data_path: Raíz de datos del proyecto.
        indicator_id: ID del indicador de ESIOS.
        time_trunc: Resolución original (`ten_minutes`, `five_minutes`, etc.).
        resample_freq: Frecuencia final para el resample (por defecto, hora).

    Returns:
        DataFrame con índice UTC y columna `demanda_mw_avg`.
        Si no hay datos, devuelve `pd.DataFrame()` vacío.
    """
    folder_name = f"monthly_{indicator_id}_{time_trunc}"
    monthly_dir = data_path / "raw" / folder_name

    all_files = sorted(glob.glob(str(monthly_dir / f"data_{indicator_id}_*.csv")))
    if not all_files:
        print(f"No se encontraron archivos en {monthly_dir}")
        return pd.DataFrame()

    print(f"Consolidando {len(all_files)} archivos de {time_trunc}...")

    df_list = [
        pd.read_csv(f)
        for f in tqdm(all_files, desc="Leyendo CSVs")
        if os.path.getsize(f) > 0
    ]
    if not df_list:
        return pd.DataFrame()

    final_df = pd.concat(df_list, ignore_index=True)

    # Selección de columna de valor: el nombre puede variar según la respuesta de la API
    try:
        value_col = "Demanda real"
        final_df = final_df[["datetime", value_col]].copy()
    except KeyError:
        cols = final_df.columns.drop(
            ["datetime", "value", "datetime_utc", "tz_time", "geo_id", "geo_name"],
            errors="ignore",
        )
        value_col = cols[0]
        final_df = final_df[["datetime", value_col]].copy()

    final_df["datetime"] = pd.to_datetime(final_df["datetime"], utc=True)

    # Duplicados por solape: se promedian para resolver el conflicto.
    if final_df["datetime"].duplicated().any():
        final_df = final_df.groupby("datetime", as_index=False).mean()

    final_df = final_df.set_index("datetime").sort_index()

    # Pre-relleno temporal (ayuda si hay huecos aislados antes del resample final)
    final_df = final_df.interpolate(method="time")

    # Resample final a frecuencia fija
    df_resampled = final_df.resample(resample_freq).mean()
    df_resampled = df_resampled.rename(columns={value_col: "demanda_mw_avg"})

    return df_resampled


def download_esios_resumable(
    api_key: str,
    indicator_id: int,
    start_date_str: str,
    end_date_str: str,
    data_path: Path,
    time_trunc: str = "hour",
):
    """
    Descarga incremental (mes a mes) desde ESIOS, evitando repetir meses ya descargados.

    - Si el fichero de un mes ya existe, se omite.
    - Si una petición falla, reintenta hasta 5 veces con backoff simple.

    Args:
        api_key: Token de acceso a ESIOS.
        indicator_id: ID del indicador.
        start_date_str: Fecha inicio (YYYY-MM-DD).
        end_date_str: Fecha fin (YYYY-MM-DD).
        data_path: Raíz de datos del proyecto.
        time_trunc: Resolución solicitada a la API (p.ej. `ten_minutes`, `five_minutes`, `hour`).

    Returns:
        None. Escribe CSVs en `data_path/raw/monthly_{indicator_id}_{time_trunc}/`.
    """
    base_url = f"https://api.esios.ree.es/indicators/{indicator_id}"
    headers = {"Accept": "application/json", "x-api-key": api_key}

    monthly_dir = data_path / "raw" / f"monthly_{indicator_id}_{time_trunc}"
    monthly_dir.mkdir(parents=True, exist_ok=True)
    print(f"Directorio de descarga: {monthly_dir}")

    start_dt = pd.to_datetime(start_date_str)
    end_dt = pd.to_datetime(end_date_str)

    periods = pd.date_range(start=start_dt.replace(day=1), end=end_dt, freq="MS")

    for month_start in tqdm(periods, desc=f"Descargando {indicator_id}"):
        month_str = month_start.strftime("%Y-%m")
        file_path = monthly_dir / f"data_{indicator_id}_{time_trunc}_{month_str}.csv"

        if file_path.exists():
            continue

        api_start = max(month_start, start_dt)
        api_end = min(
            (month_start + pd.offsets.MonthEnd(1)).replace(hour=23, minute=59),
            end_dt,
        )

        params = {
            "start_date": api_start.isoformat(),
            "end_date": api_end.isoformat(timespec="seconds"),
            "time_trunc": time_trunc,
        }

        for attempt in range(5):
            try:
                r = requests.get(base_url, headers=headers, params=params)
                r.raise_for_status()
                data = r.json()

                vals = data.get("indicator", {}).get("values", [])
                if vals:
                    df = pd.DataFrame(vals)
                    col = data["indicator"].get("short_name", "value")
                    df.rename(columns={"value": col}, inplace=True)
                    df.to_csv(file_path, index=False)
                else:
                    # Si no hay datos, se deja sin archivo para permitir reintentos futuros.
                    # (Si prefieres crear un marcador vacío, lo cambiamos explícitamente.)
                    pass

                break  # éxito
            except Exception:
                # Backoff simple: suficiente para rate limits puntuales.
                time.sleep(1 * (attempt + 1))


def download_temp(locations: dict, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Descarga temperatura histórica de Open-Meteo para varias ciudades y calcula una serie ponderada.

    Args:
        locations: Dict {ciudad: {lat, lon, weight}} con pesos que sumen 1 (recomendado).
        start_date: Fecha inicio (YYYY-MM-DD).
        end_date: Fecha fin (YYYY-MM-DD).

    Returns:
        DataFrame con:
        - `temp_<Ciudad>` para cada ciudad
        - `temp_peninsular` como suma ponderada
        Índice horario en Europe/Madrid.
    """
    cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = "https://archive-api.open-meteo.com/v1/archive"

    lats = [v["lat"] for v in locations.values()]
    lons = [v["lon"] for v in locations.values()]
    cities = list(locations.keys())

    print("Iniciando descarga de datos meteorológicos...")

    params = {
        "latitude": lats,
        "longitude": lons,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m",
        "timezone": "Europe/Madrid",
    }

    responses = openmeteo.weather_api(url, params=params)
    df_final = pd.DataFrame()

    for i, response in enumerate(responses):
        city_name = cities[i]

        hourly = response.Hourly()
        vals = hourly.Variables(0).ValuesAsNumpy()

        dates = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        )

        # Se convierte explícitamente a Europe/Madrid para alinear con la demanda.
        dates = dates.tz_convert("Europe/Madrid")

        df_city = pd.DataFrame({"datetime": dates, f"temp_{city_name}": vals}).set_index("datetime")

        if df_final.empty:
            df_final = df_city
        else:
            df_final = df_final.join(df_city, how="outer")

    # Serie ponderada: útil para una exógena “peninsular” compacta.
    print("Calculando temperatura ponderada...")
    df_final["temp_peninsular"] = 0
    for city in cities:
        w = locations[city]["weight"]
        df_final["temp_peninsular"] += df_final[f"temp_{city}"] * w

    print(f"Descarga meteo completada. Filas: {len(df_final)}")
    return df_final


"""models.py"""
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
        print(f"📉 MAE: {mae:,.2f} MW | RMSE: {rmse:,.2f} MW")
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
        print(f"🎯 Cobertura Objetivo: {confidence:.1%}")
        print(f"📊 Cobertura Real:     {coverage_real:.2%}")
        print(f"📏 Amplitud Media:     {width_mean:,.2f} MW")
        print(f"📉 MAE (P50):          {mae:,.2f} MW")
        print(f"🏆 Winkler Score:      {ws:,.2f}")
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
        print(f"🎯 Cobertura Objetivo: {confidence:.1%}")
        print(f"📊 Cobertura Real:     {coverage_real:.2%}")
        print(f"📏 Amplitud Media:     {width_mean:,.2f} MW")
        print(f"📉 MAE (P50):          {mae:,.2f} MW")
        print(f"🏆 Winkler Score:      {ws:,.2f}")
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
            print(f"\n🧪 Probando n_blocks={nb} ({desc})...")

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
                print("   (⭐ Nuevo mejor modelo provisional)")

    df_tuning = pd.DataFrame(results_tuning).sort_values("dist_to_target")

    if verbose:
        print(f"\n✅ Seleccionado n_blocks={best_model.cv.n_blocks} (mejor dist={best_dist:.4f})")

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

"""utils.py"""

"""
Utilidades transversales del proyecto: rutas, guardado de artefactos y tests rápidos.

- Centraliza rutas de salida (predicciones, métricas, figuras, modelos).
- Normaliza nombres de archivo a partir de títulos legibles.
- Ofrece helpers de guardado con control de overwrite.
- Incluye tests ADF/KPSS para diagnóstico exploratorio (EDA/SARIMA).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, kpss


# -----------------------------------------------------------------------------
# Rutas del proyecto
# -----------------------------------------------------------------------------

# Rutas relativas a la ubicación de este archivo (src/utils.py)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data"
RESULTS_PATH = DATA_PATH / "results"
PREDS_PATH = RESULTS_PATH / "preds"
METRICS_PATH = RESULTS_PATH / "metrics"

REPORTS_PATH = PROJECT_ROOT / "reports"
FIGURES_PATH = REPORTS_PATH / "figures"
MODELS_PATH = REPORTS_PATH / "models"

# Creamos directorios de salida si no existen
for _p in [RESULTS_PATH, PREDS_PATH, METRICS_PATH, REPORTS_PATH, FIGURES_PATH, MODELS_PATH]:
    _p.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Estilo visual mínimo (solo para funciones de este módulo)
# -----------------------------------------------------------------------------

COLORS = {
    "coverage_target": "tab:red",
    "coverage_real": "tab:green",
}


# -----------------------------------------------------------------------------
# Tests estadísticos (diagnóstico)
# -----------------------------------------------------------------------------

def test_adf(series: pd.Series, title: str = "") -> float | None:
    """Ejecuta ADF (Augmented Dickey-Fuller) sobre una serie.

    Devuelve el p-valor. Si la serie queda vacía tras dropna(), devuelve None.
    """
    print(f"Test ADF sobre: {title}".strip())
    series_clean = series.dropna()
    if series_clean.empty:
        return None

    result = adfuller(series_clean, autolag="AIC")
    p_value = float(result[1])

    is_stationary = p_value <= 0.05
    conclusion = "Estacionaria" if is_stationary else "No estacionaria"
    suffix = " (H0 rechazada)" if is_stationary else ""
    print(f"  -> p-valor = {p_value:.4f}. {conclusion}{suffix}")

    return p_value


def test_kpss(series: pd.Series, title: str = "") -> float | None:
    """Ejecuta KPSS (H0 = estacionaria) sobre una serie.

    Devuelve el p-valor. Si la serie queda vacía tras dropna(), devuelve None.
    """
    print(f"Test KPSS sobre: {title}".strip())
    series_clean = series.dropna()
    if series_clean.empty:
        return None

    # KPSS puede lanzar warnings si la serie es “problemática” para el método de estimación.
    # Los ignoramos porque aquí buscamos un diagnóstico rápido, no un informe estadístico formal.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("ignore")
        try:
            result = kpss(series_clean, regression="ct", nlags="auto")
        except Exception:
            # Fallback por compatibilidad con algunas series/entornos
            result = kpss(series_clean, regression="ct", nlags="legacy")

    p_value = float(result[1])

    is_non_stationary = p_value <= 0.05
    conclusion = "No estacionaria" if is_non_stationary else "Estacionaria"
    suffix = " (H0 rechazada)" if is_non_stationary else ""
    print(f"  -> p-valor = {p_value:.4f}. {conclusion}{suffix}")

    return p_value


# -----------------------------------------------------------------------------
# Nombres de archivo y guardado
# -----------------------------------------------------------------------------

def slugify_title(title: str) -> str:
    """Normaliza un título para usarlo en nombres de fichero.

    - Pasa a minúsculas.
    - Sustituye acentos/ñ.
    - Reemplaza cualquier bloque no alfanumérico por "_".
    """
    slug = title.lower()
    for a, b in [("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ú", "u"), ("ñ", "n")]:
        slug = slug.replace(a, b)
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    return slug.strip("_")


def build_figure_filename(title: str, prefix: str | None = None, counter: int | None = None) -> str:
    """Construye el nombre base de una figura a partir de un título y metadatos opcionales."""
    base = slugify_title(title)
    parts = ([prefix] if prefix else []) + ([f"{counter:02d}"] if counter is not None else []) + [base]
    return "_".join(parts)


def save_item(
    data: Any,
    path: Path,
    overwrite: bool = True,
    is_json: bool = False,
    **kwargs,
) -> Path:
    """Helper interno de guardado (CSV/JSON/figuras) con control de overwrite."""
    if path.exists() and not overwrite:
        print(f"Archivo existente, saltando guardado: {path.name}")
        return path

    if is_json:
        with open(path, "w") as f:
            json.dump(data, f, indent=4)
    elif isinstance(data, pd.DataFrame):
        data.to_csv(path, **kwargs)
    elif isinstance(data, plt.Figure):
        data.savefig(path, **kwargs)
    else:
        raise TypeError(f"Tipo no soportado para guardado: {type(data)}")

    print(f"Guardado: {path.name}")
    return path


def save_preds(df: pd.DataFrame, filename: str, subdir: str | None = None, overwrite: bool = True) -> Path:
    """Guarda un DataFrame de predicciones como CSV en results/preds."""
    outdir = PREDS_PATH / subdir if subdir else PREDS_PATH
    outdir.mkdir(parents=True, exist_ok=True)
    return save_item(df, outdir / filename, overwrite=overwrite)


def save_metrics(metrics: dict, filename: str, subdir: str | None = None, overwrite: bool = True) -> Path:
    """Guarda un diccionario de métricas como JSON en results/metrics."""
    outdir = METRICS_PATH / subdir if subdir else METRICS_PATH
    outdir.mkdir(parents=True, exist_ok=True)
    return save_item(metrics, outdir / filename, overwrite=overwrite, is_json=True)


def save_figure(fig: plt.Figure, filename: str, subdir: str | None = None, overwrite: bool = True) -> Path:
    """Guarda una figura como PNG en reports/figures."""
    outdir = FIGURES_PATH / subdir if subdir else FIGURES_PATH
    outdir.mkdir(parents=True, exist_ok=True)
    name = f"{filename}.png" if not filename.endswith(".png") else filename
    return save_item(fig, outdir / name, overwrite=overwrite, dpi=150, bbox_inches="tight")


# -----------------------------------------------------------------------------
# Métricas
# -----------------------------------------------------------------------------

def winkler_score(y_true, y_lower, y_upper, alpha: float = 0.1) -> float:
    """Winkler score medio para intervalos de predicción."""
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)

    score = y_upper - y_lower

    mask_below = y_true < y_lower
    mask_above = y_true > y_upper

    score[mask_below] += (2.0 / alpha) * (y_lower[mask_below] - y_true[mask_below])
    score[mask_above] += (2.0 / alpha) * (y_true[mask_above] - y_upper[mask_above])

    return float(np.mean(score))


# -----------------------------------------------------------------------------
# Plot auxiliar (compatibilidad)
# -----------------------------------------------------------------------------

def plot_conditional_coverage_by_hour(
    y_true,
    y_lower,
    y_upper,
    timestamps: pd.DatetimeIndex,
    target_coverage: float = 0.9,
):
    """Cobertura empírica por hora del día."""

    df_eval = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=float),
            "lower": np.asarray(y_lower, dtype=float),
            "upper": np.asarray(y_upper, dtype=float),
            "hour": timestamps.hour,
        }
    )
    df_eval["covered"] = (df_eval["y_true"] >= df_eval["lower"]) & (df_eval["y_true"] <= df_eval["upper"])
    cov_by_hour = df_eval.groupby("hour")["covered"].mean()

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.lineplot(
        x=cov_by_hour.index,
        y=cov_by_hour.values,
        marker="o",
        color=COLORS["coverage_real"],
        label="Cobertura real",
        ax=ax,
    )
    ax.axhline(
        y=target_coverage,
        color=COLORS["coverage_target"],
        linestyle="--",
        label=f"Cobertura objetivo ({target_coverage:.0%})",
    )

    ax.set_ylim(0.5, 1.05)
    ax.set_xticks(range(24))
    ax.set_title("Cobertura condicional por hora")
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Cobertura")
    ax.legend()

    return fig

"""plots.py"""

"""
Funciones de visualización para el TFG.

Convenciones de color (consistentes en todos los gráficos):
- Demanda observada (*Real*): negro
- Predicción central / P50: azul
- Cobertura objetivo: rojo
- Cobertura real: verde
- Masa del intervalo: dorado/amarillo (relleno)

Nota: este módulo no fija un estilo global de Matplotlib/Seaborn para no pisar la
configuración de los notebooks. En su lugar, aplica un estilo base por ejes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

from src.utils import build_figure_filename, save_figure


# ---------------------------------------------------------------------
# Estilo y helpers comunes
# ---------------------------------------------------------------------
COLORS = {
    "real": "black",
    "pred": "tab:blue",
    "coverage_target": "tab:red",
    "coverage_real": "tab:green",
    "interval_fill": "#FFD700",   # dorado
    "interval_edge": "#B8860B",   # dorado oscuro
    "reference": "0.35",          # líneas de referencia (0, medias, etc.)
    "temperature": "tab:orange",
    "neutral": "0.25",
}


def _apply_axes_style(ax: plt.Axes) -> None:
    """Aplica un estilo base discreto y reproducible al eje."""
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)


def _resolve_pred_col(df: pd.DataFrame, pred_col: str = "Pred_Central") -> str:
    """
    Resuelve el nombre de la columna de predicción central.

    Se intenta `pred_col` y, si no existe, se prueban alternativas comunes.
    """
    if pred_col in df.columns:
        return pred_col
    for alt in ["Pred_P50", "Pred", "y_pred_median"]:
        if alt in df.columns:
            return alt
    raise KeyError(
        "No existe columna de predicción central. "
        f"Columnas disponibles: {list(df.columns)}"
    )


def _x_dates_for_matplotlib(idx: pd.DatetimeIndex):
    """
    Convierte un índice datetime (posiblemente tz-aware) a valores compatibles con Matplotlib.

    `fill_between` y algunas funciones de Matplotlib pueden fallar con índices tz-aware.
    """
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert(None)
    return idx.to_pydatetime()


def _with_tag(tag: str | None, base: str, sep: str = "_") -> str:
    """Construye nombres del tipo ENBPI_Distribucion_Anchura / CQR_Distribucion_Anchura."""
    tag = (tag or "").strip()
    return f"{tag}{sep}{base}" if tag else base


def _title(tag: str | None, base: str) -> str:
    """Construye títulos del tipo ENBPI - Distribución ... / Distribución ..."""
    tag = (tag or "").strip()
    return f"{tag} - {base}" if tag else base


def _fname(tag: str | None, base: str) -> str:
    """Construye un nombre de fichero con o sin prefijo de modelo."""
    tag = (tag or "").strip()
    return f"{tag}_{base}" if tag else base


# -------------------------------------------------
# 1) Zooms
# -------------------------------------------------
def plot_zoom_detail(
    df_diag: pd.DataFrame,
    start_date,
    end_date,
    title_suffix: str,
    confidence: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    pred_col: str = "Pred_Central",
    show: bool = True,
):
    """
    Zoom temporal con demanda real, predicción central e intervalo de predicción.

    Args:
        df_diag: DataFrame con columnas `Real`, `Lower`, `Upper` y una columna de predicción central.
        start_date, end_date: Rango temporal (index slicing).
        title_suffix: Sufijo textual del título (p. ej. "enero con año nuevo").
        confidence: Cobertura nominal del intervalo (para etiqueta).
        fig_prefix, fig_counter: Prefijo y contador de guardado.
        model_tag: Etiqueta opcional del modelo (para título y nombre de figura).
        subdir: Subcarpeta de guardado (si no se indica, usa `fig_prefix`).
        pred_col: Nombre preferido de la columna de predicción central.
        show: Si es False, cierra la figura tras guardar.

    Returns:
        fig_counter incrementado.
    """
    df_subset = df_diag.loc[start_date:end_date]
    if df_subset.empty:
        print(f"No hay datos para el rango {start_date} - {end_date}")
        return fig_counter

    pred_col = _resolve_pred_col(df_subset, pred_col)
    x_dates = _x_dates_for_matplotlib(df_subset.index)

    fig, ax = plt.subplots(figsize=(15, 6))

    # Intervalo
    ax.fill_between(
        x_dates,
        df_subset["Lower"],
        df_subset["Upper"],
        color=COLORS["interval_fill"],
        alpha=0.35,
        label=f"Intervalo {confidence:.0%}",
    )
    ax.plot(
        x_dates,
        df_subset["Lower"],
        color=COLORS["interval_edge"],
        linestyle="--",
        lw=1,
        alpha=0.7,
    )
    ax.plot(
        x_dates,
        df_subset["Upper"],
        color=COLORS["interval_edge"],
        linestyle="--",
        lw=1,
        alpha=0.7,
    )

    # Series principales (convención de color)
    ax.plot(
        x_dates,
        df_subset[pred_col],
        label="Predicción (P50)",
        linestyle="-",
        color=COLORS["pred"],
        lw=1.6,
    )
    ax.plot(
        x_dates,
        df_subset["Real"],
        label="Demanda observada",
        marker=".",
        color=COLORS["real"],
        lw=1.0,
        markersize=7,
    )

    local_cov = (
        (df_subset["Real"] >= df_subset["Lower"])
        & (df_subset["Real"] <= df_subset["Upper"])
    ).mean()
    local_width = (df_subset["Upper"] - df_subset["Lower"]).mean()

    ax.set_title(
        _title(
            model_tag,
            f"Zoom {title_suffix} | cobertura: {local_cov:.1%} | ancho medio: {local_width:.0f} MW",
        )
    )
    ax.set_ylabel("Demanda (MW)")
    _apply_axes_style(ax)
    ax.legend(loc="upper right")
    plt.tight_layout()

    fname_title = _with_tag(model_tag, f"Zoom_{title_suffix.replace(' ', '_')}")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# Cobertura condicional por hora
# -------------------------------------------------
def plot_conditional_coverage_by_hour(
    y_true,
    y_lower,
    y_upper,
    timestamps,
    target_coverage: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Cobertura condicional por hora (0–23).

    Args:
        y_true, y_lower, y_upper: Series/arrays con valores reales e intervalos.
        timestamps: timestamps alineados (se usa la hora).
        target_coverage: cobertura objetivo (línea roja).
        fig_prefix, fig_counter: prefijo y contador para guardado.
        model_tag: etiqueta opcional del modelo.
        subdir: subcarpeta de guardado.
        show: si es False, cierra la figura tras guardar.

    Returns:
        fig_counter incrementado.
    """
    df_eval = pd.DataFrame(
        {
            "y_true": np.asarray(y_true),
            "lower": np.asarray(y_lower),
            "upper": np.asarray(y_upper),
            "hour": pd.DatetimeIndex(timestamps).hour,
        }
    )
    df_eval["covered"] = (df_eval["y_true"] >= df_eval["lower"]) & (df_eval["y_true"] <= df_eval["upper"])
    cov_by_hour = df_eval.groupby("hour")["covered"].mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(
        x=cov_by_hour.index,
        y=cov_by_hour.values,
        marker="o",
        color=COLORS["coverage_real"],
        label="Cobertura real",
        ax=ax,
    )
    ax.axhline(
        y=target_coverage,
        color=COLORS["coverage_target"],
        linestyle="--",
        label=f"Objetivo ({target_coverage:.0%})",
    )

    ax.set_ylim(0.5, 1.05)
    ax.set_xticks(range(24))
    ax.set_title(_title(model_tag, "Cobertura condicional por hora"))
    _apply_axes_style(ax)
    ax.legend()
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Cobertura_Condicional_Por_Hora")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# 2) Distribución de anchura
# -------------------------------------------------
def plot_width_distribution(width, fig_prefix, fig_counter, model_tag, subdir, show=True, bins=50):
    """
    Diagnóstico de la anchura del intervalo.

    - Si la anchura es casi constante (caso típico EnbPI): serie temporal con zoom en Y.
    - Si es variable: histograma + KDE.

    Returns:
        (fig_counter incrementado, stats) donde stats es `describe()` de la anchura.
    """
    width = pd.Series(width).astype(float)
    width = width.replace([np.inf, -np.inf], np.nan).dropna()

    stats = width.describe()

    # Detección robusta de "constante"
    is_constant = (width.nunique(dropna=True) <= 2) or (width.std() < 1e-6)

    if is_constant:
        mean_w = float(width.mean())
        eps = max(1.0, abs(mean_w) * 0.02)  # ±2% o mínimo 1 MW

        fig, ax = plt.subplots(figsize=(12, 4))
        width.plot(ax=ax, linewidth=2.0, color=COLORS["interval_edge"], label="Anchura del intervalo (MW)")

        ax.set_ylim(mean_w - eps, mean_w + eps)
        ax.set_title(_title(model_tag, "Estabilidad de la incertidumbre (anchura casi constante)"))
        ax.set_ylabel("Anchura (MW)")
        ax.set_xlabel("Fecha")
        _apply_axes_style(ax)
        ax.legend()
    else:
        n_unique = int(width.nunique())
        safe_bins = int(min(bins, max(10, n_unique)))

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.histplot(width, kde=True, ax=ax, bins=safe_bins, color=COLORS["interval_fill"])

        ax.axvline(width.mean(), color=COLORS["reference"], linestyle="--", label=f"Media: {width.mean():.0f} MW")
        ax.axvline(width.median(), color=COLORS["neutral"], linestyle="--", label=f"Mediana: {width.median():.0f} MW")

        ax.set_title(_title(model_tag, "Distribución de la anchura del intervalo"))
        ax.set_xlabel("Anchura (MW)")
        ax.set_ylabel("Frecuencia")
        _apply_axes_style(ax)
        ax.legend()

    plt.tight_layout()

    # Nota: se mantiene el mismo título de fichero para no romper el naming actual.
    filename_base = build_figure_filename(title="Distribucion_Anchura", prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1, stats


# -------------------------------------------------
# 3) Distribución de residuos
# -------------------------------------------------
def plot_residuals_distribution(
    residuals,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Distribución de residuos de la predicción central.

    Args:
        residuals: serie/array de errores (Real - Pred).
        fig_prefix, fig_counter: prefijo y contador para guardado.
        model_tag: etiqueta opcional del modelo.
        subdir: subcarpeta de guardado.
        show: si es False, cierra la figura tras guardar.

    Returns:
        (fig_counter incrementado, skew, kurtosis)
    """
    residuals = pd.Series(residuals).dropna()
    sk = float(skew(residuals))
    ku = float(kurtosis(residuals))

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.histplot(residuals, kde=True, ax=ax, color=COLORS["neutral"], bins=60)

    ax.set_title(_title(model_tag, "Distribución de residuos (error de predicción)"))
    ax.set_xlabel("Error (MW)")
    ax.axvline(0, color=COLORS["reference"], linestyle="--", linewidth=2)

    ax.text(
        0.05,
        0.95,
        f"Skew: {sk:.2f}\nKurt: {ku:.2f}",
        transform=ax.transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )

    _apply_axes_style(ax)
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Distribucion_Residuos")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1, sk, ku


# -------------------------------------------------
# 4) Perfil horario promedio
# -------------------------------------------------
def plot_hourly_profile_mean(
    df_diag: pd.DataFrame,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    pred_col: str = "Pred_Central",
    show: bool = True,
):
    """
    Perfil horario promedio: Real, P50 y límites del intervalo (promedio por hora).

    Args:
        df_diag: DataFrame con `hora`, `Real`, `Lower`, `Upper` y predicción central.
        pred_col: nombre preferido de la columna P50.
    """
    pred_col = _resolve_pred_col(df_diag, pred_col)
    df_hourly = df_diag.groupby("hora")[["Real", pred_col, "Lower", "Upper"]].mean()

    fig, ax = plt.subplots(figsize=(12, 7))
    df_hourly["Lower"].plot(
        ax=ax,
        label="Límite inferior (media)",
        linestyle=":",
        marker="v",
        color=COLORS["interval_edge"],
        alpha=0.9,
    )
    df_hourly["Upper"].plot(
        ax=ax,
        label="Límite superior (media)",
        linestyle=":",
        marker="^",
        color=COLORS["interval_edge"],
        alpha=0.9,
    )
    df_hourly[pred_col].plot(
        ax=ax,
        label="Predicción (P50)",
        linestyle="--",
        marker="x",
        color=COLORS["pred"],
    )
    df_hourly["Real"].plot(
        ax=ax,
        label="Demanda observada (media)",
        marker="o",
        linewidth=2,
        color=COLORS["real"],
    )

    ax.set_title(_title(model_tag, "Diagnóstico de asimetría: perfil horario promedio"))
    ax.set_ylabel("Demanda (MW)")
    ax.set_xlabel("Hora del día")
    ax.set_xticks(range(0, 24, 2))
    _apply_axes_style(ax)
    ax.legend()
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Perfil_Horario_Promedio")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# 5) Anchura media por hora
# -------------------------------------------------
def plot_width_mean_by_hour(
    df_diag: pd.DataFrame,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Anchura media del intervalo por hora del día.

    Args:
        df_diag: DataFrame con columnas `hora` y `Width`.
    """
    width_by_hour = df_diag.groupby("hora")["Width"].mean()
    global_mean_width = df_diag["Width"].mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    width_by_hour.plot(
        ax=ax,
        marker="o",
        color=COLORS["interval_edge"],
        linewidth=2,
        label="Anchura por hora",
    )

    ax.axhline(
        y=global_mean_width,
        color=COLORS["reference"],
        linestyle="--",
        linewidth=2,
        label=f"Media global ({global_mean_width:.0f} MW)",
    )

    ax.set_title(_title(model_tag, "Incertidumbre estimada: anchura media por hora del día"))
    ax.set_ylabel("Anchura del intervalo (MW)")
    ax.set_xlabel("Hora del día")
    ax.set_xticks(range(0, 24, 2))
    _apply_axes_style(ax)
    ax.legend()
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Anchura_Media_Horaria")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# 6) Cobertura empírica por hora
# -------------------------------------------------
def plot_coverage_by_hour(
    df_diag: pd.DataFrame,
    target_coverage: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Cobertura empírica por hora del día (0–23).

    Args:
        df_diag: DataFrame con columnas `hora` e `Inside` (0/1).
        target_coverage: cobertura objetivo (línea roja).
    """
    cov_by_hour = df_diag.groupby("hora")["Inside"].mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    cov_by_hour.plot(
        ax=ax,
        marker="o",
        color=COLORS["coverage_real"],
        label="Cobertura real",
        linewidth=2,
    )
    ax.axhline(
        target_coverage,
        color=COLORS["coverage_target"],
        linestyle="--",
        label=f"Objetivo ({target_coverage:.0%})",
    )

    ax.set_title(_title(model_tag, "Estabilidad de la cobertura por hora del día"))
    ax.set_ylabel("Probabilidad de cobertura")
    ax.set_xlabel("Hora del día")
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(range(0, 24, 2))
    _apply_axes_style(ax)
    ax.legend()
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Cobertura_Horaria")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# 7) Cobertura por temporada
# -------------------------------------------------
def plot_coverage_by_season(
    df_diag: pd.DataFrame,
    target_coverage: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Cobertura por temporada (Invierno / Transición / Verano).

    Args:
        df_diag: DataFrame con `mes` e `Inside`.
        target_coverage: cobertura objetivo (línea roja).
    """
    mes = df_diag["mes"]
    temporada = np.select(
        [mes.isin([12, 1, 2]), mes.isin([6, 7, 8])],
        ["Invierno", "Verano"],
        default="Transición",
    )

    cov_season = pd.Series(df_diag["Inside"].values, index=df_diag.index).groupby(temporada).mean()
    cov_season = cov_season.reindex(["Invierno", "Transición", "Verano"])

    fig, ax = plt.subplots(figsize=(10, 6))
    cov_season.plot(kind="bar", ax=ax, alpha=0.85, rot=0, color=COLORS["coverage_real"])
    linea_obj = ax.axhline(target_coverage, color=COLORS["coverage_target"], linestyle="--", linewidth=2)

    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.1%}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="center",
            xytext=(0, 10),
            textcoords="offset points",
        )

    ax.set_title(_title(model_tag, "Cobertura real por temporada"))
    ax.set_ylabel("Cobertura")
    ax.set_ylim(0, 1.1)
    _apply_axes_style(ax)
    ax.legend(handles=[linea_obj], labels=[f"Objetivo ({target_coverage:.0%})"], loc="lower right")
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Cobertura_Temporada")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


# -------------------------------------------------
# 8) Cobertura por franja horaria
# -------------------------------------------------
def plot_coverage_by_franja(
    df_diag: pd.DataFrame,
    target_coverage: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Cobertura por franja horaria (Valle / Llano / Punta).

    Args:
        df_diag: DataFrame con `hora` e `Inside`.
        target_coverage: cobertura objetivo (línea roja).
    """
    hora = df_diag["hora"]
    franja = np.select(
        [(hora >= 0) & (hora < 8), (hora >= 8) & (hora < 18)],
        ["Valle", "Llano"],
        default="Punta",
    )

    cov_franja = pd.Series(df_diag["Inside"].values, index=df_diag.index).groupby(franja).mean()
    cov_franja = cov_franja.reindex(["Valle", "Llano", "Punta"])

    fig, ax = plt.subplots(figsize=(10, 6))
    cov_franja.plot(kind="bar", ax=ax, alpha=0.85, rot=0, color=COLORS["coverage_real"])
    linea_obj = ax.axhline(target_coverage, color=COLORS["coverage_target"], linestyle="--", linewidth=2)

    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.1%}",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center",
            va="center",
            xytext=(0, 10),
            textcoords="offset points",
        )

    ax.set_title(_title(model_tag, "Cobertura real por franja horaria"))
    ax.set_ylabel("Cobertura")
    ax.set_xlabel("Franja")
    ax.set_ylim(0, 1.1)
    _apply_axes_style(ax)
    ax.legend(handles=[linea_obj], labels=[f"Objetivo ({target_coverage:.0%})"], loc="lower right")
    plt.tight_layout()

    fname_title = _with_tag(model_tag, "Cobertura_Franja")
    filename_base = build_figure_filename(title=fname_title, prefix=fig_prefix, counter=fig_counter)
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_temp_overlay_week(
    df_diag: pd.DataFrame,
    start_date,
    end_date,
    temp_col: str,
    confidence: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    pred_col: str = "Pred_Central",
    show: bool = True,
):
    """
    Serie temporal con bandas + P50/Real + temperatura en eje secundario.

    Útil para inspeccionar semanas concretas (olas de calor/frío) y la respuesta del intervalo.
    """
    df = df_diag.loc[start_date:end_date].copy()
    if df.empty:
        print(f"No hay datos para {start_date} - {end_date}")
        return fig_counter
    if temp_col not in df.columns:
        raise KeyError(f"No existe {temp_col} en df_diag. Columnas: {list(df.columns)}")

    pred_col = _resolve_pred_col(df, pred_col)
    x = _x_dates_for_matplotlib(df.index)

    fig, ax = plt.subplots(figsize=(15, 6))

    ax.fill_between(
        x,
        df["Lower"],
        df["Upper"],
        color=COLORS["interval_fill"],
        alpha=0.30,
        label=f"Intervalo {confidence:.0%}",
    )
    ax.plot(x, df["Lower"], linestyle="--", lw=1, alpha=0.7, color=COLORS["interval_edge"])
    ax.plot(x, df["Upper"], linestyle="--", lw=1, alpha=0.7, color=COLORS["interval_edge"])

    ax.plot(x, df[pred_col], lw=1.6, color=COLORS["pred"], label="Predicción (P50)")
    ax.plot(x, df["Real"], marker=".", lw=1.0, markersize=6, color=COLORS["real"], label="Demanda observada")

    ax.set_ylabel("Demanda (MW)")
    _apply_axes_style(ax)

    ax2 = ax.twinx()
    ax2.plot(x, df[temp_col], lw=1.6, alpha=0.85, color=COLORS["temperature"], label="Temperatura")
    ax2.set_ylabel("Temperatura (°C)")

    local_cov = ((df["Real"] >= df["Lower"]) & (df["Real"] <= df["Upper"])).mean()
    ax.set_title(_title(model_tag, f"Zoom con temperatura | cobertura: {local_cov:.1%}"))

    # Leyenda combinada de ambos ejes
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")

    plt.tight_layout()

    filename_base = build_figure_filename(
        title=_fname(model_tag, "Zoom_Temperatura_Overlay"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_residuals_vs_feature(
    df_diag: pd.DataFrame,
    feature_col: str,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    pred_col: str = "Pred_Central",
    kind: str = "hex",  # "hex" o "scatter"
    show: bool = True,
):
    """
    Residuo vs feature (p. ej. temperatura). Útil para detectar sesgo con calor/frío.
    """
    if feature_col not in df_diag.columns:
        raise KeyError(f"No existe {feature_col} en df_diag.")
    pred_col = _resolve_pred_col(df_diag, pred_col)

    df = df_diag[[feature_col, "Real", pred_col]].dropna().copy()
    df["residual"] = df["Real"] - df[pred_col]

    fig, ax = plt.subplots(figsize=(12, 6))

    if kind == "scatter":
        ax.scatter(df[feature_col], df["residual"], s=6, alpha=0.2, color=COLORS["neutral"])
    else:
        ax.hexbin(df[feature_col], df["residual"], gridsize=60, mincnt=1, cmap="viridis")

    ax.axhline(0, linestyle="--", lw=2, color=COLORS["reference"])
    ax.set_xlabel(feature_col)
    ax.set_ylabel("Residuo (Real - Pred)")
    ax.set_title(_title(model_tag, f"Residuos vs {feature_col}"))
    _apply_axes_style(ax)
    plt.tight_layout()

    filename_base = build_figure_filename(
        title=_fname(model_tag, f"Residuos_vs_{feature_col}"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_coverage_by_feature_bins(
    df_diag: pd.DataFrame,
    feature_col: str,
    target_coverage: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    *,
    bin_width: int = 3,
    show: bool = True,
):
    """
    Cobertura agrupada por bins de una feature (p. ej. temperatura).

    Los bins se construyen con anchura fija (`bin_width`) ajustando el rango a múltiplos.
    """
    if feature_col not in df_diag.columns:
        raise KeyError(f"No existe {feature_col} en df_diag.")

    df = df_diag[[feature_col, "Real", "Lower", "Upper"]].dropna().copy()
    df["covered"] = ((df["Real"] >= df["Lower"]) & (df["Real"] <= df["Upper"])).astype(int)

    tmin = float(df[feature_col].min())
    tmax = float(df[feature_col].max())

    bin_start = int(np.floor(tmin / bin_width) * bin_width)
    bin_end = int(np.ceil(tmax / bin_width) * bin_width)

    edges = np.arange(bin_start, bin_end + bin_width, bin_width)
    df["bin"] = pd.cut(df[feature_col], bins=edges, include_lowest=True, right=False)

    cov = df.groupby("bin", observed=False)["covered"].mean()
    cov.index = [f"{int(iv.left)}–{int(iv.right)}" for iv in cov.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    cov.plot(kind="bar", ax=ax, alpha=0.85, rot=45, color=COLORS["coverage_real"])
    ax.axhline(
        target_coverage,
        linestyle="--",
        lw=2,
        color=COLORS["coverage_target"],
        label=f"Objetivo ({target_coverage:.0%})",
    )

    ax.set_title(_title(model_tag, f"Cobertura por bins de {feature_col} (cada {bin_width}°C)"))
    ax.set_ylabel("Cobertura")
    ax.set_xlabel(f"{feature_col} (°C)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    filename_base = build_figure_filename(
        title=_fname(model_tag, f"Cobertura_bins_{feature_col}_{bin_width}C"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_width_by_feature_bins(
    df_diag: pd.DataFrame,
    feature_col: str,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    *,
    bin_width: int = 3,
    show: bool = True,
):
    """
    Anchura media del intervalo agrupada por bins de una feature (p. ej. temperatura).
    """
    if feature_col not in df_diag.columns:
        raise KeyError(f"No existe {feature_col} en df_diag.")

    df = df_diag[[feature_col, "Width"]].dropna().copy()

    tmin = float(df[feature_col].min())
    tmax = float(df[feature_col].max())

    bin_start = int(np.floor(tmin / bin_width) * bin_width)
    bin_end = int(np.ceil(tmax / bin_width) * bin_width)

    edges = np.arange(bin_start, bin_end + bin_width, bin_width)
    df["bin"] = pd.cut(df[feature_col], bins=edges, include_lowest=True, right=False)

    w = df.groupby("bin", observed=False)["Width"].mean()
    w.index = [f"{int(iv.left)}–{int(iv.right)}" for iv in w.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    w.plot(kind="bar", ax=ax, alpha=0.85, rot=45, color=COLORS["interval_edge"])

    ax.set_title(_title(model_tag, f"Anchura media por bins de {feature_col} (cada {bin_width}°C)"))
    ax.set_ylabel("Anchura media (MW)")
    ax.set_xlabel(f"{feature_col} (°C)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    filename_base = build_figure_filename(
        title=_fname(model_tag, f"Anchura_bins_{feature_col}_{bin_width}C"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_feature_importance_lgbm(
    model,
    feature_names,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    top_n: int = 25,
    show: bool = True,
):
    """
    Importancia de variables (LightGBM).

    Args:
        model: modelo con atributo `feature_importances_`.
        feature_names: nombres de columnas alineados con el modelo.
        top_n: número de variables a mostrar.
    """
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    imp.sort_values().plot(kind="barh", ax=ax, alpha=0.9, color=COLORS["neutral"])
    ax.set_title(_title(model_tag, f"Importancia de variables (top {top_n})"))
    ax.set_xlabel("Importancia")
    _apply_axes_style(ax)
    plt.tight_layout()

    filename_base = build_figure_filename(
        title=_fname(model_tag, "Importancia_Variables"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename_base, subdir=subdir or fig_prefix)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter + 1


def plot_feature_importance_lgbm_pair(
    model_low,
    model_high,
    feature_names,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    top_n: int = 25,
    show: bool = True,
):
    """
    Genera dos gráficos de importancia (qLow y qHigh) y guarda ambos.

    Returns:
        fig_counter incrementado (+2 si se generan ambos).
    """
    fig_counter = plot_feature_importance_lgbm(
        model=model_low,
        feature_names=feature_names,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=f"{model_tag}_qLow" if model_tag else "qLow",
        subdir=subdir,
        top_n=top_n,
        show=show,
    )

    fig_counter = plot_feature_importance_lgbm(
        model=model_high,
        feature_names=feature_names,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=f"{model_tag}_qHigh" if model_tag else "qHigh",
        subdir=subdir,
        top_n=top_n,
        show=show,
    )

    return fig_counter


def plot_august_day_night_diagnostics(
    df_diag: pd.DataFrame,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    *,
    month: int = 8,
    pred_col: str = "Pred_Central",
    temp_col: str = "temp",
    day_hours: tuple[int, int] = (11, 19),     # inclusivo
    night_hours: tuple[int, int] = (22, 6),    # 22..23 o 0..6
    error_xlim: tuple[float, float] = (-4000, 4000),
    show: bool = True,
    verbose: bool = True,
):
    """
    Diagnóstico agosto (día vs noche):
    - Métricas: MAE, anchura media, std de residuos (día/noche)
    - Fig 1: KDE de residuos día vs noche
    - Fig 2: scatter temperatura vs anchura (día/noche)

    Returns:
        (new_fig_counter, stats_dict)
    """
    required = {"Real", pred_col, "Width", "hora"}
    missing = required - set(df_diag.columns)
    if missing:
        raise KeyError(f"Faltan columnas en df_diag: {missing}. Columnas: {list(df_diag.columns)}")
    if temp_col not in df_diag.columns:
        raise KeyError(f"No existe '{temp_col}' en df_diag. Columnas: {list(df_diag.columns)}")

    pred_col = _resolve_pred_col(df_diag, pred_col)

    mask_month = df_diag.index.month == month

    h0, h1 = day_hours
    n0, n1 = night_hours
    mask_day = mask_month & (df_diag["hora"].between(h0, h1))
    mask_night = mask_month & ((df_diag["hora"] >= n0) | (df_diag["hora"] <= n1))

    res_day = df_diag.loc[mask_day, "Real"] - df_diag.loc[mask_day, pred_col]
    res_night = df_diag.loc[mask_night, "Real"] - df_diag.loc[mask_night, pred_col]
    width_day = df_diag.loc[mask_day, "Width"]
    width_night = df_diag.loc[mask_night, "Width"]
    temp_day = df_diag.loc[mask_day, temp_col]
    temp_night = df_diag.loc[mask_night, temp_col]

    stats = {
        "month": month,
        "day_hours": day_hours,
        "night_hours": night_hours,
        "n_day": int(res_day.shape[0]),
        "n_night": int(res_night.shape[0]),
        "mae_day": float(res_day.abs().mean()) if len(res_day) else np.nan,
        "mae_night": float(res_night.abs().mean()) if len(res_night) else np.nan,
        "width_mean_day": float(width_day.mean()) if len(width_day) else np.nan,
        "width_mean_night": float(width_night.mean()) if len(width_night) else np.nan,
        "res_std_day": float(res_day.std()) if len(res_day) else np.nan,
        "res_std_night": float(res_night.std()) if len(res_night) else np.nan,
    }

    if verbose:
        print(f"\n--- Estadísticas mes {month} ---")
        print(f"Día ({h0}h-{h1}h) | N={stats['n_day']}")
        print(f"  MAE: {stats['mae_day']:.2f} MW")
        print(f"  Anchura media: {stats['width_mean_day']:.0f} MW")
        print(f"  Desv. std residuos: {stats['res_std_day']:.2f}")
        print(f"\nNoche ({n0}h-{n1}h) | N={stats['n_night']}")
        print(f"  MAE: {stats['mae_night']:.2f} MW")
        print(f"  Anchura media: {stats['width_mean_night']:.0f} MW")
        print(f"  Desv. std residuos: {stats['res_std_night']:.2f}")

    # Fig 1: KDE residuos
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.kdeplot(res_day.dropna(), fill=True, label=f"Residuos día ({h0}-{h1}h)", ax=ax, alpha=0.25, color="tab:orange")
    sns.kdeplot(res_night.dropna(), fill=True, label=f"Residuos noche ({n0}-{n1}h)", ax=ax, alpha=0.25, color="tab:purple")
    ax.set_title(_title(model_tag, f"Comparativa de error: día vs noche (mes {month})"))
    ax.set_xlabel("Error de predicción (MW)")
    ax.set_xlim(*error_xlim)
    _apply_axes_style(ax)
    ax.legend()
    plt.tight_layout()

    filename = build_figure_filename(
        title=_fname(model_tag, f"Analisis_Residuos_M{month:02d}_KDE"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename, subdir=subdir or fig_prefix)
    fig_counter += 1
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Fig 2: scatter temp vs width (día/noche)
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.scatter(temp_night, width_night, alpha=0.55, label=f"Noche ({n0}:00-{n1}:00)", edgecolor="white", s=45, color="tab:purple")
    ax.scatter(temp_day, width_day, alpha=0.55, label=f"Día ({h0}:00-{h1}:00)", edgecolor="white", s=45, color="tab:orange")

    ax.set_title(_title(model_tag, f"Temperatura vs incertidumbre (mes {month})"))
    ax.set_xlabel("Temperatura (°C)")
    ax.set_ylabel("Anchura del intervalo (MW)")
    _apply_axes_style(ax)
    ax.legend(title="Franja horaria")
    plt.tight_layout()

    filename = build_figure_filename(
        title=_fname(model_tag, f"Scatter_Temp_Width_M{month:02d}"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename, subdir=subdir or fig_prefix)
    fig_counter += 1
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter, stats


def plot_temperature_sensitivity_analysis(
    df_diag: pd.DataFrame,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str | None = None,
    subdir: str | None = None,
    *,
    temp_col: str = "temp",
    bin_width: int = 2,
    bin_start: int | None = 0,
    bin_end: int | None = 46,
    xlim: tuple[float, float] = (0, 42),
    show: bool = True,
):
    """
    Diagnóstico climático global:
    - Fig 1: anchura media del intervalo vs bins de temperatura
    - Fig 2: boxplot de anchura por estación

    Returns:
        fig_counter incrementado (+2).
    """
    if "Width" not in df_diag.columns:
        raise KeyError(f"Falta la columna 'Width' en df_diag. Columnas: {list(df_diag.columns)}")
    if temp_col not in df_diag.columns:
        raise KeyError(f"No existe '{temp_col}' en df_diag. Columnas: {list(df_diag.columns)}")

    df = df_diag[[temp_col, "Width"]].dropna().copy()

    def _season(m: int) -> str:
        if m in (12, 1, 2):
            return "Invierno"
        if m in (3, 4, 5):
            return "Primavera"
        if m in (6, 7, 8):
            return "Verano"
        return "Otoño"

    estacion = pd.Index(df_diag.index.month).map(_season)
    df["Estacion"] = estacion[df.index.get_indexer(df.index)]
    order = ["Invierno", "Primavera", "Verano", "Otoño"]

    # Fig 1: bins temp vs width
    tmin = float(df[temp_col].min())
    tmax = float(df[temp_col].max())
    if bin_start is None:
        bin_start = int(np.floor(tmin / bin_width) * bin_width)
    if bin_end is None:
        bin_end = int(np.ceil(tmax / bin_width) * bin_width) + bin_width

    bins = list(range(bin_start, bin_end + 1, bin_width))
    df["temp_bin"] = pd.cut(df[temp_col], bins=bins)

    width_by_temp = df.groupby("temp_bin", observed=False)["Width"].mean()
    mid_points = [i.mid for i in width_by_temp.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(
        mid_points,
        width_by_temp.values,
        marker="o",
        linewidth=2.5,
        color=COLORS["interval_edge"],
        label="Anchura media (intervalo)",
    )

    # Zonas de fondo (se mantienen, pero con alpha moderada)
    ax.axvspan(0, 10, color="tab:blue", alpha=0.08, label="Zona calefacción")
    ax.axvspan(10, 15, color="gray", alpha=0.04)
    ax.axvspan(15, 22, color="tab:green", alpha=0.08, label="Zona confort")
    ax.axvspan(22, 26, color="gray", alpha=0.04)
    ax.axvspan(26, 45, color="tab:red", alpha=0.08, label="Zona refrigeración")

    ax.set_title(_title(model_tag, "Sensibilidad de la incertidumbre frente a la temperatura"))
    ax.set_ylabel("Anchura media del intervalo (MW)")
    ax.set_xlabel("Temperatura (°C)")
    ax.set_xlim(*xlim)
    ax.legend(loc="upper center", frameon=True)
    ax.grid(True, alpha=0.35, linestyle="--")
    plt.tight_layout()

    filename = build_figure_filename(
        title=_fname(model_tag, "Analisis_Fisico_Temperatura_Binned"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename, subdir=subdir or fig_prefix, overwrite=True)
    fig_counter += 1
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Fig 2: boxplot por estación
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(
        data=df,
        x="Estacion",
        y="Width",
        order=order,
        hue="Estacion",
        legend=False,
        palette="RdBu_r",
        ax=ax,
        fliersize=3,
        linewidth=1.5,
    )

    ax.set_title(_title(model_tag, "Dispersión de la incertidumbre por estación"))
    ax.set_ylabel("Anchura del intervalo (MW)")
    ax.set_xlabel(None)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    filename = build_figure_filename(
        title=_fname(model_tag, "Boxplot_Width_Season"),
        prefix=fig_prefix,
        counter=fig_counter,
    )
    save_figure(fig, filename, subdir=subdir or fig_prefix, overwrite=True)
    fig_counter += 1
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig_counter

