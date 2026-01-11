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
