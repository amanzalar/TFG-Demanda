import glob
import requests
import pandas as pd
import holidays
from tqdm.auto import tqdm
import time
import os

# --- CONSTANTES GLOBALES DEL PROYECTO ---

# Lista común de features categóricas para usar en los modelos.
FEATURES_CATEGORICAS = [
    'hora',
    'dia_semana',
    'dia_mes',
    'semana_anio',
    'mes',
    'anio',
    'es_festivo'
]

def download_esios_resumable(api_key: str,
                             indicator_id: int,
                             start_date_str: str,
                             end_date_str: str,
                             data_path: str,
                             time_trunc: str = 'hour'):
    """
    Descarga datos de ESIOS, guardando CADA MES en un CSV
    para que la descarga sea reanudable.

    Args:
        api_key (str): API key de ESIOS.
        indicator_id (int): ID del indicador.
        start_date_str (str): Fecha de inicio.
        end_date_str (str): Fecha de fin.
        data_path (str): Ruta a la carpeta 'data' del proyecto.
        time_trunc (str): Granularidad ('hour', 'ten_minutes', 'day', 'month').
    """

    # Configuración de la llamada
    BASE_URL = f"https://api.esios.ree.es/indicators/{indicator_id}"
    headers = {'Accept': 'application/json', 'x-api-key': api_key}

    # Carpeta para el indicador y granularidad
    monthly_dir = os.path.join(data_path, "raw", f"monthly_{indicator_id}_{time_trunc}")
    os.makedirs(monthly_dir, exist_ok=True)
    print(f"Los archivos se guardarán en: {monthly_dir}")

    start_date_dt = pd.to_datetime(start_date_str)
    end_date_dt = pd.to_datetime(end_date_str)

    # Rango mensual sobre el que iterar
    monthly_periods = pd.date_range(
        start=start_date_dt.replace(day=1),
        end=end_date_dt,
        freq='MS'
    )

    print(f"Iniciando descarga reanudable {len(monthly_periods)} meses (ID: {indicator_id}, Trunc: {time_trunc})...")

    for month_start_dt in tqdm(monthly_periods, desc=f"Progreso ID {indicator_id}"):

        month_str = month_start_dt.strftime('%Y-%m')

        # Saltar si el fichero de ese mes existe
        file_name = f"data_{indicator_id}_{time_trunc}_{month_str}.csv"
        file_path = os.path.join(monthly_dir, file_name)

        if os.path.exists(file_path):
            continue

        # Fechas de ini / fin, acotadas por el rango global
        api_start_date = max(month_start_dt, start_date_dt)
        api_end_date = min(
            (month_start_dt + pd.offsets.MonthEnd(1)).replace(hour=23, minute=59, second=59),
            end_date_dt
        )
        params = {
            'start_date': api_start_date.isoformat(),
            'end_date': api_end_date.isoformat(timespec='seconds'),
            'time_trunc': time_trunc
        }

        # Reintentos
        max_retries = 5
        success = False

        for attempt in range(max_retries):
            try:
                response = requests.get(BASE_URL, headers=headers, params=params)
                response.raise_for_status()
                data = response.json()

                if 'indicator' in data and 'values' in data['indicator']:
                    values = data['indicator']['values']
                    if values:
                        df_chunk = pd.DataFrame(values)

                        # Renombrar 'value' por el short_name del indicador
                        col_name = data['indicator'].get('short_name', f'value_{indicator_id}')
                        df_chunk = df_chunk.rename(columns={'value': col_name})

                        df_chunk.to_csv(file_path, index=False)
                        success = True
                        break
                    else:
                        print(f"No hay datos para {month_str} (lista de valores vacía).")
                        success = True
                        break

            except requests.exceptions.RequestException as e:
                print(
                    f"Error ({e.__class__.__name__}) ID {indicator_id} {month_str} (Intento {attempt + 1}/{max_retries})...")
                if attempt == max_retries - 1:
                    print(f"Falló la descarga de {month_str} tras {max_retries} intentos. Abortando.")
                else:
                    time.sleep(10 * (attempt + 1))

        if not success:
            print(f"Abortando la descarga del ID {indicator_id}.")
            break

    print(f"Proceso de descarga terminado para el ID {indicator_id}.")



def consolidate_and_resample(data_path: str,
                             indicator_id: int,
                             time_trunc: str,
                             resample_freq: str = 'h') -> pd.DataFrame:
    """
    Une todos los CSV mensuales de un indicador y los remuestrea a la
    frecuencia indicada usando la media.

    Args:
        data_path (str): Ruta a la carpeta 'data' del proyecto.
        indicator_id (int): ID del indicador.
        time_trunc (str): Granularidad original ('ten_minutes', 'five_minutes').
        resample_freq (str): Frecuencia objetivo (por defecto horaria, 'h')

    Returns:
        pd.DataFrame: DataFrame consolidado y remuestreado.
    """

    folder_name = f"monthly_{indicator_id}_{time_trunc}"
    monthly_dir = os.path.join(data_path, "raw", folder_name)

    search_pattern = os.path.join(monthly_dir, f"data_{indicator_id}_*.csv")
    all_files = sorted(glob.glob(search_pattern))

    if not all_files:
        print(f"No se encontraron CSVs en {monthly_dir}")
        return pd.DataFrame()

    print(f"Consolidando {len(all_files)} archivos de {folder_name}...")

    df_list = []
    for f in tqdm(all_files, desc=f"Leyendo ID {indicator_id} ({time_trunc})"):
        try:
            df_chunk = pd.read_csv(f)
            df_list.append(df_chunk)
        except Exception as e:
            print(f"Error leyendo el archivo {f}: {e}")

    if not df_list:
        print("No se ha podido leer ningún archivo.")
        return pd.DataFrame()

    final_df = pd.concat(df_list, ignore_index=True)

    # Procesamiento de columnas y fechas
    # Fecha es 'datetime', valor es 'Demanda real'
    try:
        value_col = 'Demanda real'
        final_df = final_df[['datetime', value_col]].copy()
    except KeyError:
        value_col = \
        final_df.columns.drop(['datetime', 'value', 'datetime_utc', 'tz_time', 'geo_id', 'geo_name'], errors='ignore')[
            0]
        final_df = final_df[['datetime', value_col]].copy()

    final_df['datetime'] = pd.to_datetime(final_df['datetime'], utc=True)
    final_df = final_df.drop_duplicates(subset=['datetime'])
    final_df = final_df.set_index('datetime').sort_index()

    # Resample usando la media
    print(f"Remuestreando datos de {time_trunc} a {resample_freq} usando la MEDIA...")
    # Rellenar huecos ante del resample para que la media no falle
    final_df = final_df.interpolate(method='time')
    df_resampled = final_df.resample(resample_freq).mean()

    # Renombrar la columna final
    df_resampled = df_resampled.rename(columns={value_col: 'demanda_mw_avg'})

    print(f"Consolidación y remuestreo completados para {indicator_id}.")
    return df_resampled


def utc_to_local(df_utc: pd.DataFrame, local_tz: str = 'Europe/Madrid') -> pd.DataFrame:
    """
    Convierte un DataFrame con índice DatetimeIndex CON ZONA HORARIA
    (ej. UTC) a la zona horaria objetivo (por defecto 'Europe/Madrid').

    Args:
        df_utc (pd.DataFrame): DataFrame con índice DatetimeIndex timezone-aware.
        local_tz (str): Zona horaria destino.

    Returns:
        pd.DataFrame: DataFrame con el índice en la zona horaria destino.
    """

    if not isinstance(df_utc.index, pd.DatetimeIndex):

        raise TypeError("El índice del DataFrame debe ser de tipo DatetimeIndex.")

    if df_utc.index.tz is None:
        raise TypeError(
            "El índice del DataFrame no tiene zona horaria (es 'naive'). "
            "Esta función espera un índice con zona horaria (ej. UTC)."
        )

    df_local = df_utc.copy()
    df_local.index = df_local.index.tz_convert(local_tz)

    return df_local


def fix_dst_nans(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """
    Detecta y corrige NaNs sistemáticos debidos a cambios de hora (DST),
    rellenándolos con interpolación lineal.

    Args:
        df (pd.DataFrame): DataFrame con DatetimeIndex.
        target_column (str): Columna a revisar (ej. 'demanda_mw_avg').

    Returns:
        pd.DataFrame: El DataFrame con los NaNs interpolados.
    """
    null_count = df[target_column].isnull().sum()

    if null_count > 0:
        print(f"Detectados {null_count} nulos (DST). Rellenando con interpolación lineal...")

        df[target_column] = df[target_column].interpolate(method='linear')

        print(f"Nulos corregidos. Nulos restantes: {df[target_column].isnull().sum()}")

    return df



def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Crea un conjunto de features temporales y exógenas ('es_festivo')
    a partir de un DataFrame con DatetimeIndex (timezone-aware).
    """

    df = df.copy()

    # Features temporales
    df['hora'] = df.index.hour
    df['dia_semana'] = df.index.dayofweek # Lunes=0, Domingo=6
    df['dia_mes'] = df.index.day
    df['semana_anio'] = df.index.isocalendar().week
    df['mes'] = df.index.month
    df['anio'] = df.index.year

    # Feature exógena 'es_festivo'. Festivo nacional en España.
    spain_holidays = holidays.Spain(years=range(df.index.year.min(), df.index.year.max() + 1))

    # Pasar el índice a naive + normalizado a medianoche para comparar con la lista de festivos
    df_index_naive_norm = df.index.tz_convert(None).normalize()
    hol_index = pd.DatetimeIndex(list(spain_holidays))

    df['es_festivo'] = df_index_naive_norm.isin(hol_index)

    print(f"Features creadas. Columnas: {df.columns.tolist()}")
    return df
