import requests
import pandas as pd
import numpy as np
import json
import re
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import kpss
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data"
RESULTS_PATH = DATA_PATH / "results"
PREDS_PATH = RESULTS_PATH / "preds"
METRICS_PATH = RESULTS_PATH / "metrics"

REPORTS_PATH = PROJECT_ROOT / "reports"
FIGURES_PATH = REPORTS_PATH / "figures"
MODELS_PATH = REPORTS_PATH / "models"

for p in [RESULTS_PATH, PREDS_PATH, METRICS_PATH, REPORTS_PATH, FIGURES_PATH, MODELS_PATH]:
    p.mkdir(parents=True, exist_ok=True)



def get_esios_catalog(api_key: str) -> pd.DataFrame:
    """
    Descarga el catálogo completo de indicadores de ESIOS y lo devuelve
    en un DataFrame con sus IDs y descripciones.

    Args:
        api_key (str): API key personal de ESIOS.

    Returns:
        pd.DataFrame: DataFrame con los indicadores o vacío si fallo.
    """
    CATALOG_URL = "https://api.esios.ree.es/indicators"
    headers = {
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'x-api-key': api_key
    }

    print("Solicitando catálogo de indicadores de ESIOS...")

    try:
        response = requests.get(CATALOG_URL, headers=headers)
        response.raise_for_status()

        data = response.json()

        if 'indicators' in data:
            df_catalog = pd.DataFrame(data['indicators'])
            print(f"Catálogo recibido. {len(df_catalog)} indicadores.")
            return df_catalog
        else:
            print("No se encontró la clave 'indicators'.")
            return pd.DataFrame()

    except requests.exceptions.HTTPError as e:
        print(f"Error HTTP al pedir el catálogo: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Error inesperado al procesar la respuesta: {e}")
        return pd.DataFrame()




def test_adf(series: pd.Series, title: str = ''):
    """
    Ejecuta el test ADF sobre una serie temporal y muestra el p-valor.
    Limpia NaNs antes del test para evitar errores.

    Args:
        series (pd.Series): Serie temporal a analizar.
        title (str): Título descriptivo para el print.
    """
    print(f'Test ADF sobre: {title}')

    # Quitar NaNs antes de lanzar el test para evitar errores en adfuller
    series_clean = series.dropna()

    if series_clean.empty:
        print("  -> Serie vacía. Saltando test.")
        return

    result = adfuller(series_clean, autolag='AIC')
    p_value = result[1]

    if p_value <= 0.05:
        print(f"  -> p-valor = {p_value:.4f}. La serie parece estacionaria (p <= 0.05).")
    else:
        print(f"  -> p-valor = {p_value:.4f}. La serie NO parece estacionaria (p > 0.05).")
    return p_value



def test_kpss(series: pd.Series, title: str = ''):
    """
    Ejecuta el test KPSS para comprobar estacionariedad en presencia de tendencia.
    Ojo con la hipótesis nula: H0 = "la serie ES estacionaria".
    Buscamos un p-valor < 0.05 para RECHAZAR H0.

    Args:
        series (pd.Series): Serie temporal a analizar.
        title (str): Título descriptivo para el print.
    """
    print(f'Test KPSS (H0=Estacionaria) sobre: {title}')

    series_clean = series.dropna()

    if series_clean.empty:
        print("  -> Serie vacía. Saltando test.")
        return

    # Usar regression='ct' para permitir constante y tendencia en la serie
    try:
        result = kpss(series_clean, regression='ct', nlags='auto')
        p_value = result[1]
    except ValueError as e:
        # En series muy cortas 'auto' puede fallar, probar con 'legacy'
        print(f"  -> Aviso: nlags='auto' ha fallado, probando con 'legacy'. Detalle: {e})")
        result = kpss(series_clean, regression='ct', nlags='legacy')
        p_value = result[1]

    # H0: la serie ES estacionaria
    if p_value <= 0.05:
        print(f"  -> p-valor = {p_value:.4f}. Rechazamos H0: la serie NO es estacionaria.")
    else:
        print(f"  -> p-valor = {p_value:.4f}. No rechazamos H0: la serie se puede considerar estacionaria.")
    return p_value


def slugify_title(title: str) -> str:
    """
    Convierte un título en un nombre de fichero limpio:
    - pasa a minúsculas
    - elimina acentos y eñes
    - sustituye espacios y caracteres no alfanuméricos por '_'
    """
    slug = title.lower()

    reemplazos = (
        ("á", "a"), ("é", "e"), ("í", "i"),
        ("ó", "o"), ("ú", "u"), ("ü", "u"), ("ñ", "n")
    )
    for a, b in reemplazos:
        slug = slug.replace(a, b)

    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    return slug



def build_figure_filename(
        title: str,
        prefix: str | None = None,
        counter: int | None = None,
) -> str:
    """
    Construye un nombre base para un fichero de figura a partir de:
    - título (obligatorio)
    - prefix opcional (ej: 'EDA', 'O3', 'O4')
    - counter opcional (ej: 1, 2, 3...)

    Devuelve solo el nombre base sin extensión, ej:
    'EDA_01_descomposicion_estacional'
    """
    base = slugify_title(title)

    parts = []
    if prefix:
        parts.append(prefix)
    if counter is not None:
        parts.append(f"{counter:02d}")
    parts.append(base)

    return "_".join(parts)


def save_preds(
    df: pd.DataFrame,
    filename: str,
    subdir: str | None = None,
    overwrite: bool = True,
):
    """
    Guarda un DataFrame de predicciones en CSV dentro de PREDS_PATH.
    Opcionalmente en un subdirectorio (por ejemplo, 'sarima', 'ml', etc.).

    Si overwrite=False y el fichero existe, no se sobrescribe.
    """
    if subdir is None:
        outdir = PREDS_PATH
    else:
        outdir = PREDS_PATH / subdir
        outdir.mkdir(parents=True, exist_ok=True)

    path = outdir / filename

    if path.exists() and not overwrite:
        print(f"Predicciones ya existentes, no se sobrescriben: {path.name}")
        return path

    df.to_csv(path)
    print(f"Predicciones guardadas como: {path.name}")
    return path


def save_metrics(
    metrics_dict: dict,
    filename: str,
    subdir: str | None = None,
    overwrite: bool = True,
):
    """
    Guarda un diccionario de métricas en JSON dentro de METRICS_PATH.
    Opcionalmente en un subdirectorio.

    Si overwrite=False y el fichero existe, no se sobrescribe.
    """
    if subdir is None:
        outdir = METRICS_PATH
    else:
        outdir = METRICS_PATH / subdir
        outdir.mkdir(parents=True, exist_ok=True)

    path = outdir / filename

    if path.exists() and not overwrite:
        print(f"Métricas ya existentes, no se sobrescriben: {path.name}")
        return path

    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=4)
    print(f"Métricas guardadas como: {path.name}")
    return path


def save_figure(
    fig: plt.Figure,
    filename: str,
    subdir: str | None = None,
    overwrite: bool = True,
    dpi: int = 150,
):
    """
    Guarda una figura de Matplotlib en FIGURES_PATH (añade .png automáticamente).
    Opcionalmente en un subdirectorio.

    Si overwrite=False y el fichero existe, no se sobrescribe.
    """
    if subdir is None:
        outdir = FIGURES_PATH
    else:
        outdir = FIGURES_PATH / subdir
        outdir.mkdir(parents=True, exist_ok=True)

    if not filename.endswith(".png"):
        path = outdir / f"{filename}.png"
    else:
        path = outdir / filename

    if path.exists() and not overwrite:
        print(f"Figura ya existente, no se sobrescribe: {path.name}")
        return path

    # 4. Guardado
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Figura guardada: {path.name}")
    return path



def winkler_score(y_true, y_lower, y_upper, alpha=0.1):
    """
    Calcula el Winkler Score (cuanto MENOR, mejor).

    Esta métrica penaliza la anchura del intervalo y aplica una penalización
    extra severa si el valor real cae fuera del intervalo.

    Args:
        y_true: Valores reales.
        y_lower: Límite inferior del intervalo de predicción.
        y_upper: Límite superior del intervalo de predicción.
        alpha: Nivel de significancia (ej. 0.1 para una cobertura objetivo del 90%).
    """

    y_true = np.array(y_true)
    y_lower = np.array(y_lower)
    y_upper = np.array(y_upper)

    score = y_upper - y_lower


    mask_below = y_true < y_lower

    score[mask_below] += (2 / alpha) * (y_lower[mask_below] - y_true[mask_below])

    mask_above = y_true > y_upper
    score[mask_above] += (2 / alpha) * (y_true[mask_above] - y_upper[mask_above])

    return np.mean(score)


def plot_conditional_coverage_by_hour(y_true, y_lower, y_upper, timestamps, target_coverage=0.9):
    """
    Genera un gráfico de la cobertura real promedio desagregada por hora del día.
    Útil para detectar si el modelo falla sistemáticamente en horas específicas (ej. picos).

    Args:
        y_true: Valores reales (Series o array).
        y_lower: Límite inferior del intervalo.
        y_upper: Límite superior del intervalo.
        timestamps: Índice temporal o array de fechas (debe tener atributo .hour).
        target_coverage (float): Nivel de cobertura objetivo (ej. 0.9 para 90%).

    Returns:
        fig: Objeto figura de Matplotlib.
    """
    # Crear un DataFrame temporal para facilitar el agrupamiento
    # Aseguramos que y_true sea un array plano para evitar problemas de índices
    y_true_vals = y_true.values if hasattr(y_true, 'values') else y_true

    df_eval = pd.DataFrame({
        'y_true': y_true_vals,
        'lower': y_lower,
        'upper': y_upper,
        'hour': timestamps.hour  # Extraemos la hora (0-23)
    })

    # Columna booleana: ¿El dato real cayó dentro del intervalo?
    df_eval['covered'] = (df_eval['y_true'] >= df_eval['lower']) & (df_eval['y_true'] <= df_eval['upper'])

    # Agrupar por hora y calcular la media (True=1, False=0), lo que da el % de cobertura
    coverage_by_hour = df_eval.groupby('hour')['covered'].mean()

    # --- PLOT ---
    fig, ax = plt.subplots(figsize=(12, 6))

    # Línea de cobertura real
    sns.lineplot(
        x=coverage_by_hour.index,
        y=coverage_by_hour.values,
        marker='o',
        linewidth=2,
        color='blue',
        label='Cobertura real observada',
        ax=ax
    )

    # Línea objetivo (ej. 0.9)
    ax.axhline(y=target_coverage, color='red', linestyle='--', linewidth=2, label=f'Objetivo ({target_coverage:.0%})')

    ax.set_title('Cobertura condicional por hora del día', fontsize=14)
    ax.set_ylabel('Probabilidad de cobertura', fontsize=12)
    ax.set_xlabel('Hora del día (0-23)', fontsize=12)

    # Ajuste del eje Y para que se vea bien la variación
    # Si la cobertura es muy mala habrá que ajustar el límite inferior a 0.0
    ax.set_ylim(0.5, 1.05)

    ax.set_xticks(range(0, 24))
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig