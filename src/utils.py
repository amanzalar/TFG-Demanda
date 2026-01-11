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

TZ = "Europe/Madrid"
CONFIDENCE = 0.80
ALPHA = 1 - CONFIDENCE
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

def build_o4_o5_comparison_df(
    file_o4: Path,
    file_o5: Path,
    tz: str = "Europe/Madrid",
    *,
    real_col: str = "Real",
    lower_col: str = "Lower",
    upper_col: str = "Upper",
    pred_candidates: tuple[str, ...] = ("Pred", "Pred_Central", "Pred_P50"),
) -> pd.DataFrame:
    """
    Carga dos CSV de predicciones (O4 vs O5), normaliza TZ y alinea por intersección de índice.
    Devuelve df_comp con:
      Real, Lower_O4, Upper_O4, Lower_O5, Upper_O5 y opcionalmente P50_O4/P50_O5.
    """
    if not (file_o4.exists() and file_o5.exists()):
        raise FileNotFoundError(f"Faltan CSV: {file_o4} | {file_o5}")

    df_o4 = load_preds(file_o4, tz)
    df_o5 = load_preds(file_o5, tz)

    df_o4 = ensure_datetime_index(df_o4, tz)
    df_o5 = ensure_datetime_index(df_o5, tz)

    common = df_o4.index.intersection(df_o5.index)
    if not isinstance(common, pd.DatetimeIndex):
        common = pd.DatetimeIndex(common)

    df_comp = pd.DataFrame(index=common).sort_index()

    # Real (asumimos la de O4 como referencia)
    if real_col not in df_o4.columns:
        raise KeyError(f"O4 sin columna '{real_col}'. Columnas: {list(df_o4.columns)}")
    df_comp["Real"] = df_o4.loc[common, real_col]

    # Intervalos
    for col in (lower_col, upper_col):
        if col not in df_o4.columns or col not in df_o5.columns:
            raise KeyError(f"Falta '{col}' en O4 u O5. O4={list(df_o4.columns)} | O5={list(df_o5.columns)}")

    df_comp["Lower_O4"] = df_o4.loc[common, lower_col]
    df_comp["Upper_O4"] = df_o4.loc[common, upper_col]
    df_comp["Lower_O5"] = df_o5.loc[common, lower_col]
    df_comp["Upper_O5"] = df_o5.loc[common, upper_col]

    # P50 (opcional) - primera columna disponible de la lista
    pred_o4 = next((c for c in pred_candidates if c in df_o4.columns), None)
    pred_o5 = next((c for c in pred_candidates if c in df_o5.columns), None)

    if pred_o4 is not None:
        df_comp["P50_O4"] = df_o4.loc[common, pred_o4]
    if pred_o5 is not None:
        df_comp["P50_O5"] = df_o5.loc[common, pred_o5]

    return df_comp


def classify_model(name: str) -> str:
    name_u = name.upper()
    if any(k in name_u for k in ["CQR", "ACI", "ENBPI"]):
        return "Conformal"
    if "Q_" in name_u:
        return "Probabilístico"
    return "Determinista"



def ensure_datetime_index(df: pd.DataFrame, tz: str = "Europe/Madrid") -> pd.DataFrame:
    """Garantiza DatetimeIndex *tz-aware* en tz.

    Estrategia:
    - Si el índice no es DatetimeIndex: lo convierto con utc=True (clave para tz-aware).
    - Si es DatetimeIndex pero naive: asumo UTC (típico si viene de CSV sin offset).
    - Convierto a tz y ordeno.
    """
    out = df.copy()
    idx = out.index

    if not isinstance(idx, pd.DatetimeIndex):
        # Esto arregla tu error: si hay tz-aware datetimes, sin utc=True peta.
        dt_idx = pd.to_datetime(idx, utc=True, errors="raise")
    else:
        dt_idx = idx
        if dt_idx.tz is None:
            dt_idx = dt_idx.tz_localize("UTC")

    out.index = dt_idx.tz_convert(tz)
    out = out.sort_index()
    return out


def mpl_x(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Matplotlib se lleva mejor con índices naive."""
    if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
        return idx.tz_convert(None)
    return idx


def load_preds(path: Path, tz: str = "Europe/Madrid") -> pd.DataFrame:
    """Carga un CSV de predicciones con columna datetime y normaliza su índice con TZ."""
    df = pd.read_csv(path, parse_dates=["datetime"])
    if "datetime" not in df.columns:
        raise ValueError(f"CSV sin columna 'datetime': {path.name}")

    df = df.set_index("datetime")
    df = ensure_datetime_index(df, tz=tz)
    return df


def interval_metrics(df: pd.DataFrame, lo: str, hi: str, pred: str | None, alpha: float = ALPHA) -> dict:
    y = df["Real"].to_numpy()
    l = df[lo].to_numpy()
    u = df[hi].to_numpy()

    covered = (y >= l) & (y <= u)
    res = {
        "Cobertura": float(np.mean(covered)),
        "Anchura_media": float(np.mean(u - l)),
        "Winkler": float(winkler_score(y, l, u, alpha=alpha)),
    }
    if pred is not None and pred in df.columns:
        res["MAE_P50"] = float(np.mean(np.abs(y - df[pred].to_numpy())))
    else:
        res["MAE_P50"] = np.nan
    return res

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
