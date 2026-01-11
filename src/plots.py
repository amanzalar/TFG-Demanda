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

from src.utils import build_figure_filename, save_figure, ensure_datetime_index, mpl_x

TZ = "Europe/Madrid"
CONFIDENCE = 0.80
ALPHA = 1 - CONFIDENCE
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
    Zoom temporal con demanda observada, predicción central e intervalo de predicción.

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

    fig, ax = plt.subplots(figsize=(12, 6))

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

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


def plot_width_comparison(
        df_res: pd.DataFrame,
        start_date: str,
        end_date: str,
        title: str,
        tz: str = "Europe/Madrid",
):
    """Comparativa O4 vs O5 en un rango: bandas + P50 + demanda observada.
    - Índice tz-aware.
    - Eje X naive para matplotlib.
    """
    df_res = ensure_datetime_index(df_res, tz=tz)

    start_ts = pd.Timestamp(start_date, tz=tz)
    end_ts = pd.Timestamp(end_date, tz=tz) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)

    subset = df_res.loc[(df_res.index >= start_ts) & (df_res.index <= end_ts)].copy()
    if subset.empty:
        print(f"No hay datos para {start_date} → {end_date}")
        return None

    x = mpl_x(subset.index)

    fig, ax = plt.subplots(figsize=(14, 6))

    # O4 (gris neutro)
    ax.fill_between(
        x,
        subset["Lower_O4"].to_numpy(),
        subset["Upper_O4"].to_numpy(),
        color=COLORS["neutral"],
        alpha=0.22,
        label="Base (O4, calendario)",
        linewidth=0,
    )

    # O5 (dorado)
    ax.fill_between(
        x,
        subset["Lower_O5"].to_numpy(),
        subset["Upper_O5"].to_numpy(),
        color=COLORS["interval_fill"],
        alpha=0.28,
        label="Mejorado (O5, +temp)",
        linewidth=0,
    )

    # Real (negro)
    ax.plot(
        x,
        subset["Real"].to_numpy(),
        color=COLORS["real"],
        linewidth=1.8,
        label="Demanda observada",
        zorder=3,
    )

    # P50 (azul) — mismo color, distinta línea para distinguir
    if "P50_O4" in subset.columns:
        ax.plot(
            x,
            subset["P50_O4"].to_numpy(),
            color=COLORS["pred"],
            linewidth=1.4,
            linestyle="--",
            alpha=0.9,
            label="P50 O4",
        )
    if "P50_O5" in subset.columns:
        ax.plot(
            x,
            subset["P50_O5"].to_numpy(),
            color=COLORS["pred"],
            linewidth=1.8,
            linestyle="-",
            alpha=0.95,
            label="P50 O5",
        )

    ax.set_title(title)
    ax.set_ylabel("Demanda (MW)")
    ax.set_xlabel("Fecha")
    ax.grid(True, alpha=0.3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.legend(ncol=2, fontsize=9, frameon=False, loc="upper left")
    plt.tight_layout()
    return fig

def plot_o4_o5_width_hist(
    df_comp: pd.DataFrame,
    *,
    model_tag: str | None = None,
    bins: int = 60,
    percentile: float = 99.0,
    title: str | None = None,
    fig_name: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    w_o4 = (df_comp["Upper_O4"] - df_comp["Lower_O4"]).astype(float).dropna()
    w_o5 = (df_comp["Upper_O5"] - df_comp["Lower_O5"]).astype(float).dropna()

    # p99 combinado (misma “lupa” para ambas distribuciones)
    w_all = np.concatenate([w_o4.values, w_o5.values])
    x_max = float(np.nanpercentile(w_all, percentile))

    # recorte para que la figura sea legible
    w_o4_clip = w_o4[w_o4 <= x_max]
    w_o5_clip = w_o5[w_o5 <= x_max]

    # info outliers
    o4_out = int((w_o4 > x_max).sum())
    o5_out = int((w_o5 > x_max).sum())
    o4_n = len(w_o4)
    o5_n = len(w_o5)

    # medias (completa y recortada) opcional, útil para leyenda
    o4_mean = float(w_o4.mean())
    o5_mean = float(w_o5.mean())

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        w_o4_clip,
        bins=bins,
        alpha=0.35,
        label=f"O4 (media: {o4_mean:,.0f} MW | outliers>{percentile:.0f}p: {o4_out}/{o4_n})",
        color=COLORS.get("neutral", "0.6"),
    )
    ax.hist(
        w_o5_clip,
        bins=bins,
        alpha=0.35,
        label=f"O5 (media: {o5_mean:,.0f} MW | outliers>{percentile:.0f}p: {o5_out}/{o5_n})",
        color=COLORS["interval_fill"],
    )

    ax.set_xlim(0, x_max)
    ax.set_title(_title(model_tag, title or f"Distribución de anchuras: O4 vs O5 (eje X truncado al p{percentile:.0f} = {x_max:,.0f} MW)"))
    ax.set_xlabel("Anchura del intervalo (MW)")
    ax.set_ylabel("Frecuencia")
    _apply_axes_style(ax)
    ax.legend()

    plt.tight_layout()

    if fig_name:
        save_figure(fig, fig_name, subdir=subdir)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_o4_o5_width_diff_mm(
    df_comp: pd.DataFrame,
    *,
    model_tag: str | None = None,
    window: int = 24,
    title: str | None = None,
    fig_name: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    w_o4 = (df_comp["Upper_O4"] - df_comp["Lower_O4"]).astype(float)
    w_o5 = (df_comp["Upper_O5"] - df_comp["Lower_O5"]).astype(float)
    w_diff = w_o4 - w_o5

    y = w_diff.rolling(window).mean()
    x = mpl_x(y.index)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y.to_numpy(), linewidth=1.2, color=COLORS.get("reference", "0.35"))
    ax.axhline(0, color="0.5", linewidth=1.0)
    ax.set_title(_title(model_tag, title or f"Diferencia de anchura (O4 - O5), media móvil {window}h"))
    ax.set_ylabel("MW")
    _apply_axes_style(ax)
    plt.tight_layout()

    if fig_name:
        save_figure(fig, fig_name, subdir=subdir)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_o4_o5_width_mean_by_hour(
    df_comp: pd.DataFrame,
    *,
    model_tag: str | None = None,
    title: str | None = None,
    fig_name: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    df_w = df_comp.copy()
    df_w["Width_O4"] = df_w["Upper_O4"] - df_w["Lower_O4"]
    df_w["Width_O5"] = df_w["Upper_O5"] - df_w["Lower_O5"]
    df_w["hora"] = df_w.index.hour

    by_hour = df_w.groupby("hora")[["Width_O4", "Width_O5"]].mean()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(by_hour.index, by_hour["Width_O4"], label="Anchura O4", linewidth=2, alpha=0.9, color=COLORS["neutral"])
    ax.plot(by_hour.index, by_hour["Width_O5"], label="Anchura O5", linewidth=2, alpha=0.9, color=COLORS["interval_edge"])
    ax.set_title(_title(model_tag, title or "Anchura media del intervalo por hora (O4 vs O5)"))
    ax.set_xlabel("Hora")
    ax.set_ylabel("MW")
    ax.set_xticks(range(0, 24, 1))
    _apply_axes_style(ax)
    ax.legend(frameon=False)
    plt.tight_layout()

    if fig_name:
        save_figure(fig, fig_name, subdir=subdir)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, by_hour
# -------------------------------------------------
# WRAPPER: Generador automático de los 8 gráficos
# -------------------------------------------------
def generate_standard_plots(
    df_diag: pd.DataFrame,
    confidence: float,
    fig_prefix: str,
    fig_counter: int,
    model_tag: str,
    subdir: str | None = None,
    pred_col: str = "Pred_Central",
):
    """
    Ejecuta la batería estándar de 8 gráficos de diagnóstico y guarda los resultados.
    Maneja automáticamente el incremento del fig_counter y la visualización de estadísticas.

    Gráficos generados:
    1. Zooms (Enero, Agosto, Mayo)
    2. Distribución de Anchura (+ Estadísticas)
    3. Distribución de Residuos (+ Skew/Kurtosis)
    4. Perfil Horario Promedio
    5. Anchura Media por Hora
    6. Cobertura por Hora
    7. Cobertura por Temporada
    8. Cobertura por Franja Tarifaria

    Args:
        df_diag: DataFrame con columnas Real, Lower, Upper, Pred_Central, Width, Inside, etc.
        confidence: Nivel de confianza (ej. 0.8).
        fig_prefix: Prefijo para los archivos (ej. "O4a_CQR").
        fig_counter: Contador inicial.
        model_tag: Etiqueta para títulos (ej. "CatBoost CQR").
        subdir: Carpeta de destino.
        pred_col: Nombre de la columna de predicción central.

    Returns:
        int: El fig_counter actualizado.
    """
    # Intentar importar display para notebooks, fallback a print
    try:
        from IPython.display import display
    except ImportError:
        def display(x): print(x)

    print(f"\n--- Generando batería de gráficos de diagnóstico para: {model_tag} ---")

    # -------------------------------------------------
    # 1. Zooms Temporales (Fechas clave del sistema eléctrico español)
    # -------------------------------------------------
    zooms = [
        ("2024-01-01", "2024-01-14", "enero con año nuevo (invierno)"),
        ("2024-01-15", "2024-01-21", "enero (invierno)"),
        ("2024-05-13", "2024-05-19", "primavera (mayo)"),
        ("2024-08-05", "2024-08-11", "ola de calor (agosto)"),
        # Puedes añadir más aquí si lo necesitas
    ]

    for start, end, suffix in zooms:
        fig_counter = plot_zoom_detail(
            df_diag=df_diag,
            start_date=start,
            end_date=end,
            title_suffix=suffix,
            confidence=confidence,
            fig_prefix=fig_prefix,
            fig_counter=fig_counter,
            model_tag=model_tag,
            subdir=subdir,
            pred_col=pred_col,
            show=True # Mostrar en notebook
        )

    # -------------------------------------------------
    # 2. Distribución de Anchura
    # -------------------------------------------------
    # Aseguramos que exista la columna Width
    if "Width" not in df_diag.columns:
        width_series = df_diag["Upper"] - df_diag["Lower"]
    else:
        width_series = df_diag["Width"]

    fig_counter, width_stats = plot_width_distribution(
        width=width_series,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )
    print("\n📊 Estadísticas del Ancho del Intervalo (MW):")
    display(width_stats.to_frame().T)

    # -------------------------------------------------
    # 3. Distribución de Residuos
    # -------------------------------------------------
    pred_col_res = _resolve_pred_col(df_diag, pred_col)
    residuals = df_diag["Real"] - df_diag[pred_col_res]

    fig_counter, sk, ku = plot_residuals_distribution(
        residuals=residuals,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )
    print(f"\nResiduos -> Skew: {sk:.3f} | Kurtosis: {ku:.3f}")

    # -------------------------------------------------
    # 4. Perfil Horario Promedio (Asimetría)
    # -------------------------------------------------
    fig_counter = plot_hourly_profile_mean(
        df_diag=df_diag,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
        pred_col=pred_col
    )

    # -------------------------------------------------
    # 5. Anchura Media por Hora
    # -------------------------------------------------
    # Necesitamos asegurar que el df tenga 'Width' para esta función
    if "Width" not in df_diag.columns:
        df_diag = df_diag.copy()
        df_diag["Width"] = df_diag["Upper"] - df_diag["Lower"]

    fig_counter = plot_width_mean_by_hour(
        df_diag=df_diag,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # -------------------------------------------------
    # 6. Cobertura por Hora
    # -------------------------------------------------
    fig_counter = plot_coverage_by_hour(
        df_diag=df_diag,
        target_coverage=confidence,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # -------------------------------------------------
    # 7. Cobertura por Temporada
    # -------------------------------------------------
    fig_counter = plot_coverage_by_season(
        df_diag=df_diag,
        target_coverage=confidence,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # -------------------------------------------------
    # 8. Cobertura por Franja Tarifaria
    # -------------------------------------------------
    fig_counter = plot_coverage_by_franja(
        df_diag=df_diag,
        target_coverage=confidence,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    print(f"\nBatería completa. Último fig_counter: {fig_counter}")
    return fig_counter


# -------------------------------------------------
# WRAPPER: Generador de gráficos específicos de Temperatura (O5)
# -------------------------------------------------
def generate_temperature_plots(
        df_diag: pd.DataFrame,
        temp_col: str,
        confidence: float,
        fig_prefix: str,
        fig_counter: int,
        model_tag: str,
        subdir: str | None = None,
        # Argumentos opcionales para feature importance (solo CQR/LGBM)
        model_low=None,
        model_high=None,
        feature_names: list | None = None,
):
    """
    Ejecuta la batería de gráficos específicos para modelos con variables exógenas (Temperatura).
    Se debe llamar DESPUÉS de generate_standard_plots para mantener el contador.

    Gráficos generados:
    1. Overlay Semana (Temp vs Intervalo)
    2. Residuos vs Temperatura (Hexbin)
    3. Cobertura por Bins de Temperatura
    4. Anchura por Bins de Temperatura
    5. Diagnóstico Agosto (Día/Noche)
    6. Análisis de Sensibilidad Térmica
    7. Feature Importance (Opcional, si se pasan modelos)

    Args:
        df_diag: DataFrame de diagnóstico.
        temp_col: Nombre de la columna de temperatura (ej. "temp").
        confidence: Nivel de confianza (ej. 0.8).
        fig_prefix, fig_counter, model_tag, subdir: Igual que en standard plots.
        model_low, model_high: (Opcional) Modelos entrenados para Feature Importance.
        feature_names: (Opcional) Lista de nombres de variables.

    Returns:
        int: fig_counter actualizado.
    """
    # Fallback para display
    try:
        from IPython.display import display
    except ImportError:
        def display(x):
            print(x)

    print(f"\n--- Generando diagnósticos CLIMÁTICOS para: {model_tag} ---")

    # 1. Overlay Temperatura (Semana crítica de agosto)
    fig_counter = plot_temp_overlay_week(
        df_diag=df_diag,
        start_date="2024-08-05",  # Ola de calor típica
        end_date="2024-08-11",
        temp_col=temp_col,
        confidence=confidence,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # 2. Residuos vs Temperatura (Sesgo térmico)
    fig_counter = plot_residuals_vs_feature(
        df_diag=df_diag,
        feature_col=temp_col,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
        kind="hex",
    )

    # 3. Cobertura por Bins de Temperatura
    fig_counter = plot_coverage_by_feature_bins(
        df_diag=df_diag,
        feature_col=temp_col,
        target_coverage=confidence,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # 4. Anchura por Bins de Temperatura (Eficiencia térmica)
    fig_counter = plot_width_by_feature_bins(
        df_diag=df_diag,
        feature_col=temp_col,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
    )

    # 5. Diagnóstico específico Agosto (Día/Noche)
    # Nota: Asume que el helper devuelve (fig_counter, stats)
    fig_counter, stats_aug = plot_august_day_night_diagnostics(
        df_diag=df_diag,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
        month=8,
        temp_col=temp_col,
        pred_col="Pred_Central",  # Asumimos nombre estándar
        verbose=False,  # Lo controlamos nosotros abajo
    )
    print("\nEstadísticas Diagnóstico Agosto (Día vs Noche):")
    display(stats_aug)

    # 6. Análisis de Sensibilidad
    fig_counter = plot_temperature_sensitivity_analysis(
        df_diag=df_diag,
        fig_prefix=fig_prefix,
        fig_counter=fig_counter,
        model_tag=model_tag,
        subdir=subdir,
        temp_col=temp_col,
    )

    # 7. Feature Importance (Solo si aplica y se pasan modelos)
    if model_low is not None and model_high is not None and feature_names is not None:
        print("\nGenerando Feature Importance (Pair LGBM)...")
        # Aseguramos que feature_names sea lista
        if not isinstance(feature_names, list):
            feature_names = list(feature_names)

        fig_counter = plot_feature_importance_lgbm_pair(
            model_low=model_low,
            model_high=model_high,
            feature_names=feature_names,
            fig_prefix=fig_prefix,
            fig_counter=fig_counter,
            model_tag=model_tag,
            subdir=subdir,
            top_n=25,
            show=True,
        )

    print(f"\nDiagnósticos completados. Último fig_counter: {fig_counter}")
    return fig_counter


# -------------------------------------------------
# 9) Comparativas O4 vs O5 (Estructural vs Exógeno)
# -------------------------------------------------

def plot_width_comparison(df_comp, start_date, end_date, title):
    """
    Zoom comparativo: Realidad vs Banda O4 vs Banda O5.
    Usa paleta estricta: O4 (Neutral/Gris) vs O5 (Dorado/Relleno oficial).
    """
    subset = df_comp.loc[start_date:end_date]
    if subset.empty:
        print(f"No hay datos para {start_date} - {end_date}")
        return None

    x = _x_dates_for_matplotlib(subset.index)

    fig, ax = plt.subplots(figsize=(15, 6))

    # Banda O4 (Base) - Gris (Neutral), muy transparente para hacer de fondo
    ax.fill_between(
        x, subset["Lower_O4"], subset["Upper_O4"],
        color=COLORS["neutral"], alpha=0.15,
        label="Intervalo O4 (Solo Calendario)"
    )
    # Borde O4 para que se vea un poco
    ax.plot(x, subset["Lower_O4"], color=COLORS["neutral"], lw=0.8, alpha=0.3, ls=":")
    ax.plot(x, subset["Upper_O4"], color=COLORS["neutral"], lw=0.8, alpha=0.3, ls=":")

    # Banda O5 (Exógeno) - Dorado (Interval Fill), estilo oficial del TFG
    ax.fill_between(
        x, subset["Lower_O5"], subset["Upper_O5"],
        color=COLORS["interval_fill"], alpha=0.5,
        label="Intervalo O5 (+Temperatura)"
    )
    # Borde O5
    ax.plot(x, subset["Lower_O5"], color=COLORS["interval_edge"], lw=1, ls="--")
    ax.plot(x, subset["Upper_O5"], color=COLORS["interval_edge"], lw=1, ls="--")

    # Línea Real
    ax.plot(x, subset["Real"], color=COLORS["real"], lw=1.2, label="Demanda observada")

    ax.set_title(title)
    ax.set_ylabel("MW")
    ax.legend(loc="upper right")
    _apply_axes_style(ax)
    plt.tight_layout()

    return fig


def plot_uncertainty_compression_scatter(df_comp, model_tag, fig_name, subdir=None, show=True):
    """
    Gráfico de dispersión 6.4.1: Demanda observada (X) vs Anchura (Y).
    Muestra cómo la temperatura 'comprime' la incertidumbre.

    Incluye recorte dinámico del eje Y al percentil 99 para evitar que
    los outliers extremos (típicos de ACI) distorsionen la escala.
    """
    # Downsampling para evitar saturación visual (5000 puntos máximo)
    df_plot = df_comp.sample(n=min(5000, len(df_comp)), random_state=42)

    fig, ax = plt.subplots(figsize=(10, 7))

    # Cálculo de anchuras
    width_o4 = df_plot["Upper_O4"] - df_plot["Lower_O4"]
    width_o5 = df_plot["Upper_O5"] - df_plot["Lower_O5"]

    # O4: Puntos grises (referencia - el modelo base)
    ax.scatter(
        df_plot["Real"], width_o4,
        alpha=0.25, s=15, color=COLORS["neutral"], label="O4 (Sin Temp)"
    )

    # O5: Puntos azules (el modelo mejorado)
    ax.scatter(
        df_plot["Real"], width_o5,
        alpha=0.4, s=15, color=COLORS["pred"], label="O5 (+ Temp)"
    )

    # --- CORTE DINÁMICO (PERCENTIL 99) ---
    # Combinamos ambas series para encontrar un límite representativo global
    all_widths = np.concatenate([width_o4, width_o5])
    limit_high = np.percentile(all_widths, 99)

    # Fijamos el límite Y con un 10% de margen sobre el p99
    ax.set_ylim(0, limit_high * 1.10)
    # -------------------------------------

    ax.set_title(f"{model_tag}: Compresión de la incertidumbre (Estructural vs Exógeno)")
    ax.set_xlabel("Demanda observada (MW)")
    ax.set_ylabel("Anchura del Intervalo (MW)")
    ax.legend(loc="upper left")

    _apply_axes_style(ax)
    plt.tight_layout()

    save_figure(fig, fig_name, subdir=subdir)
    if show:
        plt.show()
    else:
        plt.close(fig)

def plot_o4_o5_width_hist(df_comp, model_tag, fig_name, subdir=None, show=True):
    """Histograma comparativo de anchuras."""
    w_o4 = df_comp["Upper_O4"] - df_comp["Lower_O4"]
    w_o5 = df_comp["Upper_O5"] - df_comp["Lower_O5"]

    fig, ax = plt.subplots(figsize=(10, 6))

    # O4: Gris
    sns.histplot(w_o4, color=COLORS["neutral"], alpha=0.4, label=f"O4 (Media: {w_o4.mean():.0f} MW)", ax=ax, kde=True)

    # O5: Dorado (Interval Fill) o Verde (Coverage Real)?
    sns.histplot(w_o5, color=COLORS["interval_fill"], alpha=0.6, label=f"O5 (Media: {w_o5.mean():.0f} MW)", ax=ax,
                 kde=True)

    ax.set_title(f"{model_tag}: Reducción de incertidumbre (Histograma de anchuras)")
    ax.set_xlabel("Anchura del intervalo (MW)")
    ax.legend()
    _apply_axes_style(ax)

    save_figure(fig, fig_name, subdir=subdir)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_o4_o5_width_diff_mm(df_comp, model_tag, window, fig_name, subdir=None, show=True):
    """
    Serie temporal de la diferencia de anchura.
    Positivo (Verde) = O5 es mejor (más estrecho).
    Negativo (Rojo) = O5 es peor (más ancho).
    """
    w_o4 = df_comp["Upper_O4"] - df_comp["Lower_O4"]
    w_o5 = df_comp["Upper_O5"] - df_comp["Lower_O5"]

    # Ganancia positiva = O5 es más estrecho
    diff = w_o4 - w_o5
    diff_mm = diff.rolling(window=window, center=True).mean()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(diff_mm.index, diff_mm, color=COLORS["pred"], lw=1.5)

    # Relleno verde (Coverage Real) para ganancia -> "Hemos cubierto mejor/más eficiente"
    ax.fill_between(diff_mm.index, 0, diff_mm, where=(diff_mm > 0),
                    color=COLORS["coverage_real"], alpha=0.2, label="Ganancia (O5 más estrecho)")

    # Relleno rojo (Coverage Target) para pérdida -> "Alerta, intervalo más ancho"
    ax.fill_between(diff_mm.index, 0, diff_mm, where=(diff_mm < 0),
                    color=COLORS["coverage_target"], alpha=0.2, label="Pérdida (O5 más ancho)")

    ax.axhline(0, color=COLORS["real"], lw=1)  # Línea negra en 0
    ax.set_title(f"{model_tag}: Ganancia de incertidumbre (Anchura O4 - Anchura O5) | Media móvil {window}h")
    ax.set_ylabel("Reducción de anchura (MW)")
    ax.legend(loc="upper left")
    _apply_axes_style(ax)

    save_figure(fig, fig_name, subdir=subdir)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_o4_o5_width_mean_by_hour(df_comp, model_tag, fig_name, subdir=None, show=True):
    """Perfil horario medio de la anchura."""
    df = df_comp.copy()
    df["W_O4"] = df["Upper_O4"] - df["Lower_O4"]
    df["W_O5"] = df["Upper_O5"] - df["Lower_O5"]
    df["Hora"] = df.index.hour

    grouped = df.groupby("Hora")[["W_O4", "W_O5"]].mean()

    fig, ax = plt.subplots(figsize=(10, 6))

    # O4: Neutral/Gris
    ax.plot(grouped.index, grouped["W_O4"], marker="o", color=COLORS["neutral"], label="O4 (Base)")

    # O5: Dorado Oscuro (Borde de intervalo) para que se vea bien la línea
    ax.plot(grouped.index, grouped["W_O5"], marker="o", color=COLORS["interval_edge"], label="O5 (+Temp)")

    # Rellenar área de mejora con Verde (éxito)
    ax.fill_between(grouped.index, grouped["W_O4"], grouped["W_O5"],
                    color=COLORS["coverage_real"], alpha=0.15, label="Reducción Incertidumbre")

    ax.set_title(f"{model_tag}: Perfil diario de la anchura media")
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Anchura media (MW)")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    _apply_axes_style(ax)

    save_figure(fig, fig_name, subdir=subdir)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, grouped


def plot_o4_o5_width_hist_p99(
    df_comp: pd.DataFrame,
    *,
    model_tag: str | None = None,
    bins: int = 70,
    percentile: float = 99.0,
    title: str | None = None,
    fig_name: str | None = None,
    subdir: str | None = None,
    show: bool = True,
):
    """
    Histograma de anchuras O4 vs O5 truncado al percentil pXX (p99 por defecto).
    - Usa pXX combinado (O4+O5) para comparar con la misma escala.
    - Recorta al pXX para evitar que los outliers aplasten el gráfico.
    - Reporta cuántos puntos quedan fuera (outliers) en la leyenda.
    """

    # Anchuras
    w_o4 = (df_comp["Upper_O4"] - df_comp["Lower_O4"]).astype(float).dropna()
    w_o5 = (df_comp["Upper_O5"] - df_comp["Lower_O5"]).astype(float).dropna()

    if len(w_o4) == 0 or len(w_o5) == 0:
        raise ValueError("No hay datos suficientes para O4 u O5 (anchuras vacías).")

    # pXX combinado
    w_all = np.concatenate([w_o4.values, w_o5.values])
    x_max = float(np.nanpercentile(w_all, percentile))
    if not np.isfinite(x_max) or x_max <= 0:
        raise ValueError(f"Percentil p{percentile} inválido: {x_max}")

    # Recorte al pXX
    w_o4_clip = w_o4[w_o4 <= x_max]
    w_o5_clip = w_o5[w_o5 <= x_max]

    # Outliers (los cuantificamos, no los escondemos)
    o4_out = int((w_o4 > x_max).sum())
    o5_out = int((w_o5 > x_max).sum())

    # Bins explícitos (evita que la cola “contamine” el binning)
    bin_edges = np.linspace(0, x_max, bins + 1)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        w_o4_clip,
        bins=bin_edges,
        alpha=0.35,
        label=f"O4 (μ={w_o4.mean():,.0f} MW | >p{percentile:.0f}: {o4_out})",
        color=COLORS.get("neutral", "0.6"),
    )
    ax.hist(
        w_o5_clip,
        bins=bin_edges,
        alpha=0.35,
        label=f"O5 (μ={w_o5.mean():,.0f} MW | >p{percentile:.0f}: {o5_out})",
        color=COLORS["interval_fill"],
    )

    ax.set_title(_title(model_tag, title or f"Distribución de anchuras: O4 vs O5 (X truncado al p{percentile:.0f})"))
    ax.set_xlabel("Anchura del intervalo (MW)")
    ax.set_ylabel("Frecuencia")

    _apply_axes_style(ax)

    # IMPORTANTÍSIMO: después del style, para que no te lo pise
    ax.set_xlim(0, x_max)

    ax.legend(loc="upper right", frameon=True)

    # Notita de truncado (opcional, pero queda profesional)
    ax.text(
        0.99, 0.98,
        f"Eje X truncado al p{percentile:.0f} = {x_max:,.0f} MW",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=9
    )

    plt.tight_layout()

    if fig_name:
        save_figure(fig, fig_name, subdir=subdir)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig



from matplotlib.patches import Patch

def add_temperature_zones(ax, *, xlim=(0, 42), show_legend=True):
    # Colores pastel (parecidos a tu ejemplo)
    col_heat = "#cfe8ff"    # azul suave
    col_comf = "#dff5d8"    # verde suave
    col_cool = "#ffd6d6"    # rojo suave
    col_gap  = "#f2f2f2"    # gris muy suave (transiciones)

    # Límites de zonas (ajústalos si quieres)
    heat_a, heat_b = 0, 10
    comf_a, comf_b = 15, 22
    cool_a, cool_b = 26, 45

    # Zonas
    ax.axvspan(heat_a, heat_b, color=col_heat, alpha=0.35, zorder=0)
    ax.axvspan(heat_b, comf_a, color=col_gap,  alpha=0.18, zorder=0)
    ax.axvspan(comf_a, comf_b, color=col_comf, alpha=0.35, zorder=0)
    ax.axvspan(comf_b, cool_a, color=col_gap,  alpha=0.18, zorder=0)
    ax.axvspan(cool_a, cool_b, color=col_cool, alpha=0.35, zorder=0)

    # Líneas de corte (como “marcadores” de zona)
    for x in (heat_b, comf_a, comf_b, cool_a):
        ax.axvline(x, color="0.5", alpha=0.25, linewidth=1.0, zorder=1)

    ax.set_xlim(*xlim)

    if show_legend:
        handles = [
            Patch(facecolor=col_heat, edgecolor="none", alpha=0.35, label="Zona calefacción"),
            Patch(facecolor=col_comf, edgecolor="none", alpha=0.35, label="Zona confort"),
            Patch(facecolor=col_cool, edgecolor="none", alpha=0.35, label="Zona refrigeración"),
        ]
        return handles
    return []



def plot_temperature_sensitivity_two_models(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    label_a: str,
    label_b: str,
    temp_col: str = "temp",
    bin_width: int = 2,
    bin_start: int | None = None,
    bin_end: int | None = None,
    xlim: tuple[float, float] = (0, 42),
    title: str = "Sensibilidad de la incertidumbre frente a la temperatura",
    show: bool = True,
):
    # df_a y df_b deben tener columnas: temp y Width
    a = df_a[[temp_col, "Width"]].dropna().copy()
    b = df_b[[temp_col, "Width"]].dropna().copy()

    tmin = float(min(a[temp_col].min(), b[temp_col].min()))
    tmax = float(max(a[temp_col].max(), b[temp_col].max()))
    if bin_start is None:
        bin_start = int(np.floor(tmin / bin_width) * bin_width)
    if bin_end is None:
        bin_end = int(np.ceil(tmax / bin_width) * bin_width) + bin_width

    bins = list(range(bin_start, bin_end + 1, bin_width))
    a["temp_bin"] = pd.cut(a[temp_col], bins=bins)
    b["temp_bin"] = pd.cut(b[temp_col], bins=bins)

    a_mean = a.groupby("temp_bin", observed=False)["Width"].mean()
    b_mean = b.groupby("temp_bin", observed=False)["Width"].mean()
    mid = [i.mid for i in a_mean.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(mid, a_mean.values, marker="o", linewidth=2.5, label=label_a)
    ax.plot(mid, b_mean.values, marker="o", linewidth=2.5, label=label_b)

    # Zonas
    zone_handles = add_temperature_zones(ax, xlim=xlim, show_legend=True)

    # (opcional) marca T_base
    ax.axvline(18, linestyle="--", alpha=0.5, linewidth=1.5)

    ax.set_title(title)
    ax.set_ylabel("Anchura media del intervalo (MW)")
    ax.set_xlabel("Temperatura (°C)")
    ax.set_xlim(*xlim)
    ax.grid(True, alpha=0.35, linestyle="--")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + zone_handles, labels + [h.get_label() for h in zone_handles],
              loc="upper center", frameon=True)
    plt.tight_layout()

    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
