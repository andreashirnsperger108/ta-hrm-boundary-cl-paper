"""Generate thesis figures and the paper's signed-offset figure.

The four architecture overviews, twelve empirical charts/matrices used in the
thesis, and two additional diagnostic charts are rendered deterministically by
this single script.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs/reports/figures_ueberarbeitet"
DEFAULT_OFFSET_HISTOGRAM = ROOT / "outputs/paper/compmo_validity/offset_histogram.csv"
ORDER = ["Fixed TA-HRM", "ACT Best Quality", "ACT Compute-efficient", "Transformer"]
SHORT = ["Fixed\nTA-HRM", "ACT-Q", "ACT-E", "Trans-\nformer"]
COLORS = ["#4477AA", "#009E9A", "#228833", "#AA5577"]
MARKERS = ["o", "s", "^", "D"]
POLICY_LABELS = {
    ("ta_hrm", "validation_selected"): ORDER[0],
    ("ta_hrm_act", "best_quality"): ORDER[1],
    ("ta_hrm_act", "compute_efficient"): ORDER[2],
    ("transformer", "validation_selected"): ORDER[3],
}
FIGURE_TITLES = {
    "architektur_gemeinsame_module": "Gemeinsame Eingabe, Vorverarbeitung und Ausgabe",
    "architektur_fixed_ta_hrm": "Architektur des Fixed TA-HRM",
    "architektur_ta_hrm_act": "Architektur des TA-HRM-ACT",
    "architektur_transition_transformer": "Architektur des Transition Transformers",
    "figure_1_iid_f1_ap_by_tolerance": "IID: F1 und AP nach zeitlicher Toleranz",
    "figure_2_iid_precision_recall_by_tolerance": "IID: Precision und Recall nach zeitlicher Toleranz",
    "figure_3_iid_error_diagnostics": "IID: Lokalisierungsfehler und Fehler der Grenzanzahl",
    "figure_4_iid_compute_efficiency": "IID: Rechenaufwand und Inferenzleistung",
    "figure_5_iid_act_cycle_distribution": "IID: Verteilung der ausgeführten High-Level-Zyklen",
    "figure_6_iid_quality_latency_tradeoff": "IID: Boundary-Qualität und Latenz",
    "figure_1_iid_vs_cl_quality": "IID und CL: finale Boundary-Qualität",
    "figure_2_cl_test_metrics": "Continual Learning: Endqualität, Vergessen und Transfer",
    "figure_3_compute_efficiency": "IID und CL: Rechenaufwand und Inferenzleistung",
    "figure_4_quality_latency_tradeoff": "IID und CL: Boundary-Qualität und Latenz",
    "matrix_fixed_ta_hrm": "CL-Leistungsmatrix: Fixed TA-HRM",
    "matrix_act_q": "CL-Leistungsmatrix: TA-HRM-ACT (ACT-Q)",
    "matrix_act_e": "CL-Leistungsmatrix: TA-HRM-ACT (ACT-E)",
    "matrix_transformer": "CL-Leistungsmatrix: Transition Transformer",
}

PRIMARY = pd.read_csv(ROOT / "results/primary_results.csv")
TEST = pd.read_csv(ROOT / "results/iid/final_test/aggregate.csv")
TEST["model"] = [
    POLICY_LABELS[(family, policy)] for family, policy in zip(TEST.family, TEST.policy)
]

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT = DEFAULT_OUTPUT_DIR
FILES: dict[str, str] = {}


# Shared layout and export helpers

def fmt(value: float, digits: int = 3) -> str:
    """Format chart labels with the German decimal separator."""
    return f"{value:.{digits}f}".replace(".", ",")


def save(fig, group: str, name: str) -> None:
    """Export one figure and reject labels clipped by its fixed canvas."""
    # Stand-alone PNG/PDF exports require a visible title in addition to the
    # separate figure caption used when a chart is embedded in the thesis.
    fig.suptitle(FIGURE_TITLES[name], y=0.985, fontsize=11)
    folder = OUT / group
    folder.mkdir(parents=True, exist_ok=True)
    # Deliberate physical dimensions and a fixed canvas.  Every visible label must
    # remain inside the canvas; in particular, subplot titles need real headroom.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    tick_labels = {
        label
        for ax in fig.axes
        for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]
    }
    clipped = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text().strip():
            continue
        if text in tick_labels:
            continue
        box = text.get_window_extent(renderer=renderer)
        if box.x0 < 1 or box.y0 < 1 or box.x1 > canvas.width - 1 or box.y1 > canvas.height - 1:
            clipped.append(text.get_text())
    if clipped:
        raise RuntimeError(f"Labels outside canvas in {name}: {clipped}")
    for extension in ("png", "pdf"):
        fig.savefig(
            folder / f"{name}.{extension}",
            dpi=300,
            facecolor="white",
            bbox_inches=None,
        )
    FILES[name] = str((folder / f"{name}.png").relative_to(ROOT))
    plt.close(fig)


def layout(rows: int = 1, columns: int = 1, height: float = 3.3):
    """Create the standard thesis-sized chart canvas."""
    fig, axes = plt.subplots(rows, columns, figsize=(6.65, height), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.21, top=0.89, wspace=0.38, hspace=0.65)
    return fig, axes


def legend(fig, axes, columns: int = 4) -> None:
    """Place the shared model legend below the plotting area."""
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.015),
        ncol=columns, frameon=False, columnspacing=1.1, handlelength=1.7,
    )


def tolerance(ax, prefix: str, ylabel: str) -> None:
    """Draw an IID metric and its cross-seed sample-SD band by frame tolerance."""
    tolerances = [0, 1, 3, 5, 10]
    lower, upper = [], []
    for index, model in enumerate(ORDER):
        summary = TEST[TEST.model == model].set_index("metric")
        mean = np.array([summary.loc[f"{prefix}@{t}", "mean"] for t in tolerances])
        sd = np.array([summary.loc[f"{prefix}@{t}", "sample_std"] for t in tolerances])
        lower.extend(mean - sd)
        upper.extend(mean + sd)
        ax.plot(
            tolerances, mean, color=COLORS[index], marker=MARKERS[index],
            markersize=4, label=SHORT[index].replace("\n", ""), lw=1.6,
            linestyle="--" if index == 2 else "-",
        )
        ax.fill_between(tolerances, mean - sd, mean + sd, color=COLORS[index], alpha=0.12)
    ax.set(xlabel="Toleranz (Frames)", ylabel=ylabel, xticks=tolerances)
    low = float(min(lower))
    high = float(max(upper))
    span = max(high - low, 0.01)
    ymax = min(1.0, high + 0.10 * span) if prefix in {"f1", "ap", "precision", "recall"} else high + 0.10 * span
    ax.set_ylim(max(0, low - 0.08 * span), ymax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 2)))


def bars(ax, means, sd, title: str, digits: int = 3, bottom: float = 0) -> None:
    """Draw model-policy means, SD error bars, and unobstructed value labels."""
    x = np.arange(4)
    means, sd = np.asarray(means), np.asarray(sd)
    ax.bar(x, means, yerr=sd, capsize=3, width=0.65, color=COLORS,
           error_kw={"elinewidth": 1, "capthick": 1})
    low = min(bottom, float(min(means - sd)))
    high = float(max(means + sd))
    span = max(high - low, 0.01)
    ax.set_ylim(low - 0.03 * span if low < 0 else low, high + 0.30 * span)
    ax.set_title(title, pad=6)
    ax.set_xticks(x, SHORT)
    for index, (mean, error) in enumerate(zip(means, sd)):
        ax.annotate(
            fmt(mean, digits), (index, mean + error), xytext=(0, 6),
            textcoords="offset points", ha="center", va="bottom", fontsize=9.5,
        )
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: fmt(value, 3 if high < 0.15 else 2 if high < 2 else 0))
    )

# IID boundary quality and computation figures

def tolerance_pair(name: str, left: tuple[str, str], right: tuple[str, str]) -> None:
    """Plot two IID tolerance metrics with the same four-policy legend."""
    fig, axes = layout(1, 2, 3.35)
    tolerance(axes[0, 0], *left)
    tolerance(axes[0, 1], *right)
    if name == "figure_1_iid_f1_ap_by_tolerance":
        axes[0, 0].set_title("F1 nach Toleranz", pad=8)
        axes[0, 1].set_title("AP nach Toleranz", pad=8)
        fig.subplots_adjust(top=0.82, bottom=0.29)
    else:
        axes[0, 0].set_title("Precision nach Toleranz", pad=8)
        axes[0, 1].set_title("Recall nach Toleranz", pad=8)
        fig.subplots_adjust(top=0.82, bottom=0.29)
    legend(fig, axes[0, 0])
    save(fig, "iid", name)


def iid_figures() -> None:
    """Create the IID figures in the order used in the thesis."""

    # Abbildung 5: IID-F1 und AP in Abhängigkeit von der Toleranz.
    tolerance_pair(
        "figure_1_iid_f1_ap_by_tolerance",
        ("f1", "F1"),
        ("ap", "Average Precision"),
    )

    # Zusatzabbildung 1: IID-Precision und Recall in Abhängigkeit von der Toleranz.
    tolerance_pair(
        "figure_2_iid_precision_recall_by_tolerance",
        ("precision", "Precision"),
        ("recall", "Recall"),
    )

    # Zusatzabbildung 2: IID-Lokalisierungsfehler und Fehler der Grenzanzahl.
    fig, axes = layout(1, 2, 3.8)
    fig.subplots_adjust(top=0.77, bottom=0.28)
    tolerance(axes[0, 0], "localization_mae", "Lokalisierungsfehler (Frames)")
    axes[0, 0].set_title("Lokalisierungsfehler", pad=8)
    summary = TEST[TEST.metric == "mean_boundary_count_error"].set_index("model").loc[ORDER]
    bars(axes[0, 1], summary["mean"], summary.sample_std, "Fehler der Grenzanzahl")
    legend(fig, axes[0, 0])
    save(fig, "iid", "figure_3_iid_error_diagnostics")

    # Abbildung 6: IID-Recheneffizienz der Modell-Policies.
    fig, axes = layout(2, 2, 5.9)
    fig.subplots_adjust(bottom=0.12, top=0.84)
    summary = PRIMARY[PRIMARY.regime == "IID"].set_index("model_policy").loc[ORDER]
    metrics = [
        ("latency_ms_mean", "latency_ms_sample_sd", "Latenz (ms)", 1),
        ("sequences_per_second_mean", "sequences_per_second_sample_sd", "Durchsatz (Sequenzen/s)", 0),
        ("gflops_per_batch_mean", "gflops_per_batch_sample_sd", "Rechenaufwand (GFLOPs/Batch)", 1),
        ("peak_gpu_memory_mib_mean", "peak_gpu_memory_mib_sample_sd", "Maximaler GPU-Speicher (MiB)", 1),
    ]
    for ax, (mean_key, sd_key, title, digits) in zip(axes.flat, metrics):
        bars(ax, summary[mean_key], summary[sd_key], title, digits)
    save(fig, "iid", "figure_4_iid_compute_efficiency")

    # Abbildung 7: Verteilung der durch ACT-Q gewählten High-Level-Zyklen im IID-Test.
    fig, axes = layout(height=3.15)
    ax = axes[0, 0]
    fig.subplots_adjust(top=0.80, bottom=0.27)
    cycle_fractions = np.array(
        [
            [
                TEST[(TEST.model == model) & (TEST.metric == f"fraction_{cycle}_cycles")]["mean"].iloc[0]
                for cycle in [1, 2, 3]
            ]
            for model in ORDER[:3]
        ]
    )
    stacked_base = np.zeros(3)
    for cycle_index, color in enumerate(["#99C7E5", "#E8D080", "#4477AA"]):
        ax.bar(
            np.arange(3), cycle_fractions[:, cycle_index], bottom=stacked_base,
            color=color, width=0.57,
            label=f"{cycle_index + 1} Zyklus" if cycle_index == 0 else f"{cycle_index + 1} Zyklen",
        )
        for model_index, value in enumerate(cycle_fractions[:, cycle_index]):
            if value > 0.04:
                ax.text(
                    model_index, stacked_base[model_index] + value / 2,
                    fmt(value * 100, 1) + " %", ha="center", va="center",
                    fontsize=10, color="white" if cycle_index == 2 else "black",
                )
        stacked_base += cycle_fractions[:, cycle_index]
    ax.set(
        xticks=np.arange(3), xticklabels=["Fixed TA-HRM", "ACT-Q", "ACT-E"],
        ylim=(0, 1.08), ylabel="Anteil der Testsequenzen",
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * 100:.0f} %"))
    legend(fig, ax, 3)
    save(fig, "iid", "figure_5_iid_act_cycle_distribution")

    # Abbildung 8: IID-Qualitäts-Latenz-Kompromiss der Modell-Policies.
    tradeoff(include_cl=False)


def tradeoff(include_cl: bool) -> None:
    """Plot the measured F1@5-versus-latency trade-off with seed variation."""
    fig, axes = layout(1, 2 if include_cl else 1, 3.7)
    fig.subplots_adjust(bottom=0.26, left=0.10, right=0.975, top=0.88, wspace=0.38)
    regimes = ["IID", "Continual Task-IL"] if include_cl else ["IID"]
    for ax, regime in zip(axes.flat, regimes):
        summary = PRIMARY[PRIMARY.regime == regime].set_index("model_policy").loc[ORDER]
        for index, (_, row) in enumerate(summary.iterrows()):
            ax.errorbar(
                row.latency_ms_mean, row.primary_f1_at_5_mean,
                xerr=row.latency_ms_sample_sd, yerr=row.primary_f1_at_5_sample_sd,
                fmt=MARKERS[index], color=COLORS[index], capsize=3, ms=6,
                label=SHORT[index].replace("\n", ""),
            )
        ax.margins(x=0.16, y=0.15)
        ax.set(xlabel="Latenz (ms)", ylabel="F1@5", title="IID" if regime == "IID" else "CL")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt(value, 2)))
    legend(fig, axes[0, 0])
    group = "continual" if include_cl else "iid"
    name = "figure_4_quality_latency_tradeoff" if include_cl else "figure_6_iid_quality_latency_tradeoff"
    save(fig, group, name)

# Continual-learning quality and computation figures

def cl_figures() -> None:
    """Create the figures comparing IID quality with the locked CL protocol."""

    # Abbildung 9: Deskriptiver Vergleich der IID- und CL-Endqualität.
    fig, axes = layout(1, 2, 3.7)
    fig.subplots_adjust(bottom=0.2, top=0.80)
    for ax, regime in zip(axes.flat, ["IID", "Continual Task-IL"]):
        summary = PRIMARY[PRIMARY.regime == regime].set_index("model_policy").loc[ORDER]
        bars(
            ax, summary.primary_f1_at_5_mean, summary.primary_f1_at_5_sample_sd,
            "IID" if regime == "IID" else "CL", 3, 0.70,
        )
        ax.set_ylabel("F1@5" if regime == "IID" else "Final Average F1@5")
    save(fig, "continual", "figure_1_iid_vs_cl_quality")

    # Abbildung 10: Continual-Learning-Metriken auf der festgeschriebenen Testtrajektorie.
    fig, axes = layout(2, 2, 6.0)
    fig.subplots_adjust(bottom=0.12, top=0.84)
    summary = PRIMARY[PRIMARY.regime == "Continual Task-IL"].set_index("model_policy").loc[ORDER]
    metrics = [
        ("primary_f1_at_5_mean", "primary_f1_at_5_sample_sd", "Final Average F1@5", 0.88),
        ("average_forgetting_mean", "average_forgetting_sample_sd", "Average Forgetting", 0),
        ("backward_transfer_mean", "backward_transfer_sample_sd", "Backward Transfer", 0),
        ("forward_transfer_mean", "forward_transfer_sample_sd", "Forward Transfer", 0.4),
    ]
    for ax, (mean_key, sd_key, title, low) in zip(axes.flat, metrics):
        bars(ax, summary[mean_key], summary[sd_key], title, 3, low)
        if low == 0:
            ax.axhline(0, color=".4", lw=0.6)
    save(fig, "continual", "figure_2_cl_test_metrics")

    # Abbildung 15: Recheneffizienz der Modell-Policies in IID und CL.
    fig, axes = layout(2, 2, 6.0)
    fig.subplots_adjust(bottom=0.17, top=0.84)
    metrics = [
        ("latency_ms_mean", "latency_ms_sample_sd", "Latenz (ms)"),
        ("sequences_per_second_mean", "sequences_per_second_sample_sd", "Durchsatz (Sequenzen/s)"),
        ("gflops_per_batch_mean", "gflops_per_batch_sample_sd", "Rechenaufwand (GFLOPs/Batch)"),
        ("peak_gpu_memory_mib_mean", "peak_gpu_memory_mib_sample_sd", "Maximaler GPU-Speicher (MiB)"),
    ]
    for ax, (mean_key, sd_key, title) in zip(axes.flat, metrics):
        high = 0
        for delta, regime in [(-0.18, "IID"), (0.18, "Continual Task-IL")]:
            summary = PRIMARY[PRIMARY.regime == regime].set_index("model_policy").loc[ORDER]
            ax.bar(
                np.arange(4) + delta, summary[mean_key], yerr=summary[sd_key],
                width=0.34, color=COLORS, hatch="//" if delta > 0 else "",
                edgecolor=".3", lw=0.4, capsize=2,
                label="CL" if delta > 0 else "IID", alpha=0.65 if delta > 0 else 1,
            )
            high = max(high, float(max(summary[mean_key] + summary[sd_key])))
        ax.set_xticks(np.arange(4), SHORT)
        ax.set(title=title, ylim=(0, high * 1.18))
    legend(fig, axes[0, 0], 2)
    save(fig, "continual", "figure_3_compute_efficiency")

    # Abbildung 16: Qualitäts-Latenz-Kompromiss der finalen IID- und CL-Policies.
    tradeoff(include_cl=True)

# Architecture diagrams and their shared drawing primitives

def canvas(height: float):
    """Provide a title margin above an architecture diagram."""
    fig = plt.figure(figsize=(6.65, height + 0.4))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.87])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return fig, ax


def box(ax, x: float, y: float, width: float, height: float,
        text: str, face: str = "#E7EEF5", size: float = 10) -> None:
    """Draw a consistently styled module with centered text."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.009,rounding_size=0.012",
            facecolor=face, edgecolor="#53616E", lw=0.8,
        )
    )
    ax.text(x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=size, linespacing=1.2)


def arrow(ax, start, end, text: str | None = None, radius: float = 0) -> None:
    """Connect two modules without covering their labels."""
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=10, lw=1,
            color="#465460", connectionstyle=f"arc3,rad={radius}",
        )
    )
    if text:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + 0.025,
            text, fontsize=9.5, ha="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )


def architectures() -> None:
    """Draw the shared processing chain and each model-specific architecture."""

    # Abbildung 1: Gemeinsame Eingabe, Vorverarbeitung und Ausgabe der drei Modelle.
    fig, ax = canvas(2.9)
    modules = [
        (0.03, 0.67, "CompMo-Eingabe\n22 Gelenke × 3 Koordinaten"),
        (0.56, 0.67, "Kinematische Merkmale\nPosition, Geschwindigkeit,\nBeschleunigung · 198 Kanäle"),
        (0.56, 0.36, "Multi-Scale-Stem\nFaltung: 3 / 9 / 21\nModellbreite: 192"),
        (0.03, 0.36, "Modellspezifischer Sequenzkern\nFixed / ACT / Transformer"),
        (0.03, 0.05, "Transition-Extraktor\nund Boundary-Head"),
        (0.56, 0.05, "Grenzwahrscheinlichkeiten\n→ Schwelle + Mindestabstand\n→ diskrete Bewegungsgrenzen"),
    ]
    for x, y, text in modules:
        box(ax, x, y, 0.40, 0.22, text,
            "#F1F1F1" if "Sequenzkern" in text else "#E7EEF5")
    connections = [
        ((0.44, 0.78), (0.55, 0.78)),
        ((0.76, 0.66), (0.76, 0.59)),
        ((0.55, 0.47), (0.44, 0.47)),
        ((0.23, 0.35), (0.23, 0.28)),
        ((0.44, 0.16), (0.55, 0.16)),
    ]
    for start, end in connections:
        arrow(ax, start, end)
    save(fig, "architekturen", "architektur_gemeinsame_module")

    # Abbildung 2: Architektur des Fixed TA-HRM.
    fig, ax = canvas(3.0)
    box(ax, 0.08, 0.76, 0.84, 0.18,
        "Eingabe → gemeinsame Merkmalsbildung und Stem\nBasisrepräsentation mit 192 Merkmalen")
    box(ax, 0.08, 0.39, 0.84, 0.25,
        "Hierarchischer Sequenzkern · drei High-Level-Zyklen\n"
        "Pro Zyklus: zwei schnelle und ein langsames Update\n"
        "Schnell: Frameauflösung · langsam: Stride 16\n"
        "Dieselben Gewichte in allen drei Zyklen", "#E7F1E7")
    box(ax, 0.08, 0.05, 0.84, 0.20,
        "Zustände aus Zyklus 3 → Transition-Extraktor + Boundary-Head\n"
        "Grenzwahrscheinlichkeiten → kalibrierter Ereignisdecoder\n"
        "Ausgabe: diskrete Bewegungsgrenzen")
    arrow(ax, (0.5, 0.75), (0.5, 0.65))
    arrow(ax, (0.5, 0.38), (0.5, 0.26))
    save(fig, "architekturen", "architektur_fixed_ta_hrm")

    # Abbildung 3: Architektur des TA-HRM-ACT mit adaptiver Tiefenwahl.
    fig, ax = canvas(4.15)
    box(ax, 0.13, 0.84, 0.74, 0.13, "Eingabe → gemeinsame Merkmalsbildung und Stem")
    box(ax, 0.13, 0.64, 0.74, 0.14,
        "Ein High-Level-Zyklus: zwei schnelle + ein langsames Update\n"
        "Boundary-Vorhersage und langsamer Zustand", "#FFF1D8", 9.8)
    box(ax, 0.13, 0.39, 0.74, 0.17,
        "Langsamen Zustand maskiert über die Zeit mitteln\n"
        "Q-Head: 192 → 2 Ausgaben (386 Parameter)\n"
        "Softmax liefert Halt- und Fortsetzungswahrscheinlichkeit", "#FFF1D8", 10)
    box(ax, 0.13, 0.15, 0.74, 0.15,
        "Halt-Schwelle überschritten oder Zyklus 3 erreicht?\n"
        "Ja: Boundary-Vorhersage dieses Zyklus verwenden\n"
        "Nein: nächsten High-Level-Zyklus ausführen", "#FFF1D8")
    arrow(ax, (0.5, 0.83), (0.5, 0.79))
    arrow(ax, (0.5, 0.63), (0.5, 0.57))
    arrow(ax, (0.5, 0.38), (0.5, 0.31))
    # Continue branch goes outside the boxes, without crossing their text.
    ax.plot([0.88, 0.95, 0.95, 0.88], [0.20, 0.20, 0.71, 0.71], color="#465460", lw=1)
    arrow(ax, (0.95, 0.71), (0.88, 0.71))
    ax.text(0.965, 0.46, "weiter", rotation=90,
            ha="center", va="center", fontsize=9.5)
    ax.text(0.5, 0.04, "Gewählte Vorhersage → Ereignisdecoder → Bewegungsgrenzen",
            ha="center", va="center", fontsize=10)
    arrow(ax, (0.5, 0.14), (0.5, 0.075))
    save(fig, "architekturen", "architektur_ta_hrm_act")

    # Abbildung 4: Architektur des Transition Transformers.
    fig, ax = canvas(3.0)
    box(ax, 0.08, 0.76, 0.84, 0.18,
        "Eingabe → gemeinsame Merkmalsbildung und Stem\nBasisrepräsentation mit 192 Merkmalen")
    box(ax, 0.08, 0.39, 0.84, 0.25,
        "Drei aufeinanderfolgende Attention-SwiGLU-Blöcke\n"
        "6 Köpfe · Fenster 256 · SwiGLU-Dimension 768\n"
        "Dropout 0,1 · separate Gewichte je Block\n"
        "Ein Durchlauf, keine rekurrenten High-Level-Zyklen", "#EEE9F5")
    box(ax, 0.08, 0.05, 0.84, 0.20,
        "Finale Repräsentation → Transition-Extraktor + Boundary-Head\n"
        "Grenzwahrscheinlichkeiten → kalibrierter Ereignisdecoder\n"
        "Ausgabe: diskrete Bewegungsgrenzen")
    arrow(ax, (0.5, 0.75), (0.5, 0.65))
    arrow(ax, (0.5, 0.38), (0.5, 0.26))
    save(fig, "architekturen", "architektur_transition_transformer")

# Task-incremental performance matrices

def plot_matrix(name: str, matrix_data: dict) -> None:
    """Draw one five-stage by four-task F1@5 performance matrix."""
    mean = np.asarray(matrix_data["mean"], dtype=float)
    sample_sd = np.asarray(matrix_data["sample_sd"], dtype=float)
    assert mean.shape == sample_sd.shape == (5, 4)
    assert np.isfinite(mean).all() and np.isfinite(sample_sd).all()

    fig, axes = layout(height=3.15)
    ax = axes[0, 0]
    fig.subplots_adjust(left=0.20, right=0.975, top=0.72, bottom=0.04)
    ax.imshow(mean, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(
        range(4),
        ["T1\nFortbewegung", "T2\nHaltung", "T3\nObjektinteraktion", "T4\nSport / Gesten"],
    )
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0, pad=6)
    ax.set_yticks(
        range(5),
        ["Initialisierung", "nach Task 1", "nach Task 2", "nach Task 3", "nach Task 4"],
    )
    for stage in range(5):
        for task in range(4):
            ax.text(
                task, stage, fmt(mean[stage, task], 4),
                ha="center", va="center", fontsize=11,
                color="white" if mean[stage, task] > 0.65 else "black",
            )
    for boundary in np.arange(0.5, 4.5, 1):
        ax.axhline(boundary, color="white", lw=1)
    for boundary in np.arange(0.5, 3.5, 1):
        ax.axvline(boundary, color="white", lw=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "matrizen", f"matrix_{name}")


def matrices() -> None:
    """Use the versioned, seed-aggregated values for all four CL matrices."""
    matrix_data = json.loads(
        (ROOT / "figure_data/figure_matrices.json").read_text(encoding="utf-8")
    )

    # Abbildung 11: Gemittelte CL-Leistungsmatrix des Fixed TA-HRM.
    plot_matrix("fixed_ta_hrm", matrix_data["fixed_ta_hrm"])

    # Abbildung 12: Gemittelte CL-Leistungsmatrix für TA-HRM-ACT (ACT-Q).
    plot_matrix("act_q", matrix_data["act_q"])

    # Abbildung 13: Gemittelte CL-Leistungsmatrix für TA-HRM-ACT (ACT-E).
    plot_matrix("act_e", matrix_data["act_e"])

    # Abbildung 14: Gemittelte CL-Leistungsmatrix des Transition Transformers.
    plot_matrix("transformer", matrix_data["transformer"])

    (OUT / "matrizen/werte.json").write_text(
        json.dumps(matrix_data, indent=2), encoding="utf-8"
    )


def paper_iid_signed_offsets(source: Path, target: Path) -> None:
    """Reproduce the vector figure included in paper/figures from audit counts."""
    import reportlab
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    names = ("Fixed TA-HRM", "ACT-Q", "ACT-E", "Transformer")
    counts: dict[str, dict[int, int]] = {name: {} for name in names}
    with source.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if (row["regime"], row["scope"], row["seed"]) != ("IID", "all", "pooled"):
                continue
            policy = row["policy"]
            offset = float(row["signed_offset_frames"])
            count = int(row["count"])
            if policy not in counts or not offset.is_integer() or offset in counts[policy] or count <= 0:
                raise ValueError(f"Unexpected IID pooled offset row: {row}")
            counts[policy][int(offset)] = count
    if any(set(values) != set(range(-5, 6)) for values in counts.values()):
        raise ValueError("Expected complete IID pooled counts at each offset from -5 to +5")

    if target.exists():
        raise FileExistsError(f"Choose a fresh output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    vera = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont("PlotSans", str(vera)))
    c = canvas.Canvas(str(target), pagesize=(436, 200), invariant=1, initialFontName="PlotSans")
    c.setTitle("Signed offsets of matched IID boundaries")
    # Match the policy colors in the paper's quality--latency figure (Figure 4).
    palette = ("#27628F", "#6B4C9A", "#2B8652", "#B85142")
    left, bottom, width, height = 50, 38, 364, 111

    def xy(offset, share):
        return left + (offset + 5) * width / 10, bottom + (math.log10(share) + 2.4) * height / 4.4

    c.setFont("PlotSans", 9)
    for level in (.01, .1, 1, 10, 100):
        _, y = xy(0, level)
        c.setStrokeColor(colors.HexColor("#DDDDDD"))
        c.line(left, y, left + width, y)
        c.setFillColor(colors.black)
        c.drawRightString(left - 7, y - 3, f"{level:g}")
    for offset in range(-5, 6):
        x, _ = xy(offset, 1)
        c.drawCentredString(x, bottom - 13, str(offset))
    c.drawCentredString(left + width / 2, 9, "Predicted minus reference transition (frames)")
    c.saveState()
    c.translate(12, bottom + height / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, "Matched detections (%)")
    c.restoreState()

    for i, (name, color) in enumerate(zip(names, palette, strict=True)):
        shade = colors.HexColor(color)
        c.setStrokeColor(shade)
        c.setFillColor(shade)
        c.setLineWidth(1.55)
        c.setDash(([], [4, 2], [1, 2], [6, 2, 1, 2])[i])
        values = counts[name]
        total = sum(values.values())
        points = [xy(offset, count * 100 / total) for offset, count in sorted(values.items())]
        path = c.beginPath()
        path.moveTo(*points[0])
        for point in points[1:]:
            path.lineTo(*point)
        c.drawPath(path)
        x = 33 + 103 * i
        c.line(x, 176, x + 17, 176)
        c.setFillColor(colors.black)
        c.drawString(x + 21, 173, name)
    c.showPage()
    c.save()


def parse_args() -> argparse.Namespace:
    """Read the optional output directory for all PNG/PDF exports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory for generated PNG, PDF and manifests",
    )
    parser.add_argument("--paper-offset-only", action="store_true", help="Render only the paper offset PDF")
    parser.add_argument(
        "--offset-histogram", type=Path, default=DEFAULT_OFFSET_HISTOGRAM,
        help="CompMo validity audit offset histogram used with --paper-offset-only",
    )
    return parser.parse_args()


def main() -> None:
    """Build every thesis figure and the two supplementary IID diagnostics."""
    global OUT
    args = parse_args()
    OUT = args.output_dir.resolve()
    if args.paper_offset_only:
        target = OUT / "iid_signed_offsets.pdf"
        paper_iid_signed_offsets(args.offset_histogram, target)
        print(target)
        return
    architectures()
    iid_figures()
    cl_figures()
    matrices()
    (OUT / "dateien.json").write_text(json.dumps(FILES, indent=2), encoding="utf-8")
    print(f"{len(FILES)} figures generated as PNG + PDF: {OUT}")


if __name__ == "__main__":
    main()
