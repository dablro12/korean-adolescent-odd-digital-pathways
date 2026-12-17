#!/usr/bin/env python3
"""
Task 4 (Gate 4): International-Journal Pure English SCI Figures (Fig 1-4 & Fig S1-S4)
and Panel Source Data CSVs (figures/source_data/*.csv).

Follows docs/superpowers/specs/2026-12-15-odd-psu-final-publication-design.md (Section 6.1)
and sci-figure SKILL.md guidelines:
- Pure English labels, zero Hangul, zero slide callout boxes, zero commentary arrows.
- Liberation Sans registered from /usr/share/fonts/truetype/liberation2/LiberationSans-*.ttf.
- Editable PDF (pdf.fonttype = 42, zero Type 3 fonts), editable SVG (svg.fonttype = 'none'),
  and 600 DPI white-flattened RGB PNG (dpi=(600.05, 600.05)).
- Okabe-Ito colorblind-safe dual encoding (#D55E00 solid + square vs #0072B2 dashed + circle,
  #009E73, #595959) with grayscale legibility.
- Exact fixed journal canvas dimensions (7.09 in = 180 mm double-column width) with safe
  inner whitespace margins so check_diagram_edges.py --strict passes with 0 findings.
"""

from __future__ import annotations

import glob
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


import argparse
import os
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("ODD_OUTPUT_DIR", str(REPO_ROOT / "outputs")))
ARTIFACTS_DIR = OUT_ROOT / "artifacts_ml"
TABLES_DIR = OUT_ROOT / "tables"
DATA_DIR = OUT_ROOT / "processed"
FIGURES_DIR = OUT_ROOT / "figures"
SOURCE_DATA_DIR = FIGURES_DIR / "source_data"

# Okabe-Ito colorblind-safe palette
VERMILION = "#D55E00"
BLUE = "#0072B2"
BLUISH_GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
SKY_BLUE = "#56B4E9"
MUTED_GREY = "#595959"
LIGHT_GREY = "#B0B0B0"
DARK_INK = "#1F242B"


def configure_matplotlib() -> None:
    for pattern in (
        "/usr/share/fonts/truetype/liberation2/LiberationSans-*.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-*.ttf",
    ):
        for fp in sorted(glob.glob(pattern)):
            fm.fontManager.addfont(fp)
    avail = {f.name for f in fm.fontManager.ttflist}
    primary_sans = "Liberation Sans" if "Liberation Sans" in avail else ("Arial" if "Arial" in avail else "DejaVu Sans")

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [primary_sans, "Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": primary_sans,
            "mathtext.it": f"{primary_sans}:italic",
            "mathtext.bf": f"{primary_sans}:bold",
            "mathtext.cal": f"{primary_sans}:italic",
            "mathtext.sf": primary_sans,
            "mathtext.tt": primary_sans,
            "mathtext.default": "it",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 6.8,
            "axes.titlesize": 7.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": DARK_INK,
            "axes.labelcolor": DARK_INK,
            "xtick.color": DARK_INK,
            "ytick.color": DARK_INK,
            "text.color": DARK_INK,
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


def style_sci_axis(ax: plt.Axes, grid_y: bool = False, grid_x: bool = False) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
        spine.set_edgecolor(DARK_INK)
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        top=False,
        right=False,
        left=True,
        bottom=True,
        length=2.8,
        width=0.7,
        pad=2.2,
        colors=DARK_INK,
    )
    if grid_y:
        ax.yaxis.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", zorder=0)
    if grid_x:
        ax.xaxis.grid(True, linestyle=":", linewidth=0.45, color="#D8DCE2", zorder=0)
    ax.set_axisbelow(True)


def export_figure_bundle(fig: plt.Figure, stem: str, alias_stems: List[str] | None = None) -> Dict[str, Path]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    svg_path = FIGURES_DIR / f"{stem}.svg"
    png_path = FIGURES_DIR / f"{stem}.png"

    fig.savefig(pdf_path, format="pdf", facecolor="white", edgecolor="white")
    fig.savefig(svg_path, format="svg", facecolor="white", edgecolor="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="white", edgecolor="white", transparent=False)
    buf.seek(0)
    with Image.open(buf) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
            white_bg.paste(rgba, mask=rgba.split()[3])
            rgb = white_bg
        else:
            rgb = im.convert("RGB")
        # Guarantee borders have at least 8 px pure white pad while preserving exact canvas size
        arr = np.array(rgb)
        if (arr[:4, :, :].min() < 250 or arr[-4:, :, :].min() < 250
                or arr[:, :4, :].min() < 250 or arr[:, -4:, :].min() < 250):
            raise RuntimeError(f"Edge clipping detected during export of {stem}.png! Adjust axes margins.")
        rgb.save(png_path, format="PNG", dpi=(600.05, 600.05))

    if alias_stems:
        import shutil
        for astem in alias_stems:
            for ext, src_p in ((".pdf", pdf_path), (".svg", svg_path), (".png", png_path)):
                shutil.copy2(src_p, FIGURES_DIR / f"{astem}{ext}")

    plt.close(fig)
    return {"pdf": pdf_path, "svg": svg_path, "png": png_path}


def fmt_p(p: float, prefix: str = "P") -> str:
    if p < 0.001:
        return f"{prefix} < 0.001"
    return f"{prefix} = {p:.3f}"


# ==============================================================================
# Fig 1: Clean Monochrome Workflow Diagram (Reference Paper Style)
# ==============================================================================
def build_fig1() -> None:
    with open(DATA_DIR / "codebook_15vars.json", encoding="utf-8") as f:
        cb = json.load(f)
    with open(ARTIFACTS_DIR / "logistic_model_diagnostics.json", encoding="utf-8") as f:
        diag = json.load(f)

    src = cb["source_dataset"]
    n_total = int(src["n_total"])
    n_odd = int(src["n_odd_cp_total"])
    n_curr = int(src["n_odd_current"])
    n_past = int(src["n_odd_past_only"])
    n_ctrl_total = int(src["n_non_odd_total"])
    n_cc = int(src["n_complete_case_logistic"])
    n_miss_pedu = int(src["n_missing_parent_edu_college"])
    n_ctrl_cc = int(src["n_non_odd_complete_case"])
    prev_total = float(src["odd_prevalence_pct_total"])
    prev_cc = float(src["odd_prevalence_pct_complete_case"])

    fig = plt.figure(figsize=(7.09, 3.75), facecolor="white")
    ax = fig.add_axes([0.02, 0.025, 0.96, 0.95])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body_lines: List[str],
        face_color: str = "#FFFFFF",
        edge_color: str = DARK_INK,
        lw: float = 0.85,
        linestyle: str = "-",
        title_size: float = 6.8,
        body_size: float = 6.1,
        rounded: bool = False,
    ) -> None:
        if rounded:
            patch = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.004,rounding_size=0.018",
                linewidth=lw,
                edgecolor=edge_color,
                facecolor=face_color,
                linestyle=linestyle,
                zorder=2,
            )
        else:
            patch = mpatches.Rectangle(
                (x, y),
                w,
                h,
                linewidth=lw,
                edgecolor=edge_color,
                facecolor=face_color,
                linestyle=linestyle,
                zorder=2,
            )
        ax.add_patch(patch)
        if body_lines:
            title_y = y + h * 0.72 if len(body_lines) == 1 else y + h - 0.032
            ax.text(
                x + w / 2.0,
                title_y,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=DARK_INK,
                zorder=3,
            )
            body_y = (y + 0.008 + (title_y - 0.018)) / 2.0
            ax.text(
                x + w / 2.0,
                body_y,
                "\n".join(body_lines),
                ha="center",
                va="center",
                fontsize=body_size,
                color=DARK_INK,
                linespacing=1.24,
                zorder=3,
            )
        else:
            ax.text(
                x + w / 2.0,
                y + h / 2.0,
                title,
                ha="center",
                va="center",
                fontsize=title_size,
                fontweight="bold",
                color=DARK_INK,
                zorder=3,
            )

    def draw_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        lw: float = 0.85,
        ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=3.6,head_width=2.3",
            mutation_scale=1.0,
            linewidth=lw,
            linestyle=ls,
            color=DARK_INK,
            shrinkA=0,
            shrinkB=0,
            zorder=4,
        )
        ax.add_patch(arr)

    # Top centered cohort & 15-predictor specification box
    draw_box(
        0.13,
        0.790,
        0.74,
        0.180,
        "Adolescent ODD Survey Cohort & Candidate Multidomain Predictors (NMHSK-CA 2022)",
        [
            f"Adolescents aged 12–17 years (N = {n_total:,}) | Outcome: Lifetime DSM-5 ODD (n = {n_odd}, {prev_total:.1f}%)",
            "15 Independent Predictors: PSU, 4 Screen Times (Educational, Gaming, Video, SNS),",
            "School & Cyber Violence (Vic/Perp), Parental Education, Income, Age, Sex, Academic Decline & Tier",
        ],
        face_color="#FFFFFF",
        lw=0.95,
        title_size=6.85,
        body_size=5.85,
    )

    # Stem from Cohort box down into Step 1 and Step 3
    ax.plot([0.50, 0.50], [0.790, 0.752], color=DARK_INK, linewidth=0.9, zorder=3)
    ax.plot([0.164, 0.836], [0.752, 0.752], color=DARK_INK, linewidth=0.9, zorder=3)
    draw_arrow(0.164, 0.752, 0.164, 0.715)
    draw_arrow(0.836, 0.752, 0.836, 0.715)

    # =========================================================================
    # STEP 1 (Left Column): Machine Learning ODD Prediction (All 15 Predictors)
    # =========================================================================
    draw_box(
        0.012,
        0.170,
        0.304,
        0.542,
        "",
        [],
        face_color="#FFFFFF",
        lw=0.95,
        rounded=True,
    )
    ax.text(
        0.164,
        0.678,
        "Step 1. Machine Learning Model",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=DARK_INK,
    )
    draw_box(
        0.028,
        0.525,
        0.272,
        0.118,
        "Nested 5×5-Fold Cross-Validation",
        [
            f"Full cohort (N = {n_total:,}; ODD = 5.2%)",
            "All 15 predictors included",
        ],
        face_color="#EBEBEB",
        title_size=6.15,
        body_size=5.65,
    )
    draw_arrow(0.164, 0.525, 0.164, 0.485)
    draw_box(
        0.028,
        0.355,
        0.272,
        0.128,
        "8 Supervised Classifiers",
        [
            "CatBoost, Logistic Regression,",
            "Random Forest, XGBoost, and 4 others",
        ],
        face_color="#FFFFFF",
        title_size=6.15,
        body_size=5.65,
    )
    draw_arrow(0.164, 0.355, 0.164, 0.315)
    draw_box(
        0.028,
        0.195,
        0.272,
        0.118,
        "Out-of-Fold Performance",
        [
            "AUROC, AUPRC, Confusion Matrix,",
            "Accuracy, Sensitivity, Specificity, F1",
        ],
        face_color="#F8F8F8",
        title_size=6.15,
        body_size=5.60,
    )

    # Horizontal arrow Step 1 -> Step 2
    draw_arrow(0.320, 0.440, 0.344, 0.440, lw=0.95)

    # =========================================================================
    # STEP 2 (Center Column): Best-Model SHAP & Interaction Screening
    # =========================================================================
    draw_box(
        0.348,
        0.170,
        0.304,
        0.542,
        "",
        [],
        face_color="#FFFFFF",
        lw=0.95,
        rounded=True,
    )
    ax.text(
        0.500,
        0.678,
        "Step 2. SHAP Analysis",
        ha="center",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=DARK_INK,
    )
    draw_box(
        0.364,
        0.525,
        0.272,
        0.118,
        "Best Classifier (CatBoost)",
        [
            "Post-hoc Out-of-Fold TreeSHAP",
            "across all 15 predictors",
        ],
        face_color="#EBEBEB",
        title_size=6.15,
        body_size=5.65,
    )
    draw_arrow(0.500, 0.525, 0.500, 0.485)
    draw_box(
        0.364,
        0.355,
        0.272,
        0.128,
        "Global Predictor Ranking",
        [
            "Rank #1: PSU | Rank #3: Educational screen",
            "Top-7 core predictors identified",
        ],
        face_color="#FFFFFF",
        title_size=6.15,
        body_size=5.60,
    )
    draw_arrow(0.500, 0.355, 0.500, 0.315)
    draw_box(
        0.364,
        0.195,
        0.272,
        0.118,
        "Pairwise Interaction Screening",
        [
            "Educational screen × Parental education,",
            "Academic decline, School violence",
        ],
        face_color="#F8F8F8",
        title_size=6.15,
        body_size=5.60,
    )

    # Horizontal arrow Step 2 -> Step 3
    draw_arrow(0.656, 0.440, 0.680, 0.440, lw=0.95)

    # =========================================================================
    # STEP 3 (Right Column): 10:1 EPV Logistic Regression & 95% CI Line Plots
    # =========================================================================
    draw_box(
        0.684,
        0.170,
        0.304,
        0.542,
        "",
        [],
        face_color="#FFFFFF",
        lw=0.95,
        rounded=True,
    )
    ax.text(
        0.836,
        0.678,
        "Step 3. Logistic Regression (10:1 Rule)",
        ha="center",
        va="center",
        fontsize=6.65,
        fontweight="bold",
        color=DARK_INK,
    )
    draw_box(
        0.700,
        0.525,
        0.272,
        0.118,
        "Model 1: Main Effects (k = 7)",
        [
            f"Complete cases (N = {n_cc:,}; ODD = {n_odd})",
            "7 core predictors tested (EPV = 25.3)",
        ],
        face_color="#EBEBEB",
        title_size=6.10,
        body_size=5.60,
    )
    draw_arrow(0.836, 0.525, 0.836, 0.485)
    draw_box(
        0.700,
        0.355,
        0.272,
        0.128,
        "Model 2: Interaction Model (k = 10)",
        [
            "Null income omitted (EPV = 17.7)",
            "+ Educational screen ≥3h × 3 modifiers",
        ],
        face_color="#FFFFFF",
        title_size=6.10,
        body_size=5.60,
    )
    draw_arrow(0.836, 0.355, 0.836, 0.315)
    draw_box(
        0.700,
        0.195,
        0.272,
        0.118,
        "Interaction Line Plots (95% CI)",
        [
            "Predicted ODD probability curves (%)",
            "across 4 educational screen-time levels",
        ],
        face_color="#F8F8F8",
        title_size=6.10,
        body_size=5.55,
    )

    # =========================================================================
    # Bottom Full-Width Sensitivity / Ablation Bar Spanning Step 1 & Step 3
    # =========================================================================
    draw_arrow(0.164, 0.170, 0.164, 0.132, lw=0.85, ls="--")
    draw_arrow(0.836, 0.170, 0.836, 0.132, lw=0.85, ls="--")
    draw_box(
        0.012,
        0.028,
        0.976,
        0.100,
        "Sensitivity & Ablation Study: With PSU (w/ PSU) vs. Without PSU (w/o PSU)",
        [
            "Evaluates incremental predictive value of PSU in Step 1 ML (15 vs. 14 predictors) and independence of educational screen interactions in Step 3 Logistic Regression",
        ],
        face_color="#EBEBEB",
        lw=0.9,
        title_size=6.35,
        body_size=5.60,
    )

    # Save source data CSV for Fig 1
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    fig1_rows = [
        {"panel": "a", "node_id": "survey_total", "label": "National Youth Mental Health Survey (aged 12-17 y)", "n_total": n_total, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_total, "epv": np.nan},
        {"panel": "a", "node_id": "track1_ml_cohort", "label": "Track 1 Full ML Analytic Cohort (current=115, past_only=62)", "n_total": n_total, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_total, "epv": np.nan},
        {"panel": "a", "node_id": "excluded_missing_parent_edu", "label": "Missing Both Parents Education Excluded in Track 2", "n_total": n_miss_pedu, "n_odd_cp": 0, "odd_prevalence_pct": 0.0, "epv": np.nan},
        {"panel": "a", "node_id": "track2_complete_case", "label": "Track 2 Complete-Case Logistic Cohort (100% ODD preserved)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": np.nan},
        {"panel": "b", "node_id": "Model_1", "label": "Model 1 Main Effects (with household income)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_1"]["EPV"]},
        {"panel": "b", "node_id": "Model_1_noinc", "label": "Model 1_noinc (household income p=0.543 removed)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_1_noinc"]["EPV"]},
        {"panel": "b", "node_id": "Model_1_plus", "label": "Model 1+ (adds recent academic decline)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_1_plus"]["EPV"]},
        {"panel": "b", "node_id": "Model_2A", "label": "Model 2A (x Parental highest education)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_2A"]["EPV"]},
        {"panel": "b", "node_id": "Model_2B", "label": "Model 2B (x Recent academic decline)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_2B"]["EPV"]},
        {"panel": "b", "node_id": "Model_2C", "label": "Model 2C (x School violence victimization)", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_2C"]["EPV"]},
        {"panel": "b", "node_id": "Model_2D", "label": "Model 2D Joint 3-Interaction Model", "n_total": n_cc, "n_odd_cp": n_odd, "odd_prevalence_pct": prev_cc, "epv": diag["models"]["Model_2D"]["EPV"]},
    ]
    pd.DataFrame(fig1_rows).to_csv(SOURCE_DATA_DIR / "Fig1_source_data.csv", index=False)

    export_figure_bundle(fig, "Fig1_StudyFlow_and_Analytic_Architecture")


# ==============================================================================
# Fig 2: Primary 15-Predictor Out-of-Fold ROC, PR, and Confusion Matrices (Zero w/o PSU)
# ==============================================================================
def build_fig2() -> None:
    with open(ARTIFACTS_DIR / "oof_calibration_and_dca.json", encoding="utf-8") as f:
        cal = json.load(f)
    with open(ARTIFACTS_DIR / "psu_sensitivity_bootstrap.json", encoding="utf-8") as f:
        psu = json.load(f)
    oof_df = pd.read_parquet(ARTIFACTS_DIR / "oof_predictions_full_vs_nopsu.parquet")

    cat_boot = psu["full15_vs_nopsu14"]["CatBoost"]
    lr_boot = psu["full15_vs_nopsu14"]["Logistic Regression"]
    rf_boot = psu["full15_vs_nopsu14"]["Random Forest"]
    prev = float(cal["prevalence"])
    y_true = oof_df["ODD_CP"].to_numpy(dtype=int)

    roc_f15_cat = cal["roc_pr_curves"]["full15_cat"]
    roc_f15_lr = cal["roc_pr_curves"]["full15_lr"]
    roc_f15_rf = cal["roc_pr_curves"]["full15_rf"]

    # Compute pooled confusion matrices & Youden operating points for primary 15-predictor models
    pred_cat = oof_df["pred_full15_cat"].to_numpy(dtype=int)
    pred_lr = oof_df["pred_full15_lr"].to_numpy(dtype=int)

    def _cm_stats(y: np.ndarray, yhat: np.ndarray) -> Tuple[np.ndarray, float, float]:
        tn = int(np.sum((y == 0) & (yhat == 0)))
        fp = int(np.sum((y == 0) & (yhat == 1)))
        fn = int(np.sum((y == 1) & (yhat == 0)))
        tp = int(np.sum((y == 1) & (yhat == 1)))
        cm = np.array([[tn, fp], [fn, tp]], dtype=int)
        fpr_pt = fp / max(tn + fp, 1)
        tpr_pt = tp / max(tp + fn, 1)
        return cm, fpr_pt, tpr_pt

    cm_cat, fpr_cat, tpr_cat = _cm_stats(y_true, pred_cat)
    cm_lr, fpr_lr, tpr_lr = _cm_stats(y_true, pred_lr)
    prec_cat = cm_cat[1, 1] / max(cm_cat[0, 1] + cm_cat[1, 1], 1)
    prec_lr = cm_lr[1, 1] / max(cm_lr[0, 1] + cm_lr[1, 1], 1)

    fig = plt.figure(figsize=(7.09, 4.35), facecolor="white")
    ax_roc = fig.add_axes([0.085, 0.565, 0.395, 0.365])
    ax_pr = fig.add_axes([0.575, 0.565, 0.395, 0.365])
    ax_cm_cat = fig.add_axes([0.135, 0.085, 0.310, 0.355])
    ax_cm_lr = fig.add_axes([0.615, 0.085, 0.310, 0.355])

    # --- Panel (a): Out-of-fold ROC Curve (Primary 15-Predictor Models) ---
    style_sci_axis(ax_roc, grid_y=True, grid_x=True)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8, color=LIGHT_GREY, zorder=1)
    ax_roc.plot(
        roc_f15_rf["roc_fpr"],
        roc_f15_rf["roc_tpr"],
        color=MUTED_GREY,
        linestyle="-.",
        linewidth=1.20,
        label=f"Random Forest ({rf_boot['auroc_with_psu']['estimate']:.3f})",
        zorder=2,
    )
    ax_roc.plot(
        roc_f15_lr["roc_fpr"],
        roc_f15_lr["roc_tpr"],
        color=BLUE,
        linestyle="--",
        linewidth=1.40,
        label=f"Logistic Regression ({lr_boot['auroc_with_psu']['estimate']:.3f})",
        zorder=3,
    )
    ax_roc.plot(
        roc_f15_cat["roc_fpr"],
        roc_f15_cat["roc_tpr"],
        color=VERMILION,
        linestyle="-",
        linewidth=1.65,
        label=f"CatBoost ({cat_boot['auroc_with_psu']['estimate']:.3f})",
        zorder=4,
    )
    ax_roc.scatter([fpr_cat], [tpr_cat], marker="*", s=58, facecolor=VERMILION, edgecolor=DARK_INK, linewidths=0.6, zorder=6)
    ax_roc.scatter([fpr_lr], [tpr_lr], marker="*", s=54, facecolor=BLUE, edgecolor=DARK_INK, linewidths=0.6, zorder=5)
    ax_roc.scatter([], [], marker="*", s=46, facecolor="#7A7A7A", edgecolor=DARK_INK, linewidths=0.6, label="Youden cutoff")

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("(a) ROC curve", loc="left", pad=6)

    h1, l1 = ax_roc.get_legend_handles_labels()
    ax_roc.legend(
        [h1[2], h1[1], h1[0], h1[3]],
        [l1[2], l1[1], l1[0], l1[3]],
        loc="lower right",
        fontsize=5.8,
        handlelength=1.7,
        labelspacing=0.30,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DCE2",
        framealpha=0.95,
    )

    # --- Panel (b): Out-of-fold Precision-Recall Curve (Primary 15-Predictor Models) ---
    style_sci_axis(ax_pr, grid_y=True, grid_x=True)
    ax_pr.axhline(prev, linestyle="--", linewidth=0.85, color=LIGHT_GREY, label=f"Baseline ({prev:.3f})", zorder=1)
    ax_pr.plot(
        roc_f15_rf["pr_recall"],
        roc_f15_rf["pr_precision"],
        color=MUTED_GREY,
        linestyle="-.",
        linewidth=1.20,
        label=f"Random Forest ({rf_boot['auprc_with_psu']['estimate']:.3f})",
        zorder=2,
    )
    ax_pr.plot(
        roc_f15_lr["pr_recall"],
        roc_f15_lr["pr_precision"],
        color=BLUE,
        linestyle="--",
        linewidth=1.40,
        label=f"Logistic Regression ({lr_boot['auprc_with_psu']['estimate']:.3f})",
        zorder=3,
    )
    ax_pr.plot(
        roc_f15_cat["pr_recall"],
        roc_f15_cat["pr_precision"],
        color=VERMILION,
        linestyle="-",
        linewidth=1.65,
        label=f"CatBoost ({cat_boot['auprc_with_psu']['estimate']:.3f})",
        zorder=4,
    )
    ax_pr.scatter([tpr_cat], [prec_cat], marker="*", s=58, facecolor=VERMILION, edgecolor=DARK_INK, linewidths=0.6, zorder=6)
    ax_pr.scatter([tpr_lr], [prec_lr], marker="*", s=54, facecolor=BLUE, edgecolor=DARK_INK, linewidths=0.6, zorder=5)
    ax_pr.scatter([], [], marker="*", s=46, facecolor="#7A7A7A", edgecolor=DARK_INK, linewidths=0.6, label="Youden cutoff")

    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(0.0, 1.03)
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(b) Precision–recall curve", loc="left", pad=6)
    h2, l2 = ax_pr.get_legend_handles_labels()
    ax_pr.legend(
        [h2[3], h2[1], h2[2], h2[0], h2[4]],
        [l2[3], l2[1], l2[2], l2[0], l2[4]],
        loc="upper right",
        fontsize=5.8,
        handlelength=1.7,
        labelspacing=0.28,
        frameon=True,
        facecolor="white",
        edgecolor="#D8DCE2",
        framealpha=0.95,
    )

    # --- Panels (c) & (d): Confusion Matrices (Row-Normalized Blue Heatmap Matching Displayed %) ---
    cm_cmap = LinearSegmentedColormap.from_list("ref_blues", ["#EDF4FB", "#B7D4EA", "#3B82B6", "#08306B"])

    def _draw_cm(ax_cm: plt.Axes, cm: np.ndarray, title_str: str) -> None:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_props = cm / np.maximum(row_sums, 1)
        ax_cm.imshow(row_props, cmap=cm_cmap, vmin=0.0, vmax=0.95, aspect="equal")
        ax_cm.axhline(0.5, color="white", linewidth=0.9, zorder=3)
        ax_cm.axvline(0.5, color="white", linewidth=0.9, zorder=3)
        for r_i in range(2):
            for c_i in range(2):
                cnt = int(cm[r_i, c_i])
                pct_row = 100.0 * row_props[r_i, c_i]
                is_dark = row_props[r_i, c_i] > 0.52
                txt_col = "white" if is_dark else DARK_INK
                ax_cm.text(
                    c_i,
                    r_i,
                    f"{cnt:,}\n({pct_row:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    fontweight="bold",
                    color=txt_col,
                    zorder=4,
                )
        ax_cm.set_xticks([0, 1])
        ax_cm.set_xticklabels(["Control", "ODD Case"], fontsize=6.6)
        ax_cm.set_yticks([0, 1])
        ax_cm.set_yticklabels(["Control", "ODD Case"], fontsize=6.6)
        ax_cm.set_xlabel("Prediction", fontsize=6.8)
        ax_cm.set_ylabel("Ground Truth", fontsize=6.8)
        ax_cm.set_title(title_str, loc="left", pad=6)
        for sp in ax_cm.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.75)
            sp.set_edgecolor(DARK_INK)
        ax_cm.tick_params(direction="out", top=False, right=False, length=2.8, width=0.7)

    _draw_cm(ax_cm_cat, cm_cat, "(c) Confusion matrix: CatBoost")
    _draw_cm(ax_cm_lr, cm_lr, "(d) Confusion matrix: Logistic Regression")

    # Save source data CSVs for Fig 2 (ROC, PR, and Confusion Matrix counts)
    rows: List[Dict[str, Any]] = []
    for model_key, label in [("full15_cat", "CatBoost"), ("full15_lr", "Logistic_Regression"), ("full15_rf", "Random_Forest")]:
        rc = cal["roc_pr_curves"][model_key]
        for x_val, y_val in zip(rc["roc_fpr"], rc["roc_tpr"]):
            rows.append({"panel": "a_roc", "series": label, "x": x_val, "y": y_val})
        for x_val, y_val in zip(rc["pr_recall"], rc["pr_precision"]):
            rows.append({"panel": "b_pr", "series": label, "x": x_val, "y": y_val})
    for panel_tag, series_tag, cm_mat in [
        ("c_confusion_matrix", "CatBoost", cm_cat),
        ("d_confusion_matrix", "Logistic_Regression", cm_lr),
    ]:
        for r_i, gt_lbl in enumerate(["Control", "ODD_Case"]):
            r_tot = float(cm_mat[r_i].sum())
            for c_i, pr_lbl in enumerate(["Pred_Control", "Pred_ODD_Case"]):
                rows.append(
                    {
                        "panel": panel_tag,
                        "series": f"{series_tag}_{gt_lbl}_{pr_lbl}",
                        "x": float(cm_mat[r_i, c_i]),
                        "y": float(100.0 * cm_mat[r_i, c_i] / max(r_tot, 1.0)),
                    }
                )
    pd.DataFrame(rows).to_csv(SOURCE_DATA_DIR / "Fig2_source_data.csv", index=False)

    export_figure_bundle(fig, "Fig2_ML_ROC_PR_Calibration_PSUSensitivity")


# ==============================================================================
# Fig 3: Clean Out-of-Fold TreeSHAP Global Importance & Educational Interactions
# ==============================================================================
def build_fig3() -> None:
    df_imp = pd.read_csv(ARTIFACTS_DIR / "shap_importance_full15.csv")
    df_int = pd.read_csv(ARTIFACTS_DIR / "shap_edu_interactions_full15.csv")
    npz = np.load(ARTIFACTS_DIR / "oof_shap_cat_full15.npz", allow_pickle=True)

    feat_names = list(npz["feature_names"])
    shap_vals = npz["shap_values"]
    X_imp = npz["X_oof_imputed"]

    short_labels = {
        "psu_total": "Problematic smartphone use",
        "cyb_vic": "Cyberbullying victimization",
        "cyb_perp": "Cyberbullying perpetration",
        "acad_decline": "Recent academic decline",
        "st_edu": "Educational screen time",
        "sch_perp": "School violence perpetration",
        "acad_grade": "Academic achievement tier",
        "sch_vic": "School violence victimization",
        "age": "Age (years)",
        "income_100m": "Monthly household income",
        "parent_edu_college": "Parental college education",
        "st_video": "Video/streaming screen time",
        "st_game": "Gaming screen time",
        "st_sns": "Social networking (SNS) time",
        "sex_female": "Female sex",
    }

    # Show Top-10 predictors in Panel (a) for generous vertical breathing room (all 15 in Table S1)
    df_imp_top10 = (
        df_imp.sort_values("cat_rank", ascending=True)
        .head(10)
        .sort_values("cat_rank", ascending=False)
        .reset_index(drop=True)
    )
    cmap_bee = LinearSegmentedColormap.from_list("okabe_bee", [BLUE, "#B7C9D7", VERMILION])

    fig = plt.figure(figsize=(7.09, 3.60), facecolor="white")
    ax_a = fig.add_axes([0.235, 0.145, 0.250, 0.745])
    ax_cbar = fig.add_axes([0.495, 0.270, 0.011, 0.490])
    ax_b = fig.add_axes([0.752, 0.145, 0.220, 0.745])

    # --- Panel (a): Top-10 Out-of-fold CatBoost TreeSHAP Beeswarm ---
    style_sci_axis(ax_a, grid_x=True, grid_y=False)
    ax_a.axvline(0.0, color=DARK_INK, linewidth=0.75, linestyle="--", zorder=1)

    rng = np.random.default_rng(42)
    y_positions = np.arange(len(df_imp_top10))
    x_min_lim = -1.32
    x_max_data = 1.85

    for y_idx, row in df_imp_top10.iterrows():
        fname = row["feature"]
        col_i = feat_names.index(fname)
        sv_col = shap_vals[:, col_i]
        x_col = X_imp[:, col_i]

        lo, hi = np.percentile(x_col, 2), np.percentile(x_col, 98)
        if hi <= lo:
            lo, hi = x_col.min(), x_col.max()
        norm_val = np.clip((x_col - lo) / max(hi - lo, 1e-9), 0.0, 1.0)

        top_idx = np.argsort(np.abs(sv_col))[-260:]
        rem_idx = np.setdiff1d(np.arange(len(sv_col)), top_idx)
        sub_rem = rng.choice(rem_idx, size=min(480, len(rem_idx)), replace=False)
        plot_idx = np.concatenate([sub_rem, top_idx])

        sv_sub = np.clip(sv_col[plot_idx], x_min_lim + 0.06, x_max_data - 0.08)
        nv_sub = norm_val[plot_idx]
        bins = np.linspace(sv_sub.min() - 1e-6, sv_sub.max() + 1e-6, 24)
        bin_ids = np.digitize(sv_sub, bins)
        counts = np.bincount(bin_ids, minlength=len(bins) + 2)
        max_c = max(counts.max(), 1)
        widths = 0.28 * np.sqrt(counts[bin_ids] / max_c)
        jitter = rng.uniform(-1.0, 1.0, size=len(sv_sub)) * widths

        ax_a.scatter(
            sv_sub,
            np.full_like(sv_sub, float(y_idx)) + jitter,
            c=nv_sub,
            cmap=cmap_bee,
            vmin=0.0,
            vmax=1.0,
            s=4.2,
            alpha=0.80,
            linewidths=0.0,
            rasterized=True,
            zorder=3,
        )

    ax_a.set_yticks(y_positions)
    ax_a.set_yticklabels([short_labels[r["feature"]] for _, r in df_imp_top10.iterrows()], fontsize=6.2)
    ax_a.get_yticklabels()[-1].set_fontweight("bold")
    ax_a.set_xlim(x_min_lim, x_max_data)
    ax_a.set_ylim(-0.65, len(df_imp_top10) - 0.35)
    ax_a.set_xlabel("Out-of-Fold SHAP Value (Log-Odds)")
    ax_a.set_title("(a) Top-10 global SHAP predictors", loc="left", x=-0.78, pad=7)

    # Colorbar for feature value
    norm_cb = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    cb_obj = mpl.colorbar.ColorbarBase(ax_cbar, cmap=cmap_bee, norm=norm_cb, orientation="vertical")
    cb_obj.set_ticks([0.0, 1.0])
    cb_obj.set_ticklabels(["Low", "High"])
    cb_obj.ax.tick_params(labelsize=5.6, length=1.8, width=0.6, pad=1.5)
    cb_obj.outline.set_linewidth(0.6)
    cb_obj.set_label("Feature value", fontsize=5.8, labelpad=2.5)

    # --- Panel (b): Top-10 Pairwise SHAP Interactions with Educational Screen Time ---
    style_sci_axis(ax_b, grid_x=True, grid_y=False)
    df_top10 = (
        df_int.sort_values("cat_edu_partner_rank", ascending=True)
        .head(10)
        .sort_values("cat_edu_partner_rank", ascending=False)
        .reset_index(drop=True)
    )

    y_pos_b = np.arange(len(df_top10))
    colors_b = [
        VERMILION if bool(r["selected_for_track2_hypothesis_test"]) else "#CBD5E1"
        for _, r in df_top10.iterrows()
    ]

    ax_b.barh(
        y_pos_b,
        df_top10["cat_mean_abs_interaction"] * 100.0,
        height=0.62,
        color=colors_b,
        edgecolor=DARK_INK,
        linewidth=0.6,
        zorder=3,
    )

    max_int_scaled = float((df_top10["cat_mean_abs_interaction"] * 100.0).max())
    ax_b.set_yticks(y_pos_b)
    partner_short = {
        "cyb_vic": "Cyberbullying victimization",
        "acad_decline": "Recent academic decline",
        "sch_vic": "School violence victimization",
        "psu_total": "Problematic smartphone use",
        "age": "Age (years)",
        "st_sns": "Social networking (SNS) time",
        "cyb_perp": "Cyberbullying perpetration",
        "sch_perp": "School violence perpetration",
        "st_game": "Gaming screen time",
        "parent_edu_college": "Parental college education",
        "income_100m": "Monthly household income",
        "acad_grade": "Academic achievement tier",
    }
    ax_b.set_yticklabels(
        [partner_short.get(r["partner_feature"], r["partner_label"]) for _, r in df_top10.iterrows()],
        fontsize=6.2,
    )
    for tick_lbl, (_, r) in zip(ax_b.get_yticklabels(), df_top10.iterrows()):
        if bool(r["selected_for_track2_hypothesis_test"]):
            tick_lbl.set_fontweight("bold")

    ax_b.set_xlim(0.0, max_int_scaled * 1.18)
    ax_b.set_ylim(-1.35, len(df_top10) - 0.35)
    ax_b.set_xlabel(r"SHAP Interaction ($\times 10^{-2}$ log-odds)")
    ax_b.set_title("(b) Educational screen interactions", loc="left", x=-0.82, pad=7)

    leg_b = [
        mpatches.Patch(facecolor=VERMILION, edgecolor=DARK_INK, linewidth=0.6, label="Tested in Model 2"),
        mpatches.Patch(facecolor="#CBD5E1", edgecolor=DARK_INK, linewidth=0.6, label="Other predictors"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="lower right",
        fontsize=5.5,
        handlelength=1.2,
        labelspacing=0.25,
        borderaxespad=0.3,
    )

    # Save source data CSV for Fig 3
    src_a = df_imp[
        [
            "cat_rank",
            "rf_rank",
            "feature",
            "feature_label",
            "cat_mean_abs_shap",
            "cat_sd_abs_shap",
            "cat_pct_total_shap",
            "rf_mean_abs_shap",
            "gb_mean_abs_shap",
        ]
    ].copy()
    src_a["panel"] = "a_global_shap_importance"
    src_b = df_top10.sort_values("cat_edu_partner_rank")[
        [
            "cat_edu_partner_rank",
            "rf_edu_partner_rank",
            "focal_feature",
            "partner_feature",
            "partner_label",
            "cat_mean_abs_interaction",
            "rf_mean_abs_interaction",
            "selected_for_track2_hypothesis_test",
        ]
    ].copy()
    src_b["panel"] = "b_top10_st_edu_interactions"
    pd.concat([src_a, src_b], ignore_index=True).to_csv(SOURCE_DATA_DIR / "Fig3_source_data.csv", index=False)

    export_figure_bundle(fig, "Fig3_SHAP_Importance_and_EduInteractions")


# ==============================================================================
# Fig 4: Logistic Model 1 Main-Effects & Stratum-Specific Interaction Forest Plot
# ==============================================================================
def build_fig4() -> None:
    with open(ARTIFACTS_DIR / "logistic_model_diagnostics.json", encoding="utf-8") as f:
        diag = json.load(f)

    m1_terms = diag["models"]["Model_1"]["terms"]
    strat_info = diag["stratum_specific_and_additive_interactions"]
    m2a_lrt_p = diag["models"]["Model_2A"]["lrt"]["p_value"]
    m2b_lrt_p = diag["models"]["Model_2B"]["lrt"]["p_value"]
    m2c_lrt_p = diag["models"]["Model_2C"]["lrt"]["p_value"]

    fig = plt.figure(figsize=(7.09, 3.70), facecolor="white")
    ax_a = fig.add_axes([0.235, 0.145, 0.265, 0.745])
    ax_b = fig.add_axes([0.695, 0.145, 0.282, 0.745])

    # --- Panel (a): Model 1 Multivariable Forest Plot (N = 3,355, EPV = 25.3) ---
    style_sci_axis(ax_a, grid_x=True, grid_y=False)
    ax_a.set_xscale("log")
    ax_a.axvline(1.0, color=DARK_INK, linestyle="--", linewidth=0.85, zorder=1)

    m1_order = [
        ("edu_scr_3h", "Educational screen ≥3 h/day\n(vs <3 h/day)"),
        ("sch_vic", "School violence victimization\n(vs none)"),
        ("psu_z", "Problematic smartphone use\n(per +1 SD [+10.66 pts])"),
        ("age", "Age (per +1 year)"),
        ("sex_female", "Female sex (vs male)"),
        ("parent_edu_college", "Parental college+ education\n(vs ≤high school)"),
        ("income_100m", "Monthly household income\n(per +1,000,000 KRW; removed)"),
    ]
    m1_order_rev = list(reversed(m1_order))
    y_a = np.arange(len(m1_order_rev))

    fig4_rows: List[Dict[str, Any]] = []
    for idx, (t_code, t_lbl) in enumerate(m1_order_rev):
        td = m1_terms[t_code]
        aor = float(td["or"])
        lo = float(td["or_ci_low"])
        hi = float(td["or_ci_high"])
        pval = float(td["p"])
        is_sig = pval < 0.05
        is_inc = t_code == "income_100m"

        col = VERMILION if is_sig else MUTED_GREY
        mkr = "s" if is_sig else "o"
        mfc = VERMILION if is_sig else ("#EAECEF" if is_inc else "white")

        ax_a.errorbar(
            aor,
            idx,
            xerr=[[aor - lo], [hi - aor]],
            fmt=mkr,
            color=col,
            ecolor=col,
            markerfacecolor=mfc,
            markeredgecolor=col,
            markersize=4.5,
            elinewidth=1.15,
            capsize=2.4,
            capthick=0.9,
            zorder=4,
        )
        p_str = "P < 0.001" if pval < 0.001 else f"P = {pval:.3f}"
        ax_a.text(
            1.14 if aor < 2.50 else aor,
            idx + 0.26,
            f"{aor:.2f} ({lo:.2f}–{hi:.2f}), {p_str}",
            ha="left" if aor < 2.50 else "center",
            va="bottom",
            fontsize=5.1,
            fontweight="bold" if (is_sig or is_inc) else "normal",
            color=col,
        )
        fig4_rows.append(
            {
                "panel": "a_Model1_main_effects",
                "group": "Model 1 (N=3,355, k=7, EPV=25.3)",
                "term": t_code,
                "label": t_lbl.replace("\n", " "),
                "aor": aor,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": pval,
            }
        )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl in m1_order_rev], fontsize=5.75)
    # Highlight income row label in muted grey italic/bold clarity
    ax_a.get_yticklabels()[0].set_color(MUTED_GREY)

    ax_a.set_xlim(0.42, 14.5)
    ax_a.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0])
    ax_a.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_a.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax_a.set_xticklabels(["0.5", "1.0", "2.0", "4.0", "8.0"])
    ax_a.set_ylim(-0.55, len(m1_order_rev) - 0.12)
    ax_a.set_xlabel("Adjusted Odds Ratio, aOR (95% CI; log scale)")
    ax_a.set_title("(a) Model 1 main effects (N = 3,355; EPV = 25.3)", loc="left", x=-0.82, pad=7)

    # --- Panel (b): Stratum-Specific aOR of Educational Screen Time (>=3 vs <3 h/day) ---
    style_sci_axis(ax_b, grid_x=True, grid_y=False)
    ax_b.set_xscale("log")
    ax_b.axvline(1.0, color=DARK_INK, linestyle="--", linewidth=0.85, zorder=1)

    m3_terms = diag["models"]["Model_2D"]["terms"]
    m2a_ror = diag["models"]["Model_2A"]["terms"]["edu_scr_3h:parent_edu_college"]["or"]
    m2b_ror = diag["models"]["Model_2B"]["terms"]["edu_scr_3h:acad_decline"]["or"]
    m2c_ror = diag["models"]["Model_2C"]["terms"]["edu_scr_3h:sch_vic"]["or"]
    m3a_ror = m3_terms["edu_scr_3h:parent_edu_college"]["or"]
    m3b_ror = m3_terms["edu_scr_3h:acad_decline"]["or"]
    m3c_ror = m3_terms["edu_scr_3h:sch_vic"]["or"]

    strata_items = [
        (6.2, f"Parental education (M2a ROR={m2a_ror:.2f}; M2={m3a_ror:.2f})", "≤High school (n = 987)", strat_info["Model_2A"]["stratum_0_indiv"], False, m2a_lrt_p, 6.82),
        (5.3, "Parental highest education", "College or higher (n = 2,368)", strat_info["Model_2A"]["stratum_1_indiv"], True, None, None),
        (3.8, f"Academic decline (M2b ROR={m2b_ror:.2f}; M2={m3b_ror:.2f})", "No academic decline (n = 2,754)", strat_info["Model_2B"]["stratum_0_indiv"], False, m2b_lrt_p, 4.42),
        (2.9, "Recent academic decline", "Academic decline (n = 601)", strat_info["Model_2B"]["stratum_1_indiv"], True, None, None),
        (1.4, f"School violence (M2c ROR={m2c_ror:.2f}; M2={m3c_ror:.2f})", "No victimization (n = 2,926)", strat_info["Model_2C"]["stratum_0_indiv"], False, m2c_lrt_p, 2.02),
        (0.5, "School violence victimization", "Victimized (n = 429)", strat_info["Model_2C"]["stratum_1_indiv"], True, None, None),
    ]

    # Subtle separator lines between moderator blocks
    for sep_y in [4.82, 2.42]:
        ax_b.axhline(sep_y, color="#E1E5EB", linewidth=0.65, linestyle="-", zorder=1)

    ytick_pos_b = []
    ytick_lbl_b = []
    for y_c, grp, s_lbl, s_dat, is_hi, lrt_p, hdr_y in strata_items:
        ytick_pos_b.append(y_c)
        ytick_lbl_b.append(s_lbl)
        aor = float(s_dat["aor"])
        lo = float(s_dat["ci_low"])
        hi = float(s_dat["ci_high"])
        pval = float(s_dat["p"])

        col = VERMILION if is_hi else BLUE
        mkr = "s" if is_hi else "o"
        mfc = VERMILION if is_hi else "white"

        ax_b.errorbar(
            aor,
            y_c,
            xerr=[[aor - lo], [hi - aor]],
            fmt=mkr,
            color=col,
            ecolor=col,
            markerfacecolor=mfc,
            markeredgecolor=col,
            markersize=4.5,
            elinewidth=1.2,
            capsize=2.4,
            capthick=0.9,
            zorder=4,
        )
        ax_b.text(
            hi * 1.07,
            y_c,
            f"{aor:.2f} ({lo:.2f}–{hi:.2f})",
            ha="left",
            va="center",
            fontsize=5.2,
            fontweight="bold" if is_hi else "normal",
            color=col,
        )
        if hdr_y is not None and lrt_p is not None:
            ax_b.text(
                0.56,
                hdr_y,
                f"{grp}, P={lrt_p:.3f}",
                ha="left",
                va="center",
                fontsize=4.85,
                fontweight="bold",
                color=DARK_INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
                zorder=5,
            )

        fig4_rows.append(
            {
                "panel": "b_StratumSpecific_EduScreen_3h",
                "group": grp,
                "term": s_lbl,
                "label": f"{grp}: {s_lbl}",
                "aor": aor,
                "ci_low": lo,
                "ci_high": hi,
                "p_value": pval,
            }
        )

    ax_b.set_yticks(ytick_pos_b)
    ax_b.set_yticklabels(ytick_lbl_b, fontsize=5.75)
    ax_b.set_xlim(0.50, 68.0)
    ax_b.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    ax_b.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_xticklabels(["0.5", "1.0", "2.0", "4.0", "8.0", "16", "32"])
    ax_b.set_ylim(-0.05, 7.35)
    ax_b.set_xlabel("Educational Screen ≥3 vs <3 h/day, aOR (95% CI)")
    ax_b.set_title("(b) Model 2 interaction & stratum effects", loc="left", x=-0.72, pad=7)

    pd.DataFrame(fig4_rows).to_csv(SOURCE_DATA_DIR / "FigS1_Forest_source_data.csv", index=False)
    pd.DataFrame(fig4_rows).to_csv(SOURCE_DATA_DIR / "Fig4_Forest_legacy_source_data.csv", index=False)
    export_figure_bundle(fig, "FigS1_Logistic_Model1_Model2_Forest", alias_stems=["Fig4_Logistic_Model1_Model2_Forest"])


# ==============================================================================
# Helper for Interaction Line Plots with 95% CI Ribbons + Error Bars + n Strip
# ==============================================================================
def plot_interaction_panel(
    ax: plt.Axes,
    df_panel: pd.DataFrame,
    x_col: str,
    x_ticks: List[int],
    x_ticklabels: List[str],
    panel_title: str,
    p_annot_lines: List[str],
    level0_legend: str,
    level1_legend: str,
    level0_n_tag: str,
    level1_n_tag: str,
    dodge: float = 0.035,
    y_max: float = 44.0,
    n_strip_fontsize: float = 5.2,
    show_n_tag_prefix: bool = True,
) -> None:
    style_sci_axis(ax, grid_y=True, grid_x=False)

    d0 = df_panel[df_panel["moderator_level"] == 0].sort_values(x_col).reset_index(drop=True)
    d1 = df_panel[df_panel["moderator_level"] == 1].sort_values(x_col).reset_index(drop=True)

    x_base = np.arange(len(x_ticks), dtype=float)
    x0 = x_base - dodge
    x1 = x_base + dodge

    # Level 0: Blue dashed + open/white-filled circle
    y0 = d0["pred_prob_pct"].to_numpy(dtype=float)
    lo0 = d0["ci_low_pct"].to_numpy(dtype=float)
    hi0 = d0["ci_high_pct"].to_numpy(dtype=float)

    ax.fill_between(x0, lo0, hi0, color=BLUE, alpha=0.15, linewidth=0.0, zorder=2)
    ax.errorbar(
        x0,
        y0,
        yerr=[y0 - lo0, hi0 - y0],
        fmt="o--",
        color=BLUE,
        ecolor=BLUE,
        markerfacecolor="white",
        markeredgecolor=BLUE,
        markeredgewidth=1.0,
        markersize=4.3,
        linewidth=1.35,
        elinewidth=0.95,
        capsize=2.3,
        capthick=0.85,
        label=level0_legend,
        zorder=4,
    )

    # Level 1: Vermilion solid + filled square
    y1 = d1["pred_prob_pct"].to_numpy(dtype=float)
    lo1 = d1["ci_low_pct"].to_numpy(dtype=float)
    hi1 = d1["ci_high_pct"].to_numpy(dtype=float)

    ax.fill_between(x1, lo1, hi1, color=VERMILION, alpha=0.15, linewidth=0.0, zorder=3)
    ax.errorbar(
        x1,
        y1,
        yerr=[y1 - lo1, hi1 - y1],
        fmt="s-",
        color=VERMILION,
        ecolor=VERMILION,
        markerfacecolor=VERMILION,
        markeredgecolor=VERMILION,
        markersize=4.2,
        linewidth=1.50,
        elinewidth=1.0,
        capsize=2.3,
        capthick=0.85,
        label=level1_legend,
        zorder=5,
    )

    ax.set_xlim(-0.36, len(x_ticks) - 0.64)
    ax.set_ylim(0.0, y_max)
    ax.set_xticks(x_base)
    ax.set_xticklabels(x_ticklabels)
    ax.set_title(panel_title, loc="left", pad=6)

    # Top-left P_interaction text
    p_text = "\n".join(p_annot_lines)
    ax.text(
        0.04,
        0.955,
        p_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.65,
        fontweight="bold",
        color=DARK_INK,
        linespacing=1.18,
    )

    # Frameless 2-line legend directly below P_interaction in top-left (high values are on right x>=2)
    handles, labels = ax.get_legend_handles_labels()
    leg_y = 0.855 if len(p_annot_lines) == 1 else 0.785
    ax.legend(
        [handles[1], handles[0]],
        [labels[1], labels[0]],
        loc="upper left",
        bbox_to_anchor=(0.01, leg_y),
        fontsize=5.75,
        handlelength=1.75,
        handletextpad=0.45,
        labelspacing=0.30,
        borderpad=0.1,
    )

    # Optional sample size (n) strip beneath x-axis tick labels
    if level1_n_tag or level0_n_tag:
        trans_blended = ax.get_xaxis_transform()
        row1_y = -0.175
        row0_y = -0.242
        if show_n_tag_prefix:
            ax.text(
                -0.36,
                row1_y,
                level1_n_tag,
                transform=trans_blended,
                ha="right",
                va="top",
                fontsize=n_strip_fontsize,
                fontweight="bold",
                color=VERMILION,
            )
            ax.text(
                -0.36,
                row0_y,
                level0_n_tag,
                transform=trans_blended,
                ha="right",
                va="top",
                fontsize=n_strip_fontsize,
                fontweight="bold",
                color=BLUE,
            )
        for xi, n1_val, n0_val in zip(x_base, d1["n_cell"].astype(int), d0["n_cell"].astype(int)):
            ax.text(
                xi,
                row1_y,
                f"{n1_val:,}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=n_strip_fontsize,
                color=VERMILION,
            )
            ax.text(
                xi,
                row0_y,
                f"{n0_val:,}",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=n_strip_fontsize,
                color=BLUE,
            )


# ==============================================================================
# Fig 4: Clean 4-Level Educational Screen Time Interaction Line Plots (95% CI)
# ==============================================================================
def build_fig5() -> None:
    df = pd.read_csv(ARTIFACTS_DIR / "interaction_curves_4level.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.95), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.088, right=0.985, bottom=0.195, top=0.880, wspace=0.13)

    panel_specs = [
        (
            "A",
            "(a) Parental education",
            "≤High school",
            "College or higher",
        ),
        (
            "B",
            "(b) Academic decline",
            "No decline",
            "Academic decline",
        ),
        (
            "C",
            "(c) School violence",
            "No victimization",
            "Victimized",
        ),
    ]

    x_labels = ["<1h", "1–3h", "3–5h", "≥5h"]

    for idx, (p_code, p_title, l0_leg, l1_leg) in enumerate(panel_specs):
        ax = axes[idx]
        sub = df[df["panel"] == p_code].copy()
        p_bin = float(sub["lrt_binary_1df_p"].iloc[0])
        p_lines = [f"$P_{{\\mathrm{{interaction}}}}$ (≥3 vs <3h) = {p_bin:.3f}"]

        plot_interaction_panel(
            ax=ax,
            df_panel=sub,
            x_col="screen_level",
            x_ticks=[1, 2, 3, 4],
            x_ticklabels=x_labels,
            panel_title=p_title,
            p_annot_lines=p_lines,
            level0_legend=l0_leg,
            level1_legend=l1_leg,
            level0_n_tag="",
            level1_n_tag="",
            dodge=0.035,
            y_max=44.0,
            n_strip_fontsize=5.2,
            show_n_tag_prefix=False,
        )
        if idx > 0:
            ax.tick_params(axis="y", labelleft=False)

    axes[0].set_ylabel("Predicted ODD Probability, % (95% CI)")
    fig.text(
        0.536,
        0.042,
        "Daily Educational Screen Time (h/day)",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=DARK_INK,
    )

    df.to_csv(SOURCE_DATA_DIR / "Fig4_source_data.csv", index=False)
    df.to_csv(SOURCE_DATA_DIR / "Fig5_source_data.csv", index=False)
    export_figure_bundle(fig, "Fig4_Interaction_LinePlots_4Level_CI", alias_stems=["Fig5_Interaction_LinePlots_4Level_CI"])


# ==============================================================================
# Fig S1: Binary (<3 vs >=3 h/day) Interaction Line Plots (Models 2A-2C)
# ==============================================================================
def build_figs1() -> None:
    df = pd.read_csv(ARTIFACTS_DIR / "interaction_curves_binary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.09, 3.05), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.255, top=0.880, wspace=0.14)

    panel_specs = [
        ("A", "(a) Model 2A: × Parental education", "≤High school", "College or higher", "n (≤HS):", "n (Col+):", True),
        ("B", "(b) Model 2B: × Academic decline", "No academic decline", "Academic decline", "No:", "Yes:", False),
        ("C", "(c) Model 2C: × School violence", "No victimization", "Victimized", "No:", "Yes:", False),
    ]
    x_labels = ["<3 h/day", "≥3 h/day"]

    for idx, (p_code, p_title, l0_leg, l1_leg, tag0, tag1, show_full_tag) in enumerate(panel_specs):
        ax = axes[idx]
        sub = df[df["panel"] == p_code].copy()
        ror = float(sub["interaction_ror"].iloc[0])
        p_lrt = float(sub["lrt_1df_p"].iloc[0])
        p_lines = [
            f"LRT $P_{{\\mathrm{{interaction}}}}$ = {p_lrt:.3f}",
            f"(Interaction ROR = {ror:.2f})",
        ]

        plot_interaction_panel(
            ax=ax,
            df_panel=sub,
            x_col="screen_binary",
            x_ticks=[0, 1],
            x_ticklabels=x_labels,
            panel_title=p_title,
            p_annot_lines=p_lines,
            level0_legend=l0_leg,
            level1_legend=l1_leg,
            level0_n_tag=tag0,
            level1_n_tag=tag1,
            dodge=0.035,
            y_max=39.0,
            n_strip_fontsize=5.3,
            show_n_tag_prefix=show_full_tag,
        )
        if not show_full_tag:
            ax.text(
                -0.18,
                -0.175,
                tag1,
                transform=ax.get_xaxis_transform(),
                ha="right",
                va="top",
                fontsize=5.0,
                fontweight="bold",
                color=VERMILION,
            )
            ax.text(
                -0.18,
                -0.242,
                tag0,
                transform=ax.get_xaxis_transform(),
                ha="right",
                va="top",
                fontsize=5.0,
                fontweight="bold",
                color=BLUE,
            )
        if idx > 0:
            ax.tick_params(axis="y", labelleft=False)

    axes[0].set_ylabel("Adjusted Predicted ODD Probability, % (95% CI)")
    fig.text(
        0.54,
        0.032,
        "Binary Educational Screen Time Threshold (<3 vs ≥3 h/day; Models 2A–2C, N = 3,355)",
        ha="center",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=DARK_INK,
    )

    df.to_csv(SOURCE_DATA_DIR / "FigS2_Binary_source_data.csv", index=False)
    df.to_csv(SOURCE_DATA_DIR / "FigS1_source_data.csv", index=False)
    export_figure_bundle(fig, "FigS2_Interaction_LinePlots_Binary_CI", alias_stems=["FigS1_Interaction_LinePlots_Binary_CI"])


# ==============================================================================
# Fig S2: 4 Screen Modalities Comparator Line Plots (x Academic Decline)
# ==============================================================================
def build_figs2() -> None:
    df = pd.read_csv(ARTIFACTS_DIR / "interaction_curves_4screentypes.csv")

    fig, axes = plt.subplots(1, 4, figsize=(7.09, 2.95), sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.088, right=0.988, bottom=0.260, top=0.875, wspace=0.11)

    panel_specs = [
        ("a", "(a) Educational screen"),
        ("b", "(b) Gaming screen"),
        ("c", "(c) Video / streaming"),
        ("d", "(d) Social networking"),
    ]
    x_labels = ["<1h", "1–3h", "3–5h", "≥5h"]

    for idx, (p_code, p_title) in enumerate(panel_specs):
        ax = axes[idx]
        sub = df[df["panel"] == p_code].copy()
        p_bin = float(sub["lrt_binary_1df_p"].iloc[0])
        ror_bin = float(sub["binary_interaction_ror"].iloc[0])
        p_lines = [
            f"$P_{{\\mathrm{{int}}}}$ = {p_bin:.3f}",
            f"(ROR = {ror_bin:.2f})",
        ]

        style_sci_axis(ax, grid_y=True, grid_x=False)
        d0 = sub[sub["moderator_level"] == 0].sort_values("screen_level").reset_index(drop=True)
        d1 = sub[sub["moderator_level"] == 1].sort_values("screen_level").reset_index(drop=True)

        x_base = np.arange(4, dtype=float)
        x0 = x_base - 0.035
        x1 = x_base + 0.035

        y0, lo0, hi0 = d0["pred_prob_pct"].to_numpy(), d0["ci_low_pct"].to_numpy(), d0["ci_high_pct"].to_numpy()
        y1, lo1, hi1 = d1["pred_prob_pct"].to_numpy(), d1["ci_low_pct"].to_numpy(), d1["ci_high_pct"].to_numpy()

        ax.fill_between(x0, lo0, hi0, color=BLUE, alpha=0.15, linewidth=0.0, zorder=2)
        ax.errorbar(
            x0,
            y0,
            yerr=[y0 - lo0, hi0 - y0],
            fmt="o--",
            color=BLUE,
            ecolor=BLUE,
            markerfacecolor="white",
            markeredgecolor=BLUE,
            markeredgewidth=0.95,
            markersize=3.8,
            linewidth=1.25,
            elinewidth=0.85,
            capsize=2.0,
            capthick=0.8,
            label="No decline",
            zorder=4,
        )

        ax.fill_between(x1, lo1, hi1, color=VERMILION, alpha=0.15, linewidth=0.0, zorder=3)
        ax.errorbar(
            x1,
            y1,
            yerr=[y1 - lo1, hi1 - y1],
            fmt="s-",
            color=VERMILION,
            ecolor=VERMILION,
            markerfacecolor=VERMILION,
            markeredgecolor=VERMILION,
            markersize=3.8,
            linewidth=1.40,
            elinewidth=0.9,
            capsize=2.0,
            capthick=0.8,
            label="Academic decline",
            zorder=5,
        )

        ax.set_xlim(-0.38, 3.38)
        ax.set_ylim(0.0, 40.0)
        ax.set_xticks(x_base)
        ax.set_xticklabels(x_labels, fontsize=5.9)
        ax.set_title(p_title, loc="left", fontsize=7.0, pad=5)

        ax.text(
            0.04,
            0.955,
            "\n".join(p_lines),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.35,
            fontweight="bold" if idx == 0 else "normal",
            color=VERMILION if idx == 0 else DARK_INK,
            linespacing=1.16,
        )

        if idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(
                [handles[1], handles[0]],
                [labels[1], labels[0]],
                loc="upper left",
                bbox_to_anchor=(0.01, 0.785),
                fontsize=5.1,
                handlelength=1.55,
                handletextpad=0.35,
                labelspacing=0.24,
                borderpad=0.05,
            )
            ax.text(-0.40, -0.180, "n (Yes):", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=4.85, fontweight="bold", color=VERMILION)
            ax.text(-0.40, -0.250, "n (No):", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=4.85, fontweight="bold", color=BLUE)

        for xi, n1_v, n0_v in zip(x_base, d1["n_cell"].astype(int), d0["n_cell"].astype(int)):
            ax.text(xi, -0.180, f"{n1_v:,}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=4.75, color=VERMILION)
            ax.text(xi, -0.250, f"{n0_v:,}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=4.75, color=BLUE)

        if idx > 0:
            ax.tick_params(axis="y", labelleft=False)

    axes[0].set_ylabel("Adjusted Predicted ODD Probability, % (95% CI)")
    fig.text(
        0.538,
        0.032,
        "Daily Screen Modality Duration (h/day; Comparator Screen Modality Comparison × Recent Academic Decline, N = 3,355)",
        ha="center",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color=DARK_INK,
    )

    df.to_csv(SOURCE_DATA_DIR / "FigS3_ScreenModalities_source_data.csv", index=False)
    df.to_csv(SOURCE_DATA_DIR / "FigS2_source_data.csv", index=False)
    export_figure_bundle(fig, "FigS3_ScreenModalities_Comparator_LinePlots", alias_stems=["FigS2_ScreenModalities_Comparator_LinePlots"])


# ==============================================================================
# Fig S3: Multi-Model OOF LOESS Calibration & Decision-Curve Analysis (DCA)
# ==============================================================================
def build_figs3() -> None:
    with open(ARTIFACTS_DIR / "oof_calibration_and_dca.json", encoding="utf-8") as f:
        cal = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 3.05), facecolor="white")
    fig.subplots_adjust(left=0.085, right=0.982, bottom=0.165, top=0.880, wspace=0.25)

    # --- Panel (a): Multi-Model OOF LOESS Calibration Comparison ---
    ax = axes[0]
    style_sci_axis(ax, grid_y=True, grid_x=True)
    max_xy = 0.50
    ax.plot([0.0, max_xy], [0.0, max_xy], linestyle=":", linewidth=0.9, color=MUTED_GREY, label="Ideal 45° calibration", zorder=1)

    cal_models = [
        ("full15_cat", "CatBoost w/ PSU", VERMILION, "-", "s", 1.5),
        ("full15_lr", "Logistic w/ PSU", MUTED_GREY, ":", "D", 1.25),
        ("full15_rf", "Random Forest w/ PSU", BLUE, "--", "o", 1.3),
        ("full15_gb", "Gradient Boosting w/ PSU", BLUISH_GREEN, "-.", "^", 1.25),
    ]

    figs3_rows: List[Dict[str, Any]] = []
    for m_slug, m_disp, col, ls, mkr, lw in cal_models:
        m_name = "Logistic Regression" if m_slug == "full15_lr" else m_disp.replace(" w/ PSU", "")
        cc = cal["calibration_curves"][m_slug]
        mm = cal["metrics_full15"][m_name]
        lx = np.asarray(cc["loess_x"])
        ly = np.asarray(cc["loess_y"])
        mask = lx <= max_xy
        lbl = f"{m_disp} (Slope {mm['cal_slope']:.3f}, Brier {mm['brier']:.4f})"
        ax.plot(lx[mask], ly[mask], color=col, linestyle=ls, linewidth=lw, zorder=3)
        dx = [d["mean_predicted"] for d in cc["deciles"]]
        dy = [d["observed_proportion"] for d in cc["deciles"]]
        ax.scatter(
            dx,
            dy,
            color=col if m_slug == "full15_cat" else "white",
            edgecolor=col,
            marker=mkr,
            s=15,
            linewidths=0.8,
            zorder=4,
        )
        # Proxy line+marker for legend
        ax.plot([], [], color=col, linestyle=ls, linewidth=lw, marker=mkr,
                markerfacecolor=col if m_slug == "full15_cat" else "white",
                markeredgecolor=col, markersize=3.6, label=lbl)

        for xv, yv in zip(lx, ly):
            figs3_rows.append({"panel": "a_multimodel_loess", "series": m_disp, "x": xv, "y": yv})
        for d in cc["deciles"]:
            figs3_rows.append({"panel": "a_multimodel_decile", "series": m_disp, "x": d["mean_predicted"], "y": d["observed_proportion"]})

    ax.set_xlim(-0.01, max_xy)
    ax.set_ylim(-0.01, 0.55)
    ax.set_xlabel("Out-of-Fold Predicted ODD Probability")
    ax.set_ylabel("Observed ODD Proportion")
    ax.set_title("(a) Multi-model OOF LOESS calibration (w/ PSU)", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=4.9, handlelength=1.6, labelspacing=0.25, borderaxespad=0.32)

    # --- Panel (b): Decision-Curve Analysis Net Benefit across p_t in [0.01, 0.25] ---
    ax = axes[1]
    style_sci_axis(ax, grid_y=True, grid_x=True)
    dca = cal["decision_curve_analysis"]
    pt = np.asarray(dca["thresholds"], dtype=float) * 100.0
    nb_none = np.asarray(dca["treat_none"], dtype=float)
    nb_all = np.asarray(dca["treat_all"], dtype=float)
    nb_cat15 = np.asarray(dca["models"]["full15_cat"], dtype=float)
    nb_cat14 = np.asarray(dca["models"]["nopsu14_cat"], dtype=float)
    nb_lr15 = np.asarray(dca["models"]["full15_lr"], dtype=float)

    ax.plot(pt, nb_none, color=LIGHT_GREY, linestyle=":", linewidth=1.0, label="Treat None (Net Benefit = 0)", zorder=1)
    ax.plot(pt, nb_all, color="#8C8C8C", linestyle="-.", linewidth=1.1, label="Treat All (Prevalence = 5.2%)", zorder=2)
    ax.plot(pt, nb_lr15, color=BLUISH_GREEN, linestyle=":", linewidth=1.3, label="Logistic Regression w/ PSU", zorder=3)
    ax.plot(pt, nb_cat14, color=BLUE, linestyle="--", linewidth=1.35, label="CatBoost w/o PSU (14 predictors)", zorder=4)
    ax.plot(pt, nb_cat15, color=VERMILION, linestyle="-", linewidth=1.55, label="CatBoost w/ PSU (15 predictors)", zorder=5)

    ax.set_xlim(1.0, 25.0)
    ax.set_ylim(-0.012, 0.050)
    ax.set_xticks([1, 5, 10, 15, 20, 25])
    ax.set_xlabel("Clinical Screening Threshold Probability, $p_t$ (%)")
    ax.set_ylabel("Net Benefit (True-Positive Equivalents)")
    ax.set_title("(b) Decision-curve analysis ($p_t \in [1\%, 25\%]$)", loc="left", pad=6)

    h_b, l_b = ax.get_legend_handles_labels()
    order_b = [4, 3, 2, 1, 0]
    ax.legend(
        [h_b[i] for i in order_b],
        [l_b[i] for i in order_b],
        loc="upper right",
        fontsize=5.3,
        handlelength=1.8,
        labelspacing=0.28,
        borderaxespad=0.35,
    )

    for s_name, arr in [
        ("Treat_None", nb_none),
        ("Treat_All", nb_all),
        ("Logistic_w_PSU", nb_lr15),
        ("CatBoost_wo_PSU", nb_cat14),
        ("CatBoost_w_PSU", nb_cat15),
    ]:
        for xv, yv in zip(pt / 100.0, arr):
            figs3_rows.append({"panel": "b_decision_curve", "series": s_name, "x": xv, "y": float(yv)})

    pd.DataFrame(figs3_rows).to_csv(SOURCE_DATA_DIR / "FigS4_CalDCA_source_data.csv", index=False)
    pd.DataFrame(figs3_rows).to_csv(SOURCE_DATA_DIR / "FigS3_source_data.csv", index=False)
    export_figure_bundle(fig, "FigS4_ML_Calibration_and_DecisionCurve", alias_stems=["FigS3_ML_Calibration_and_DecisionCurve"])




# ==============================================================================
# v9 Figure 2 (Outer-Fold +-1 SD Bands) + Supplementary Figures 1 & 2
# ==============================================================================
def _compute_outer_fold_roc_band(
    y: np.ndarray, prob: np.ndarray, folds: np.ndarray, grid_n: int = 201
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    fpr_grid = np.linspace(0.0, 1.0, grid_n)
    tprs: List[np.ndarray] = []
    aucs: List[float] = []
    for f in sorted(np.unique(folds)):
        m = folds == f
        fpr_f, tpr_f, _ = roc_curve(y[m], prob[m])
        tpr_interp = np.interp(fpr_grid, fpr_f, tpr_f)
        tpr_interp[0] = 0.0
        tpr_interp[-1] = 1.0
        tprs.append(tpr_interp)
        aucs.append(float(roc_auc_score(y[m], prob[m])))
    arr = np.vstack(tprs)
    mean_tpr = arr.mean(axis=0)
    sd_tpr = arr.std(axis=0, ddof=1)
    return (
        fpr_grid,
        mean_tpr,
        np.clip(mean_tpr - sd_tpr, 0.0, 1.0),
        np.clip(mean_tpr + sd_tpr, 0.0, 1.0),
        float(np.mean(aucs)),
        float(np.std(aucs, ddof=1)),
    )


def _compute_outer_fold_pr_band(
    y: np.ndarray, prob: np.ndarray, folds: np.ndarray, grid_n: int = 201
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    rec_grid = np.linspace(0.0, 1.0, grid_n)
    precs: List[np.ndarray] = []
    aps: List[float] = []
    for f in sorted(np.unique(folds)):
        m = folds == f
        prec_f, rec_f, _ = precision_recall_curve(y[m], prob[m])
        rec_inc = rec_f[::-1]
        prec_inc = np.maximum.accumulate(prec_f)[::-1]
        uniq_rec, idx_inv = np.unique(rec_inc, return_inverse=True)
        uniq_prec = np.zeros_like(uniq_rec)
        for idx_u in range(len(uniq_rec)):
            uniq_prec[idx_u] = prec_inc[idx_inv == idx_u].max()
        precs.append(np.interp(rec_grid, uniq_rec, uniq_prec))
        aps.append(float(average_precision_score(y[m], prob[m])))
    arr = np.vstack(precs)
    mean_p = arr.mean(axis=0)
    sd_p = arr.std(axis=0, ddof=1)
    return (
        rec_grid,
        mean_p,
        np.clip(mean_p - sd_p, 0.0, 1.0),
        np.clip(mean_p + sd_p, 0.0, 1.0),
        float(np.mean(aps)),
        float(np.std(aps, ddof=1)),
    )


def _draw_cm_cell_v9(
    ax_cm: plt.Axes,
    cm: np.ndarray,
    title_str: str,
    font_cell: float = 7.0,
    title_size: float = 7.4,
    show_yticklabels: bool = True,
) -> None:
    cm_cmap = LinearSegmentedColormap.from_list("ref_blues", ["#EDF4FB", "#B7D4EA", "#3B82B6", "#08306B"])
    row_sums = cm.sum(axis=1, keepdims=True)
    row_props = cm / np.maximum(row_sums, 1)
    ax_cm.imshow(row_props, cmap=cm_cmap, vmin=0.0, vmax=0.95, aspect="equal")
    ax_cm.axhline(0.5, color="white", linewidth=0.9, zorder=3)
    ax_cm.axvline(0.5, color="white", linewidth=0.9, zorder=3)
    for r_i in range(2):
        for c_i in range(2):
            cnt = int(cm[r_i, c_i])
            pct_row = 100.0 * row_props[r_i, c_i]
            txt_col = "white" if row_props[r_i, c_i] > 0.52 else DARK_INK
            ax_cm.text(
                c_i,
                r_i,
                f"{cnt:,}\n({pct_row:.1f}%)",
                ha="center",
                va="center",
                fontsize=font_cell,
                fontweight="bold",
                color=txt_col,
                zorder=4,
            )
    ax_cm.set_xticks([0, 1])
    ax_cm.set_xticklabels(["Control", "ODD Case"], fontsize=6.4)
    ax_cm.set_yticks([0, 1])
    ax_cm.set_yticklabels(["Control", "ODD Case"] if show_yticklabels else ["", ""], fontsize=6.4)
    ax_cm.set_xlabel("Prediction", fontsize=6.7)
    ax_cm.set_ylabel("Ground Truth" if show_yticklabels else "", fontsize=6.7)
    ax_cm.set_title(title_str, loc="left", pad=5.5, fontsize=title_size)
    for sp in ax_cm.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.75)
        sp.set_edgecolor(DARK_INK)
    ax_cm.tick_params(direction="out", top=False, right=False, length=2.8, width=0.7)


def build_fig2_outer_fold_bands() -> None:
    oof_df = pd.read_parquet(ARTIFACTS_DIR / "oof_predictions_full_vs_nopsu.parquet")
    y_true = oof_df["ODD_CP"].to_numpy(dtype=int)
    folds = oof_df["outer_fold"].to_numpy(dtype=int)
    prev = float(y_true.mean())

    series_cfg = [
        ("cat", "CatBoost", VERMILION, "-", 1.65, 0.18, 4),
        ("lr", "Logistic Regression", BLUE, "--", 1.45, 0.15, 3),
        ("rf", "Random Forest", BLUISH_GREEN, "-.", 1.30, 0.13, 2),
    ]

    fig = plt.figure(figsize=(7.09, 4.45), facecolor="white")
    ax_roc = fig.add_axes([0.085, 0.565, 0.390, 0.365])
    ax_pr = fig.add_axes([0.575, 0.565, 0.390, 0.365])
    ax_cm_cat = fig.add_axes([0.130, 0.082, 0.305, 0.355])
    ax_cm_lr = fig.add_axes([0.585, 0.082, 0.305, 0.355])

    style_sci_axis(ax_roc, grid_x=True, grid_y=True)
    style_sci_axis(ax_pr, grid_x=True, grid_y=True)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=0.8, color=LIGHT_GREY, zorder=1)
    ax_pr.axhline(prev, linestyle="--", linewidth=0.85, color=LIGHT_GREY, label=f"Baseline ({prev:.3f})", zorder=1)

    for code, name, col, ls, lw, alpha_band, z in series_cfg:
        prob = oof_df[f"prob_full15_{code}"].to_numpy(dtype=float)
        yhat = oof_df[f"pred_full15_{code}"].to_numpy(dtype=int)
        fpr_g, tpr_m, tpr_lo, tpr_hi, auc_m, auc_sd = _compute_outer_fold_roc_band(y_true, prob, folds)
        rec_g, pr_m, pr_lo, pr_hi, ap_m, ap_sd = _compute_outer_fold_pr_band(y_true, prob, folds)

        tn = int(np.sum((y_true == 0) & (yhat == 0)))
        fp = int(np.sum((y_true == 0) & (yhat == 1)))
        fn = int(np.sum((y_true == 1) & (yhat == 0)))
        tp = int(np.sum((y_true == 1) & (yhat == 1)))
        fpr_pt = fp / max(tn + fp, 1)
        tpr_pt = tp / max(tp + fn, 1)
        prec_pt = tp / max(tp + fp, 1)

        ax_roc.fill_between(fpr_g, tpr_lo, tpr_hi, color=col, alpha=alpha_band, linewidth=0.0, zorder=z - 1)
        ax_roc.plot(fpr_g, tpr_m, color=col, linestyle=ls, linewidth=lw, label=f"{name} ({auc_m:.3f} ± {auc_sd:.3f})", zorder=z)
        ax_pr.fill_between(rec_g, pr_lo, pr_hi, color=col, alpha=alpha_band, linewidth=0.0, zorder=z - 1)
        ax_pr.plot(rec_g, pr_m, color=col, linestyle=ls, linewidth=lw, label=f"{name} ({ap_m:.3f} ± {ap_sd:.3f})", zorder=z)
        ax_roc.scatter([fpr_pt], [tpr_pt], marker="*", s=54, facecolor=col, edgecolor=DARK_INK, linewidths=0.6, zorder=7)
        ax_pr.scatter([tpr_pt], [prec_pt], marker="*", s=54, facecolor=col, edgecolor=DARK_INK, linewidths=0.6, zorder=7)

    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.03)
    ax_roc.set_xlabel("False Positive Rate (1 − Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
    ax_roc.set_title("(a) ROC curve (±1 SD band)", loc="left", pad=6)
    ax_roc.legend(loc="lower right", fontsize=5.5, handlelength=1.6, labelspacing=0.28, frameon=False)

    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(0.0, 1.03)
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(b) Precision–recall curve (±1 SD band)", loc="left", pad=6)
    ax_pr.legend(loc="upper right", fontsize=5.5, handlelength=1.6, labelspacing=0.26, frameon=False)

    for ax_c, code, ttl in [
        (ax_cm_cat, "cat", "(c) Confusion matrix: CatBoost"),
        (ax_cm_lr, "lr", "(d) Confusion matrix: Logistic Regression"),
    ]:
        yh = oof_df[f"pred_full15_{code}"].to_numpy(int)
        cm = np.array(
            [
                [int(np.sum((y_true == 0) & (yh == 0))), int(np.sum((y_true == 0) & (yh == 1)))],
                [int(np.sum((y_true == 1) & (yh == 0))), int(np.sum((y_true == 1) & (yh == 1)))],
            ],
            dtype=int,
        )
        _draw_cm_cell_v9(ax_c, cm, ttl)

    export_figure_bundle(fig, "Fig2_ML_ROC_PR_OuterFoldBands")


def build_supp_fig1_all8_confusion_matrices() -> None:
    oof_df = pd.read_parquet(ARTIFACTS_DIR / "oof_predictions_full_vs_nopsu.parquet")
    y_true = oof_df["ODD_CP"].to_numpy(dtype=int)
    models_8 = [
        ("a", "cat", "CatBoost"),
        ("b", "lsvm", "Linear SVM"),
        ("c", "lr", "Logistic Regression"),
        ("d", "xgb", "XGBoost"),
        ("e", "rf", "Random Forest"),
        ("f", "gb", "Gradient Boosting"),
        ("g", "hgb", "HistGradientBoosting"),
        ("h", "gnb", "Gaussian Naive Bayes"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.40, 4.10), facecolor="white")
    fig.subplots_adjust(left=0.090, right=0.975, top=0.910, bottom=0.110, wspace=0.24, hspace=0.46)
    for idx, (plet, code, name) in enumerate(models_8):
        r_idx, c_idx = divmod(idx, 4)
        ax = axes[r_idx, c_idx]
        yh = oof_df[f"pred_full15_{code}"].to_numpy(dtype=int)
        cm = np.array(
            [
                [int(np.sum((y_true == 0) & (yh == 0))), int(np.sum((y_true == 0) & (yh == 1)))],
                [int(np.sum((y_true == 1) & (yh == 0))), int(np.sum((y_true == 1) & (yh == 1)))],
            ],
            dtype=int,
        )
        _draw_cm_cell_v9(ax, cm, f"({plet}) {name}", font_cell=6.3, title_size=6.8, show_yticklabels=(c_idx == 0))
        if r_idx == 0:
            ax.set_xlabel("")
    export_figure_bundle(fig, "SuppFig1_All8Models_2x4_ConfusionMatrices")


def build_supp_fig2_paired_psu_ablation() -> None:
    df = pd.read_csv(TABLES_DIR / "TableS1_Full8Model_Benchmark.csv")
    df["w_auc"] = df["Full15_AUROC"].astype(float)
    df["wo_auc"] = df["NoPSU14_AUROC"].astype(float)
    df["d_auc"] = df["Delta_AUROC"].astype(float)
    df["p_val"] = df["Delta_AUROC_p"].astype(float)

    def _parse_ci(s: str) -> Tuple[float, float]:
        inside = s.split("(")[1].split(")")[0]
        sep = "–" if "–" in inside else (" to " if " to " in inside else "-")
        a, b = inside.split(sep)
        return float(a.strip()), float(b.strip())

    df["w_lo"], df["w_hi"] = zip(*(_parse_ci(s) for s in df["Full15_AUROC_95CI"]))
    df["wo_lo"], df["wo_hi"] = zip(*(_parse_ci(s) for s in df["NoPSU14_AUROC_95CI"]))
    df["d_lo"], df["d_hi"] = zip(*(_parse_ci(s) for s in df["Delta_AUROC_95CI"]))
    df = df.sort_values(["w_auc", "Classifier"], ascending=[True, False]).reset_index(drop=True)
    y = np.arange(len(df), dtype=float)
    off = 0.14

    fig = plt.figure(figsize=(7.09, 3.15), facecolor="white")
    ax1 = fig.add_axes([0.20, 0.16, 0.36, 0.74])
    ax2 = fig.add_axes([0.61, 0.16, 0.36, 0.74])
    style_sci_axis(ax1, grid_x=True, grid_y=False)
    style_sci_axis(ax2, grid_x=True, grid_y=False)

    ax1.errorbar(
        df["wo_auc"], y - off,
        xerr=[df["wo_auc"] - df["wo_lo"], df["wo_hi"] - df["wo_auc"]],
        fmt="o", color=BLUE, ecolor=BLUE, markerfacecolor="white",
        markeredgewidth=1.0, markersize=4.2, elinewidth=1.0, capsize=2.2,
        label="w/o PSU (14 predictors)", zorder=3,
    )
    ax1.errorbar(
        df["w_auc"], y + off,
        xerr=[df["w_auc"] - df["w_lo"], df["w_hi"] - df["w_auc"]],
        fmt="s", color=VERMILION, ecolor=VERMILION, markerfacecolor=VERMILION,
        markersize=4.1, elinewidth=1.05, capsize=2.2,
        label="w/ PSU (15 predictors)", zorder=4,
    )
    for yi, r in df.iterrows():
        ax1.plot([r["wo_auc"], r["w_auc"]], [yi - off, yi + off], color=LIGHT_GREY, lw=0.75, zorder=2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["Classifier"], fontsize=6.3)
    ax1.set_xlim(0.760, 0.900)
    ax1.set_xlabel("Out-of-Fold AUROC (95% CI)")
    ax1.set_title("(a) AUROC with vs. without PSU", loc="left", pad=6)
    ax1.legend(loc="lower left", fontsize=5.5)

    ax2.axvline(0.0, linestyle="--", color=MUTED_GREY, lw=0.85, zorder=1)
    for yi, r in df.iterrows():
        sig = r["p_val"] < 0.05
        col = VERMILION if sig else MUTED_GREY
        ax2.errorbar(
            [r["d_auc"]], [yi],
            xerr=[[r["d_auc"] - r["d_lo"]], [r["d_hi"] - r["d_auc"]]],
            fmt="D" if sig else "o", color=col, ecolor=col,
            markerfacecolor=col if sig else "white", markeredgewidth=0.95,
            markersize=4.0, elinewidth=1.05, capsize=2.2, zorder=3,
        )
        p_str = "p<0.001" if r["p_val"] < 0.001 else f"p={r[p_val]:.3f}"
        ax2.text(r["d_hi"] + 0.0015, yi, f"{r[d_auc]:+.3f} ({p_str})", va="center", ha="left", fontsize=5.4, color=col)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(-0.006, 0.082)
    ax2.set_xlabel("Paired ΔAUROC: w/ PSU − w/o PSU (95% CI)")
    ax2.set_title("(b) Paired bootstrap ΔAUROC (B = 2,000)", loc="left", pad=6)

    export_figure_bundle(fig, "SuppFig2_Paired_AUROC_With_vs_Without_PSU")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate vector/high-DPI publication Figures 1-4 and Supplementary Figures 1-6.")
    p.add_argument("--output-dir", type=Path, default=OUT_ROOT, help="Output root directory containing processed/, artifacts_ml/, and tables/ (defaults to ./outputs or ODD_OUTPUT_DIR).")
    return p.parse_args()


def main() -> int:
    global ARTIFACTS_DIR, TABLES_DIR, DATA_DIR, FIGURES_DIR, SOURCE_DATA_DIR
    args = parse_args()
    out_root = args.output_dir.resolve()
    DATA_DIR = out_root / "processed"
    ARTIFACTS_DIR = out_root / "artifacts_ml"
    TABLES_DIR = out_root / "tables"
    FIGURES_DIR = out_root / "figures"
    SOURCE_DATA_DIR = FIGURES_DIR / "source_data"

    if not (ARTIFACTS_DIR / "oof_calibration_and_dca.json").is_file():
        raise SystemExit(
            f"ERROR: Model artifacts not found under {ARTIFACTS_DIR}. Run scripts 01-03 first "
            "(or scripts/verify_synthetic_demo.py for synthetic verification)."
        )

    configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    builders = [
        ("Figure 1 (Study Flowchart & Analytic Architecture)", build_fig1),
        ("Figure 2 (ROC/PR Curves With Outer-Fold SD Bands & Confusion Matrices)", build_fig2_outer_fold_bands),
        ("Figure 2 Pooled Reference Variant", build_fig2),
        ("Figure 3 (Out-of-Fold TreeSHAP Global Importance & Educational Interactions)", build_fig3),
        ("Figure 4 (4-Level Educational Screen Time G-Computation Curves)", build_fig5),
        ("Supplementary Figure 1 (2x4 Confusion Matrices Across All 8 Classifiers)", build_supp_fig1_all8_confusion_matrices),
        ("Supplementary Figure 2 (Paired AUROC With vs Without PSU Across All 8 Classifiers)", build_supp_fig2_paired_psu_ablation),
        ("Supplementary Figure 3 (LOESS Calibration & Decision-Curve Analysis)", build_figs3),
        ("Supplementary Figure 4 (Model 1 & Stratum-Specific Forest Plots)", build_fig4),
        ("Supplementary Figure 5 (2-Point Binary Educational Screen Time Curves)", build_figs1),
        ("Supplementary Figure 6 (4-Modality Comparator Screen Curves)", build_figs2),
    ]
    for label, fn in builders:
        print(f"[Figures] Building {label} ...")
        fn()
    print(f"[Figures] Successfully exported all vector/600-DPI figure bundles (.pdf, .svg, .png) to {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
