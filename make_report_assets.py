"""Generate the four flow diagrams used in the 12-week internship report."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY = "#1F4E79"
BLUE = "#2E75B6"
LIGHT = "#EAF1F8"
MINT = "#E2EFDA"
CREAM = "#FFF2CC"
ROSE = "#FCE4E4"
LILAC = "#EDE7F6"
GRAY = "#555555"
OUT = Path(__file__).parent / "report_assets"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=NAVY, fs=11, bold=False, lw=1.6):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            fc=fc, ec=ec, lw=lw, zorder=2,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs, color="#2D2D2D",
        fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35,
    )


def arrow(ax, x1, y1, x2, y2, rad=0.0, lw=1.8):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=18, lw=lw, color=NAVY,
            connectionstyle=f"arc3,rad={rad}", zorder=4,
            shrinkA=2, shrinkB=2,
        )
    )


def elbow(ax, x1, y1, x2, ymid, x3, y2, lw=1.8):
    """Arrow from (x1,y1) down to ymid, across to x3, then down to (x3,y2)."""
    ax.plot([x1, x1], [y1, ymid], color=NAVY, lw=lw, zorder=4, solid_capstyle="round")
    ax.plot([x1, x3], [ymid, ymid], color=NAVY, lw=lw, zorder=4, solid_capstyle="round")
    ax.add_patch(
        FancyArrowPatch(
            (x3, ymid), (x3, y2),
            arrowstyle="-|>", mutation_scale=18, lw=lw, color=NAVY, zorder=4,
            shrinkA=0, shrinkB=2,
        )
    )


def finish(fig, ax, path):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def fig_overview():
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    w, h = 2.7, 1.7
    xs = [0.4, 3.65, 6.9]
    y1, y2 = 6.6, 2.2
    r1 = [
        (xs[0], "Employee Data\n(CSV, HR records)"),
        (xs[1], "Preprocessing &\nEDA (pandas)"),
        (xs[2], "Model Training\nLR / DT / RF / KNN"),
    ]
    r2 = [
        (xs[0], "Evaluation\nF1, ROC-AUC, CV"),
        (xs[1], "Pipeline + Joblib\n(serialised model)"),
        (xs[2], "FastAPI + Web UI\nLow / Medium / High risk"),
    ]
    for i, (x, t) in enumerate(r1):
        box(ax, x, y1, w, h, t, fc=LIGHT if i % 2 == 0 else MINT, fs=11.5)
    for i, (x, t) in enumerate(r2):
        box(ax, x, y2, w, h, t, fc=CREAM if i % 2 == 0 else ROSE, fs=11.5)
    for x in xs[:2]:
        arrow(ax, x + w + 0.05, y1 + h / 2, x + 3.2 - 0.05, y1 + h / 2)
        arrow(ax, x + w + 0.05, y2 + h / 2, x + 3.2 - 0.05, y2 + h / 2)
    elbow(ax, xs[2] + w / 2, y1, xs[0] + w / 2, 4.7, xs[0] + w / 2, y2 + h + 0.05)
    ax.text(5, 9.5, "Employee Attrition Prediction — System Overview",
            ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")
    finish(fig, ax, OUT / "fig_overview.png")


def fig_problem():
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    w, h = 2.9, 6.4
    xs = [0.35, 3.55, 6.75]
    titles = ["Problem Statement", "Proposed Solution", "Expected Outcomes"]
    bodies = [
        "• Manual HR reviews are slow\n  and subjective\n"
        "• Resignations are discovered\n  only after they happen\n"
        "• No early warning of\n  at-risk employees\n"
        "• Retention action comes\n  too late to matter",
        "• Machine Learning model\n  trained on employee records\n"
        "• Predicts attrition probability\n  from 7 HR features\n"
        "• FastAPI service with a\n  browser-based HR interface\n"
        "• Low / Medium / High risk\n  band for every employee",
        "• Employees at risk identified\n  before they resign\n"
        "• Data-driven retention and\n  engagement decisions\n"
        "• Fair, consistent screening\n  across departments\n"
        "• Foundation for a full\n  people-analytics platform",
    ]
    fills = [ROSE, LIGHT, MINT]
    for x, t, b, fc in zip(xs, titles, bodies, fills):
        box(ax, x, 1.2, w, h, "", fc=fc, fs=11)
        ax.text(x + w / 2, 6.9, t, ha="center", va="center",
                fontsize=12.5, color=NAVY, fontweight="bold", zorder=3)
        ax.text(x + w / 2, 4.0, b, ha="center", va="center",
                fontsize=10.2, color="#2D2D2D", zorder=3, linespacing=1.5)
    arrow(ax, xs[0] + w + 0.05, 4.4, xs[1] - 0.05, 4.4)
    arrow(ax, xs[1] + w + 0.05, 4.4, xs[2] - 0.05, 4.4)
    ax.text(5, 9.3, "Problem → Solution → Outcomes",
            ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")
    finish(fig, ax, OUT / "fig_problem.png")


def fig_existing():
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    w, h = 2.15, 1.6
    xs = [0.3, 2.8, 5.3, 7.8]
    steps = [
        "Employee records\nkept in\nspreadsheets",
        "Manual periodic\nreview by\nHR staff",
        "Reactive exit\ninterviews after\nresignation",
        "Turnover already\nhappened —\nno early warning",
    ]
    for i, t in enumerate(steps):
        box(ax, xs[i], 5.4, w, h, t, fc=CREAM if i % 2 == 0 else ROSE, fs=10.5)
    for x in xs[:3]:
        arrow(ax, x + w + 0.05, 5.4 + h / 2, x + 2.45, 5.4 + h / 2)
    box(ax, 0.3, 1.0, 9.75, 3.2, "", fc=LIGHT, fs=10.6)
    ax.text(5.15, 3.55, "Limitations of the existing manual system",
            ha="center", va="center", fontsize=12, color=NAVY, fontweight="bold", zorder=3)
    ax.text(5.15, 2.25,
            "• Time-consuming and labour-intensive        • Subjective and inconsistent between reviewers\n"
            "• Requires experienced HR judgement        • No quantitative early-warning signal\n"
            "• Not scalable across departments          • Retention action begins only after the resignation",
            ha="center", va="center", fontsize=10.6, color="#2D2D2D", zorder=3, linespacing=1.6)
    ax.text(5.15, 9.2, "Existing Manual Attrition-Tracking Workflow",
            ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")
    finish(fig, ax, OUT / "fig_existing.png")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    w, h = 1.72, 1.55
    xs = [0.25, 2.2, 4.15, 6.1, 8.05]
    r1 = ["Collect\nemployee\ndata", "Clean &\nimpute\nmissing", "Exploratory\ndata\nanalysis",
          "Encode &\nscale\nfeatures", "Train / test\nsplit\n(80 / 20)"]
    r2 = ["Train\nsupervised\nmodels", "Tune with\nGridSearch\nCV", "Evaluate\nF1 / ROC-\nAUC",
          "Serialise\nJoblib &\nPickle", "Deploy\nFastAPI +\nWeb UI"]
    y1, y2 = 6.7, 2.3
    for i, t in enumerate(r1):
        box(ax, xs[i], y1, w, h, t, fc=LIGHT, fs=10)
    for i, t in enumerate(r2):
        box(ax, xs[i], y2, w, h, t, fc=MINT, fs=10)
    for row in (y1, y2):
        for x in xs[:4]:
            arrow(ax, x + w + 0.04, row + h / 2, x + 1.95 - 0.04, row + h / 2, lw=1.5)
    elbow(ax, xs[4] + w / 2, y1, xs[0] + w / 2, 4.7, xs[0] + w / 2, y2 + h + 0.05, lw=1.5)
    ax.text(5, 9.5, "Machine Learning Workflow of the Project",
            ha="center", va="center", fontsize=14, color=NAVY, fontweight="bold")
    finish(fig, ax, OUT / "fig_workflow.png")


if __name__ == "__main__":
    fig_overview()
    fig_problem()
    fig_existing()
    fig_workflow()
