# -*- coding: utf-8 -*-
"""Figure S2. Flip-pair networks of the negative-control panel robustness
enumeration. Data: figures/FigureS2_flip_pairs.csv (deterministic
recomputation from the frozen panel HRs; see deep_audit.py AXIS 2).

(a) MIMIC-IV: the 11 leave-two-out pairs (of 120) whose joint deletion
    breaks flag A. Edge label = empirical-null centre HR after deletion.
(b) eICU: the 5 leave-two-out pairs (of 105) whose joint deletion restores
    flag B. Edge label = calibrated lower 95% bound after deletion.
"""
import csv
import math

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Liberation Sans", "Arimo", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CLASSES = {
    "laxative":              ["docusate", "senna", "bisacodyl", "peg"],
    "antiemetic":            ["ondansetron", "metoclopramide"],
    "acid_suppression":      ["famotidine", "pantoprazole"],
    "micronutrient":         ["multivitamin", "thiamine", "folic"],
    "analgesic_antipyretic": ["acetaminophen"],
    "antiseptic":            ["chlorhexidine"],
    "electrolyte":           ["magnesium", "kcl"],
    "prophylactic_anticoag": ["heparin_sc"],
}
NONINERT = {"heparin_sc", "acetaminophen", "thiamine", "multivitamin", "folic"}
CLASS_OF = {c: k for k, v in CLASSES.items() for c in v}

CLASS_COLOR = {
    "laxative":              "#0072B2",
    "antiemetic":            "#E69F00",
    "acid_suppression":      "#009E73",
    "micronutrient":         "#CC79A7",
    "analgesic_antipyretic": "#D55E00",
    "antiseptic":            "#56B4E9",
    "electrolyte":           "#F0E442",
    "prophylactic_anticoag": "#882255",
}
CLASS_LABEL = {
    "laxative": "Laxative",
    "antiemetic": "Antiemetic",
    "acid_suppression": "Acid suppression",
    "micronutrient": "Micronutrient",
    "analgesic_antipyretic": "Analgesic/antipyretic",
    "antiseptic": "Antiseptic",
    "electrolyte": "Electrolyte",
    "prophylactic_anticoag": "Prophylactic anticoagulation",
}
DISPLAY = {"peg": "PEG", "kcl": "KCl", "heparin_sc": "heparin SC",
           "folic": "folic acid"}

PANELS = ["docusate", "senna", "bisacodyl", "peg", "ondansetron",
          "metoclopramide", "famotidine", "pantoprazole", "multivitamin",
          "thiamine", "folic", "acetaminophen", "chlorhexidine",
          "magnesium", "kcl", "heparin_sc"]
PANEL_E = [p for p in PANELS if p != "multivitamin"]

# hand-tuned ring order for the involved nodes (minimises chord crossings)
ORDER_M = ["folic", "thiamine", "peg", "multivitamin", "acetaminophen",
           "heparin_sc"]
ORDER_E = ["thiamine", "pantoprazole", "folic", "chlorhexidine"]


def load_pairs(path="figures/FigureS2_flip_pairs.csv"):
    rows = {"mimic4": [], "eicu": []}
    key = {"MIMIC-IV": "mimic4", "eICU": "eicu"}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[key[r["database"]]].append(r)
    return rows


def layout(panel, involved_order):
    """Involved nodes on a top arc (150 deg -> 30 deg); all others on the
    remaining lower arc (175 deg -> 365 deg), strictly separated."""
    others = [p for p in panel if p not in involved_order]
    pos = {}
    ni, no = len(involved_order), len(others)
    for i, node in enumerate(involved_order):
        ang = math.radians(150 - i * (120 / max(ni - 1, 1)))
        pos[node] = (math.cos(ang), math.sin(ang))
    for j, node in enumerate(others):
        ang = math.radians(175 + (j + 0.5) * (190 / no))
        pos[node] = (math.cos(ang), math.sin(ang))
    return pos


def draw_panel(ax, pairs, panel, involved_order, title, edge_key):
    deg = {c: sum(1 for r in pairs if c in (r["control_a"], r["control_b"]))
           for c in panel}
    pos = layout(panel, involved_order)

    # edges: label at chord midpoint with alternating perpendicular offset
    for k, r in enumerate(pairs):
        a, b = r["control_a"], r["control_b"]
        x1, y1 = pos[a]
        x2, y2 = pos[b]
        both_ni = r["both_noninert"] == "True"
        ax.plot([x1, x2], [y1, y2], color="#B2182B" if both_ni else "#8A8A8A",
                lw=2.0 if both_ni else 1.2, alpha=0.9 if both_ni else 0.65,
                zorder=2)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy) or 1.0
        # short chords (adjacent nodes) need a larger perpendicular push so
        # the label clears the node markers; alternate sides to avoid
        # label-label collisions on near-parallel chords
        base = 0.16 if ln < 0.75 else 0.075
        off = base if k % 2 == 0 else -base
        mx, my = mx - dy / ln * off, my + dx / ln * off
        ax.text(mx, my, "{:.3f}".format(float(r[edge_key])), fontsize=6.4,
                ha="center", va="center", zorder=4,
                color="#7F0000" if both_ni else "#3A3A3A",
                bbox=dict(boxstyle="round,pad=0.12", fc="white",
                          ec="none", alpha=0.9))

    # nodes
    for c in panel:
        x, y = pos[c]
        d = deg[c]
        size = 340 + 240 * d
        isolated = d == 0
        ax.scatter([x], [y], s=size, zorder=3,
                   c=CLASS_COLOR[CLASS_OF[c]],
                   alpha=0.30 if isolated else 1.0,
                   edgecolors="black" if c in NONINERT else "#444444",
                   linewidths=2.4 if c in NONINERT else 0.7)
        rr = math.hypot(x, y)
        lx, ly = x * (1 + 0.235 / rr), y * (1 + 0.235 / rr)
        ax.text(lx, ly, DISPLAY.get(c, c), fontsize=8.4, ha="center",
                va="center", zorder=5,
                color="#1a1a1a" if not isolated else "#707070",
                fontweight="bold" if c in NONINERT else "normal")

    ax.set_title(title, fontsize=10.5, loc="center", pad=6)
    ax.set_xlim(-1.62, 1.62)
    ax.set_ylim(-1.5, 1.62)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    pairs = load_pairs()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 8.0))

    draw_panel(axes[0], pairs["mimic4"], PANELS, ORDER_M,
               "(a) MIMIC-IV: 11 of 120 leave-two-out pairs break flag A",
               "mu_hr")
    draw_panel(axes[1], pairs["eicu"], PANEL_E, ORDER_E,
               "(b) eICU: 5 of 105 leave-two-out pairs restore flag B",
               "cal_ci_low")

    class_handles = [Patch(facecolor=CLASS_COLOR[k], edgecolor="#444444",
                           lw=0.7, label=CLASS_LABEL[k]) for k in CLASSES]
    style_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#BBBBBB",
               markeredgecolor="black", markeredgewidth=2.4, markersize=12,
               label="not credibly inert (thick border)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#BBBBBB",
               markeredgecolor="#444444", markeredgewidth=0.7, markersize=12,
               alpha=0.30, label="in no flip pair (faded); size ~ degree"),
        Line2D([0], [0], color="#B2182B", lw=2.0,
               label="both controls not inert"),
        Line2D([0], [0], color="#8A8A8A", lw=1.2,
               label="one control inert"),
    ]
    leg1 = fig.legend(handles=class_handles, loc="lower left",
                      bbox_to_anchor=(0.015, 0.055), fontsize=7.8,
                      frameon=False, ncol=2, title="Therapeutic class",
                      title_fontsize=8.4, columnspacing=0.9,
                      handletextpad=0.5)
    fig.legend(handles=style_handles, loc="lower right",
               bbox_to_anchor=(0.985, 0.055), fontsize=7.8, frameon=False,
               title="Node / edge", title_fontsize=8.4,
               handletextpad=0.5)

    fig.text(0.265, 0.012,
             "edge label: empirical-null centre HR after deleting the pair "
             "(flag A breaks when its 95% CI reaches 1.00)",
             fontsize=7.8, ha="center", color="#333333")
    fig.text(0.735, 0.012,
             "edge label: calibrated lower 95% bound after deleting the pair "
             "(flag B is restored when it exceeds 0.43)",
             fontsize=7.8, ha="center", color="#333333")

    fig.tight_layout(rect=[0, 0.10, 1, 1])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(f"figures/FigureS2_flip_network.{ext}",
                    dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    print("saved figures/FigureS2_flip_network.{png,pdf,svg}")


if __name__ == "__main__":
    main()
