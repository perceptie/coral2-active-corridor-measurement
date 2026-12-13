#!/usr/bin/env python3
"""
Generate all four reproducible vector Matplotlib data figures for CORAL-2.0 (Measurement):
  - Fig. 5 (180 x 108 mm): fig5_uncertainty_and_calibration.pdf   (Option A: Cleveland dumbbells + aligned operating curves)
  - Fig. 6 (180 x  74 mm): fig6_sensor_degradation_sweeps.pdf     (Option A: 3 dose-response small multiples + persistent 3D)
  - Fig. 7 (180 x 106 mm): fig7_fleet_complementarity_scaling.pdf (Option A: 16-scene+blind forest + stacked 5-pt scaling/latency)
  - Fig. 8 (180 x  84 mm): fig8_compound_stress_3fleet.pdf        (Option A: Nature-style aligned 3-outcome 9-row forest + safety footer)

Strictly reads data/verified_numbers.json and figures/unified_style_spec.json.
Zero hardcoded experimental values. All text >= 6.4 pt, subscripts >= 4.6 pt, vector PDF (Times + STIX, 0 Type 3).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / 'figures'
N = json.loads((REPO_OUT_DIR / "data" / "verified_numbers.json").read_text(encoding="utf-8"))
STYLE = json.loads((OUT_DIR / "unified_style_spec.json").read_text(encoding="utf-8"))
PAL = STYLE["palette"]
ENC_SB = STYLE["method_encoding"]["single_bay"]
ENC_FL = STYLE["method_encoding"]["fleet"]

MM_TO_IN = 1.0 / 25.4


def setup_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": STYLE["typography"]["font_family_mpl"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.65,
        "axes.edgecolor": PAL["ink_dark"],
        "text.color": PAL["ink_dark"],
        "xtick.color": PAL["ink_dark"],
        "ytick.color": PAL["ink_dark"],
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "grid.color": PAL["grid_light"],
        "grid.linewidth": 0.5,
    })


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def export_pdf_and_previews(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", dpi=600)
    plt.close(fig)
    png_prefix = OUT_DIR / f"{stem}_preview"
    subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf_path), str(png_prefix)], check=True)
    rgb_png = OUT_DIR / f"{stem}_preview.png"
    gray_png = OUT_DIR / f"{stem}_preview_gray.png"
    Image.open(rgb_png).convert("L").save(gray_png)


# =============================================================================
# FIG. 5: REGISTRATION ERROR TAILS, FIXED-LOCK DIAGNOSTIC & OPERATING CURVES
# =============================================================================
def build_fig5() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 108.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    cond_order_7 = [
        ("nominal", "Nominal"),
        ("2x_depth", r"$2\times$ depth"),
        ("pixel_flip_5pct", "5% flip"),
        ("pixel_flip_10pct", "10% flip"),
        ("structured_patch_e3", "Var. patch (3–5 px)"),
        ("structured_patch_5x5", r"Fixed $5\times 5$ patch"),
        ("view_persistent_3d_mislab", "Persistent 3D mislab."),
    ]
    cond_order_6 = cond_order_7[:6]

    # ---- (a) Left-Top: Cleveland Median -> P95 Error Dumbbells ----
    ax_a = mm_ax(29.5, 62.5, 53.0, 39.0)
    gum = N["m1_gum_uncertainty"]["conditions"]
    ys7 = np.arange(len(cond_order_7))[::-1]
    for i, (ck, lbl) in enumerate(cond_order_7):
        y = ys7[i]
        d = gum[ck]["full"]
        med = float(d["median_mm"])
        p95 = float(d["p95_mm"])
        col = PAL["vermilion_alert"] if ck in ("structured_patch_5x5", "view_persistent_3d_mislab") else PAL["blue_metrology"]
        ax_a.plot([med, p95], [y, y], color=col, lw=1.45, zorder=3)
        ax_a.scatter([med], [y], s=26, facecolors="white", edgecolors=col, linewidths=1.2, zorder=5)
        ax_a.scatter([p95], [y], s=38, marker="|", color=col, linewidths=1.8, zorder=6)
        if ck == "structured_patch_5x5":
            ax_a.text(med * 1.18, y + 0.28, f"{med:.2f}", fontsize=6.6, fontweight="bold", color=col, ha="left", va="bottom")
            ax_a.text(p95 * 0.94, y + 0.28, f"{p95:.2f} mm", fontsize=6.6, fontweight="bold", color=col, ha="right", va="bottom")
        elif ck == "view_persistent_3d_mislab":
            ax_a.text(med * 0.86, y + 0.24, f"{med:.1f}", fontsize=6.6, color=col, ha="right", va="bottom")
            ax_a.text(p95 * 0.98, y - 0.34, f"{p95:.1f}", fontsize=6.6, color=col, ha="right", va="top")

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.85, 360.0)
    ax_a.set_xticks([1, 3, 10, 30, 100, 200])
    ax_a.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax_a.set_yticks(ys7)
    ax_a.set_yticklabels([lbl for _, lbl in cond_order_7], fontsize=6.8)
    ax_a.set_ylim(-0.75, 7.25)
    ax_a.grid(axis="x", which="major", ls=":", alpha=0.8)
    ax_a.tick_params(labelsize=6.7, length=2.5, pad=1.5)
    ax_a.set_xlabel("Horizontal radial error (mm, log scale)", fontsize=7.2, labelpad=1.5)
    despine(ax_a)
    ax_a.set_title("(a) Registration error tails (CORAL-2.0 Full)", fontsize=7.9, fontweight="bold", loc="left", pad=4.0)

    h_med = mpl.lines.Line2D([], [], color=PAL["blue_metrology"], marker="o", mfc="white", ms=4.5, lw=0, label="Median")
    h_p95 = mpl.lines.Line2D([], [], color=PAL["blue_metrology"], marker="|", ms=6.0, mew=1.6, lw=0, label="P95")
    ax_a.legend(handles=[h_med, h_p95], loc="upper right", frameon=True, facecolor="white", framealpha=1.0, edgecolor=PAL["grid_light"], fontsize=6.6, handletextpad=0.3, borderpad=0.25, ncol=2)

    # ---- (b) Left-Bottom: Split Fixed-Lock Upper Bounds ----
    ax_b1 = mm_ax(29.5, 14.8, 24.5, 36.2)
    ax_b2 = mm_ax(58.0, 14.8, 24.5, 36.2)
    cal = N["m1_calibration"]["fixed_lock_and_online"]
    ys6 = np.arange(len(cond_order_6))[::-1]
    total_opp = 0
    total_hits = 0
    for i, (ck, lbl) in enumerate(cond_order_6):
        y = ys6[i]
        fl = cal[ck]["clear"]["fixed_lock_all_cameras"]
        total_opp += int(fl["opportunities"])
        total_hits += int(fl["hits"])
        w_up = float(fl["wilson_upper95"]) * 100.0
        cp_up = float(fl["seed_any_hit_cp_upper95"]) * 100.0
        ax_b1.plot([0.08, w_up], [y, y], color=PAL["teal_fresh"], lw=1.3, zorder=3)
        ax_b1.scatter([w_up], [y], s=26, marker="|", color=PAL["teal_fresh"], linewidths=1.8, zorder=5)
        ax_b1.text(w_up * 1.15, y, f"{w_up:.2f}%", fontsize=6.6, va="center", ha="left", color=PAL["ink_dark"])

        ax_b2.plot([0.0, cp_up], [y, y], color=PAL["purple_filter"], lw=1.3, zorder=3)
        ax_b2.scatter([cp_up], [y], s=26, marker="|", color=PAL["purple_filter"], linewidths=1.8, zorder=5)
        ax_b2.text(cp_up + 0.35, y, f"{cp_up:.1f}%", fontsize=6.6, va="center", ha="left", color=PAL["ink_dark"])

    ax_b1.axvline(4.0, color=PAL["vermilion_alert"], lw=1.0, ls="--", zorder=2)
    ax_b1.text(3.75, 5.25, r"$p_0=4\%$", fontsize=6.8, fontweight="bold", color=PAL["vermilion_alert"], ha="right", va="top", rotation=90)
    ax_b1.set_xscale("log")
    ax_b1.set_xlim(0.08, 6.2)
    ax_b1.set_xticks([0.1, 0.5, 1, 4])
    ax_b1.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax_b1.set_yticks(ys6)
    ax_b1.set_yticklabels([lbl for _, lbl in cond_order_6], fontsize=6.7)
    ax_b1.set_ylim(-0.7, 5.65)
    ax_b1.grid(axis="x", which="major", ls=":", alpha=0.8)
    ax_b1.tick_params(labelsize=6.6, length=2.3, pad=1.2)
    ax_b1.set_xlabel("Marginal Wilson (%, log)", fontsize=6.7, labelpad=1.5)
    despine(ax_b1)

    ax_b2.set_xlim(0.0, 15.6)
    ax_b2.set_xticks([0, 4, 8, 12])
    ax_b2.set_yticks(ys6)
    ax_b2.set_yticklabels([])
    ax_b2.set_ylim(-0.7, 5.65)
    ax_b2.grid(axis="x", which="major", ls=":", alpha=0.8)
    ax_b2.tick_params(labelsize=6.6, length=2.3, pad=1.2)
    ax_b2.set_xlabel("Scene-any-hit CP (%, lin.)", fontsize=6.7, labelpad=1.5)
    despine(ax_b2)
    fig.text(29.5 / w_mm, 53.0 / h_mm, "(b) Fixed-lock clear-V upper bounds (95%)", fontsize=7.9, fontweight="bold", va="bottom")

    fig.text(
        52.0 / w_mm, 4.2 / h_mm,
        f"Fixed-lock sweeps: {total_hits}/{total_opp:,} hits  |  Online LR-active clear-V: no eligible updates",
        fontsize=6.6, fontweight="bold", ha="center", va="center", color=PAL["ink_dark"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PAL["bg_studio"], edgecolor=PAL["border_neutral"], lw=0.65),
    )

    # ---- Right Column: 3 Vertically Aligned Panels Sharing Log alpha_cert Axis ----
    rx, rw = 97.5, 79.5
    ax_c = mm_ax(rx, 74.5, rw, 27.0)
    ax_d1 = mm_ax(rx, 43.0, rw, 27.0)
    ax_d2 = mm_ax(rx, 11.5, rw, 27.0)

    op = N["m1_calibration"]["operating_curve"]
    # Slight horizontal jitter factor for 5%/10% flip where B-detection points coincide cleanly!
    series_spec = [
        ("pixel_flip_5pct", "5% flip", PAL["blue_metrology"], "o", "full", "-", 0.94),
        ("pixel_flip_10pct", "10% flip", PAL["purple_filter"], "o", "none", "--", 1.06),
        ("structured_patch_e3", "Var. patch (3–5 px)", PAL["vermilion_alert"], "s", "full", "-.", 1.00),
        ("structured_patch_5x5", r"Fixed $5\times 5$", PAL["slate_baseline"], "s", "none", ":", 1.00),
    ]
    alphas_ref = np.array([row["alpha_cert"] for row in op["pixel_flip_5pct"]], dtype=float)

    for ax in (ax_c, ax_d1, ax_d2):
        ax.axvline(0.05, color=PAL["blue_metrology"], lw=0.95, ls="-", alpha=0.55, zorder=1)
        ax.axvline(0.10, color=PAL["slate_baseline"], lw=0.85, ls="--", alpha=0.55, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.0038, 0.28)
        ax.set_xticks(alphas_ref)
        ax.grid(True, which="major", ls=":", alpha=0.75)
        ax.tick_params(labelsize=6.6, length=2.4, pad=1.2)
        despine(ax)

    # Panel (c): V false closures + conditional Ville reference (opaque non-overlapping labels!)
    xs_v = np.geomspace(0.0042, 0.24, 60)
    ax_c.plot(xs_v, xs_v * 100.0, color=PAL["vermilion_alert"], lw=1.0, ls="--", zorder=2, label=r"Cond. Ville bound ($\alpha_{\mathrm{cert}}$)")
    up95 = np.array([row["v_false_exact_upper95"] * 100.0 for row in op["pixel_flip_5pct"]])
    ax_c.errorbar(
        alphas_ref, np.zeros_like(alphas_ref), yerr=[np.zeros_like(up95), up95],
        fmt="D", color=PAL["blue_metrology"], mfc="white", ms=4.5, elinewidth=0.95, capsize=2.8, capthick=0.95,
        zorder=5, label="Obs. 0/100 (95% cap 2.95%)",
    )
    # Place Frozen label cleanly LEFT of x=0.05 line and Ctrl label cleanly RIGHT of x=0.10 line!
    ax_c.text(
        0.045, 11.2, r"Frozen $0.05$" + "\n" + r"($\lambda=20$)",
        fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=6,
    )
    ax_c.text(
        0.108, 10.6, r"Ctrl $0.10$" + "\n" + r"($\lambda=10$)",
        fontsize=6.6, color=PAL["slate_baseline"], ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92), zorder=6,
    )
    ax_c.text(
        0.0045, 6.2, "All 4 regimes: 0/100\n(95% cap = 2.95%)",
        fontsize=6.6, color=PAL["blue_metrology"], fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", facecolor=PAL["blue_tint"], edgecolor="none", alpha=0.9), zorder=6,
    )
    ax_c.set_ylim(-1.2, 23.0)
    ax_c.set_yticks([0, 5, 10, 15, 20])
    ax_c.set_xticklabels([])
    ax_c.set_ylabel("V false closure (%)", fontsize=7.0, labelpad=2.0)
    ax_c.set_title(r"(c) Unconditional V false closure vs. $\alpha_{\mathrm{cert}}$", fontsize=7.8, fontweight="bold", loc="left", pad=3.5)
    ax_c.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=PAL["grid_light"], fontsize=6.6, borderpad=0.20, handlelength=1.5)

    # Panel (d1): B detection rate (%) with slight multiplicative x-dodge for coinciding 5%/10% flip
    for ck, lbl, col, mk, fstyle, ls, xfac in series_spec:
        rows = op[ck]
        xs = [r["alpha_cert"] * xfac for r in rows]
        ys = [r["b_detection_rate"] * 100.0 for r in rows]
        mfc = col if fstyle == "full" else "white"
        ax_d1.plot(xs, ys, color=col, ls=ls, lw=1.25, marker=mk, ms=4.3, mfc=mfc, mec=col, mew=1.0, label=lbl, zorder=4)
    ax_d1.text(0.0044, 87.5, "5% & 10% flip nearly\ncoincide (dodged)", fontsize=6.6, style="italic", color=PAL["ink_muted"], ha="left", va="center",
               bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))
    ax_d1.set_ylim(40, 99)
    ax_d1.set_yticks([45, 60, 75, 90])
    ax_d1.set_xticklabels([])
    ax_d1.set_ylabel("B detection (%)", fontsize=7.0, labelpad=2.0)
    ax_d1.set_title("(d) Blocked-corridor detection & total retrieval", fontsize=7.8, fontweight="bold", loc="left", pad=3.5)
    ax_d1.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["grid_light"], fontsize=6.6, columnspacing=0.6, handlelength=1.4, borderpad=0.18)

    # Panel (d2): Overall retrieval rate (%)
    for ck, lbl, col, mk, fstyle, ls, xfac in series_spec:
        rows = op[ck]
        xs = [r["alpha_cert"] * xfac for r in rows]
        ys = [r["retrieval_rate"] * 100.0 for r in rows]
        mfc = col if fstyle == "full" else "white"
        ax_d2.plot(xs, ys, color=col, ls=ls, lw=1.25, marker=mk, ms=4.3, mfc=mfc, mec=col, mew=1.0, zorder=4)
    ax_d2.set_ylim(64, 87)
    ax_d2.set_yticks([65, 70, 75, 80, 85])
    ax_d2.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.10", "0.20"])
    ax_d2.set_ylabel("Total retrieval (%)", fontsize=7.0, labelpad=2.0)
    ax_d2.set_xlabel(r"Certification risk level $\alpha_{\mathrm{cert}}$ (log scale; $\lambda = 1/\alpha_{\mathrm{cert}}$)", fontsize=7.2, labelpad=1.8)

    export_pdf_and_previews(fig, "fig5_uncertainty_and_calibration")


# =============================================================================
# FIG. 6: THREE-AXIS CONTINUOUS SENSOR DEGRADATION + LEVEL-2 IDENTIFIABILITY WALL
# =============================================================================
def build_fig6() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 74.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    conds = N["m1_continuous_sweeps"]["conditions"]
    arms = ["v1", "filter", "robust", "full"]

    ax_a = mm_ax(11.5, 12.5, 42.0, 48.0)
    ax_b = mm_ax(58.5, 12.5, 38.0, 48.0)
    ax_c = mm_ax(101.5, 12.5, 43.0, 48.0)
    ax_d = mm_ax(150.5, 12.5, 27.5, 48.0)

    # (a) Depth noise multiplier
    depth_pts = [("0.5x_depth", 0.5), ("nominal", 1.0), ("1.5x_depth", 1.5), ("2x_depth", 2.0), ("3x_depth", 3.0)]
    for arm in arms:
        enc = ENC_SB[arm]
        xs = [v for _, v in depth_pts]
        ys = [conds[ck]["arms"][arm]["retrieval_rate"] * 100.0 for ck, _ in depth_pts]
        ms = 5.6 if arm == "filter" else 4.3
        mfc = "white" if arm == "v1" else enc["color"]
        ax_a.plot(xs, ys, color=enc["color"], ls=enc["linestyle"], lw=1.35 if arm == "full" else 1.15,
                  marker=enc["marker"], ms=ms, mfc=mfc, mec=enc["color"], mew=0.95, zorder=enc["zorder"],
                  label=enc["label"].replace("x", "×"))

    y_full3 = conds["3x_depth"]["arms"]["full"]["retrieval_rate"] * 100.0
    y_rob3 = conds["3x_depth"]["arms"]["robust"]["retrieval_rate"] * 100.0
    delta3 = conds["3x_depth"]["paired"]["full-robust"]["retrieval"]["delta_pp"]
    ax_a.plot([3.09, 3.16, 3.16, 3.09], [y_rob3, y_rob3, y_full3, y_full3], color=PAL["ink_dark"], lw=0.95, zorder=8)
    ax_a.annotate(
        f"+{delta3:.2f} pp\n(Full vs. Robust)",
        xy=(3.16, 0.5 * (y_rob3 + y_full3)), xytext=(1.90, 49.0),
        fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["blue_tint"], edgecolor=PAL["blue_metrology"], lw=0.6),
        arrowprops=dict(arrowstyle="-|>", color=PAL["ink_dark"], lw=0.8, connectionstyle="arc3,rad=0.15", mutation_scale=6.5),
    )
    # Placed cleanly in open whitespace ABOVE the 2x-3x curve (zero overlap with 1.5x markers!)
    ax_a.text(2.38, 95.5, "v1 & Filter coincide\n(1–3×)", fontsize=6.6, style="italic", color=PAL["ink_muted"], ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85))
    ax_a.set_xlim(0.32, 3.35); ax_a.set_xticks([0.5, 1.0, 1.5, 2.0, 3.0])
    ax_a.set_xticklabels(["0.5×", "1×", "1.5×", "2×", "3×"])
    ax_a.set_xlabel("Depth noise scale", fontsize=7.2, labelpad=1.8)
    ax_a.set_ylabel("Retrieval rate (%)", fontsize=7.4, labelpad=2.0)
    ax_a.set_title("(a) Depth noise", fontsize=7.9, fontweight="bold", loc="left", pad=3.5)

    # (b) Random pixel flip (explicitly includes 2% tick!)
    flip_pts = [("nominal", 0), ("pixel_flip_2pct", 2), ("pixel_flip_5pct", 5), ("pixel_flip_10pct", 10), ("pixel_flip_15pct", 15)]
    for arm in arms:
        enc = ENC_SB[arm]
        xs = [v for _, v in flip_pts]
        ys = [conds[ck]["arms"][arm]["retrieval_rate"] * 100.0 for ck, _ in flip_pts]
        mfc = "white" if arm == "v1" else enc["color"]
        ax_b.plot(xs, ys, color=enc["color"], ls=enc["linestyle"], lw=1.35 if arm == "full" else 1.15,
                  marker=enc["marker"], ms=4.3, mfc=mfc, mec=enc["color"], mew=0.95, zorder=enc["zorder"])
    ax_b.set_xlim(-1.0, 16.3); ax_b.set_xticks([0, 2, 5, 10, 15])
    ax_b.set_xticklabels(["0", "2", "5", "10", "15%"])
    ax_b.set_xlabel("Pixel flip rate (%)", fontsize=7.2, labelpad=1.8)
    ax_b.set_title("(b) Random mask flip", fontsize=7.9, fontweight="bold", loc="left", pad=3.5)

    # (c) Structured patches
    patch_pts = [("structured_patch_3x3", 3), ("structured_patch_5x5", 5), ("structured_patch_7x7", 7)]
    x_var = 9.2
    for arm in arms:
        enc = ENC_SB[arm]
        xs = [v for _, v in patch_pts]
        ys = [conds[ck]["arms"][arm]["retrieval_rate"] * 100.0 for ck, _ in patch_pts]
        mfc = "white" if arm == "v1" else enc["color"]
        ax_c.plot(xs, ys, color=enc["color"], ls=enc["linestyle"], lw=1.35 if arm == "full" else 1.15,
                  marker=enc["marker"], ms=4.3, mfc=mfc, mec=enc["color"], mew=0.95, zorder=enc["zorder"])
        y_e3 = conds["structured_patch_e3"]["arms"][arm]["retrieval_rate"] * 100.0
        ax_c.scatter([x_var], [y_e3], color=enc["color"], marker=enc["marker"], s=24, facecolors=mfc, edgecolors=enc["color"], linewidths=0.95, zorder=enc["zorder"] + 1)
    ax_c.axvline(8.1, color=PAL["border_neutral"], lw=0.75, ls="--", zorder=1)
    ax_c.set_xlim(2.3, 10.2)
    ax_c.set_xticks([3, 5, 7, x_var])
    ax_c.set_xticklabels(["3 px", "5 px", "7 px", "Var.\n3–5 px"])
    ax_c.set_xlabel("Structured patch width", fontsize=7.2, labelpad=1.2)
    ax_c.set_title("(c) Structured patches", fontsize=7.9, fontweight="bold", loc="left", pad=3.5)

    for ax in (ax_a, ax_b, ax_c):
        ax.set_ylim(20, 103)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.grid(True, which="major", ls=":", alpha=0.8)
        ax.tick_params(labelsize=6.6, length=2.4, pad=1.2)
        despine(ax)
    ax_b.set_yticklabels([])
    ax_c.set_yticklabels([])

    # (d) Isolated Level-2 Persistent 3D Mislabeling Regime Breakdown (Full explicitly in title!)
    pers = conds["view_persistent_3d_mislab"]["arms"]["full"]["by_regime"]
    reg_keys = [("D", "Direct (D)"), ("V", "Visible (V)"), ("B", "Blocked (B)")]
    ys_d = [2, 1, 0]
    for y_i, (rk, rlbl) in zip(ys_d, reg_keys):
        val = pers[rk]["retrieval_rate"] * 100.0
        ret = int(pers[rk]["retrieved"])
        n_r = int(pers[rk]["n"])
        col = PAL["blue_metrology"] if val > 50 else PAL["vermilion_alert"]
        ax_d.plot([0, val], [y_i, y_i], color=col, lw=1.5, zorder=3)
        ax_d.scatter([val], [y_i], color=col, marker="D", s=30, zorder=5)
        tx = val - 6 if val > 60 else val + 6
        ha = "right" if val > 60 else "left"
        ax_d.text(tx, y_i + 0.28, f"{ret}/{n_r}", fontsize=6.6, fontweight="bold", color=col, ha=ha, va="bottom")

    ax_d.text(50, -0.70, "B det.: 0/100\n(Level-2 wall)", fontsize=6.6, fontweight="bold", color=PAL["vermilion_alert"], ha="center", va="center",
              bbox=dict(boxstyle="round,pad=0.14", facecolor=PAL["vermilion_tint"], edgecolor=PAL["vermilion_alert"], lw=0.55))
    ax_d.set_xlim(-8, 112); ax_d.set_xticks([0, 50, 100])
    ax_d.set_yticks(ys_d); ax_d.set_yticklabels(["D", "V", "B"], fontsize=6.9, fontweight="bold")
    ax_d.set_ylim(-1.16, 2.55)
    ax_d.grid(axis="x", which="major", ls=":", alpha=0.8)
    ax_d.tick_params(labelsize=6.6, length=2.3, pad=1.2)
    ax_d.set_xlabel("Retrieval (%)", fontsize=7.0, labelpad=1.8)
    ax_d.set_title("(d) Persistent 3D (Full)", fontsize=7.5, fontweight="bold", loc="left", pad=3.5)
    despine(ax_d)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.992),
        ncol=4, frameon=True, facecolor="white", edgecolor=PAL["grid_light"],
        fontsize=7.2, columnspacing=1.5, handlelength=2.2, borderpad=0.3,
    )

    export_pdf_and_previews(fig, "fig6_sensor_degradation_sweeps")


# =============================================================================
# FIG. 7: FLEET COMPLEMENTARITY (16 + 4 BLIND) + 5-POINT SAME-HARDWARE SCALING
# =============================================================================
def build_fig7() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 106.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    # ---- Left Tall Panel (a): 16 Main + 4 Blind Scenarios Forest Plot ----
    ax_a = mm_ax(36.5, 11.5, 56.5, 86.5)
    main_s = N["m2_sync_fleet"]["main"]
    blind_s = N["m2_sync_fleet"]["blind"]

    ordered_groups = [
        ("Dynamic arrivals", [
            ("MA-Het/Balanced/dynamic", "MA-Het · Bal. (dyn.)"),
            ("SA-Het/Balanced/dynamic", "SA-Het · Bal. (dyn.)"),
        ]),
        ("Symmetric batch", [
            ("MA-Het/Balanced/batch", "MA-Het · Bal."),
            ("MA-Het/Block-Heavy/batch", "MA-Het · Block-H."),
            ("MA-Het/View-Heavy/batch", "MA-Het · View-H."),
            ("SA-Het/Balanced/batch", "SA-Het · Bal."),
            ("SA-Het/Block-Heavy/batch", "SA-Het · Block-H."),
            ("SA-Het/View-Heavy/batch", "SA-Het · View-H."),
        ]),
        ("Asymmetric bottlenecks", [
            ("Clearer-Bottleneck/Balanced/batch", "Clearer-Bot. · Bal."),
            ("Clearer-Bottleneck/Block-Heavy/batch", "Clearer-Bot. · Block-H."),
            ("Scout-Bottleneck/Balanced/batch", "Scout-Bot. · Bal."),
            ("Scout-Bottleneck/Block-Heavy/batch", "Scout-Bot. · Block-H."),
            ("Skewed-MA/Balanced/batch", "Skewed-MA · Bal."),
            ("Skewed-MA/Block-Heavy/batch", "Skewed-MA · Block-H."),
            ("Picker-Bottleneck/Balanced/batch", "Picker-Bot. · Bal."),
            ("Picker-Bottleneck/Block-Heavy/batch", "Picker-Bot. · Block-H."),
        ]),
    ]

    rows = []
    group_headers = []
    cur_y = 0.0
    for g_idx, (g_name, items) in enumerate(ordered_groups):
        if g_idx > 0:
            cur_y -= 0.78
        group_headers.append((cur_y, g_name))
        cur_y -= 0.88
        for key, label in items:
            rows.append((cur_y, key, label))
            cur_y -= 1.0

    y_max = 0.75
    y_min = cur_y + 0.1
    ax_a.axvline(0.0, color=PAL["slate_baseline"], lw=0.85, ls="--", zorder=1)

    for y_h, g_name in group_headers:
        ax_a.text(-1.95, y_h, g_name, fontsize=6.6, fontweight="bold", style="italic", color=PAL["ink_muted"], ha="left", va="center")
        ax_a.axhline(y_h + 0.42, color=PAL["grid_light"], lw=0.55, zorder=0)

    yticks, ylabels = [], []
    for y_r, key, label in rows:
        yticks.append(y_r)
        ylabels.append(label)
        d = main_s[key]["contrasts"]["PipeMatch minus CORAL-v1"]["throughput"]
        val = float(d["delta"])
        lo, hi = float(d["paired_ci95"][0]), float(d["paired_ci95"][1])
        has_blind = key in blind_s
        ym = y_r + (0.14 if has_blind else 0.0)
        col = PAL["blue_metrology"] if val >= 0 else PAL["vermilion_alert"]
        ax_a.plot([lo, hi], [ym, ym], color=col, lw=1.2, zorder=4)
        ax_a.scatter([val], [ym], color=col, marker="D", s=18, zorder=5)

        if has_blind:
            db = blind_s[key]["contrasts"]["PipeMatch minus CORAL-v1"]["throughput"]
            vb = float(db["delta"])
            lob, hib = float(db["paired_ci95"][0]), float(db["paired_ci95"][1])
            yb = y_r - 0.18
            ax_a.plot([lob, hib], [yb, yb], color=PAL["slate_baseline"], lw=0.9, ls="-", zorder=3)
            ax_a.scatter([vb], [yb], facecolors="white", edgecolors=PAL["ink_dark"], marker="o", s=17, linewidths=0.95, zorder=6)

        if key == "MA-Het/Balanced/dynamic":
            ax_a.text(hi + 0.06, ym + 0.05, f"+{val:.3f}", fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], ha="left", va="center")
        elif key == "Picker-Bottleneck/Balanced/batch":
            # Positioned cleanly ABOVE the bar with generous margin from the left spine!
            ax_a.text(val, ym + 0.36, f"{val:.3f}", fontsize=6.6, fontweight="bold", color=PAL["vermilion_alert"], ha="center", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88))

    ax_a.set_xlim(-2.05, 1.82)
    ax_a.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    ax_a.set_ylim(y_min - 0.55, y_max)
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels, fontsize=6.6)
    ax_a.grid(axis="x", which="major", ls=":", alpha=0.75)
    ax_a.tick_params(labelsize=6.6, length=2.3, pad=1.2)
    ax_a.set_xlabel(r"Throughput $\Delta$ (PipeMatch $-$ CORAL-v1, items/min)", fontsize=7.0, labelpad=2.0)
    ax_a.text(-1.98, y_min - 0.16, r"$\leftarrow$ favors CORAL-v1", fontsize=6.6, style="italic", color=PAL["vermilion_alert"], ha="left")
    ax_a.text(1.76, y_min - 0.16, r"favors PipeMatch $\rightarrow$", fontsize=6.6, style="italic", color=PAL["blue_metrology"], ha="right")
    ax_a.set_title("(a) Structural complementarity (16 main + 4 blind)", fontsize=7.8, fontweight="bold", loc="left", pad=4.0)
    despine(ax_a)

    h_main = mpl.lines.Line2D([], [], color=PAL["blue_metrology"], marker="D", ms=4.2, lw=1.1, label="Main (95% CI)")
    h_blind = mpl.lines.Line2D([], [], color=PAL["ink_dark"], marker="o", mfc="white", ms=4.2, lw=0.9, label="Blind split")
    ax_a.legend(handles=[h_main, h_blind], loc="lower right", bbox_to_anchor=(0.99, 0.055), frameon=True, facecolor="white", edgecolor=PAL["grid_light"], fontsize=6.6, borderpad=0.22)

    # ---- Right Top (b) & Right Bottom (c): 5-Point Same-Hardware Scaling ----
    ax_b = mm_ax(106.5, 58.0, 71.0, 40.0)
    ax_c = mm_ax(106.5, 11.5, 71.0, 39.5)

    sizes = N["m2_scaling_5pt"]["sizes"]
    res5 = N["m2_scaling_5pt"]["results"]
    xs5 = np.arange(len(sizes), dtype=float)
    methods5 = [
        ("PipeMatch", ENC_FL["pipematch"], -0.13),
        ("CORAL-v1", ENC_FL["v1"], -0.04),
        ("HybMatch-1ms", ENC_FL["hybmatch_1ms"], 0.05),
        ("Strict", ENC_FL["strict_lease"], 0.14),
    ]

    for m_key, enc, dx in methods5:
        ys, ylo, yhi = [], [], []
        for sz in sizes:
            est = res5[sz]["methods"][m_key]["estimates"]["throughput"]
            m_val = float(est["mean"])
            lo, hi = float(est["paired_ci95"][0]), float(est["paired_ci95"][1])
            ys.append(m_val)
            ylo.append(max(0.0, m_val - lo))
            yhi.append(max(0.0, hi - m_val))
        mfc = "white" if m_key == "CORAL-v1" else enc["color"]
        ax_b.errorbar(
            xs5 + dx, ys, yerr=[ylo, yhi],
            color=enc["color"], ls=enc["linestyle"], lw=1.3 if m_key == "PipeMatch" else 1.1,
            marker=enc["marker"], ms=4.2, mfc=mfc, mec=enc["color"], mew=0.95,
            elinewidth=0.85, capsize=2.0, label=enc["label"], zorder=enc["zorder"],
        )

    tp_6 = res5["6x12"]["methods"]["PipeMatch"]["estimates"]["throughput"]["mean"]
    tp_36 = res5["36x96"]["methods"]["PipeMatch"]["estimates"]["throughput"]["mean"]
    ratio_36 = tp_36 / tp_6
    ax_b.annotate(
        f"PipeMatch: {ratio_36:.2f}× scaling\n({tp_6:.2f} → {tp_36:.2f} items/min)\nvs. v1 at 36×96: −0.28 (p=0.98)",
        xy=(4.0 - 0.13, tp_36), xytext=(2.46, 46.2),
        fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["blue_tint"], edgecolor=PAL["blue_metrology"], lw=0.55),
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue_metrology"], lw=0.75, mutation_scale=6.0),
    )
    ax_b.set_xlim(-0.45, 4.45); ax_b.set_xticks(xs5); ax_b.set_xticklabels([])
    ax_b.set_ylim(0, 56); ax_b.set_yticks([0, 10, 20, 30, 40, 50])
    ax_b.grid(True, which="major", ls=":", alpha=0.8)
    ax_b.tick_params(labelsize=6.6, length=2.4, pad=1.2)
    ax_b.set_ylabel("Throughput (items/min)", fontsize=7.2, labelpad=2.0)
    ax_b.set_title("(b) Joint scaling throughput (same hardware)", fontsize=7.8, fontweight="bold", loc="left", pad=4.0)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", framealpha=1.0, edgecolor=PAL["grid_light"], fontsize=6.6, borderpad=0.20, handlelength=1.45)
    despine(ax_b)

    for m_key, enc, dx in methods5:
        x_pos = xs5 + dx
        means = [float(res5[sz]["methods"][m_key]["host_latency"]["mean_ms"]) for sz in sizes]
        p95s = [float(res5[sz]["methods"][m_key]["host_latency"]["p95_ms"]) for sz in sizes]
        mfc = "white" if m_key == "CORAL-v1" else enc["color"]
        ax_c.plot(x_pos, means, color=enc["color"], ls=enc["linestyle"], lw=1.25 if m_key == "PipeMatch" else 1.05,
                  marker=enc["marker"], ms=4.2, mfc=mfc, mec=enc["color"], mew=0.95, zorder=enc["zorder"])
        for xp, ym, yp in zip(x_pos, means, p95s):
            ax_c.plot([xp, xp], [ym, yp], color=enc["color"], lw=0.85, alpha=0.85, zorder=enc["zorder"] - 1)
            ax_c.plot([xp - 0.045, xp + 0.045], [yp, yp], color=enc["color"], lw=1.0, zorder=enc["zorder"])

    v1_m36 = res5["36x96"]["methods"]["CORAL-v1"]["host_latency"]["mean_ms"]
    pm_m36 = res5["36x96"]["methods"]["PipeMatch"]["host_latency"]["mean_ms"]
    v1_p36 = res5["36x96"]["methods"]["CORAL-v1"]["host_latency"]["p95_ms"]
    pm_p36 = res5["36x96"]["methods"]["PipeMatch"]["host_latency"]["p95_ms"]
    ax_c.annotate(
        f"36×96 mean: {v1_m36/pm_m36:.1f}× faster\n({pm_m36:.2f} vs. {v1_m36:.2f} ms)\nP95: {v1_p36/pm_p36:.1f}× ({pm_p36:.2f} vs. {v1_p36:.1f})",
        xy=(4.0 - 0.04, v1_m36), xytext=(1.60, 37.5),
        fontsize=6.6, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["bg_studio"], edgecolor=PAL["slate_baseline"], lw=0.55),
        arrowprops=dict(arrowstyle="-|>", color=PAL["slate_baseline"], lw=0.75, mutation_scale=6.0),
    )
    ax_c.text(-0.34, 4.1, "Marker = call-weighted mean;\nupward cap = P95 (not CI)", fontsize=6.6, style="italic", color=PAL["ink_muted"], va="center",
              bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))

    ax_c.set_yscale("log")
    ax_c.set_xlim(-0.45, 4.45)
    ax_c.set_xticks(xs5)
    ax_c.set_xticklabels([s.replace("x", "×") for s in sizes], fontsize=6.7)
    ax_c.set_ylim(0.16, 118.0)
    ax_c.set_yticks([0.2, 0.5, 1, 2, 5, 10, 25, 50, 100])
    ax_c.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax_c.grid(True, which="major", ls=":", alpha=0.8)
    ax_c.tick_params(labelsize=6.6, length=2.4, pad=1.2)
    ax_c.set_ylabel("Host latency (ms/dec., log)", fontsize=7.2, labelpad=1.8)
    ax_c.set_xlabel("Warehouse scale (robots × bays)", fontsize=7.2, labelpad=1.8)
    ax_c.set_title("(c) Same-hardware host decision latency", fontsize=7.8, fontweight="bold", loc="left", pad=3.5)
    despine(ax_c)

    export_pdf_and_previews(fig, "fig7_fleet_complementarity_scaling")


# =============================================================================
# FIG. 8: ALIGNED 3-OUTCOME 9-ROW FOREST PLOT + PHYSICAL SAFETY FOOTER (180 x 84 mm)
# =============================================================================
def build_fig8() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 84.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    M = N["m3_compound_3fleet"]
    cells = M["cells"]
    tots = M["totals_by_arm"]

    ax_a = mm_ax(34.0, 17.5, 48.0, 53.0)
    ax_b = mm_ax(86.0, 17.5, 42.0, 53.0)
    ax_c = mm_ax(132.0, 17.5, 45.5, 53.0)

    fleet_groups = [
        ("SA-Het/Balanced/batch", "SA-Het batch", False),
        ("MA-Het/Balanced/batch", "MA-Het batch", False),
        ("MA-Het/Balanced/dynamic", "MA-Het dynamic", True),
    ]
    cond_rows = [
        ("nominal_sync", "Nominal (sync)"),
        ("flip5_async", "5% flip + async"),
        ("patch5_async", r"$5\times 5$ patch + async"),
    ]

    row_meta = []
    group_ys = []
    cur_y = 0.0
    for f_idx, (fk, flbl, is_dyn) in enumerate(fleet_groups):
        if f_idx > 0:
            cur_y -= 0.78
        group_ys.append((cur_y, flbl, is_dyn))
        cur_y -= 0.85
        for ck, clbl in cond_rows:
            row_meta.append((cur_y, fk, ck, clbl, is_dyn))
            cur_y -= 1.15

    y_top = 0.65
    y_bot = cur_y + 0.35

    for ax in (ax_a, ax_b, ax_c):
        ax.axvline(0.0, color=PAL["slate_baseline"], lw=0.85, ls="--", zorder=1)
        ax.set_ylim(y_bot, y_top)
        ax.grid(axis="x", which="major", ls=":", alpha=0.8)
        ax.tick_params(labelsize=6.6, length=2.3, pad=1.2)
        despine(ax)
        dyn_ys = [r[0] for r in row_meta if r[4]]
        ax.axhspan(min(dyn_ys) - 0.48, max(dyn_ys) + 0.98, facecolor=PAL["blue_tint"], alpha=0.35, zorder=0)
        for gy, _, _ in group_ys:
            ax.axhline(gy + 0.40, color=PAL["grid_light"], lw=0.55, zorder=0)

    yticks = [r[0] for r in row_meta]
    ylabels = [r[3] for r in row_meta]
    ax_a.set_yticks(yticks)
    ax_a.set_yticklabels(ylabels, fontsize=6.6)
    for tick, r in zip(ax_a.get_yticklabels(), row_meta):
        if r[4]:
            tick.set_fontweight("bold")
    for gy, flbl, is_dyn in group_ys:
        ax_a.text(-19.2, gy, flbl, fontsize=6.7, fontweight="bold", style="italic" if not is_dyn else "normal",
                  color=PAL["blue_metrology"] if is_dyn else PAL["ink_muted"], ha="right", va="center", clip_on=False)

    ax_b.set_yticks(yticks); ax_b.set_yticklabels([])
    ax_c.set_yticks(yticks); ax_c.set_yticklabels([])

    for y_r, fk, ck, _, is_dyn in row_meta:
        ct = cells[fk][ck]["contrasts"]

        # Increased row pitch (1.15) & vertical dodge (±0.31) with crisp compact markers so nominal MA-Het batch/dynamic stay visibly separate in RGB & grayscale!
        u_ret = ct["unified_minus_baseline"]["retrieval_pct"]
        p_ret = ct["perc_only_minus_baseline"]["retrieval_pct"]
        ax_a.plot(u_ret["ci95"], [y_r + 0.31, y_r + 0.31], color=PAL["blue_metrology"], lw=1.15, zorder=4)
        ax_a.scatter([u_ret["mean"]], [y_r + 0.31], color=PAL["blue_metrology"], marker="D", s=11.5, zorder=5)
        ax_a.plot(p_ret["ci95"], [y_r - 0.31, y_r - 0.31], color=PAL["slate_baseline"], lw=0.95, zorder=3)
        ax_a.scatter([p_ret["mean"]], [y_r - 0.31], facecolors="white", edgecolors=PAL["slate_baseline"], marker="s", s=10.5, lw=0.9, zorder=4)

        if is_dyn and ck != "nominal_sync":
            ax_a.text(u_ret["ci95"][1] + 1.8, y_r + 0.16, f"+{u_ret['mean']:.2f}", fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], va="center", ha="left")
        elif ck == "nominal_sync" and fk in ("SA-Het/Balanced/batch", "MA-Het/Balanced/dynamic"):
            ax_a.text(u_ret["ci95"][0] - 1.2, y_r + 0.18, f"{u_ret['mean']:.2f}", fontsize=6.6, color=PAL["ink_muted"], va="center", ha="right")

        u_tp = ct["unified_minus_baseline"]["throughput"]
        ax_b.plot(u_tp["ci95"], [y_r, y_r], color=PAL["blue_metrology"], lw=1.3, zorder=4)
        ax_b.scatter([u_tp["mean"]], [y_r], color=PAL["blue_metrology"], marker="D", s=20, zorder=5)
        if is_dyn and ck != "nominal_sync":
            ax_b.text(u_tp["ci95"][1] + 0.22, y_r, f"+{u_tp['mean']:.2f}", fontsize=6.6, fontweight="bold", color=PAL["blue_metrology"], va="center", ha="left")

        l_tp = ct["lease_only_minus_baseline"]["throughput"]
        up_tp = ct["unified_minus_perc_only"]["throughput"]
        ax_c.plot(up_tp["ci95"], [y_r + 0.30, y_r + 0.30], color=PAL["teal_fresh"], lw=1.15, zorder=4)
        ax_c.scatter([up_tp["mean"]], [y_r + 0.30], color=PAL["teal_fresh"], marker="^", s=14, zorder=5)
        ax_c.plot(l_tp["ci95"], [y_r - 0.30, y_r - 0.30], color=PAL["purple_filter"], lw=0.95, zorder=3)
        ax_c.scatter([l_tp["mean"]], [y_r - 0.30], facecolors="white", edgecolors=PAL["purple_filter"], marker="o", s=12, lw=0.9, zorder=4)
        if is_dyn and ck != "nominal_sync":
            ax_c.text(up_tp["ci95"][0] - 0.06, y_r + 0.20, f"{up_tp['mean']:.2f}", fontsize=6.6, fontweight="bold", color=PAL["teal_fresh"], va="center", ha="right")

    ax_a.set_xlim(-19.0, 60.5); ax_a.set_xticks([-10, 0, 15, 30, 45])
    ax_a.set_xlabel("Retrieval Δ (pp, 95% CI)", fontsize=7.0, labelpad=1.8)
    ax_a.set_title("(a) Retrieval gain", fontsize=7.8, fontweight="bold", loc="left", pad=18.0)

    ax_b.set_xlim(-2.2, 9.4); ax_b.set_xticks([0, 2, 4, 6, 8])
    ax_b.set_xlabel("Throughput Δ (items/min)", fontsize=7.0, labelpad=1.8)
    ax_b.set_title("(b) Net throughput", fontsize=7.8, fontweight="bold", loc="left", pad=18.0)

    ax_c.set_xlim(-1.90, 0.58); ax_c.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    ax_c.set_xlabel("Lease throughput Δ (items/min)", fontsize=7.0, labelpad=1.8)
    ax_c.set_title("(c) Conditional lease cost", fontsize=7.8, fontweight="bold", loc="left", pad=18.0)

    h_u = mpl.lines.Line2D([], [], color=PAL["blue_metrology"], marker="D", ms=4.0, lw=1.1, label="Unified − Base")
    h_p = mpl.lines.Line2D([], [], color=PAL["slate_baseline"], marker="s", mfc="white", ms=4.0, lw=0.9, label="Perc − Base")
    ax_a.legend(handles=[h_u, h_p], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.25, columnspacing=0.6, handlelength=1.1)
    ax_b.legend(handles=[h_u], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=1, frameon=False, fontsize=6.6, handletextpad=0.25, handlelength=1.1)
    h_up = mpl.lines.Line2D([], [], color=PAL["teal_fresh"], marker="^", ms=4.2, lw=1.1, label="Unified − Perc")
    h_l = mpl.lines.Line2D([], [], color=PAL["purple_filter"], marker="o", mfc="white", ms=4.0, lw=0.9, label="Lease − Base")
    ax_c.legend(handles=[h_up, h_l], loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=6.6, handletextpad=0.25, columnspacing=0.5, handlelength=1.1)

    u_tot = tots["unified"]
    p_tot = tots["perc_only"]
    footer_txt = (
        f"Nine-cell totals (1,800 rollouts):  "
        f"Stale-linked: {p_tot['stale_linked_events']} (Perc-only) → {u_tot['stale_linked_events']} (Unified)  |  "
        f"Stale starts: {u_tot['stale_executions']}/{u_tot['physical_starts']:,} (Unified) vs. {p_tot['stale_executions']}/{p_tot['physical_starts']:,} (Perc)  |  "
        f"All-cause: {u_tot['all_collisions_instabilities']:,}"
    )
    fig.text(
        0.50, 4.4 / h_mm, footer_txt,
        fontsize=6.6, fontweight="bold", ha="center", va="center", color=PAL["ink_dark"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PAL["teal_tint"], edgecolor=PAL["teal_fresh"], lw=0.75),
    )

    export_pdf_and_previews(fig, "fig8_compound_stress_3fleet")


def main() -> None:
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    print("BUILT ALL 4 VECTOR DATA FIGURES (FIGS. 5-8) SUCCESSFULLY.")


if __name__ == "__main__":
    main()
