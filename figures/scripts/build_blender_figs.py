#!/usr/bin/env python3
"""
Composite the two Blender 3D technical scene figures for CORAL-2.0 (Measurement):
  - Fig. 1 (180 x 70 mm): fig1_matched_frontal_3d.pdf   (Option A: shared frontal frame + 3 matched 3D bays)
  - Fig. 3 (180 x 66 mm): fig3_depdag_twostep_3d.pdf    (Option B: 4-frame 3D filmstrip + 2 top-down contact details)

Reads exact sensor frames & contact trajectories from m1_exact_trajectories.json
and Blender transparent renders from figures/blender_renders/.
All subscripts use STIX mathtext (>= 4.6 pt printed), body labels >= 6.4 pt, 650 DPI raster layers (>= 600 ppi at 520 pt).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / 'figures'
STYLE = json.loads((OUT_DIR / "unified_style_spec.json").read_text(encoding="utf-8"))
PAL = STYLE["palette"]
T = json.loads((REPO_OUT_DIR / "data" / "exact_trajectories.json").read_text(encoding="utf-8"))
RENDERS = OUT_DIR / "blender_renders"

MM_TO_IN = 1.0 / 25.4


def setup_mpl() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": STYLE["typography"]["font_family_mpl"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.65,
        "axes.edgecolor": PAL["border_neutral"],
        "text.color": PAL["ink_dark"],
        "xtick.color": PAL["ink_dark"],
        "ytick.color": PAL["ink_dark"],
    })


def load_cropped_render(path: Path, pad_frac: float = 0.025) -> np.ndarray:
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 10)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = y1 - y0, x1 - x0
    py, px = int(h * pad_frac), int(w * pad_frac)
    y0 = max(0, y0 - py)
    y1 = min(arr.shape[0], y1 + py)
    x0 = max(0, x0 - px)
    x1 = min(arr.shape[1], x1 + px)
    crop = Image.fromarray(arr[y0:y1, x0:x1])
    bg = Image.new("RGBA", crop.size, (255, 255, 255, 255))
    bg.alpha_composite(crop)
    return np.asarray(bg.convert("RGB"))


def draw_rect_box(ax, x, y, hx, hy, yaw, **kwargs):
    c, s = math.cos(yaw), math.sin(yaw)
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    pts = [(x + c * lx - s * ly, y + s * lx + c * ly) for lx, ly in local]
    poly = mpatches.Polygon(pts, closed=True, **kwargs)
    ax.add_patch(poly)
    return poly


def export_pdf_and_previews(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", dpi=650)
    plt.close(fig)
    png_prefix = OUT_DIR / f"{stem}_preview"
    subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", str(pdf_path), str(png_prefix)], check=True)
    rgb_png = OUT_DIR / f"{stem}_preview.png"
    gray_png = OUT_DIR / f"{stem}_preview_gray.png"
    Image.open(rgb_png).convert("L").save(gray_png)


# =============================================================================
# FIG. 1: MATCHED FRONTAL FRAME -> OPPOSITE CORRIDOR VERDICTS (180 x 70 mm)
# =============================================================================
def build_fig1() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 70.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    # ---- Left Column (a): Shared frontal sensor frame (x=1.2..37.7, w=36.5 mm) ----
    bg_a = mm_ax(1.2, 1.4, 36.5, 67.2)
    bg_a.set_xlim(0, 1); bg_a.set_ylim(0, 1); bg_a.axis("off")
    bg_a.add_patch(mpatches.FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.03",
        facecolor=PAL["bg_studio"], edgecolor=PAL["border_neutral"], linewidth=0.8, linestyle="--"
    ))
    fig.text(2.4 / w_mm, 65.8 / h_mm, "(a) Shared frontal view", fontsize=8.1, fontweight="bold", va="center")

    fr0 = T["trajectories"]["V"]["steps"][0]["frame"]
    depth = np.asarray(fr0["depth_m"], dtype=float)
    depth_masked = np.ma.masked_where(depth <= 0.0, depth)
    mask = np.asarray(fr0["corrupted"], dtype=int)

    # Depth panel
    ax_d = mm_ax(3.8, 41.2, 31.3, 19.8)
    cmap_d = plt.cm.cividis_r.copy()
    cmap_d.set_bad(color="#E2E8F0")
    im_d = ax_d.imshow(depth_masked, cmap=cmap_d, vmin=0.25, vmax=0.72, interpolation="nearest", aspect="auto")
    ax_d.set_xticks([]); ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_edgecolor(PAL["slate_baseline"]); sp.set_linewidth(0.75)
    ax_d.set_title("Axial depth (m; gray = miss)", fontsize=6.8, pad=2.0, color=PAL["ink_dark"])

    cax = mm_ax(6.5, 37.9, 25.8, 1.8)
    cb = fig.colorbar(im_d, cax=cax, orientation="horizontal")
    cb.set_ticks([0.3, 0.5, 0.7])
    cb.ax.tick_params(labelsize=6.5, length=1.8, pad=0.8)
    cb.outline.set_linewidth(0.5)

    # Corrupted semantic mask panel
    ax_m = mm_ax(3.8, 12.6, 31.3, 18.2)
    mask_cmap = ListedColormap(["#FFFFFF", "#CBD5E1", "#C49354", "#1B365D"])
    ax_m.imshow(mask, cmap=mask_cmap, vmin=-0.5, vmax=3.5, interpolation="nearest", aspect="auto")
    ax_m.set_xticks([]); ax_m.set_yticks([])
    for sp in ax_m.spines.values():
        sp.set_edgecolor(PAL["slate_baseline"]); sp.set_linewidth(0.75)
    ax_m.set_title(r"Corrupted mask ($5\times 5$ patch)", fontsize=6.8, pad=2.2, color=PAL["ink_dark"])

    # Four-class semantic legend (2x2 clean grid so Miss is explicitly encoded!)
    leg_grid = [
        (3.8, 9.0, "Miss", "#FFFFFF"),
        (19.6, 9.0, "Wall", "#CBD5E1"),
        (3.8, 6.2, "Clutter", "#C49354"),
        (19.6, 6.2, "Target", "#1B365D"),
    ]
    for lx, ly, lbl, col in leg_grid:
        fig.patches.append(mpatches.Rectangle(
            (lx / w_mm, (ly - 0.85) / h_mm), 2.5 / w_mm, 1.8 / h_mm,
            facecolor=col, edgecolor=PAL["ink_dark"], linewidth=0.45, transform=fig.transFigure
        ))
        fig.text((lx + 3.1) / w_mm, ly / h_mm, lbl, fontsize=6.5, va="center", color=PAL["ink_dark"])
    fig.text(19.45 / w_mm, 3.3 / h_mm, "Identical hash (seed 1900009)", fontsize=6.4, style="italic", ha="center", va="center", color=PAL["ink_muted"])

    # ---- Right Three Matched 3D Bay Panels (b), (c), (d) ----
    panels = [
        {
            "x": 40.5, "w": 42.5, "img": RENDERS / "fig1_b_V_clear.png",
            "title": "(b) V: Corridor 3 certified", "title_col": PAL["blue_metrology"],
            "border": PAL["blue_metrology"],
            "footer": "4 views · 0 clears · Epoch 0",
            "notes": [
                (0.54, 0.56, "Target", (0.52, 0.81), PAL["target_navy"]),
                (0.67, 0.56, "Clutter 1\n(behind)", (0.84, 0.74), "#8A5A1E"),
                (0.28, 0.42, "Certified\nsweep", (0.17, 0.76), PAL["blue_metrology"]),
                (0.39, 0.20, "Cam v4", (0.17, 0.12), PAL["purple_filter"]),
            ],
        },
        {
            "x": 85.3, "w": 42.5, "img": RENDERS / "fig1_c_B1_blocked.png",
            "title": "(c) B-1: Corridor 3 rejected", "title_col": PAL["vermilion_alert"],
            "border": PAL["vermilion_alert"],
            "footer": "5 views · Epoch 0 · Blocked",
            "notes": [
                (0.50, 0.42, "Clutter 1\nblocks path", (0.80, 0.19), PAL["vermilion_alert"]),
                (0.24, 0.44, "Rejected\nsweep", (0.18, 0.76), PAL["vermilion_alert"]),
                (0.57, 0.52, r"Clear ($-y$)", (0.81, 0.76), PAL["vermilion_alert"]),
            ],
        },
        {
            "x": 136.2, "w": 42.6, "img": RENDERS / "fig1_d_B1_postclear.png",
            "title": "(d) B-1: Re-certified & grasped", "title_col": PAL["teal_fresh"],
            "border": PAL["teal_fresh"],
            "footer": "9 views · 1 clear · Epoch 1",
            "notes": [
                (0.62, 0.34, "Displaced\nClutter 1", (0.81, 0.16), "#8A5A1E"),
                (0.27, 0.44, "Re-certified\nCorridor 3", (0.21, 0.78), PAL["blue_metrology"]),
            ],
        },
    ]

    for p in panels:
        card = mm_ax(p["x"], 1.4, p["w"], 67.2)
        card.set_xlim(0, 1); card.set_ylim(0, 1); card.axis("off")
        card.add_patch(mpatches.FancyBboxPatch(
            (0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor="#FFFFFF", edgecolor=p["border"], linewidth=0.85
        ))
        fig.text((p["x"] + 1.4) / w_mm, 65.8 / h_mm, p["title"], fontsize=7.6, fontweight="bold", color=p["title_col"], va="center")

        ax_img = mm_ax(p["x"] + 1.0, 8.6, p["w"] - 2.0, 53.6)
        ax_img.imshow(load_cropped_render(p["img"], pad_frac=0.025))
        ax_img.axis("off")

        for tx, ty, lbl, (lx_n, ly_n), col in p["notes"]:
            ax_img.annotate(
                lbl, xy=(tx, ty), xycoords="axes fraction",
                xytext=(lx_n, ly_n), textcoords="axes fraction",
                fontsize=6.6, fontweight="bold", color=col,
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.86),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=0.75, shrinkA=1, shrinkB=1, mutation_scale=6.4),
            )

        fig.text((p["x"] + p["w"] / 2) / w_mm, 4.4 / h_mm, p["footer"], fontsize=6.6, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center")

    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ov.set_xlim(0, w_mm); ov.set_ylim(0, h_mm); ov.axis("off")
    ov.annotate("", xy=(40.3, 35.0), xytext=(37.8, 35.0), arrowprops=dict(arrowstyle="-|>", color=PAL["slate_baseline"], lw=1.2, mutation_scale=8))
    ov.annotate("", xy=(135.9, 34.0), xytext=(128.0, 34.0), arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion_alert"], lw=1.6, mutation_scale=9.5))
    ov.text(132.0, 41.5, "1 clear\n$e: 0\\to 1$", fontsize=6.4, fontweight="bold", color=PAL["vermilion_alert"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor=PAL["vermilion_tint"], edgecolor=PAL["vermilion_alert"], lw=0.55))

    export_pdf_and_previews(fig, "fig1_matched_frontal_3d")


# =============================================================================
# FIG. 3: EXACT TWO-STEP DEP-DAG WITH INTER-PUSH REOBSERVATION (180 x 66 mm)
# =============================================================================
def build_fig3() -> None:
    setup_mpl()
    w_mm, h_mm = 180.0, 66.0
    fig = plt.figure(figsize=(w_mm * MM_TO_IN, h_mm * MM_TO_IN), dpi=300, facecolor="white")

    def mm_ax(x, y, w, h):
        return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])

    b2 = T["trajectories"]["B-2"]["steps"]
    st1 = b2[1]
    st3 = b2[3]

    top_specs = [
        (1.1, RENDERS / "fig3_a_B2_blocked.png", "(a) Blocked (Epoch 0)", PAL["vermilion_alert"], r"Corridor 14 blocked by $O_2$",
         [(0.46, 0.65, "T", (0.37, 0.86), PAL["target_navy"]),
          (0.49, 0.50, r"$O_2$", (0.58, 0.86), "#8A5A1E"),
          (0.69, 0.45, r"$O_1$", (0.86, 0.72), PAL["vermilion_alert"]),
          (0.22, 0.38, "Rejected\nCorr. 14", (0.19, 0.77), PAL["vermilion_alert"])]),
        (46.1, RENDERS / "fig3_b_B2_pushO1.png", r"(b) Push $O_1$ (Epoch $0\to 1$)", PAL["vermilion_alert"], r"Opens pocket for $O_2$",
         [(0.72, 0.57, "Push $O_1$\n$[0.97, -0.24]$", (0.74, 0.83), PAL["vermilion_alert"]),
          (0.65, 0.34, "Pre-push\nfootprint", (0.28, 0.14), "#8A5A1E")]),
        (91.1, RENDERS / "fig3_c_B2_pushO2.png", r"(c) Rebind & Push $O_2$ ($1\to 2$)", PAL["purple_filter"], r"Reobserve $\to$ rebind 4.69 mm",
         [(0.55, 0.59, "Push $O_2$\n$[0, -1]$", (0.75, 0.83), PAL["vermilion_alert"]),
          (0.43, 0.49, r"Old $O_2$", (0.20, 0.75), "#8A5A1E")]),
        (136.1, RENDERS / "fig3_d_B2_grasp.png", "(d) Certify & Grasp (Ep. 2)", PAL["blue_metrology"], "Corr. 14 retrieved (6 views)",
         [(0.28, 0.40, "Certified\nCorr. 14", (0.21, 0.78), PAL["blue_metrology"]),
          (0.45, 0.63, "Target\ncaptured", (0.72, 0.85), PAL["target_navy"])]),
    ]

    for x0, img_p, title, col, sub, notes in top_specs:
        w = 42.8
        card = mm_ax(x0, 27.6, w, 37.4)
        card.set_xlim(0, 1); card.set_ylim(0, 1); card.axis("off")
        card.add_patch(mpatches.FancyBboxPatch(
            (0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor="#FFFFFF", edgecolor=col, linewidth=0.8
        ))
        fig.text((x0 + 1.3) / w_mm, 62.7 / h_mm, title, fontsize=7.0, fontweight="bold", color=col, va="center")
        ax_i = mm_ax(x0 + 1.0, 31.4, w - 2.0, 29.2)
        ax_i.imshow(load_cropped_render(img_p, pad_frac=0.02))
        ax_i.axis("off")
        for tx, ty, lbl, (lx_n, ly_n), ncol in notes:
            ax_i.annotate(
                lbl, xy=(tx, ty), xycoords="axes fraction",
                xytext=(lx_n, ly_n), textcoords="axes fraction",
                fontsize=6.6, fontweight="bold", color=ncol, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.86),
                arrowprops=dict(arrowstyle="-|>", color=ncol, lw=0.68, shrinkA=1, shrinkB=1, mutation_scale=5.8),
            )
        fig.text((x0 + w / 2) / w_mm, 29.5 / h_mm, sub, fontsize=6.6, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center")

    # ---- Bottom Row: 2 Enlarged Top-Down Evaluator Contact Details (y=1.0..25.4, h=24.4 mm) ----
    ax_e_bg = mm_ax(1.1, 1.0, 87.8, 24.4)
    ax_e_bg.set_xlim(0, 1); ax_e_bg.set_ylim(0, 1); ax_e_bg.axis("off")
    ax_e_bg.add_patch(mpatches.FancyBboxPatch(
        (0.005, 0.01), 0.99, 0.98, boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor=PAL["bg_studio"], edgecolor=PAL["border_neutral"], linewidth=0.75
    ))
    fig.text(2.4 / w_mm, 23.3 / h_mm, r"(e) First push ($O_1$, step 1; top-down $x$–$y$, mm)", fontsize=7.0, fontweight="bold", color=PAL["ink_dark"], va="center")

    ax_e = mm_ax(10.8, 7.8, 45.2, 13.4)
    o1_pre = st1["scene_before"]["clutter"][1]
    o1_post = st1["scene_after"]["clutter"][1]
    o2_pre_s1 = st1["scene_before"]["clutter"][0]
    push1 = st1["push"]

    draw_rect_box(ax_e, o2_pre_s1["x"] * 1000, o2_pre_s1["y"] * 1000, o2_pre_s1["hx"] * 1000, o2_pre_s1["hy"] * 1000, o2_pre_s1["yaw"],
                  facecolor="#E5D5BE", edgecolor="#8A5A1E", lw=0.7, alpha=0.6)
    ax_e.text(o2_pre_s1["x"] * 1000 + 28, -82, r"$O_2$ edge", fontsize=6.6, fontweight="bold", color="#8A5A1E", ha="left", va="center")

    acc_pts = [(st_p["poses_xy_yaw"]["clutter_1"][0] * 1000, st_p["poses_xy_yaw"]["clutter_1"][1] * 1000)
               for st_p in push1["path"] if st_p.get("accepted")]
    if acc_pts:
        xs_tr, ys_tr = zip(*acc_pts)
        ax_e.plot(xs_tr, ys_tr, color=PAL["vermilion_alert"], lw=1.0, ls=":", zorder=3)

    draw_rect_box(ax_e, o1_pre["x"] * 1000, o1_pre["y"] * 1000, o1_pre["hx"] * 1000, o1_pre["hy"] * 1000, o1_pre["yaw"],
                  facecolor="none", edgecolor=PAL["vermilion_alert"], lw=0.95, ls="--", zorder=4)
    draw_rect_box(ax_e, o1_post["x"] * 1000, o1_post["y"] * 1000, o1_post["hx"] * 1000, o1_post["hy"] * 1000, o1_post["yaw"],
                  facecolor=PAL["vermilion_soft"], edgecolor=PAL["vermilion_alert"], lw=1.0, alpha=0.85, zorder=3)
    ax_e.text(o1_pre["x"] * 1000 + 2, -162, r"$O_1$ pre", fontsize=6.6, fontweight="bold", color=PAL["vermilion_alert"], ha="center", va="center")
    ax_e.text(o1_post["x"] * 1000, o1_post["y"] * 1000, r"$O_1$ post", fontsize=6.6, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center", zorder=6)

    cmd1 = [push1["command_m"][0] * 1000, push1["command_m"][1] * 1000]
    fc1 = [push1["face_contact_m"][0] * 1000, push1["face_contact_m"][1] * 1000]
    ax_e.scatter([cmd1[0]], [cmd1[1]], s=24, facecolors="white", edgecolors=PAL["blue_metrology"], linewidths=1.1, zorder=8)
    ax_e.scatter([fc1[0]], [fc1[1]], s=22, facecolors=PAL["ink_dark"], edgecolors=PAL["ink_dark"], zorder=9)
    d1 = push1["direction_xy"]
    ax_e.annotate("", xy=(fc1[0] + d1[0] * 40, fc1[1] + d1[1] * 40), xytext=(fc1[0] - d1[0] * 16, fc1[1] - d1[1] * 16),
                  arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion_alert"], lw=1.25, mutation_scale=7.5), zorder=7)

    ax_e.set_xlim(115, 315); ax_e.set_ylim(-188, -72)
    ax_e.set_xticks([150, 200, 250, 300]); ax_e.set_yticks([-160, -120, -80])
    ax_e.tick_params(labelsize=6.4, length=2, pad=1.0)
    ax_e.set_xlabel(r"$x$ (mm)", fontsize=6.5, labelpad=0.6)
    ax_e.set_ylabel(r"$y$ (mm)", fontsize=6.5, labelpad=1.0)
    ax_e.spines["top"].set_visible(False); ax_e.spines["right"].set_visible(False)

    # Compact legend card
    ax_el = mm_ax(57.8, 3.0, 29.8, 17.8)
    ax_el.set_xlim(0, 1); ax_el.set_ylim(0, 1); ax_el.axis("off")
    ax_el.add_patch(mpatches.FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.0,rounding_size=0.08",
                                            facecolor="#FFFFFF", edgecolor=PAL["border_neutral"], lw=0.6))
    ax_el.scatter([0.13], [0.80], s=20, facecolors="white", edgecolors=PAL["blue_metrology"], lw=1.1)
    ax_el.text(0.22, 0.80, "Commanded pt.", fontsize=6.4, va="center", color=PAL["blue_metrology"], fontweight="bold")
    ax_el.scatter([0.13], [0.58], s=18, facecolors=PAL["ink_dark"], edgecolors=PAL["ink_dark"])
    ax_el.text(0.22, 0.58, "Face contact pt.", fontsize=6.4, va="center", color=PAL["ink_dark"], fontweight="bold")
    ax_el.scatter([0.13], [0.36], s=22, marker="x", color=PAL["purple_filter"], lw=1.2)
    ax_el.text(0.22, 0.36, "Pending target", fontsize=6.4, va="center", color=PAL["purple_filter"], fontweight="bold")
    ax_el.text(0.08, 0.14, r"$O_1$ disp.: $+75.2$ mm", fontsize=6.5, va="center", color=PAL["vermilion_alert"], fontweight="bold")

    # Right Detail (f): Inter-push rebind (4.69 mm) & Push O2 contact (step 3; axes rotated 90 deg to y-x)
    ax_f_bg = mm_ax(91.1, 1.0, 87.8, 24.4)
    ax_f_bg.set_xlim(0, 1); ax_f_bg.set_ylim(0, 1); ax_f_bg.axis("off")
    ax_f_bg.add_patch(mpatches.FancyBboxPatch(
        (0.005, 0.01), 0.99, 0.98, boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor=PAL["bg_studio"], edgecolor=PAL["purple_filter"], linewidth=0.8
    ))
    fig.text(92.4 / w_mm, 23.3 / h_mm, r"(f) Rebind (4.69 mm) & $O_2$ push (step 3; exchanged $y$–$x$, mm)", fontsize=7.0, fontweight="bold", color=PAL["purple_filter"], va="center")

    ax_f = mm_ax(100.2, 7.8, 46.8, 13.4)
    o2_pre = st3["scene_before"]["clutter"][0]
    o2_post = st3["scene_after"]["clutter"][0]
    push2 = st3["push"]
    pend2 = [st3["pending_before"][0][0] * 1000, st3["pending_before"][0][1] * 1000]
    cmd2 = [push2["command_m"][0] * 1000, push2["command_m"][1] * 1000]
    fc2 = [push2["face_contact_m"][0] * 1000, push2["face_contact_m"][1] * 1000]

    def draw_rect_yx(ax, x, y, hx, hy, yaw, **kwargs):
        c, s = math.cos(yaw), math.sin(yaw)
        local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        pts = [(y + s * lx + c * ly, x + c * lx - s * ly) for lx, ly in local]
        ax.add_patch(mpatches.Polygon(pts, closed=True, **kwargs))

    draw_rect_yx(ax_f, o2_pre["x"] * 1000, o2_pre["y"] * 1000, o2_pre["hx"] * 1000, o2_pre["hy"] * 1000, o2_pre["yaw"],
                 facecolor="none", edgecolor="#8A5A1E", lw=0.95, ls="--", zorder=4)
    draw_rect_yx(ax_f, o2_post["x"] * 1000, o2_post["y"] * 1000, o2_post["hx"] * 1000, o2_post["hy"] * 1000, o2_post["yaw"],
                 facecolor="#EED8B8", edgecolor="#8A5A1E", lw=1.0, alpha=0.85, zorder=3)
    ax_f.text(-124, o2_post["x"] * 1000, r"$O_2$ post", fontsize=6.6, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center", zorder=6)
    ax_f.text(30, 212, r"$O_2$ pre", fontsize=6.6, fontweight="bold", color="#8A5A1E", ha="center", va="center")

    ax_f.annotate("", xy=(fc2[1] - 46, fc2[0]), xytext=(fc2[1] + 10, fc2[0]),
                  arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion_alert"], lw=1.2, mutation_scale=7.0), zorder=7)
    ax_f.scatter([pend2[1]], [pend2[0]], s=24, marker="x", color=PAL["purple_filter"], linewidths=1.2, zorder=9)
    ax_f.scatter([cmd2[1]], [cmd2[0]], s=22, facecolors="white", edgecolors=PAL["blue_metrology"], linewidths=1.1, zorder=8)
    ax_f.scatter([fc2[1]], [fc2[0]], s=22, facecolors=PAL["ink_dark"], edgecolors=PAL["ink_dark"], zorder=9)
    ax_f.annotate("Contact", xy=(fc2[1], fc2[0]), xytext=(fc2[1] - 34, 158),
                  fontsize=6.4, fontweight="bold", color=PAL["ink_dark"], ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=PAL["ink_dark"], lw=0.6))
    ax_f.add_patch(mpatches.Rectangle((-20, 166), 20, 20, fill=False, edgecolor=PAL["purple_filter"], lw=0.75, ls=":"))

    ax_f.set_xlim(-175, 95); ax_f.set_ylim(148, 224)
    ax_f.set_xticks([-150, -100, -50, 0, 50]); ax_f.set_yticks([160, 190, 220])
    ax_f.tick_params(labelsize=6.4, length=2, pad=1.0)
    ax_f.set_xlabel(r"$y$ (mm; push $-y \leftarrow$)", fontsize=6.5, labelpad=0.6)
    ax_f.set_ylabel(r"$x$ (mm)", fontsize=6.5, labelpad=1.0)
    ax_f.spines["top"].set_visible(False); ax_f.spines["right"].set_visible(False)

    # Dedicated clean micro-zoom box isolating ONLY the 4.69 mm rebind vector (enlarged labels >= 6.4 pt!)
    ax_z = mm_ax(152.0, 6.8, 25.4, 14.4)
    ax_z.set_facecolor("#FFFFFF")
    ax_z.plot([pend2[1], cmd2[1]], [pend2[0], cmd2[0]], color=PAL["purple_filter"], lw=1.45, zorder=5)
    ax_z.scatter([pend2[1]], [pend2[0]], s=34, marker="x", color=PAL["purple_filter"], linewidths=1.4, zorder=8)
    ax_z.scatter([cmd2[1]], [cmd2[0]], s=32, facecolors="white", edgecolors=PAL["blue_metrology"], linewidths=1.3, zorder=8)
    ax_z.annotate("Pending", xy=(pend2[1], pend2[0]), xytext=(-4.2, 179.4),
                  fontsize=6.4, fontweight="bold", color=PAL["purple_filter"], ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=PAL["purple_filter"], lw=0.55))
    ax_z.annotate("Rebound\ncmd", xy=(cmd2[1], cmd2[0]), xytext=(-15.0, 170.3),
                  fontsize=6.4, fontweight="bold", color=PAL["blue_metrology"], ha="center", va="center",
                  arrowprops=dict(arrowstyle="-", color=PAL["blue_metrology"], lw=0.55))
    mid_y = 0.5 * (pend2[1] + cmd2[1])
    mid_x = 0.5 * (pend2[0] + cmd2[0])
    ax_z.annotate("4.69 mm", xy=(mid_y, mid_x), xytext=(-13.0, 181.2),
                  fontsize=6.4, fontweight="bold", color=PAL["purple_filter"], ha="center", va="center",
                  bbox=dict(boxstyle="round,pad=0.10", facecolor=PAL["purple_tint"], edgecolor=PAL["purple_filter"], lw=0.55),
                  arrowprops=dict(arrowstyle="-|>", color=PAL["purple_filter"], lw=0.65, mutation_scale=5.5))
    ax_z.set_xlim(-18.5, 0.2); ax_z.set_ylim(168.0, 184.0)
    ax_z.set_xticks([-15, -5]); ax_z.set_yticks([172, 178])
    ax_z.tick_params(labelsize=6.4, length=1.8, pad=0.8)
    for sp in ax_z.spines.values():
        sp.set_edgecolor(PAL["purple_filter"]); sp.set_linewidth(0.75)

    # Overlay transition arrows between (a)->(b)->(c)->(d) and vertical drop connectors
    ov = fig.add_axes([0, 0, 1, 1], facecolor="none")
    ov.set_xlim(0, w_mm); ov.set_ylim(0, h_mm); ov.axis("off")
    for x_arr in (44.0, 89.0, 134.0):
        ov.annotate("", xy=(x_arr + 2.0, 46.5), xytext=(x_arr - 0.1, 46.5),
                    arrowprops=dict(arrowstyle="-|>", color=PAL["ink_dark"], lw=1.2, mutation_scale=7.5))
    ov.annotate("", xy=(67.5, 25.4), xytext=(67.5, 27.6), arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion_alert"], lw=1.0, mutation_scale=6.5))
    ov.annotate("", xy=(112.5, 25.4), xytext=(112.5, 27.6), arrowprops=dict(arrowstyle="-|>", color=PAL["purple_filter"], lw=1.0, mutation_scale=6.5))

    export_pdf_and_previews(fig, "fig3_depdag_twostep_3d")


def main() -> None:
    build_fig1()
    build_fig3()
    print("COMPOSITED POLISHED FIG 1 & FIG 3.")


if __name__ == "__main__":
    main()
