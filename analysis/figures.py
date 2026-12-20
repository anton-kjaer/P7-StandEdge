"""

This is the script that makes the figures, saved as PNG files in out/figures/.

  figure_3_1  sections and compartments of Gammelskov on top of the orthophoto
  figure_3_2  brightness of each species, compared to the rest of the estate
  figure_3_3  canopy height of Gammelskov, in full detail and as one value for each section
  figure_3_4  two of the excluded forests, with the drawn boundaries on top of the orthophoto
  figure_b_1  change in brightness across the drawn boundaries, compared to inside the sections
  figure_5_1  StandEdge on Hinge: found sections, drawn and predicted boundaries, and the two predicted maps

The last one is made with `python -m analysis figures`, and the rest with `python -m analysis data`.
"""
from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely
from affine import Affine
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from skimage.segmentation import find_boundaries

from analysis.common import all_areas, load_run, out_dir, run_settings
from sections.evaluate import section_outcomes
from sections.segment import hmax_markers, merge_small, standedge_regions

OUTCOME_COLOUR = {"found": "#009E73", "merged": "#E69F00", "split": "#CC79A7", "missed": "#56B4E9"}  # Okabe-Ito
FOUND_COLOUR = {"found": "#009E73", "not found": "#D55E00"}
LINE = "#ffd400"
GROUND = 1 / np.cos(np.radians(56.5))     # Web Mercator units per ground metre in Denmark
GAMMELSKOV = "vnyB1TnoBAzpgIHCjKRN"
EXCLUDED_EXAMPLES = (("NFB7q09PIjUUYj0DhSww__39", "Skive, forest 40"),
                     ("x_iFpAGm4r1Io7oM5zxhiz_6Jpt95XeMHgQftr2zUW3", "Ringkøbing-Skjern, Sdr. Vium Skoleskov"))
NOT_A_SPECIES = {"Uncultivated", "Forest edge", "Brushwood", "Mixed foliage", "Other foliage"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.frameon": False, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02, "axes.spines.top": False, "axes.spines.right": False})


# ---------------- helpers -----------------------------------------------------

# Gets the outlines of the polygons as lines that can be drawn on top of the orthophoto.
def _merc_lines(geoms4326):
    out = []
    for g in geoms4326:
        m = shape(transform_geom("EPSG:4326", "EPSG:3857", mapping(g)))
        for p in getattr(m, "geoms", [m]):
            out.append(np.asarray(p.exterior.coords))
            out += [np.asarray(r.coords) for r in p.interiors]
    return out


# Draws the orthophoto with the polygons on top and a scale bar.
def ortho_panel(ax, cfg, area_id, geoms4326, pad=0.05, lines=None):
    d = cfg["data"]
    z = np.load(d["mosaics"].format(run=d["run"], area=area_id))
    fwd, rgb = Affine(*z["transform"]), z["rgb"]
    merc = [shape(transform_geom("EPSG:4326", "EPSG:3857", mapping(g))) for g in geoms4326]
    x0, y0, x1, y1 = shapely.total_bounds(merc)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    (c0, r0), (c1, r1) = ~fwd * (cx - side / 2, cy + side / 2), ~fwd * (cx + side / 2, cy - side / 2)
    r0, c0 = max(int(r0), 0), max(int(c0), 0)
    r1, c1 = min(int(np.ceil(r1)), rgb.shape[0]), min(int(np.ceil(c1)), rgb.shape[1])
    ext = (fwd.c + fwd.a * c0, fwd.c + fwd.a * c1, fwd.f + fwd.e * r1, fwd.f + fwd.e * r0)
    ax.imshow(rgb[r0:r1, c0:c1], extent=ext, interpolation="bilinear")
    for coords, colour, width in (lines or [(_merc_lines(geoms4326), LINE, 1.0)]):
        ax.add_collection(LineCollection(coords, colors=colour, linewidths=width))
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_axis_off()
    ground_m = (ext[1] - ext[0]) / GROUND
    bar_m = next(b for b in (500, 200, 100, 50, 20, 10) if b <= ground_m / 4)
    bx, by = ext[0] + 0.05 * (ext[1] - ext[0]), ext[2] + 0.05 * (ext[3] - ext[2])
    ax.plot([bx, bx + bar_m * GROUND], [by, by], color="white", lw=2.5, solid_capstyle="butt")
    ax.text(bx + bar_m * GROUND / 2, by + 0.02 * (ext[3] - ext[2]), f"{bar_m} m", color="white",
            ha="center", va="bottom", fontsize=8)
    return ext


# Saves a figure as PNG.
def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  -> {out / name}.png")


# Draws the boundaries between sections as a see-through image.
def outline_rgba(labels, colour):
    rgba = np.zeros(labels.shape + (4,))
    rgba[find_boundaries(labels, mode="inner") & (labels > 0)] = matplotlib.colors.to_rgba(colour)
    return rgba


# ---------------- data figures ------------------------------------------------

# Makes the figures about the data.
def data_figures(df, cfg, tables, cache):
    from analysis.data_chapter import canopy_forest
    fig_dir = out_dir(cfg, "figures")

    # 3.1: Gammelskov, sections thin and compartments thick
    g = df[df["area_id"] == GAMMELSKOV]
    comps = [shapely.union_all(s["geom4326"].values) for _, s in g[g["compartment_no"] != ""].groupby("compartment_no")]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    ortho_panel(ax, cfg, GAMMELSKOV, g["geom4326"].values,
                lines=[(_merc_lines(g["geom4326"].values), "white", 0.6), (_merc_lines(comps), LINE, 1.6)])
    ax.legend(handles=[Patch(color="white", label="section"), Patch(color=LINE, label="compartment")],
              loc="upper right", labelcolor="white")
    save(fig, fig_dir, "figure_3_1")

    # 3.2: brightness per species, relative to the estate median
    sp = tables["species_brightness"]
    sp = sp[~sp["mainSpecies"].isin(NOT_A_SPECIES)]
    fig, ax = plt.subplots(figsize=(4.2, 0.22 * len(sp) + 0.6))
    ax.barh(sp["mainSpecies"], sp["relative"], color=np.where(sp["relative"] < 0, "#2a78d6", "#eda100"))
    ax.axvline(0, color="#52514e", lw=0.6)
    ax.set_xlabel("Brightness vs. estate median (luma, 0–255)")
    ax.invert_yaxis()
    save(fig, fig_dir, "figure_3_2")

    # 3.3: canopy height of Gammelskov
    r = canopy_forest(GAMMELSKOV, df, cfg, cache, keep_raster=True)
    h, tr = r["raster"], r["transform"]
    ext = (tr.c, tr.c + tr.a * h.shape[1], tr.f + tr.e * h.shape[0], tr.f)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    axes[0].imshow(h, extent=ext, cmap="viridis", vmin=0, vmax=35, interpolation="nearest")
    axes[0].set_title("(a) Canopy height at 0.4 m")
    medians = g.assign(h=g.index.map(r["median"].get))
    for geom, v in zip(medians["geom"], medians["h"]):
        for p in getattr(geom, "geoms", [geom]):
            axes[1].fill(*p.exterior.xy, color=plt.cm.viridis(min(v / 35, 1)) if v == v else "#cccccc", lw=0)
            axes[1].plot(*p.exterior.xy, color="white", lw=0.4)
    axes[1].set_aspect("equal")
    axes[1].set_xlim(ext[0], ext[1])
    axes[1].set_ylim(ext[2], ext[3])
    axes[1].set_title("(b) Median canopy height per section")
    for a in axes:
        a.set_axis_off()
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 35), cmap="viridis"), ax=axes, shrink=0.7,
                 label="Canopy height (m)")
    save(fig, fig_dir, "figure_3_3")

    # 3.4: two excluded forests
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
    for ax, (aid, title) in zip(axes, EXCLUDED_EXAMPLES):
        sub = df[df["area_id"] == aid]
        ortho_panel(ax, cfg, aid, sub["geom4326"].values, pad=0.25)
        ax.set_title(f"{title}\n{len(sub)} section{'s' if len(sub) != 1 else ''}, {sub['area_ha'].sum():.1f} ha", fontsize=8)
    save(fig, fig_dir, "figure_3_4")

    # brightness step across the drawn boundaries
    prof = tables["step_profile"]
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.plot(prof["position_m"], prof["boundaries"], color="#2a78d6", label="drawn boundaries")
    ax.plot(prof["position_m"], prof["inside"], color="#52514e", label="inside sections")
    ax.axvline(0, color="#9a9993", lw=0.6)
    ax.axhline(1, color="#9a9993", lw=0.6, ls=":")
    ax.set_xlabel("Position across boundary (m)")
    ax.set_ylabel("Mean brightness step\n(× inside sections)")
    ax.legend(loc="upper right", fontsize=7)
    save(fig, fig_dir, "figure_b_1")


# ---------------- result figures ----------------------------------------------

# Shows how StandEdge does on one forest: A found or not found, B drawn and predicted, C boundary map,
# D distance map with the markers.
def figure_5_1(cfg, forest="SZae7BAzXVYHyOZAmQtV", name="figure_5_1"):
    areas = all_areas(cfg)
    val, test = load_run(cfg, "final", areas)
    item = next(t for t in test if t.area_id == forest)
    settings = run_settings(cfg, "final", val, None, log=lambda m: None)["standedge"]
    raw = standedge_regions(item.maps, item.mask, settings["h"])
    final = merge_small(raw, settings["min_area_ha"] * 10_000 / item.cell_m ** 2)
    markers = hmax_markers(np.where(item.mask, item.maps["distance"], 0).astype(np.uint8),
                           max(1, int(round(settings["h"] * 255))), item.mask)
    outcomes = {r["section"]: r["outcome"] for r in section_outcomes(final, item.gt, item.cell_m)}
    counts = {o: sum(v == o for v in outcomes.values()) for o in OUTCOME_COLOUR}
    found = {s: "found" if o == "found" else "not found" for s, o in outcomes.items()}
    n_found = {k: sum(v == k for v in found.values()) for k in FOUND_COLOUR}

    d = cfg["data"]
    rgb = np.load(d["mosaics"].format(run=d["run"], area=forest))["rgb"]
    scale = item.transform.a / Affine(*np.load(d["mosaics"].format(run=d["run"], area=forest))["transform"]).a
    hh, w = item.gt.shape
    ext_rgb = (0, rgb.shape[1] / scale, rgb.shape[0] / scale, 0)     # the mosaic on the label grid
    ext = (0, w, hh, 0)

    fill = np.zeros((hh, w, 4))
    for s, o in found.items():
        fill[item.gt == s] = matplotlib.colors.to_rgba(FOUND_COLOUR[o], 0.45)
    s_in = 12 / max(hh, w)
    fig, ax = plt.subplots(2, 2, figsize=(2 * w * s_in + 1, 2 * hh * s_in + 1.6), constrained_layout=True)
    for a in ax[0]:
        a.imshow(rgb, extent=ext_rgb)
    ax[0, 0].imshow(fill, extent=ext, interpolation="nearest")
    ax[0, 0].imshow(outline_rgba(item.gt, "white"), extent=ext, interpolation="nearest")
    ax[0, 0].set_title("A. drawn sections found (IoU > 0.5) or not")
    ax[0, 1].imshow(outline_rgba(item.gt, "white"), extent=ext, interpolation="nearest")
    ax[0, 1].imshow(outline_rgba(np.where(item.mask, final, 0), "red"), extent=ext, interpolation="nearest")
    n_drawn, n_pred = len(np.unique(item.gt[item.gt > 0])), len(np.unique(final[item.mask & (final > 0)]))
    ax[0, 1].set_title(f"B. {n_drawn} drawn (white), {n_pred} predicted (red)")
    ax[1, 0].imshow(np.where(item.mask, item.maps["boundary"] / 255, np.nan), extent=ext, cmap="magma",
                    vmin=0, vmax=1, interpolation="nearest")
    ax[1, 0].imshow(outline_rgba(item.gt, "cyan"), extent=ext, interpolation="nearest")
    ax[1, 0].set_title("C. predicted boundary")
    ax[1, 1].imshow(np.where(item.mask, item.maps["distance"] / 255, np.nan), extent=ext, cmap="viridis",
                    vmin=0, vmax=1, interpolation="nearest")
    dots = np.zeros((hh, w, 4))
    dots[markers > 0] = (1, 0, 1, 0.8)
    ax[1, 1].imshow(dots, extent=ext, interpolation="nearest")
    ax[1, 1].imshow(outline_rgba(item.gt, "cyan"), extent=ext, interpolation="nearest")
    ax[1, 1].set_title(f"D. predicted distance and markers (magenta, {len(np.unique(markers[markers > 0]))})")
    for a in ax.flat:
        a.set_xlim(0, w)
        a.set_ylim(hh, 0)
        a.set_xticks([])
        a.set_yticks([])
    fig.legend(handles=[Patch(color=FOUND_COLOUR[o], label=f"{o} ({n})") for o, n in n_found.items()],
               loc="outside lower center", ncol=2)
    save(fig, out_dir(cfg, "figures"), name)
    return counts, n_pred


def main(cfg: dict):
    counts, n_pred = figure_5_1(cfg)
    print(f"  figure 5.1: {counts}, {n_pred} predicted regions")
