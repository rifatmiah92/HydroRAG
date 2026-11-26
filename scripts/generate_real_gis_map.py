"""
Figure 0: Study Area Map — 5-panel GIS cartographic figure for PLOS ONE.
Uses geopandas + cached Natural Earth shapefiles.
NO empty elevation colorbars.
Legend cleaned with official agency names.

Run from project root:
    python scripts/generate_real_gis_map.py

Output:
    figures/Figure_0_Study_Area_Map.png   (300 DPI, 6.85 in)
    figures/Figure_0_Study_Area_Map.pdf
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pyproj import Geod
import geopandas as gpd

ROOT  = Path(__file__).resolve().parents[1]
OUT   = ROOT / 'figures'; OUT.mkdir(exist_ok=True)
CACHE = ROOT / 'data' / 'ne_cache'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

def load_cached_gdf(name):
    cache_dir = CACHE / name
    shps = list(cache_dir.glob('*.shp'))
    if shps:
        return gpd.read_file(shps[0])
    return gpd.GeoDataFrame(columns=['geometry'], geometry='geometry')

land_gdf    = load_cached_gdf('land')
ocean_gdf   = load_cached_gdf('ocean')
rivers_gdf  = load_cached_gdf('rivers_lake_centerlines')
lakes_gdf   = load_cached_gdf('lakes')
borders_gdf = load_cached_gdf('admin_0_boundary_lines_land')
states_gdf  = load_cached_gdf('admin_1_states_provinces_lines')

LAND_C   = '#d4e6b5'; WATER_C  = '#c9e8f0'; RIVER_C  = '#5ba4cf'
BORDER_C = '#888888'; GAUGE_C  = '#c92332'
geod     = Geod(ellps='WGS84')
stroke   = [pe.withStroke(linewidth=2.6, foreground='white')]

BASINS = [
    dict(name='Ohio River',     gauge='USGS 03049500', label='Allegheny River at Natrona',
         lat=40.6148,  lon=-79.7159,  dy=0.65, dx=0.85),
    dict(name='Colorado River', gauge='USGS 09114500', label='Gunnison River near Gunnison',
         lat=38.5447,  lon=-106.9406, dy=0.55, dx=0.70),
    dict(name='Upper Rhine',    gauge='FOEN 2289',     label='Rhine at Basel Rheinhalle',
         lat=47.5596,  lon=7.6186,   dy=0.60, dx=0.75),
    dict(name='Brahmaputra',    gauge='BWDB SW46.9',   label='Bahadurabad Transit',
         lat=25.1049,  lon=89.7011,  dy=0.70, dx=0.90),
    dict(name='Upper Paraná',   gauge='ANA 64843000',  label='Paraná at Guaíra (upstream Itaipu)',
         lat=-24.0667, lon=-54.2500, dy=0.85, dx=1.10),
]

manual = {
    1: [(1.4, [(-107.30, 38.57), (-107.15, 38.56), (-107.00, 38.545),
               (-106.94, 38.545), (-106.80, 38.53), (-106.65, 38.52), (-106.50, 38.51)]),
        (0.7, [(-106.94, 38.42), (-106.94, 38.545)]),
        (0.6, [(-106.94, 38.65), (-106.94, 38.545)])],
    3: [(2.0, [(89.00, 25.18), (89.20, 25.16), (89.40, 25.14),
               (89.60, 25.12), (89.70, 25.10), (89.85, 25.08), (90.20, 25.04)]),
        (0.8, [(89.70, 25.10), (89.80, 24.75)])],
    4: [(1.8, [(-54.25, -23.20), (-54.25, -23.50), (-54.25, -24.07),
               (-54.26, -24.40), (-54.28, -24.65)]),
        (0.9, [(-53.60, -24.07), (-53.90, -24.07), (-54.25, -24.07)])],
}

def clip(gdf, lon, lat, dx, dy):
    if gdf.empty or 'geometry' not in gdf.columns:
        return gdf
    from shapely.geometry import box
    bbox = box(lon-dx-0.05, lat-dy-0.05, lon+dx+0.05, lat+dy+0.05)
    try:
        return gdf[gdf.geometry.intersects(bbox)]
    except Exception:
        return gdf.iloc[:0]

def north_arrow(ax):
    ax.annotate('', xy=(0.92, 0.94), xytext=(0.92, 0.83),
                xycoords='axes fraction',
                arrowprops=dict(arrowstyle='->', color='#111', lw=1.3))
    ax.text(0.92, 0.96, 'N', ha='center', va='bottom', fontsize=7,
            fontweight='bold', transform=ax.transAxes, path_effects=stroke)

def scale_bar(ax, lon, lat, dy):
    x0 = lon - 0.60
    end, _, _ = geod.fwd(x0, lat - 0.75*dy, 90, 50_000)
    y  = lat - 0.80 * dy
    t  = dy * 0.03
    ax.plot([x0, end], [y, y], color='white', lw=4, zorder=14, solid_capstyle='butt')
    ax.plot([x0, end], [y, y], color='#111', lw=1.8, zorder=15, solid_capstyle='butt')
    ax.plot([x0, x0], [y-t, y+t], color='#111', lw=1, zorder=15)
    ax.plot([end, end], [y-t, y+t], color='#111', lw=1, zorder=15)
    ax.text((x0+end)/2, y+dy*0.05, '50 km', ha='center',
            fontsize=6.5, zorder=16, path_effects=stroke)

# Figure setup: direct 3x2 grid without subgridspec
fig = plt.figure(figsize=(6.85, 8.2), constrained_layout=True)
fig.get_layout_engine().set(w_pad=.06, h_pad=.04, hspace=.06, wspace=.05)
gs  = fig.add_gridspec(3, 2)

for i, b in enumerate(BASINS):
    lon, lat = b['lon'], b['lat']
    dx,  dy  = b['dx'],  b['dy']

    ax = fig.add_subplot(gs[i//2, i%2])
    ax.set_facecolor(WATER_C)

    for gdf, kw in [
        (clip(land_gdf,    lon, lat, dx, dy), dict(color=LAND_C, edgecolor='#aaaaaa', linewidth=0.3, zorder=1)),
        (clip(ocean_gdf,   lon, lat, dx, dy), dict(color=WATER_C, edgecolor='none', linewidth=0, zorder=1)),
        (clip(lakes_gdf,   lon, lat, dx, dy), dict(color=WATER_C, edgecolor=RIVER_C, linewidth=0.3, zorder=2)),
    ]:
        if not gdf.empty:
            gdf.plot(ax=ax, **kw)

    for gdf, col, lw, ls, z in [
        (clip(rivers_gdf,  lon, lat, dx, dy), RIVER_C,  0.75, '-',  3),
        (clip(borders_gdf, lon, lat, dx, dy), BORDER_C, 0.50, '--', 4),
        (clip(states_gdf,  lon, lat, dx, dy), BORDER_C, 0.40, '--', 4),
    ]:
        if not gdf.empty:
            gdf.plot(ax=ax, color=col, linewidth=lw, linestyle=ls, zorder=z)

    # Manual river reaches
    for lw, pts in manual.get(i, []):
        x, y = zip(*pts)
        ax.plot(x, y, color=RIVER_C, lw=lw, ls='--', zorder=6)

    # Gauge marker
    ax.scatter(lon, lat, marker='^', s=72, c=GAUGE_C,
               edgecolors='white', linewidth=0.9, zorder=10)
    ax.annotate(b['gauge'] + '\n' + b['label'], (lon, lat),
                xytext=(0, 13), textcoords='offset points',
                ha='center', fontsize=6.5, zorder=11, path_effects=stroke)

    ax.set_xlim(lon-dx, lon+dx)
    ax.set_ylim(lat-dy, lat+dy)
    ax.set_xticks(np.linspace(lon-dx*0.7, lon+dx*0.7, 3))
    ax.set_yticks(np.linspace(lat-dy*0.7, lat+dy*0.7, 3))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.2f}°{'E' if v>=0 else 'W'}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{abs(v):.2f}°{'N' if v>=0 else 'S'}"))
    ax.tick_params(labelsize=7, length=2.5, pad=2)
    ax.grid(color='#777777', linestyle=':', linewidth=0.4, alpha=0.65, zorder=5)
    ax.set_xlabel(''); ax.set_ylabel('')
    ax.set_title(f"({chr(97+i)})  {b['name']}", loc='left', fontsize=9, fontweight='bold', pad=4)
    north_arrow(ax)
    scale_bar(ax, lon, lat, dy)

# Panel (f): Legend
ax_f = fig.add_subplot(gs[2, 1])
ax_f.set_facecolor('#f8fafc')
ax_f.set_xticks([]); ax_f.set_yticks([])
for sp in ax_f.spines.values():
    sp.set_edgecolor('#cbd5e1')
ax_f.set_title('(f)  Cartographic Legend & Sources', loc='left', fontsize=9, fontweight='bold', pad=4)

handles = [
    Line2D([], [], marker='^', color='none', markerfacecolor=GAUGE_C,
           markeredgecolor='white', markersize=8, label='Hydrometric reference station'),
    mpatches.Patch(facecolor=LAND_C, edgecolor='#aaaaaa', label='Land (Natural Earth 1:10m)'),
    mpatches.Patch(facecolor=WATER_C, edgecolor=RIVER_C, label='Ocean / lakes'),
    Line2D([], [], color=RIVER_C, lw=1, label='GIS river network (NE 1:10m)'),
    Line2D([], [], color=RIVER_C, lw=1.4, ls='--', label='Digitised river reach'),
    Line2D([], [], color=BORDER_C, lw=0.6, ls='--', label='Administrative boundary'),
    Line2D([], [], color='#777', lw=0.5, ls=':', label='Geographic grid (WGS84)'),
]
ax_f.legend(handles=handles, loc='upper left', bbox_to_anchor=(.025, .985),
            frameon=False, fontsize=6.5, borderaxespad=0, labelspacing=.28, handlelength=2.3)

ax_f.text(.04, .48, 'Data sources', transform=ax_f.transAxes, va='top', fontsize=6.5, fontweight='bold')
ax_f.text(.04, .43,
          "• Basemap: Natural Earth 1:10m (public domain)\n"
          "• Rivers: Natural Earth + regional digitised reaches\n"
          "• Reference gauge stations: USGS NWIS, FOEN/BAFU,\n"
          "  BWDB, and ANA hydrometric telemetry networks\n"
          "• Projection: WGS84 geographic (EPSG:4326)\n\n"
          "Benchmark data are semi-synthetic; stations\n"
          "serve as regional hydro-climatic analogues only.",
          transform=ax_f.transAxes, va='top', fontsize=6.3, linespacing=1.2, color='#334155')

kw = dict(dpi=300, bbox_inches='tight', pad_inches=0.04, facecolor='white')
fig.savefig(OUT / 'Figure_0_Study_Area_Map.png', **kw)
fig.savefig(OUT / 'Figure_0_Study_Area_Map.pdf', **kw)
plt.close()
print(f"[SUCCESS] Saved clean Figure_0_Study_Area_Map.png / .pdf → {OUT}")
