"""
city_loader.py - turn real city data into the City object used by warehouse_qubo.py,
run the optimizer, and export results.

Inputs (all via a YAML config, see demo_config.yaml)
    bbox                 [min_lat, min_lon, max_lat, max_lon]   (or use_osm: true to geocode city_name)
    population           CSV (lat,lon,population)  OR  WorldPop GeoTIFF "people per pixel" (.tif, needs rasterio)
    existing_warehouses  CSV (lat,lon)
    land_cost_csv        optional CSV (lat,lon,rate_per_sqm); otherwise a distance-to-centre PROXY is used
Pure numpy/pandas/matplotlib core; osmnx + rasterio are optional and only imported when requested.
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import yaml
from matplotlib.path import Path as MplPath
from scipy.spatial.distance import cdist

from warehouse_qubo import City, Params, compute_model, solve

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320

DEFAULTS = dict(
    city_name="demo city", use_osm=False, bbox=None,
    population=None, existing_warehouses=None, land_cost_csv=None,
    grid_km=1.0, n_candidates=60, out_dir="results",
    model=dict(K=3, tau=3.0, min_spacing=2.0, alpha=0.5),
    # PLACEHOLDER economics - replace with real figures for your city
    econ=dict(plot_area_sqm=4000, build_cost_inr=20_000_000, horizon_years=10,
              proxy_base_rate_inr_per_sqm=15000, proxy_centre_premium=2.0, proxy_decay_km=8.0,
              profit_per_capita_inr="auto", target_ratio=1.5),
    osm_exclude_tags={"natural": ["water", "wood"], "leisure": ["park", "golf_course"],
                      "landuse": ["residential", "forest", "cemetery", "reservoir"]},
)


# --------------------------------------------------------------------------- #
# Coordinates: local flat-earth km frame (accurate to well under 1% over a city)
# --------------------------------------------------------------------------- #
@dataclass
class Frame:
    lat0: float
    lon0: float
    lat_ref: float

    @classmethod
    def from_bbox(cls, bbox):
        return cls(bbox[0], bbox[1], (bbox[0] + bbox[2]) / 2)

    def to_km(self, lat, lon) -> np.ndarray:
        lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
        return np.c_[(lon - self.lon0) * KM_PER_DEG_LON_EQ * math.cos(math.radians(self.lat_ref)),
                     (lat - self.lat0) * KM_PER_DEG_LAT]

    def to_latlon(self, xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        return (self.lat0 + xy[:, 1] / KM_PER_DEG_LAT,
                self.lon0 + xy[:, 0] / (KM_PER_DEG_LON_EQ * math.cos(math.radians(self.lat_ref))))


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #
def read_population(path, bbox) -> pd.DataFrame:
    if str(path).lower().endswith((".tif", ".tiff")):
        import rasterio                                            # optional dependency
        from rasterio.transform import xy
        from rasterio.windows import from_bounds
        with rasterio.open(path) as src:
            win = from_bounds(bbox[1], bbox[0], bbox[3], bbox[2], src.transform)
            arr = np.ma.filled(src.read(1, window=win, masked=True), 0.0)
            tr = src.window_transform(win)
        rows, cols = np.nonzero(arr > 0)
        lons, lats = xy(tr, rows, cols)                            # pixel centres
        df = pd.DataFrame({"lat": lats, "lon": lons, "population": arr[rows, cols]})
    else:
        df = pd.read_csv(path)
    need = {"lat", "lon", "population"}
    if not need <= set(df.columns):
        raise ValueError(f"population file needs columns {need}, found {list(df.columns)}")
    ok = df.lat.between(bbox[0], bbox[2]) & df.lon.between(bbox[1], bbox[3]) & (df.population > 0)
    return df[ok].reset_index(drop=True)


def read_points(path, cols) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not set(cols) <= set(df.columns):
        raise ValueError(f"{path} needs columns {cols}, found {list(df.columns)}")
    return df


def fetch_osm_city(city_name, tags):
    """OPTIONAL (needs osmnx + internet): city bbox, centre and no-build polygons (lat/lon rings)."""
    import osmnx as ox
    gdf = ox.geocode_to_gdf(city_name)
    minx, miny, maxx, maxy = gdf.total_bounds
    poly = gdf.geometry.iloc[0]
    feats = ox.features_from_polygon(poly, tags)
    rings = []
    for g in feats.geometry:
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon":
                rings.append(np.asarray(part.exterior.coords)[:, ::-1])   # (lat, lon)
    c = poly.centroid
    return [miny, minx, maxy, maxx], (c.y, c.x), rings


# --------------------------------------------------------------------------- #
# Core transforms (pure numpy - unit tested offline)
# --------------------------------------------------------------------------- #
def make_grid(frame: Frame, bbox, cell_km):
    x_max, y_max = frame.to_km(bbox[2], bbox[3])[0]
    nx, ny = math.ceil(x_max / cell_km), math.ceil(y_max / cell_km)
    gx, gy = np.meshgrid((np.arange(nx) + 0.5) * cell_km, (np.arange(ny) + 0.5) * cell_km)
    return np.c_[gx.ravel(), gy.ravel()], nx, ny                   # index = iy*nx + ix


def aggregate_population(xy_km, pop, cell_km, nx, ny) -> np.ndarray:
    ix, iy = np.floor(xy_km[:, 0] / cell_km).astype(int), np.floor(xy_km[:, 1] / cell_km).astype(int)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.bincount(iy[ok] * nx + ix[ok], weights=np.asarray(pop)[ok], minlength=nx * ny)


def inside_any(points_km, polygons_km) -> np.ndarray:
    mask = np.zeros(len(points_km), bool)
    for poly in polygons_km:
        mask |= MplPath(poly).contains_points(points_km)
    return mask


def idw(sites_km, pts_km, values, k=5, power=2.0) -> np.ndarray:
    d = cdist(sites_km, pts_km)
    idx = np.argsort(d, axis=1)[:, :min(k, len(pts_km))]
    dk = np.take_along_axis(d, idx, 1)
    w = 1.0 / (dk + 0.05) ** power
    return (w * np.asarray(values)[idx]).sum(1) / w.sum(1)


def proxy_rate(sites_km, centre_km, base, premium, decay_km) -> np.ndarray:
    dist = np.linalg.norm(sites_km - centre_km, axis=1)
    return base * (1.0 + premium * np.exp(-dist / decay_km))


def prefilter(city: City, score: np.ndarray, n_keep: int, min_sep_km: float) -> City:
    """Keep the n best-scoring sites, thinned so they aren't all piled on one hotspot."""
    order, keep = np.argsort(-score), []
    for i in order:
        if all(np.linalg.norm(city.sites[i] - city.sites[j]) >= min_sep_km for j in keep):
            keep.append(i)
        if len(keep) == n_keep:
            break
    for i in order:                                                # top up if thinning was too strict
        if len(keep) >= n_keep:
            break
        if i not in keep:
            keep.append(i)
    keep = np.array(keep)
    return City(city.sites[keep], city.zones, city.demand, city.land_cost[keep], city.existing)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def build_city(cfg: dict, base_dir="."):
    path = lambda p: p if (p is None or os.path.isabs(p)) else os.path.join(base_dir, p)
    bbox, centre_ll, exclude_rings = cfg["bbox"], None, []
    if cfg["use_osm"]:
        bbox, centre_ll, exclude_rings = fetch_osm_city(cfg["city_name"], cfg["osm_exclude_tags"])
    if bbox is None:
        raise ValueError("give a bbox [min_lat, min_lon, max_lat, max_lon] or set use_osm: true")
    frame = Frame.from_bbox(bbox)

    zones, nx, ny = make_grid(frame, bbox, cfg["grid_km"])
    pop = read_population(path(cfg["population"]), bbox)
    demand = aggregate_population(frame.to_km(pop.lat, pop.lon), pop.population.values,
                                  cfg["grid_km"], nx, ny)

    ex = (read_points(path(cfg["existing_warehouses"]), ["lat", "lon"])
          if cfg["existing_warehouses"] else pd.DataFrame({"lat": [], "lon": []}))
    existing = frame.to_km(ex.lat, ex.lon) if len(ex) else np.zeros((0, 2))

    # candidate sites = grid cells that are not in no-build polygons
    blocked = inside_any(zones, [frame.to_km(r[:, 0], r[:, 1]) for r in exclude_rings]) \
        if exclude_rings else np.zeros(len(zones), bool)
    sites = zones[~blocked]

    e = cfg["econ"]
    if cfg["land_cost_csv"]:
        lc = read_points(path(cfg["land_cost_csv"]), ["lat", "lon", "rate_per_sqm"])
        rate = idw(sites, frame.to_km(lc.lat, lc.lon), lc.rate_per_sqm.values)
        cost_source = "user land-cost CSV (IDW interpolation)"
    else:
        centre = (frame.to_km(*centre_ll)[0] if centre_ll
                  else (demand[:, None] * zones).sum(0) / max(demand.sum(), 1e-9))
        rate = proxy_rate(sites, centre, e["proxy_base_rate_inr_per_sqm"],
                          e["proxy_centre_premium"], e["proxy_decay_km"])
        cost_source = "PROXY (distance-to-centre) - replace with real land prices"
    annual_cost = (rate * e["plot_area_sqm"] + e["build_cost_inr"]) / e["horizon_years"]

    city = City(sites, zones, demand, annual_cost, existing)
    return city, frame, dict(bbox=bbox, nx=nx, ny=ny, cost_source=cost_source,
                             n_blocked=int(blocked.sum()), total_pop=float(demand.sum()))


def calibrate(city: City, p: Params, econ: dict) -> float:
    """profit per person per year. 'auto' = the 75th-percentile site earns target_ratio x median cost."""
    if econ["profit_per_capita_inr"] != "auto":
        return float(econ["profit_per_capita_inr"])
    rev1 = compute_model(city, replace(p, profit_per_demand=1.0)).revenue
    return float(econ["target_ratio"] * np.median(city.land_cost) / max(np.quantile(rev1, 0.75), 1e-9))


def run(cfg: dict, base_dir="."):
    city, frame, meta = build_city(cfg, base_dir)
    mp = cfg["model"]
    p = Params(K=mp["K"], tau=mp["tau"], min_spacing=mp["min_spacing"], alpha=mp["alpha"])
    p.profit_per_demand = calibrate(city, p, cfg["econ"])

    rev = compute_model(city, p).revenue
    city = prefilter(city, rev - city.land_cost, cfg["n_candidates"],
                     min_sep_km=0.5 * p.min_spacing)
    # re-derive costs for kept sites is unnecessary: prefilter carried land_cost along
    model, chosen, feasible = solve(city, p, method="sa")

    lat, lon = frame.to_latlon(city.sites[chosen])
    res = pd.DataFrame({"lat": lat, "lon": lon,
                        "revenue_inr_per_year": model.revenue[chosen],
                        "annual_cost_inr": city.land_cost[chosen]})
    res["net_inr_per_year"] = res.revenue_inr_per_year - res.annual_cost_inr
    os.makedirs(cfg["out_dir"], exist_ok=True)
    res.to_csv(os.path.join(cfg["out_dir"], "selected_sites.csv"), index=False)
    plot_city(city, frame, meta, chosen, os.path.join(cfg["out_dir"], "map.png"), cfg["city_name"])
    return res, meta, p, model


def plot_city(city, frame, meta, chosen, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nx, ny, c = meta["nx"], meta["ny"], city.zones[1, 0] - city.zones[0, 0] if len(city.zones) > 1 else 1.0
    (la0, la1), (lo0, lo1) = [(a[0], a[1]) for a in
                              (frame.to_latlon([[0, 0], [nx * c, ny * c]])[0], frame.to_latlon([[0, 0], [nx * c, ny * c]])[1])]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(city.demand.reshape(ny, nx), origin="lower", extent=(lo0, lo1, la0, la1), cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="population per cell")
    sl, so = frame.to_latlon(city.sites)
    ax.scatter(so, sl, c="grey", s=12, label="candidate sites")
    if len(city.existing):
        el, eo = frame.to_latlon(city.existing)
        ax.scatter(eo, el, marker="s", c="blue", s=80, label="existing warehouses")
    ax.scatter(so[chosen], sl[chosen], marker="*", c="lime", edgecolors="k", s=350, label="NEW (selected)")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title(f"{title}: suggested warehouse sites")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


# --------------------------------------------------------------------------- #
# Offline self-test + demo data
# --------------------------------------------------------------------------- #
def selftest():
    f = Frame.from_bbox([28.39, 76.95, 28.52, 77.12])
    ll = np.array([[28.45, 77.03], [28.50, 77.10]])
    lat_b, lon_b = f.to_latlon(f.to_km(ll[:, 0], ll[:, 1]))
    assert np.allclose(np.c_[lat_b, lon_b], ll, atol=1e-9)

    zones, nx, ny = make_grid(f, [28.39, 76.95, 28.52, 77.12], 1.0)
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [nx, ny], (5000, 2))
    pop = rng.uniform(1, 10, 5000)
    assert abs(aggregate_population(xy, pop, 1.0, nx, ny).sum() - pop.sum()) < 1e-6   # nothing lost

    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    assert inside_any(np.array([[1, 1], [3, 3]]), [sq]).tolist() == [True, False]

    pts, vals = np.array([[0, 0], [5, 5], [9, 1]], float), np.array([10., 20., 30.])
    assert abs(idw(pts[:1], pts, vals)[0] - 10) < 1.0                                 # ~exact at a data point
    print("loader selftest OK: projection round-trip, population conserved, polygon mask, IDW")


def make_demo(dirpath):
    """Write synthetic demo inputs around Gurugram's coordinates (NOT real population data)."""
    os.makedirs(dirpath, exist_ok=True)
    bbox = [28.39, 76.95, 28.52, 77.12]
    rng = np.random.default_rng(42)
    lat = rng.uniform(bbox[0], bbox[2], 60000)
    lon = rng.uniform(bbox[1], bbox[3], 60000)
    hot = np.array([[28.46, 77.03], [28.43, 77.07], [28.49, 76.99], [28.41, 77.00]])
    w = sum(np.exp(-(((lat - h[0]) * 110) ** 2 + ((lon - h[1]) * 98) ** 2) / (2 * 2.5 ** 2)) for h in hot)
    pop = (30 + 900 * w) * rng.uniform(0.7, 1.3, len(lat))
    pd.DataFrame({"lat": lat, "lon": lon, "population": pop}).to_csv(f"{dirpath}/demo_population.csv", index=False)
    pd.DataFrame({"lat": [28.455, 28.425, 28.495], "lon": [77.035, 77.075, 76.995]}) \
        .to_csv(f"{dirpath}/demo_warehouses.csv", index=False)
    cfg = dict(city_name="Demo city (synthetic data near Gurugram)", bbox=bbox,
               population="demo_population.csv", existing_warehouses="demo_warehouses.csv",
               out_dir=f"{dirpath}/results", model=dict(K=4))
    yaml.safe_dump(cfg, open(f"{dirpath}/demo_config.yaml", "w"), sort_keys=False)
    return f"{dirpath}/demo_config.yaml"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--make-demo", metavar="DIR", help="write synthetic demo inputs + config to DIR")
    a = ap.parse_args()
    selftest()
    if a.make_demo:
        a.config = make_demo(a.make_demo)
        print(f"demo inputs written; using {a.config}")
    if not a.config:
        return
    cfg = merge(DEFAULTS, yaml.safe_load(open(a.config)))
    res, meta, p, model = run(cfg, os.path.dirname(os.path.abspath(a.config)))
    print(f"\n{cfg['city_name']}: population in area = {meta['total_pop']:,.0f}, "
          f"{meta['n_blocked']} cells excluded by zoning")
    print(f"land cost source: {meta['cost_source']}")
    print(f"profit per capita used: Rs {p.profit_per_demand:,.2f}/yr (calibrated)")
    print(res.round(4).to_string(index=False))
    print(f"\nsaved: {cfg['out_dir']}/selected_sites.csv and map.png")


if __name__ == "__main__":
    main()
