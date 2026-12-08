"""Label loaders. Each returns a GeoDataFrame (EPSG:4326) with one row per roof:

roof_id, dataset, site, split, class_raw, cls, licence, img_kind, img_ref, geometry

img_kind is "tms" (img_ref = JSON list of XYZ URL templates, best first) or
"raster" (img_ref = GDAL path, or JSON {"zip": url, "member": path} for Nacala).
"""
import json
import logging
from datetime import date
from importlib import resources
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

from .taxonomy import normalise

log = logging.getLogger(__name__)

COLUMNS = ["roof_id", "dataset", "site", "split", "class_raw", "cls", "licence", "img_kind", "img_ref", "geometry"]

HOT_REPO = "hotosm/fAIr-guru-td-roof-type"
OPEN_CITIES = "https://data.source.coop/open-cities/ai-challenge"
NACALA = "https://sid.erda.dk/share_redirect/fOxSHwH5hr"
NACALA_ARCHIVES = ("raw_data", "test", "test2")
NACALA_CLASSES = {1: "metal_sheet", 2: "thatch", 3: "asbestos", 4: "concrete", 5: "no_roof"}  # paper, Table 1
KAKUMA_LABELS = ("https://zenodo.org/api/records/14607339/files/"
                 "osm-20241001-transformed-buildings_toilets_solar.geojson/content")
OAM_META = "https://api.openaerialmap.org/meta"


def _download(url, dest):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def _frame(rows):
    gdf = gpd.GeoDataFrame(rows, columns=COLUMNS, geometry="geometry", crs=4326)
    gdf = gdf[gdf["cls"].notna() & gdf.geometry.notna() & ~gdf.geometry.is_empty]
    return gdf.reset_index(drop=True)


# ---------------------------------------------------------------- HOT guru set
def load_hot(cache):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(HOT_REPO, repo_type="dataset", local_dir=Path(cache) / "hot",
                                  allow_patterns=["stac/*", "data/*"]))
    urls = {}
    for f in (root / "data").glob("*.parquet"):
        meta = pd.read_parquet(f, columns=["project_id", "imagery_url", "project_name"])
        for pid, url, name in meta.drop_duplicates("project_id").itertuples(index=False):
            urls[int(pid)] = (url, name)
    rows = []
    for f in sorted((root / "stac").glob("project-*/labels.parquet")):
        labels = gpd.read_parquet(f).to_crs(4326).drop_duplicates("osm_id")
        for osm_id, pid, split, raw, geom in zip(labels["osm_id"], labels["project_id"], labels["split"],
                                                  labels["class"], labels.geometry):
            url, name = urls[int(pid)]
            site = "stellenbosch" if "stellenbosch" in name.lower() else "nairobi"
            rows.append([f"hot:{osm_id}", "hot", site, split, raw, normalise(raw), "CC-BY-4.0 imagery",
                         "tms", json.dumps([url]), geom])
    return _frame(rows)


# ---------------------------------------------------------------- Open Cities
def _open_cities_keys(cities):
    text = resources.files(__package__).joinpath("open_cities_keys.txt").read_text()
    out = []
    for key in text.split():
        tier, city, folder = key.split("/")[:3]
        if city in cities and folder.endswith("-labels"):
            out.append((tier, city, folder[: -len("-labels")]))
    return out


def load_open_cities(cache, cities):
    rows, seen = [], set()
    for tier, city, scene in _open_cities_keys(cities):
        base = f"{OPEN_CITIES}/{tier}/{city}/{scene}"
        try:
            meta = json.loads(_download(f"{base}/{scene}.json",
                                        Path(cache) / "open_cities" / f"{tier}_{city}_{scene}.json").read_text())
            labels = json.loads(_download(f"{base}-labels/{scene}.geojson",
                                          Path(cache) / "open_cities" / f"{tier}_{city}_{scene}.geojson").read_text())
        except requests.HTTPError as err:
            log.warning("skip Open Cities scene %s/%s: %s", city, scene, err)
            continue
        licence = meta.get("properties", {}).get("license", "CC-BY-4.0")
        img = f"/vsicurl/{base}/{scene}.tif"
        for i, ft in enumerate(labels["features"]):
            p = ft.get("properties") or {}
            raw = p.get("roof:material") or p.get("building:roof")
            cls = normalise(raw)
            if cls is None or not ft.get("geometry"):
                continue
            try:
                geom = shape(ft["geometry"])
            except (ValueError, TypeError):
                continue
            c = geom.centroid
            key = (round(c.x, 6), round(c.y, 6))  # tier-1 and tier-2 scenes overlap
            if key in seen:
                continue
            seen.add(key)
            rows.append([f"oc_{city}:{scene}:{i}", f"oc_{city}", f"{city}_{scene}", tier, raw, cls, licence,
                         "raster", img, geom])
    return _frame(rows)


# ---------------------------------------------------------------- Nacala
def load_nacala(cache):
    from remotezip import RemoteZip

    rows, seen = [], set()
    for archive in NACALA_ARCHIVES:
        url = f"{NACALA}/{archive}.zip"
        with RemoteZip(url) as z:
            for info in z.infolist():
                if not info.filename.endswith(".geojson"):
                    continue
                dest = Path(cache) / "nacala" / "labels" / info.filename.replace("/", "__")
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(z.read(info.filename))
                labels = json.loads(dest.read_text())
                member = info.filename[: -len(".geojson")] + ".tif"
                parts = info.filename.split("/")
                split = parts[1] if archive == "raw_data" else archive
                site = Path(info.filename).stem.split("_")[-1]
                ref = json.dumps({"zip": url, "member": member})
                for ft in labels.get("features", []):
                    p = ft.get("properties") or {}
                    if not ft.get("geometry"):
                        continue
                    geom = shape(ft["geometry"])
                    c = geom.centroid
                    key = (round(c.x, 6), round(c.y, 6))  # a roof can appear in two image tiles
                    if key in seen:
                        continue
                    seen.add(key)
                    # mater_id is the authors' checked label; roof_mater is the raw OSM tag and can differ.
                    raw = NACALA_CLASSES.get(p.get("mater_id"), p.get("roof_mater"))
                    rows.append([f"nacala:{key[0]:.6f},{key[1]:.6f}", "nacala", site, split, raw, normalise(raw),
                                 "CC-BY-SA-4.0 imagery (OAM)", "raster", ref, geom])
    return _frame(rows)


# ---------------------------------------------------------------- KakumaAerial
def _oam_images(bbox, cache, max_gsd):
    dest = Path(cache) / "kakuma" / "oam_meta.json"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(OAM_META, params={"bbox": ",".join(map(str, bbox)), "limit": 500}, timeout=60)
        r.raise_for_status()
        dest.write_text(r.text)
    out = []
    for item in json.loads(dest.read_text())["results"]:
        tms = (item.get("properties") or {}).get("tms")
        if tms and item.get("gsd", 1) <= max_gsd:
            out.append({"tms": tms, "bbox": item["bbox"], "gsd": item["gsd"],
                        "date": item.get("acquisition_start", "")[:10],
                        "licence": (item.get("properties") or {}).get("license", "")})
    return out


def load_kakuma(cache, max_gsd=0.1, target_date="2022-11-15"):
    labels = gpd.read_file(_download(KAKUMA_LABELS, Path(cache) / "kakuma" / "labels.geojson")).to_crs(4326)
    labels = labels[labels["building"].notna()]
    images = _oam_images(labels.total_bounds.tolist(), cache, max_gsd)
    target = date.fromisoformat(target_date)

    def rank(img):
        try:
            days = abs((date.fromisoformat(img["date"]) - target).days)
        except ValueError:
            days = 10 ** 6
        return (days, img["gsd"])

    images.sort(key=rank)
    rows = []
    for osmid, raw, geom in zip(labels["osmid"], labels["roof:material"], labels.geometry):
        c = geom.centroid
        cands = [i["tms"] for i in images
                 if i["bbox"][0] <= c.x <= i["bbox"][2] and i["bbox"][1] <= c.y <= i["bbox"][3]]
        if cands:
            rows.append([f"kakuma:{osmid}", "kakuma", "kakuma", "", raw, normalise(raw), "CC-BY-4.0",
                         "tms", json.dumps(cands[:4]), geom])
    return _frame(rows)


LOADERS = {"hot": load_hot, "open_cities": load_open_cities, "nacala": load_nacala, "kakuma": load_kakuma}
