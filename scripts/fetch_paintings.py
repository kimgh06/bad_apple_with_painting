"""Parallel public-domain Renaissance (1400-1600) artwork collector.

Downloads CC0/PD paintings, drawings, and prints from:
  - nga: National Gallery of Art (US) Open Data CSVs + IIIF
  - cma: The Cleveland Museum of Art Open Access API (CC0)
  - rijks: Rijksmuseum Linked Art API + Micrio IIIF (CC0/PD)
  - met: The Metropolitan Museum of Art Open Access API (v1.1 search)
  - aic: Art Institute of Chicago API (Elasticsearch search + IIIF)

Organizes images into per-artist folders under data/raw/<artist_slug>/,
tracks progress in data/meta/manifest.jsonl for instant resume, and
generates explain.md inside every artist folder.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import html
import io
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CONFIG_ARTISTS = ROOT / "config" / "artists.json"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META_DIR = DATA_DIR / "meta"
NGA_DIR = META_DIR / "nga"
MANIFEST_PATH = META_DIR / "manifest.jsonl"

USER_AGENT = "RenaissanceBadAppleCollector/1.0 (https://github.com/bad-apple-renaissance; open-access research)"

NGA_CSV_URLS = {
    "objects.csv": "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects.csv",
    "published_images.csv": "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/published_images.csv",
    "constituents.csv": "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/constituents.csv",
    "objects_constituents.csv": "https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects_constituents.csv",
}

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
NON_ASCII_SLUG_RE = re.compile(r"[^a-z0-9]+")

YEAR_START = 1400
YEAR_END = 1600


@dataclass
class Candidate:
    key: str
    source: str
    source_id: str
    title: str
    artist_raw: str
    artist_slug: str
    date_display: str
    begin_year: int | None
    end_year: int | None
    medium: str
    classification: str
    repository: str
    credit_line: str
    description: str
    license_name: str
    source_url: str
    image_url: str
    fallback_image_url: str = ""


@dataclass
class ManifestEntry:
    key: str
    source: str
    source_id: str
    artist_slug: str
    artist_raw: str
    filename: str
    rel_path: str
    title: str
    date_display: str
    begin_year: int | None
    end_year: int | None
    medium: str
    classification: str
    repository: str
    credit_line: str
    description: str
    license_name: str
    source_url: str
    width: int
    height: int
    mean_luma: float
    std_luma: float


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return WS_RE.sub(" ", stripped).strip().lower()


def strip_html(text: str) -> str:
    if not text:
        return ""
    unescaped = html.unescape(text)
    cleaned = TAG_RE.sub(" ", unescaped)
    return WS_RE.sub(" ", cleaned).strip()


def slugify(text: str) -> str:
    norm = normalize_text(text)
    slug = NON_ASCII_SLUG_RE.sub("_", norm).strip("_")
    if not slug:
        return "anonymous_northern_renaissance"
    if len(slug) > 60:
        return slug[:60].rstrip("_")
    return slug


def parse_year(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        match = re.search(r"\b(1[3-6]\d{2})\b", text)
        if match:
            return int(match.group(1))
        return None


def load_artists() -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    data = json.loads(CONFIG_ARTISTS.read_text(encoding="utf-8"))
    by_slug: dict[str, dict[str, Any]] = {}
    match_pairs: list[tuple[str, str]] = []
    for entry in data.get("artists", []):
        slug = entry["slug"]
        by_slug[slug] = entry
        if slug.startswith("anonymous_"):
            continue
        names = [entry["name_en"]] + list(entry.get("search_terms", []))
        for name in names:
            norm = normalize_text(name)
            if len(norm) >= 5:
                match_pairs.append((norm, slug))
    match_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return by_slug, match_pairs


def is_anonymous_label(artist_raw: str) -> bool:
    norm = normalize_text(artist_raw)
    if not norm:
        return True
    markers = (
        "unknown",
        "unidentified",
        "anonymous",
        "unattributed",
        "italian school",
        "flemish school",
        "netherlandish school",
        "german school",
        "french school",
        "spanish school",
        "master of ",
        "workshop of ",
        "follower of ",
        "circle of ",
        "school of ",
        "after ",
        "style of ",
        "attributed to ",
    )
    for marker in markers:
        if norm.startswith(marker):
            return True
    return False


def resolve_artist_slug(
    artist_raw: str,
    medium: str,
    classification: str,
    match_pairs: list[tuple[str, str]],
) -> str:
    norm = normalize_text(artist_raw)
    for term, slug in match_pairs:
        if term == norm:
            return slug
    if norm and not is_anonymous_label(artist_raw):
        for term, slug in match_pairs:
            if term in norm:
                return slug
        clean_name = artist_raw.split("(")[0].split(",")[0].strip()
        if clean_name and len(clean_name) >= 3:
            return slugify(clean_name)

    combo = normalize_text(f"{classification} {medium}")
    if any(k in combo for k in ("print", "engrav", "woodcut", "etching", "intaglio", "litho")):
        return "anonymous_renaissance_prints"
    if any(k in combo for k in ("draw", "chalk", "ink", "silverpoint", "metalpoint", "wash", "sketch", "pen ")):
        return "anonymous_renaissance_drawings"
    if any(k in norm for k in ("italian", "italy", "venet", "florent", "roman", "sienese", "bolognese", "lombard", "milanese", "paduan", "ferrarese")):
        return "anonymous_italian_renaissance"
    return "anonymous_northern_renaissance"


def luma_bucket(mean_luma: float) -> str:
    if mean_luma < 60.0:
        return "dark"
    if mean_luma > 195.0:
        return "bright"
    return "mid"


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, ManifestEntry]:
    existing: dict[str, ManifestEntry] = {}
    if not manifest_path.exists():
        return existing
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                entry = ManifestEntry(**raw)
                existing[entry.key] = entry
            except Exception:
                continue
    return existing


def append_manifest(entry: ManifestEntry, manifest_path: Path = MANIFEST_PATH) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def compute_stats_and_save(
    img_bytes: bytes,
    out_path: Path,
    max_edge: int,
) -> tuple[int, int, float, float]:
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w < 120 or h < 120:
            raise ValueError(f"image too small: {w}x{h}")
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            w, h = rgb.size

        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
        mean_luma = float(gray.mean())
        std_luma = float(gray.std())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(out_path, format="JPEG", quality=88, optimize=True)
        return w, h, round(mean_luma, 2), round(std_luma, 2)


async def fetch_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    retries: int = 3,
    timeout: float = 30.0,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    retry_on_403: bool = False,
) -> httpx.Response:
    last_exc: Exception | None = None
    retry_statuses = {429, 500, 502, 503, 504}
    if retry_on_403:
        retry_statuses.add(403)
    for attempt in range(retries):
        try:
            resp = await client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
                timeout=timeout,
            )
            if resp.status_code in retry_statuses:
                retry_after = resp.headers.get("Retry-After")
                wait_s = 1.5 * (2 ** attempt) + random.uniform(0.1, 0.5)
                if retry_after and retry_after.isdigit():
                    wait_s = max(wait_s, min(30.0, float(retry_after)))
                await asyncio.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                await asyncio.sleep(1.0 * (2 ** attempt) + random.uniform(0.1, 0.4))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"failed to fetch {url}")


async def ensure_nga_csvs(client: httpx.AsyncClient) -> None:
    NGA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in NGA_CSV_URLS.items():
        dest = NGA_DIR / filename
        if dest.exists() and dest.stat().st_size > 1024:
            continue
        print(f"[nga] downloading {filename} ...", flush=True)
        resp = await fetch_with_retry(client, "GET", url, timeout=120.0, retries=3)
        dest.write_bytes(resp.content)
        print(f"[nga] saved {filename} ({len(resp.content) / (1024 * 1024):.1f} MiB)", flush=True)


def load_nga_candidates(
    match_pairs: list[tuple[str, str]],
    existing_keys: set[str],
    max_edge: int,
    limit: int,
) -> list[Candidate]:
    print("[nga] joining local CSVs for 1400-1600 open-access works ...", flush=True)
    csv.field_size_limit(sys.maxsize)

    images_by_obj: dict[str, dict[str, str]] = {}
    with (NGA_DIR / "published_images.csv").open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_l = {k.lower(): (v or "").strip() for k, v in row.items() if k}
            if row_l.get("openaccess") != "1":
                continue
            obj_id = row_l.get("depictstmsobjectid", "")
            iiif_url = row_l.get("iiifurl", "")
            if not obj_id or not iiif_url:
                continue
            viewtype = row_l.get("viewtype", "").lower()
            if obj_id in images_by_obj and viewtype != "primary":
                continue
            if viewtype == "primary" or obj_id not in images_by_obj:
                images_by_obj[obj_id] = row_l

    constituents: dict[str, str] = {}
    with (NGA_DIR / "constituents.csv").open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_l = {k.lower(): (v or "").strip() for k, v in row.items() if k}
            cid = row_l.get("constituentid", "")
            name = row_l.get("forwarddisplayname") or row_l.get("preferreddisplayname") or ""
            if cid and name:
                constituents[cid] = name

    artist_by_obj: dict[str, tuple[int, str]] = {}
    with (NGA_DIR / "objects_constituents.csv").open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_l = {k.lower(): (v or "").strip() for k, v in row.items() if k}
            role = row_l.get("role", "").lower()
            if role not in ("artist", "after", "associated"):
                continue
            obj_id = row_l.get("objectid", "")
            cid = row_l.get("constituentid", "")
            if obj_id not in images_by_obj or cid not in constituents:
                continue
            order_str = row_l.get("displayorder", "999")
            try:
                order_val = int(order_str)
            except ValueError:
                order_val = 999
            if obj_id not in artist_by_obj or order_val < artist_by_obj[obj_id][0]:
                artist_by_obj[obj_id] = (order_val, constituents[cid])

    candidates: list[Candidate] = []
    allowed_types = ("painting", "drawing", "print", "miniature", "volume")

    with (NGA_DIR / "objects.csv").open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_l = {k.lower(): (v or "").strip() for k, v in row.items() if k}
            obj_id = row_l.get("objectid", "")
            if obj_id not in images_by_obj:
                continue
            key = f"nga:{obj_id}"
            if key in existing_keys:
                continue

            begin_y = parse_year(row_l.get("beginyear"))
            end_y = parse_year(row_l.get("endyear"))
            if begin_y is None:
                continue
            if begin_y < YEAR_START or begin_y > YEAR_END:
                continue
            if end_y is not None and end_y > 1615:
                continue

            classification = (
                row_l.get("classification")
                or row_l.get("visualbrowserclassification")
                or ""
            )
            class_norm = classification.lower()
            if not any(t in class_norm for t in allowed_types):
                continue

            img_row = images_by_obj[obj_id]
            iiif_base = img_row["iiifurl"].rstrip("/")
            image_url = f"{iiif_base}/full/!{max_edge},{max_edge}/0/default.jpg"
            fallback_url = f"{iiif_base}/full/!900,900/0/default.jpg"

            artist_raw = row_l.get("attribution", "")
            if not artist_raw and obj_id in artist_by_obj:
                artist_raw = artist_by_obj[obj_id][1]
            medium = row_l.get("medium", "")
            slug = resolve_artist_slug(artist_raw, medium, classification, match_pairs)

            title = row_l.get("title", "") or f"Untitled ({obj_id})"
            date_display = row_l.get("displaydate", "") or str(begin_y)
            credit_line = row_l.get("creditline", "")
            description = img_row.get("assistivetext", "")
            source_url = f"https://www.nga.gov/collection/art-object-page.{obj_id}.html"

            candidates.append(
                Candidate(
                    key=key,
                    source="nga",
                    source_id=obj_id,
                    title=title,
                    artist_raw=artist_raw or "Unknown",
                    artist_slug=slug,
                    date_display=date_display,
                    begin_year=begin_y,
                    end_year=end_y,
                    medium=medium,
                    classification=classification,
                    repository="National Gallery of Art, Washington",
                    credit_line=credit_line,
                    description=description,
                    license_name="CC0 1.0 (Public Domain)",
                    source_url=source_url,
                    image_url=image_url,
                    fallback_image_url=fallback_url,
                )
            )
            if len(candidates) >= limit:
                break

    print(f"[nga] found {len(candidates)} candidate works (limit={limit})", flush=True)
    return candidates


async def discover_met_ids(
    client: httpx.AsyncClient,
    departments: tuple[int, ...],
    max_ids: int,
) -> list[int]:
    all_ids: list[int] = []
    seen: set[int] = set()
    windows = [
        (1400, 1460),
        (1461, 1500),
        (1501, 1540),
        (1541, 1570),
        (1571, 1600),
    ]
    for dept in departments:
        for y0, y1 in windows:
            if len(all_ids) >= max_ids:
                break
            offset = 0
            limit = 500
            while len(all_ids) < max_ids:
                params = {
                    "q": "*",
                    "hasImages": "true",
                    "isPublicDomain": "true",
                    "departmentId": str(dept),
                    "dateBegin": str(y0),
                    "dateEnd": str(y1),
                    "offset": str(offset),
                    "limit": str(limit),
                }
                try:
                    resp = await fetch_with_retry(
                        client,
                        "GET",
                        "https://collectionapi.metmuseum.org/public/collection/v1.1/search",
                        params=params,
                        timeout=30.0,
                    )
                    payload = resp.json()
                except Exception as exc:
                    print(f"[met] search error dept={dept} {y0}-{y1} offset={offset}: {exc}", flush=True)
                    break

                ids = payload.get("objectIDs") or []
                if not ids:
                    break
                added = 0
                for oid in ids:
                    if oid not in seen:
                        seen.add(oid)
                        all_ids.append(int(oid))
                        added += 1
                print(
                    f"[met] dept={dept} {y0}-{y1} offset={offset} got={len(ids)} total_ids={len(all_ids)}",
                    flush=True,
                )
                if len(ids) < limit or added == 0:
                    break
                offset += limit
    return all_ids[:max_ids]


async def fetch_met_candidate(
    client: httpx.AsyncClient,
    oid: int,
    match_pairs: list[tuple[str, str]],
) -> Candidate | None:
    url = f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{oid}"
    resp = await fetch_with_retry(
        client,
        "GET",
        url,
        timeout=25.0,
        retries=4,
        retry_on_403=True,
    )
    obj = resp.json()
    if not obj.get("isPublicDomain"):
        return None
    img_url = obj.get("primaryImageSmall") or obj.get("primaryImage") or ""
    if not img_url:
        return None
    begin_y = parse_year(obj.get("objectBeginDate"))
    end_y = parse_year(obj.get("objectEndDate"))
    if begin_y is None or begin_y < YEAR_START or begin_y > YEAR_END:
        return None
    if end_y is not None and end_y > 1615:
        return None

    artist_raw = obj.get("artistDisplayName") or obj.get("culture") or "Unknown"
    medium = obj.get("medium") or ""
    classification = obj.get("classification") or obj.get("department") or ""
    slug = resolve_artist_slug(artist_raw, medium, classification, match_pairs)
    bio = obj.get("artistDisplayBio") or ""
    dims = obj.get("dimensions") or ""
    desc_parts = [p for p in (classification, dims, bio) if p]

    return Candidate(
        key=f"met:{oid}",
        source="met",
        source_id=str(oid),
        title=obj.get("title") or f"Untitled ({oid})",
        artist_raw=artist_raw,
        artist_slug=slug,
        date_display=obj.get("objectDate") or str(begin_y),
        begin_year=begin_y,
        end_year=end_y,
        medium=medium,
        classification=classification,
        repository="The Metropolitan Museum of Art, New York",
        credit_line=obj.get("creditLine") or "",
        description=" | ".join(desc_parts),
        license_name="CC0 1.0 (Public Domain)",
        source_url=obj.get("objectURL") or f"https://www.metmuseum.org/art/collection/search/{oid}",
        image_url=img_url,
        fallback_image_url=obj.get("primaryImage") or "",
    )


def _as_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    return [val]


def _extract_rijks_artist(produced_by: Any) -> str:
    if not isinstance(produced_by, dict):
        return ""
    person_nodes: list[dict[str, Any]] = []
    for p in _as_list(produced_by.get("carried_out_by")):
        if isinstance(p, dict):
            person_nodes.append(p)
    for part in _as_list(produced_by.get("part")):
        if isinstance(part, dict):
            for p in _as_list(part.get("carried_out_by")):
                if isinstance(p, dict):
                    person_nodes.append(p)
    for assign in _as_list(produced_by.get("assigned_by")):
        if isinstance(assign, dict):
            for assigned in _as_list(assign.get("assigned")):
                if isinstance(assigned, dict):
                    for p in _as_list(assigned.get("carried_out_by")):
                        if isinstance(p, dict):
                            person_nodes.append(p)
    for person in person_nodes:
        notations = _as_list(person.get("notation"))
        for n in notations:
            if isinstance(n, dict) and n.get("@language") == "en" and n.get("@value"):
                return str(n["@value"]).strip()
        for n in notations:
            if isinstance(n, dict) and n.get("@value"):
                return str(n["@value"]).strip()
        if person.get("_label"):
            return str(person["_label"]).strip()
    return ""


async def discover_rijks_urls(
    client: httpx.AsyncClient,
    max_items: int,
) -> list[tuple[str, str]]:
    """Return list of (object_uri, art_type) prioritizing paintings & drawings first."""
    queries = [
        ("15??", "painting", 200),
        ("1600", "painting", 200),
        ("14??", "drawing", 50),
        ("15??", "drawing", 300),
        ("1600", "drawing", 900),
        ("14??", "print", 1100),
        ("15??", "print", 3000),
        ("1600", "print", 1500),
    ]
    results: list[tuple[str, str]] = []
    seen: set[str] = set()
    for cd, art_type, cap in queries:
        if len(results) >= max_items:
            break
        url: str | None = "https://data.rijksmuseum.nl/search/collection"
        params: dict[str, str] | None = {
            "creationDate": cd,
            "imageAvailable": "true",
            "type": art_type,
        }
        got_for_q = 0
        while url and got_for_q < cap and len(results) < max_items:
            try:
                resp = await fetch_with_retry(
                    client,
                    "GET",
                    url,
                    params=params,
                    headers={"Accept": "application/ld+json"},
                    timeout=30.0,
                    retries=3,
                )
                payload = resp.json()
            except Exception as exc:
                print(f"[rijks] search error {cd} {art_type}: {exc}", flush=True)
                break
            params = None
            items = payload.get("orderedItems") or []
            if not items:
                break
            for it in items:
                uri = ""
                if isinstance(it, dict):
                    uri = it.get("id") or ""
                if uri and uri not in seen:
                    seen.add(uri)
                    results.append((uri, art_type))
                    got_for_q += 1
                    if got_for_q >= cap or len(results) >= max_items:
                        break
            nxt = payload.get("next")
            if isinstance(nxt, dict) and nxt.get("id"):
                url = str(nxt["id"])
            else:
                url = None
            await asyncio.sleep(0.1)
        print(f"[rijks] discovered {cd} {art_type}: +{got_for_q} (total={len(results)})", flush=True)
    return results[:max_items]


async def fetch_rijks_candidate(
    client: httpx.AsyncClient,
    obj_uri: str,
    art_type: str,
    match_pairs: list[tuple[str, str]],
    max_edge: int,
) -> Candidate | None:
    oid = obj_uri.rstrip("/").split("/")[-1]
    hdrs = {"Accept": "application/ld+json"}
    resp = await fetch_with_retry(client, "GET", obj_uri, headers=hdrs, timeout=25.0, retries=3)
    obj = resp.json()

    shows = _as_list(obj.get("shows"))
    if not shows or not isinstance(shows[0], dict) or not shows[0].get("id"):
        return None
    vis_resp = await fetch_with_retry(client, "GET", str(shows[0]["id"]), headers=hdrs, timeout=25.0, retries=3)
    vis = vis_resp.json()

    # Check CC0 / public domain rights if present
    is_open = False
    for subj in _as_list(vis.get("subject_of")):
        if not isinstance(subj, dict):
            continue
        for right in _as_list(subj.get("subject_to")):
            if not isinstance(right, dict):
                continue
            for cl in _as_list(right.get("classified_as")):
                if isinstance(cl, dict):
                    rid = str(cl.get("id") or "").lower()
                    if "publicdomain" in rid or "creativecommons.org/publicdomain/zero" in rid:
                        is_open = True
    # 1400-1600 Rijksmuseum works with downloadable image are CC0/PD; require open or downloadable
    dig_list = _as_list(vis.get("digitally_shown_by"))
    if not dig_list or not isinstance(dig_list[0], dict) or not dig_list[0].get("id"):
        return None
    dig_resp = await fetch_with_retry(client, "GET", str(dig_list[0]["id"]), headers=hdrs, timeout=25.0, retries=3)
    dig = dig_resp.json()

    access_pts = _as_list(dig.get("access_point"))
    raw_img_url = ""
    for ap in access_pts:
        if isinstance(ap, dict) and ap.get("id"):
            raw_img_url = str(ap["id"])
            break
    if not raw_img_url:
        return None
    if not is_open:
        # Check if marked downloadable
        downloadable = False
        for ref in _as_list(dig.get("referred_to_by")):
            if isinstance(ref, dict) and str(ref.get("content") or "").lower() == "downloadbaar":
                downloadable = True
        if not downloadable:
            return None

    image_url = raw_img_url.replace("/full/max/", f"/full/!{max_edge},{max_edge}/")
    fallback_url = raw_img_url.replace("/full/max/", "/full/1000,/")

    # Title & object number
    title_en = ""
    title_any = ""
    obj_num = ""
    for ident in _as_list(obj.get("identified_by")):
        if not isinstance(ident, dict):
            continue
        itype = ident.get("type")
        content = str(ident.get("content") or "").strip()
        if not content:
            continue
        if itype == "Identifier" and not obj_num:
            obj_num = content
        elif itype == "Name":
            if not title_any:
                title_any = content
            langs = _as_list(ident.get("language"))
            for lg in langs:
                if isinstance(lg, dict) and str(lg.get("id") or "").endswith("300388277"):
                    if not title_en:
                        title_en = content
    title = title_en or title_any or f"Untitled ({oid})"

    # Dates
    produced_by = obj.get("produced_by")
    begin_y: int | None = None
    end_y: int | None = None
    date_display = ""
    if isinstance(produced_by, dict):
        ts = produced_by.get("timespan")
        if isinstance(ts, dict):
            begin_y = parse_year(ts.get("begin_of_the_begin"))
            end_y = parse_year(ts.get("end_of_the_end"))
            for ti in _as_list(ts.get("identified_by")):
                if isinstance(ti, dict) and ti.get("content"):
                    date_display = str(ti["content"]).strip()
                    break
    if begin_y is not None and (begin_y < YEAR_START or begin_y > YEAR_END):
        return None
    if end_y is not None and end_y > 1615:
        return None
    if not date_display and begin_y is not None:
        date_display = str(begin_y)

    artist_raw = _extract_rijks_artist(produced_by) or "Unknown"
    classification = art_type.capitalize()
    slug = resolve_artist_slug(artist_raw, art_type, classification, match_pairs)
    source_url = obj_uri
    if obj_num:
        source_url = f"https://www.rijksmuseum.nl/en/collection/{obj_num}"

    return Candidate(
        key=f"rijks:{oid}",
        source="rijks",
        source_id=oid,
        title=title,
        artist_raw=artist_raw,
        artist_slug=slug,
        date_display=date_display or "1400-1600",
        begin_year=begin_y,
        end_year=end_y,
        medium=classification,
        classification=classification,
        repository="Rijksmuseum, Amsterdam",
        credit_line="",
        description="",
        license_name="CC0 1.0 (Public Domain)",
        source_url=source_url,
        image_url=image_url,
        fallback_image_url=fallback_url,
    )


async def fetch_cma_candidates(
    client: httpx.AsyncClient,
    match_pairs: list[tuple[str, str]],
    existing_keys: set[str],
    limit: int,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    art_types = ("Painting", "Drawing", "Manuscript", "Print")
    page_size = 100

    for art_type in art_types:
        if len(candidates) >= limit:
            break
        skip = 0
        while len(candidates) < limit:
            params = {
                "cc0": "",
                "created_after": str(YEAR_START),
                "created_before": str(YEAR_END),
                "has_image": "1",
                "type": art_type,
                "limit": str(page_size),
                "skip": str(skip),
            }
            try:
                resp = await fetch_with_retry(
                    client,
                    "GET",
                    "https://openaccess-api.clevelandart.org/api/artworks/",
                    params=params,
                    timeout=30.0,
                    retries=3,
                )
                payload = resp.json()
            except Exception as exc:
                print(f"[cma] search error type={art_type} skip={skip}: {exc}", flush=True)
                break

            rows = payload.get("data") or []
            if not rows:
                break

            for row in rows:
                if row.get("share_license_status") != "CC0":
                    continue
                oid = row.get("id")
                if not oid:
                    continue
                key = f"cma:{oid}"
                if key in existing_keys:
                    continue

                begin_y = parse_year(row.get("creation_date_earliest"))
                end_y = parse_year(row.get("creation_date_latest"))
                if begin_y is None or begin_y < YEAR_START or begin_y > YEAR_END:
                    continue
                if end_y is not None and end_y > 1615:
                    continue

                images = row.get("images") or {}
                web_info = images.get("web") or {}
                print_info = images.get("print") or {}
                img_url = web_info.get("url") or print_info.get("url") or ""
                if not img_url:
                    continue
                fallback_url = print_info.get("url") or ""

                creators = row.get("creators") or []
                artist_raw = ""
                if creators and isinstance(creators, list):
                    first_creator = creators[0]
                    if isinstance(first_creator, dict):
                        artist_raw = first_creator.get("description") or ""
                if not artist_raw:
                    culture = row.get("culture") or []
                    if isinstance(culture, list) and culture:
                        artist_raw = str(culture[0])
                    elif isinstance(culture, str):
                        artist_raw = culture
                if not artist_raw:
                    artist_raw = "Unknown"

                medium = row.get("technique") or ""
                classification = row.get("type") or art_type
                slug = resolve_artist_slug(artist_raw, medium, classification, match_pairs)
                desc = strip_html(row.get("description") or "")
                acc = row.get("accession_number") or str(oid)
                source_url = row.get("url") or f"https://www.clevelandart.org/art/{acc}"

                candidates.append(
                    Candidate(
                        key=key,
                        source="cma",
                        source_id=str(oid),
                        title=row.get("title") or f"Untitled ({oid})",
                        artist_raw=artist_raw,
                        artist_slug=slug,
                        date_display=row.get("creation_date") or str(begin_y),
                        begin_year=begin_y,
                        end_year=end_y,
                        medium=medium,
                        classification=classification,
                        repository="The Cleveland Museum of Art",
                        credit_line=row.get("creditline") or "",
                        description=desc,
                        license_name="CC0 1.0 (Public Domain)",
                        source_url=source_url,
                        image_url=img_url,
                        fallback_image_url=fallback_url,
                    )
                )
                if len(candidates) >= limit:
                    break

            print(
                f"[cma] type={art_type} skip={skip} rows={len(rows)} candidates={len(candidates)}",
                flush=True,
            )
            if len(rows) < page_size:
                break
            skip += page_size
            await asyncio.sleep(0.25)

    return candidates


async def fetch_aic_candidates(
    client: httpx.AsyncClient,
    match_pairs: list[tuple[str, str]],
    existing_keys: set[str],
    limit: int,
) -> list[Candidate]:
    headers = {"AIC-User-Agent": USER_AGENT}
    candidates: list[Candidate] = []
    seen_keys: set[str] = set()
    windows = [
        (1400, 1460),
        (1461, 1485),
        (1486, 1500),
        (1501, 1515),
        (1516, 1530),
        (1531, 1545),
        (1546, 1560),
        (1561, 1575),
        (1576, 1590),
        (1591, 1600),
    ]
    fields = [
        "id",
        "title",
        "artist_title",
        "artist_display",
        "date_display",
        "date_start",
        "date_end",
        "medium_display",
        "artwork_type_title",
        "classification_title",
        "credit_line",
        "description",
        "short_description",
        "image_id",
        "is_public_domain",
    ]
    for y0, y1 in windows:
        if len(candidates) >= limit:
            break
        for page in range(1, 11):
            if len(candidates) >= limit:
                break
            body = {
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"is_public_domain": True}},
                            {"exists": {"field": "image_id"}},
                            {"range": {"date_start": {"gte": y0, "lte": y1}}},
                            {
                                "terms": {
                                    "artwork_type_title.keyword": [
                                        "Painting",
                                        "Drawing and Watercolor",
                                        "Print",
                                    ]
                                }
                            },
                        ]
                    }
                },
                "fields": fields,
                "limit": 100,
                "page": page,
            }
            try:
                resp = await fetch_with_retry(
                    client,
                    "POST",
                    "https://api.artic.edu/api/v1/artworks/search",
                    headers=headers,
                    json_body=body,
                    timeout=30.0,
                )
                payload = resp.json()
            except Exception as exc:
                print(f"[aic] search error {y0}-{y1} page={page}: {exc}", flush=True)
                break

            rows = payload.get("data") or []
            if not rows:
                break
            iiif_base = (payload.get("config") or {}).get("iiif_url") or "https://www.artic.edu/iiif/2"
            for row in rows:
                oid = row.get("id")
                image_id = row.get("image_id")
                if not oid or not image_id:
                    continue
                key = f"aic:{oid}"
                if key in existing_keys or key in seen_keys:
                    continue
                seen_keys.add(key)
                artwork_type = (row.get("artwork_type_title") or "").lower()
                cls_title = (row.get("classification_title") or "").lower()
                combo = f"{artwork_type} {cls_title}"
                if not any(t in combo for t in ("painting", "drawing", "print", "watercolor")):
                    continue

                artist_raw = row.get("artist_title") or row.get("artist_display") or "Unknown"
                medium = row.get("medium_display") or ""
                classification = row.get("artwork_type_title") or row.get("classification_title") or ""
                slug = resolve_artist_slug(artist_raw, medium, classification, match_pairs)
                desc = strip_html(row.get("short_description") or row.get("description") or "")

                candidates.append(
                    Candidate(
                        key=key,
                        source="aic",
                        source_id=str(oid),
                        title=row.get("title") or f"Untitled ({oid})",
                        artist_raw=artist_raw,
                        artist_slug=slug,
                        date_display=row.get("date_display") or str(y0),
                        begin_year=parse_year(row.get("date_start")),
                        end_year=parse_year(row.get("date_end")),
                        medium=medium,
                        classification=classification,
                        repository="Art Institute of Chicago",
                        credit_line=row.get("credit_line") or "",
                        description=desc,
                        license_name="CC0 1.0 (Public Domain)",
                        source_url=f"https://www.artic.edu/artworks/{oid}",
                        image_url=f"{iiif_base}/{image_id}/full/843,/0/default.jpg",
                        fallback_image_url=f"{iiif_base}/{image_id}/full/!1200,1200/0/default.jpg",
                    )
                )
                if len(candidates) >= limit:
                    break
            print(f"[aic] {y0}-{y1} page={page} rows={len(rows)} candidates={len(candidates)}", flush=True)
            if len(rows) < 100:
                break
            await asyncio.sleep(1.05)
    return candidates


async def download_candidate(
    client: httpx.AsyncClient,
    cand: Candidate,
    max_edge: int,
) -> ManifestEntry | None:
    safe_id = NON_ASCII_SLUG_RE.sub("_", cand.source_id).strip("_")
    filename = f"{cand.source}_{safe_id}.jpg"
    out_path = RAW_DIR / cand.artist_slug / filename
    rel_path = f"data/raw/{cand.artist_slug}/{filename}"

    headers = {"User-Agent": USER_AGENT}
    if cand.source == "aic":
        headers["AIC-User-Agent"] = USER_AGENT

    urls_to_try = [cand.image_url]
    if cand.fallback_image_url and cand.fallback_image_url != cand.image_url:
        urls_to_try.append(cand.fallback_image_url)

    last_err: Exception | None = None
    for url in urls_to_try:
        try:
            resp = await fetch_with_retry(
                client,
                "GET",
                url,
                headers=headers,
                timeout=35.0,
                retries=2,
            )
            w, h, mean_luma, std_luma = compute_stats_and_save(resp.content, out_path, max_edge)
            return ManifestEntry(
                key=cand.key,
                source=cand.source,
                source_id=cand.source_id,
                artist_slug=cand.artist_slug,
                artist_raw=cand.artist_raw,
                filename=filename,
                rel_path=rel_path,
                title=cand.title,
                date_display=cand.date_display,
                begin_year=cand.begin_year,
                end_year=cand.end_year,
                medium=cand.medium,
                classification=cand.classification,
                repository=cand.repository,
                credit_line=cand.credit_line,
                description=cand.description,
                license_name=cand.license_name,
                source_url=cand.source_url,
                width=w,
                height=h,
                mean_luma=mean_luma,
                std_luma=std_luma,
            )
        except Exception as exc:
            last_err = exc
    if last_err is not None:
        return None
    return None


def rebuild_explain_files(
    manifest: dict[str, ManifestEntry],
    artists_by_slug: dict[str, dict[str, Any]],
) -> int:
    grouped: dict[str, list[ManifestEntry]] = defaultdict(list)
    for entry in manifest.values():
        grouped[entry.artist_slug].append(entry)

    written = 0
    for slug, entries in sorted(grouped.items()):
        folder = RAW_DIR / slug
        folder.mkdir(parents=True, exist_ok=True)
        entries.sort(key=lambda e: (e.begin_year or 9999, e.title, e.filename))

        info = artists_by_slug.get(slug)
        if info:
            heading = f"# {info['name_ko']} ({info['name_en']})"
            meta_lines = [
                f"- **생몰년/시대:** {info['years']}",
                f"- **분류:** {info['region_group']}",
                f"- **명도 성향:** `{info['luma_bias']}`",
                f"- **수집 작품 수:** {len(entries)}점",
                "",
                info["bio_ko"],
            ]
        else:
            display_artist = entries[0].artist_raw
            heading = f"# {display_artist}"
            meta_lines = [
                f"- **폴더 ID:** `{slug}`",
                f"- **수집 작품 수:** {len(entries)}점",
                "",
                "1400–1600년 르네상스 시기 퍼블릭 도메인 수집 작품입니다.",
            ]

        lines: list[str] = [heading, "", *meta_lines, "", "## 수집 작품 목록", ""]
        lines.append("| 파일 | 작품명 | 연도 | 기법/재료 | 명도 | 소장처 | 출처 |")
        lines.append("|---|---|---|---|---:|---|---|")
        for e in entries:
            title_safe = e.title.replace("|", "\\|")
            medium_safe = e.medium.replace("|", "\\|")[:80]
            date_safe = e.date_display.replace("|", "\\|")
            repo_safe = e.repository.replace("|", "\\|")
            lines.append(
                f"| `{e.filename}` | {title_safe} | {date_safe} | {medium_safe} | {e.mean_luma:.1f} | {repo_safe} | [링크]({e.source_url}) |"
            )

        detailed = [e for e in entries if e.description]
        if detailed:
            lines.extend(["", "## 작품 해설 / 메타데이터 노트", ""])
            for e in detailed:
                desc_safe = WS_RE.sub(" ", e.description).strip()
                lines.append(f"### {e.title} (`{e.filename}`)")
                lines.append(f"- **연도:** {e.date_display} | **기법:** {e.medium} | **라이선스:** {e.license_name}")
                lines.append(f"- **설명:** {desc_safe}")
                if e.credit_line:
                    lines.append(f"- **크레딧:** {e.credit_line}")
                lines.append("")

        (folder / "explain.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
        written += 1

    return written


def print_summary(manifest: dict[str, ManifestEntry]) -> None:
    total = len(manifest)
    by_source: dict[str, int] = defaultdict(int)
    by_bucket: dict[str, int] = defaultdict(int)
    artists: set[str] = set()
    for e in manifest.values():
        by_source[e.source] += 1
        by_bucket[luma_bucket(e.mean_luma)] += 1
        artists.add(e.artist_slug)
    print(
        f"[summary] total={total} artists={len(artists)} "
        f"sources={dict(by_source)} luma={dict(by_bucket)}",
        flush=True,
    )


async def run_collector(args: argparse.Namespace) -> None:
    artists_by_slug, match_pairs = load_artists()
    out_manifest_path = MANIFEST_PATH
    if args.manifest_path:
        out_manifest_path = Path(args.manifest_path)
    manifest = load_manifest(MANIFEST_PATH)
    if out_manifest_path != MANIFEST_PATH and out_manifest_path.exists():
        manifest.update(load_manifest(out_manifest_path))
    print(f"[start] existing manifest entries: {len(manifest)} (writing to {out_manifest_path.name})", flush=True)

    if args.rebuild_explain:
        count = rebuild_explain_files(manifest, artists_by_slug)
        print(f"[explain] rebuilt {count} explain.md files", flush=True)
        print_summary(manifest)
        return

    needed = max(0, args.target - len(manifest))
    if needed == 0:
        print("[start] target already reached; rebuilding explain.md only", flush=True)
        count = rebuild_explain_files(manifest, artists_by_slug)
        print(f"[explain] rebuilt {count} explain.md files", flush=True)
        print_summary(manifest)
        return

    sources = [s.strip().lower() for s in args.sources.split(",") if s.strip()]
    max_conns = max(48, args.concurrency * 4)
    limits = httpx.Limits(max_connections=max_conns, max_keepalive_connections=max_conns // 2)
    headers = {"User-Agent": USER_AGENT}

    async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
        downloaded = 0
        failed = 0
        existing_keys = set(manifest.keys())

        def record_entry(entry: ManifestEntry) -> None:
            nonlocal downloaded
            if entry.key in existing_keys:
                return
            manifest[entry.key] = entry
            existing_keys.add(entry.key)
            append_manifest(entry, out_manifest_path)
            downloaded += 1
            if downloaded % 25 == 0 or len(manifest) >= args.target:
                print(
                    f"[progress] saved={len(manifest)}/{args.target} "
                    f"(session +{downloaded}, failed={failed}) last={entry.artist_slug}/{entry.filename}",
                    flush=True,
                )

        async def process_batch(candidates: list[Candidate], source_concurrency: int) -> None:
            nonlocal failed
            if not candidates or len(manifest) >= args.target:
                return
            sem = asyncio.Semaphore(source_concurrency)
            stop_event = asyncio.Event()

            async def worker(cand: Candidate) -> None:
                nonlocal failed
                if stop_event.is_set() or cand.key in existing_keys:
                    return
                async with sem:
                    if stop_event.is_set() or len(manifest) >= args.target:
                        stop_event.set()
                        return
                    entry = await download_candidate(client, cand, args.max_edge)
                    if entry is None:
                        failed += 1
                        return
                    record_entry(entry)
                    if len(manifest) >= args.target:
                        stop_event.set()

            tasks = [asyncio.create_task(worker(c)) for c in candidates]
            await asyncio.gather(*tasks)

        async def run_nga() -> None:
            if len(manifest) >= args.target:
                return
            await ensure_nga_csvs(client)
            nga_budget = min(args.target - len(manifest) + 200, args.nga_limit)
            nga_cands = load_nga_candidates(match_pairs, existing_keys, args.max_edge, nga_budget)
            await process_batch(nga_cands, max(2, min(8, args.concurrency)))

        async def run_cma() -> None:
            if len(manifest) >= args.target:
                return
            remaining = args.target - len(manifest)
            cma_budget = min(args.cma_limit, remaining + 200)
            cma_cands = await fetch_cma_candidates(client, match_pairs, existing_keys, cma_budget)
            print(f"[cma] usable CC0 candidates: {len(cma_cands)}", flush=True)
            await process_batch(cma_cands, max(4, min(12, args.concurrency)))

        async def run_rijks() -> None:
            nonlocal failed
            if len(manifest) >= args.target:
                return
            remaining = args.target - len(manifest)
            rijks_cap = min(args.rijks_limit, remaining + 400)
            rijks_items = await discover_rijks_urls(client, rijks_cap)
            rijks_items = [
                (uri, atype)
                for uri, atype in rijks_items
                if f"rijks:{uri.rstrip('/').split('/')[-1]}" not in existing_keys
            ]
            print(f"[rijks] streaming metadata + downloads for {len(rijks_items)} items ...", flush=True)
            rijks_conc = max(4, min(10, args.concurrency))
            sem_meta = asyncio.Semaphore(rijks_conc)
            sem_img = asyncio.Semaphore(rijks_conc)
            stop_rijks = asyncio.Event()
            meta_errors = 0

            async def rijks_worker(uri: str, atype: str) -> None:
                nonlocal failed, meta_errors
                if stop_rijks.is_set() or len(manifest) >= args.target:
                    stop_rijks.set()
                    return
                cand: Candidate | None = None
                async with sem_meta:
                    if stop_rijks.is_set() or len(manifest) >= args.target:
                        stop_rijks.set()
                        return
                    try:
                        cand = await fetch_rijks_candidate(client, uri, atype, match_pairs, args.max_edge)
                    except Exception:
                        meta_errors += 1
                        if meta_errors % 50 == 0:
                            print(f"[rijks] meta_errors={meta_errors}", flush=True)
                if cand is None:
                    return
                async with sem_img:
                    if stop_rijks.is_set() or len(manifest) >= args.target:
                        stop_rijks.set()
                        return
                    entry = await download_candidate(client, cand, args.max_edge)
                    if entry is None:
                        failed += 1
                        return
                    record_entry(entry)
                    if len(manifest) >= args.target:
                        stop_rijks.set()

            chunk_size = 200
            for i in range(0, len(rijks_items), chunk_size):
                if stop_rijks.is_set() or len(manifest) >= args.target:
                    break
                chunk = rijks_items[i : i + chunk_size]
                await asyncio.gather(*(rijks_worker(u, t) for u, t in chunk))
            print(f"[rijks] finished: meta_errors={meta_errors}", flush=True)

        async def run_met() -> None:
            nonlocal failed
            if len(manifest) >= args.target:
                return
            remaining = args.target - len(manifest)
            met_id_cap = min(args.met_limit, remaining * 2 + 500)
            met_ids = await discover_met_ids(client, (11, 9), met_id_cap)
            met_ids = [oid for oid in met_ids if f"met:{oid}" not in existing_keys]
            print(f"[met] streaming metadata + downloads for {len(met_ids)} IDs ...", flush=True)
            # Met uses Imperva WAF; keep metadata concurrency low & paced to avoid 403 blocks.
            sem_meta = asyncio.Semaphore(2)
            sem_img = asyncio.Semaphore(max(4, min(8, args.concurrency)))
            stop_met = asyncio.Event()
            meta_errors = 0
            meta_skipped = 0

            async def met_stream_worker(oid: int) -> None:
                nonlocal failed, meta_errors, meta_skipped
                if stop_met.is_set() or len(manifest) >= args.target:
                    stop_met.set()
                    return
                cand: Candidate | None = None
                async with sem_meta:
                    if stop_met.is_set() or len(manifest) >= args.target:
                        stop_met.set()
                        return
                    try:
                        cand = await fetch_met_candidate(client, oid, match_pairs)
                    except Exception:
                        meta_errors += 1
                        if meta_errors % 25 == 0:
                            print(f"[met] meta_errors={meta_errors} meta_skipped={meta_skipped}", flush=True)
                    await asyncio.sleep(0.35)
                if cand is None:
                    meta_skipped += 1
                    return
                async with sem_img:
                    if stop_met.is_set() or len(manifest) >= args.target:
                        stop_met.set()
                        return
                    entry = await download_candidate(client, cand, args.max_edge)
                    if entry is None:
                        failed += 1
                        return
                    record_entry(entry)
                    if len(manifest) >= args.target:
                        stop_met.set()

            chunk_size = 100
            for i in range(0, len(met_ids), chunk_size):
                if stop_met.is_set() or len(manifest) >= args.target:
                    break
                chunk = met_ids[i : i + chunk_size]
                await asyncio.gather(*(met_stream_worker(oid) for oid in chunk))
            print(
                f"[met] finished: meta_errors={meta_errors} meta_skipped={meta_skipped}",
                flush=True,
            )

        async def run_aic() -> None:
            if len(manifest) >= args.target:
                return
            remaining = args.target - len(manifest)
            aic_budget = min(args.aic_limit, remaining + 200)
            aic_cands = await fetch_aic_candidates(client, match_pairs, existing_keys, aic_budget)
            print(f"[aic] usable CC0 candidates: {len(aic_cands)}", flush=True)
            await process_batch(aic_cands, max(4, min(6, args.concurrency)))

        source_runners = {
            "nga": run_nga,
            "cma": run_cma,
            "rijks": run_rijks,
            "met": run_met,
            "aic": run_aic,
        }
        coros = [source_runners[s]() for s in sources if s in source_runners]
        if coros:
            print(f"[start] running {len(coros)} source(s) concurrently: {sources}", flush=True)
            await asyncio.gather(*coros)

    if out_manifest_path == MANIFEST_PATH:
        explain_count = rebuild_explain_files(manifest, artists_by_slug)
        print(f"[explain] wrote {explain_count} explain.md files under data/raw/", flush=True)
    print_summary(manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect 1400-1600 Renaissance CC0 artworks")
    parser.add_argument("--target", type=int, default=100, help="Total target images in manifest")
    parser.add_argument("--sources", type=str, default="nga,cma,rijks,aic,met", help="Comma-separated sources: nga,cma,rijks,aic,met")
    parser.add_argument("--max-edge", type=int, default=1400, help="Max image edge length in pixels")
    parser.add_argument("--concurrency", type=int, default=12, help="Max concurrent image downloads per source")
    parser.add_argument("--nga-limit", type=int, default=7000, help="Max candidates pulled from NGA")
    parser.add_argument("--cma-limit", type=int, default=4000, help="Max candidates pulled from CMA")
    parser.add_argument("--rijks-limit", type=int, default=5500, help="Max items pulled from Rijksmuseum")
    parser.add_argument("--met-limit", type=int, default=10500, help="Max IDs scanned from Met")
    parser.add_argument("--aic-limit", type=int, default=5000, help="Max candidates pulled from AIC")
    parser.add_argument("--manifest-path", type=str, default="", help="Optional separate manifest output path for parallel processes")
    parser.add_argument("--rebuild-explain", action="store_true", help="Only rebuild explain.md from manifest")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run_collector(args))


if __name__ == "__main__":
    main()
