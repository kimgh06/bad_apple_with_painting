# Museum & Open Access API Reference (1400–1600 Renaissance Collector)

Verified via web search (December 2026). Items that could not be live-tested against an HTTP response (e.g., exact nested JSON-LD paths in Rijksmuseum's Linked Art resolver) are explicitly marked **`[verify on live sample]`**.

---

## Quick Comparison & `httpx` Concurrency Summary

| Source | Auth / Key | CC0 / PD Filter | Pagination / Bulk Strategy | Image Resize Target (~1000–1600px) | Recommended `httpx` Concurrency |
|---|---|---|---|---|---|
| **1. The Met** | None | `isPublicDomain=true` | `/v1.1/search` (`limit<=500`, cap 10k) or `/v1/objects?departmentIds=9\|11` or `MetObjects.csv` (Git LFS) | `primaryImageSmall` (`web-large`, ~800–2000px) or `primaryImage` (full) | `8–15` (official ceiling 80 req/s; keep well under) |
| **2. AIC** | None (`AIC-User-Agent` header) | `query[term][is_public_domain]=true` | `POST /artworks/search` (max 1,000 per query -> slice by year/type) **or** nightly `api-data` dump | `https://www.artic.edu/iiif/2/{image_id}/full/!1600,1600/0/default.jpg` (or `843,`) | `1–2` (60 req/min per IP; AIC requests single-threaded self-throttling) |
| **3. Rijksmuseum** | None (`data.rijksmuseum.nl`) | Mostly CC0 (check rights in Linked Art `[verify]`) | `GET /search/collection` + `next.id` (`pageToken`, 100/page) or OAI-PMH / bulk dump | `https://iiif.micr.io/{id}/full/!1600,1600/0/default.jpg` (or `1600,`) | `5–10` (no published key quota; polite exponential backoff) |
| **4. NGA (US)** | None | `openaccess == 1` in `published_images.csv` | Download GitHub CSVs once, join locally in Python/SQLite | `{iiifurl}/full/!1600,1600/0/default.jpg` (from `published_images.csv`) | `5–10` (polite concurrency against `api.nga.gov/iiif`) |
| **5. Wikimedia Commons** | None (strict `User-Agent` required) | `LicenseShortName` in `extmetadata` (`Public domain`, `CC0`, `PD-*`) | Category/PetScan/Wikidata SPARQL -> batch `titles=` (50/req) on `w/api.php` | `iiurlwidth=1400` -> `thumburl` (never hammer `Special:FilePath` unthrottled) | `2–3` (`~200 req/min` unauth limit; honor `Retry-After`) |

---

## 1. The Metropolitan Museum of Art (`collectionapi.metmuseum.org`)

- **Base URL & Endpoints:**
  - Search (current): `GET https://collectionapi.metmuseum.org/public/collection/v1.1/search`
    *(Note: `/public/collection/v1/search` was retired on **October 1, 2026** and returns HTTP 410.)*
  - Object IDs list: `GET https://collectionapi.metmuseum.org/public/collection/v1/objects` (supports `?departmentIds=9|11`)
  - Object detail: `GET https://collectionapi.metmuseum.org/public/collection/v1/objects/{objectID}`
  - Departments list: `GET https://collectionapi.metmuseum.org/public/collection/v1/departments` (verified IDs: `9` = Drawings and Prints, `11` = European Paintings; also check `12` European Sculpture & Decorative Arts / `17` Medieval if needed).
  - Bulk CSV alternative: `https://github.com/metmuseum/openaccess` (`MetObjects.csv`, requires **Git LFS**).
- **Authentication:** None required.
- **Public Domain / CC0 Filter:** `isPublicDomain=true` on `/v1.1/search`, plus double-check `obj["isPublicDomain"] is True` and `bool(obj["primaryImage"])` on `/v1/objects/{id}`.
- **Date Range (`1400–1600`):**
  - Search params: `dateBegin=1400&dateEnd=1600&hasImages=true&isPublicDomain=true&departmentId=11&q=*` (run separately for `departmentId=9` and `11`).
  - Verify `objectBeginDate` / `objectEndDate` in the `/v1/objects/{id}` JSON (e.g., reject items spanning huge ranges like `1200–1900` if undesired).
- **Pagination / Bulk Listing:**
  - `/v1.1/search` uses `offset` (0-based) and `limit` (default `100`, max `500`), **hard-capped at 10,000 results per query**.
  - To avoid missing records if a department exceeds 10k, either slice `dateBegin`/`dateEnd` into decade/20-year windows or pull `MetObjects.csv` via Git LFS / `/v1/objects?departmentIds=9|11` and filter locally before fetching object JSONs.
- **Image URL Construction:**
  - Met does **not** expose a public IIIF resize endpoint on `images.metmuseum.org`.
  - Use `primaryImageSmall` (`/web-large/`, typically ~800–2000px long edge depending on digitization vintage) as the primary target to keep disk usage reasonable, or `primaryImage` (`/original/`) and downscale locally with Pillow if `primaryImageSmall` is too small.
- **Metadata Fields for `explain.md`:**
  - Title: `title`
  - Artist: `artistDisplayName` (fallback `culture` / `artistAlphaSort`)
  - Date: `objectDate` (plus `objectBeginDate`, `objectEndDate`)
  - Medium: `medium` (and `classification`)
  - Credit / Repository: `creditLine`, `repository` (typically `"Metropolitan Museum of Art, New York, NY"`)
  - Description: No dedicated narrative `description` field in standard `/v1/objects/{id}` output — synthesize from `classification`, `department`, `dimensions`, `artistDisplayBio` `[verify if additional fields present]`
  - License: `"CC0 1.0 (Public Domain)"` when `isPublicDomain == true`
  - Source URL: `objectURL`
- **Rate Limits & Concurrency:**
  - Official ceiling: **80 requests/second**.
  - Recommended `httpx` policy: `Semaphore(8–12)` + token bucket `<= 25–40 req/s`; retry `429`/`5xx` with exponential backoff + jitter.
- **Python Collector Gotchas:**
  1. `q=` is required on `/v1.1/search` (use `q=*`).
  2. `/v1/search` returns **410 Gone** as of Oct 1, 2026 — must use `/v1.1/search`.
  3. `/v1/search` uses `departmentId` (singular), whereas `/v1/objects` uses `departmentIds` (plural, pipe-delimited `9|11`).
  4. `MetObjects.csv` in `metmuseum/openaccess` is tracked via **Git LFS** (plain `git clone` downloads a tiny pointer file).
  5. `primaryImage` can be `""` even when `hasImages=true` was passed if `isPublicDomain` wasn't checked.

---

## 2. Art Institute of Chicago (`api.artic.edu`)

- **Base URL & Endpoints:**
  - Base: `https://api.artic.edu/api/v1`
  - Search: `POST https://api.artic.edu/api/v1/artworks/search` (Elasticsearch DSL)
  - List / Detail: `GET https://api.artic.edu/api/v1/artworks/{id}`
  - Nightly Bulk Dump (recommended for >1,000 items): Hugging Face `https://huggingface.co/datasets/art-institute-of-chicago/api-data`, GitHub `art-institute-of-chicago/api-data`, or S3 `artic-api-data.tar.bz2`.
- **Authentication:** None required. **Custom header strongly requested:** `AIC-User-Agent: <app-name> (<contact-email>)`.
- **Public Domain / CC0 Filter:**
  - In `POST /artworks/search` `bool.filter`: `{"term": {"is_public_domain": true}}` (or `query[term][is_public_domain]=true` on `GET`).
  - Also require `{"exists": {"field": "image_id"}}`.
- **Date Range (`1400–1600`):**
  - Elasticsearch range filter on `date_start` / `date_end`:
    ```json
    { "range": { "date_start": { "gte": 1400, "lte": 1600 } } }
    ```
    plus artwork type filter e.g. `{"terms": {"artwork_type_title.keyword": ["Painting", "Drawing and Watercolor", "Print"]}}` `[verify exact keyword subfield vs match on artwork_type_title]`.
- **Pagination / Bulk Listing:**
  - `limit` max is **100** per page; **deep pagination on `/artworks/search` is capped at 1,000 total results** (`page=11` with `limit=100` returns HTTP **403 Forbidden** `"Invalid number of results"`).
  - Strategy: Either download the nightly `api-data` dump once and filter locally, **or** partition `POST /artworks/search` queries by 10–25 year slices + `artwork_type_title` so every slice has `< 1,000` hits. Use `fields=...` to fetch all metadata in the search response without extra `/artworks/{id}` calls.
- **Image URL Construction:**
  - IIIF Image API 2.0 base from response `config.iiif_url` (standard: `https://www.artic.edu/iiif/2`).
  - Target ~1000–1600px long edge:
    `https://www.artic.edu/iiif/2/{image_id}/full/!1600,1600/0/default.jpg`
    *(Note: AIC caches `200`, `400`, `600`, `843` widths heavily; `!1600,1600` or `1200,` works on public-domain items `[verify cache/latency vs 843,]`.)*
- **Metadata Fields for `explain.md`:**
  - Request via `fields=id,title,artist_title,artist_display,date_display,date_start,date_end,medium_display,artwork_type_title,classification_title,credit_line,description,short_description,provenance_text,image_id,is_public_domain`
  - Title: `title`
  - Artist: `artist_title` (or `artist_display` with lifespan/nationality)
  - Date: `date_display` (`date_start`–`date_end`)
  - Medium: `medium_display`
  - Credit / Repository: `credit_line`, `"Art Institute of Chicago"`
  - Description: `description` or `short_description` (contains HTML tags -> strip to Markdown)
  - License: `"CC0 1.0 (Public Domain)"` (`is_public_domain == true`)
  - Source URL: `https://www.artic.edu/artworks/{id}`
- **Rate Limits & Concurrency:**
  - **60 requests/minute per IP** for anonymous API calls; AIC explicitly asks scripts to be **single-threaded / self-throttled**.
  - Recommended `httpx` policy: `Semaphore(1)` + `1.0–1.2s` delay for `api.artic.edu` JSON calls (or skip API pagination entirely via the bulk dump!); `Semaphore(2–3)` for `www.artic.edu/iiif/2` image downloads with `429`/`403` backoff.
- **Python Collector Gotchas:**
  1. **1,000-result cap** on `/artworks/search` triggers `403` if `page * limit > 1000`.
  2. `GET /api/v1/artworks` ignores/errors on Elasticsearch `query[...]` DSL; DSL belongs on `/api/v1/artworks/search`.
  3. `description` contains HTML `<p>` tags; `image_id` can be `null` even when `is_public_domain` is `true`.
  4. `User-Agent` / `AIC-User-Agent` missing or generic leads to blocks/throttling.

---

## 3. Rijksmuseum (`data.rijksmuseum.nl` + `iiif.micr.io`)

- **Important 2026 Migration Notice:** The legacy API (`https://www.rijksmuseum.nl/api`, which required a Rijksstudio API key) was **permanently retired on January 5, 2026**. All collection access now goes through **`data.rijksmuseum.nl`**.
- **Base URL & Endpoints:**
  - Search (Linked Art Search): `GET https://data.rijksmuseum.nl/search/collection`
  - Object Resolver (LOD JSON-LD): `GET https://id.rijksmuseum.nl/{id}` with header `Accept: application/ld+json` (returns Linked Art JSON-LD).
  - Bulk Alternatives: OAI-PMH (`https://data.rijksmuseum.nl/oai`), LDES (Linked Data Event Streams), and full data dumps on `data.rijksmuseum.nl`.
  - IIIF Image & Presentation (Micrio): `https://iiif.micr.io`
- **Authentication:** **No API key required.**
- **Public Domain / CC0 Filter:**
  - Search parameter `imageAvailable=true` filters to digitized works.
  - Most digitized public-domain works are CC0, **but** verify rights per resolved Linked Art record (`subject_to` / `rights` / license URI `[verify exact Linked Art property on live sample]`).
- **Date Range (`1400–1600`):**
  - Search parameter `creationDate` supports `?` (single char) and `*` wildcards:
    - Query `creationDate=14??&imageAvailable=true` and `creationDate=15??&imageAvailable=true` (plus `creationDate=1600`), combined with `type=painting`, `type=drawing`, `type=print` (English and Dutch terms like `schilderij` are supported).
    - Note: Verify on a live call whether repeating `creationDate=14??&creationDate=15??` acts as `OR` or overwrites; safer to run separate queries per century/type and deduplicate object URIs.
- **Pagination / Bulk Listing:**
  - Each page returns up to **100** `orderedItems` (`{"id": "https://id.rijksmuseum.nl/...", "type": "HumanMadeObject"}`).
  - Follow `next.id` (which embeds the `pageToken` query param) until `next` is absent.
- **Image URL Construction:**
  - Search results return only LOD URIs (`id.rijksmuseum.nl/...`), **not** image URLs.
  - Resolve each `id.rijksmuseum.nl/...` JSON-LD -> follow Linked Art graph: `HumanMadeObject` -> `shows` (`VisualItem`) -> `digitally_shown_by` (`DigitalObject`) -> `access_point` (or IIIF service URI on `https://iiif.micr.io/{identifier}`) `[verify exact JSON-LD keys & nesting on 1 live record]`.
  - Request scaled JPEG via IIIF Image API v3:
    `https://iiif.micr.io/{identifier}/full/!1600,1600/0/default.jpg` (or `/full/1600,/0/default.jpg`).
- **Metadata Fields for `explain.md` (`[verify exact Linked Art JSON-LD paths on live sample]`):**
  - Parsed from Linked Art JSON-LD (`https://linked.art/ns/v1/linked-art.json`):
    - Title: `identified_by` (type `Name`, primary title / `pref_label` / `_label`)
    - Artist: `produced_by.carried_out_by` (or `produced_by.part[].carried_out_by`)
    - Date: `produced_by.timespan` (`identified_by` / `begin_of_the_begin`, `end_of_the_end`)
    - Medium: `made_of` / `classified_as` (materials & techniques)
    - Credit / Repository: `"Rijksmuseum, Amsterdam"`, `current_owner` / `referred_to_by` credit statement
    - Description: `referred_to_by` (classified as description)
    - License: CC0 / Public Domain URI in rights/license block
    - Source URL: Persistent URI `id` (`https://id.rijksmuseum.nl/...` or `https://www.rijksmuseum.nl/en/collection/{objectNumber}`)
- **Rate Limits & Concurrency:**
  - No strict published per-key quota on `data.rijksmuseum.nl`.
  - Recommended `httpx` policy: `Semaphore(5–8)` for JSON-LD resolution + `Semaphore(5–8)` for `iiif.micr.io`, with polite backoff on `429`/`503`.
- **Python Collector Gotchas:**
  1. **Two-step metadata fetch:** `/search/collection` only yields object IDs; every item requires resolving `id.rijksmuseum.nl/...` (or harvesting bulk via OAI-PMH / data dump if pulling thousands of prints!).
  2. **Micrio pixel cap:** `iiif.micr.io` enforces max pixel area / dimension caps on single requests (e.g., ~16MP); `!1600,1600` stays safely under the cap.
  3. **Print volume dominance:** Rijksmuseum has tens of thousands of 16th-century prints (`type=print`) — filter/cap prints vs paintings so prints don't flood your 10,000 budget.
  4. **Linked Art JSON-LD shapes:** Properties can be single dicts or lists, and bilingual (Dutch/English) — normalize with helper functions and inspect 2–3 live records first.

---

## 4. National Gallery of Art (US) Open Data (`NationalGalleryOfArt/opendata` + `api.nga.gov/iiif`)

- **Base URL & Endpoints:**
  - Bulk Metadata CSVs (updated daily, no search API needed):
    - `https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects.csv`
    - `https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/published_images.csv`
    - `https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/constituents.csv`
    - `https://raw.githubusercontent.com/NationalGalleryOfArt/opendata/main/data/objects_constituents.csv`
    - Optional text/descriptions: `objects_text_entries.csv` (check `documentation/Data Dictionary.txt` in the repo `[verify if separate CSV needed]`).
  - Image Server (IIIF Image API 2.1): `https://api.nga.gov/iiif/...`
- **Authentication:** None required.
- **Public Domain / CC0 Filter:**
  - In `published_images.csv`: filter `openaccess == 1` (and `maxpixels == 0` for unrestricted open access; `0` = non-open-access fair-use restricted).
  - Also prefer `viewtype == "primary"` to avoid duplicate detail/verso/frame shots of the same artwork.
- **Date Range (`1400–1600`):**
  - Filter `objects.csv` locally:
    - `1400 <= beginyear <= 1600` and `endyear <= 1610` (or `beginyear >= 1400 and endyear <= 1600`, noting `beginyear`/`endyear` may be floats/nullable in CSV).
    - Filter `classification` / `visualbrowserclassification` for paintings, drawings, prints (e.g., `"Painting"`, `"Drawing"`, `"Print"` `[verify exact string casing in CSV]`).
- **Pagination / Bulk Listing:**
  - **Zero pagination needed.** Download the 4 CSVs once (~130k objects total) and join in Python (`duckdb` / `polars` / `pandas` / `csv`):
    - `objects.objectid == published_images.depictstmsobjectid`
    - `objects.objectid == objects_constituents.objectid` -> `constituents.constituentid` (filter `role` e.g. `"artist"`/`"Artist"`, ordered by `displayorder`).
- **Image URL Construction:**
  - `published_images.csv` provides `iiifurl` (base IIIF 2.1 URL, e.g., `https://api.nga.gov/iiif/{uuid}`).
  - Target ~1000–1600px long edge:
    `{iiifurl}/full/!1600,1600/0/default.jpg`
    *(Check `width`/`height` in `published_images.csv`; if native image is smaller than 1600px, compare `max(width, height)` locally and pick `full` when `<= 1600`.)*
- **Metadata Fields for `explain.md`:**
  - Title: `objects.title`
  - Artist: `constituents.displayname` (or `objects.attribution`)
  - Date: `objects.displaydate` (`beginyear`–`endyear`)
  - Medium: `objects.medium`
  - Credit / Repository: `objects.creditline`, `"National Gallery of Art, Washington"`
  - Description: `published_images.assistivetext` (alt-text) or `objects_text_entries.csv` if downloaded
  - License: `"CC0 1.0 (Public Domain)"` (when `openaccess == 1`)
  - Source URL: `https://www.nga.gov/collection/art-object-page.{objectid}.html` `[verify current NGA URL pattern]`
- **Rate Limits & Concurrency:**
  - GitHub raw CSV download: 1 request per file.
  - `api.nga.gov/iiif`: No published hard limit, but bulk IIIF scraping can trigger `429`/throttling.
  - Recommended `httpx` policy: `Semaphore(5–8)` + jittered delay + exponential backoff on `429`/`5xx`.
- **Python Collector Gotchas:**
  1. **Join key mismatch name:** In `published_images.csv`, the foreign key to `objects.objectid` is named **`depictstmsobjectid`**, not `objectid`.
  2. **Multiple images per object:** One `objectid` can have many rows (`viewtype == "alternate"`, details, back of panel). Filter `viewtype == "primary"` (and deduplicate on `objectid`).
  3. **CSV column casing:** Data dictionary docs sometimes camelCase (`beginYear`, `depictstmsobjectid`), while actual CSV headers are lowercase (`beginyear`, `endyear`, `visualbrowserclassification`) — normalize column names `.lower()` on read.
  4. **Nullable numeric fields:** `beginyear`/`endyear` can be empty or float-formatted; parse defensively.

---

## 5. Wikimedia Commons (`commons.wikimedia.org/w/api.php`)

- **Base URL & Endpoints:**
  - Action API: `https://commons.wikimedia.org/w/api.php`
  - Discovery helpers (ideal for finding exact Renaissance masterpieces / frescos / Sistine Chapel / Italian & Northern Renaissance works missing from the 4 museum APIs):
    - **Wikidata SPARQL:** `https://query.wikidata.org/sparql` (query `P31` painting/drawing/print + `P571` inception `1400–1600` + `P18` image filename -> batch-resolve via Commons API)
    - **PetScan:** `https://petscan.wmflabs.org/` (category tree traversal with `depth` + JSON output)
    - **Commons Category Generator:** `action=query&generator=categorymembers&gcmtype=file&prop=imageinfo`
- **Authentication & Mandatory `User-Agent`:**
  - No API key required for public reads.
  - **Strict `User-Agent` policy:** Generic/default user agents (`python-httpx/...`) receive **HTTP 403 or 429**. Must send:
    `User-Agent: RenaissanceMosaicCollector/1.0 (https://github.com/<you>; <your-email>) httpx`
- **Public Domain / CC0 Filter:**
  - Request `prop=imageinfo&iiprop=url|size|mime|extmetadata&iiextmetadatafilter=ImageDescription|Artist|DateTimeOriginal|LicenseShortName|ObjectName|Credit|Categories`.
  - Filter strictly on `extmetadata.LicenseShortName.value`: accept `"Public domain"`, `"CC0"`, `"PD-old"`, `"PD-Art"`, etc. (reject `"CC BY*"`, `"Fair use"`, or missing license).
- **Date Range (`1400–1600`):**
  - **Best strategy:** Do **not** rely on `extmetadata.DateTimeOriginal` alone (it frequently contains upload/photo dates like `2014-05-12` or messy HTML like `circa 1485`). Instead:
    1. Query **Wikidata SPARQL** for artworks (`P31` = painting/drawing/print, `P170` = artist, `P571` inception between `1400` and `1600`, `P18` = Commons file), **or**
    2. Walk artist-specific Commons categories (`Category:Paintings_by_Michelangelo`, etc.) and verify dates via Wikidata / regex on `DateTimeOriginal`.
- **Pagination / Bulk Listing:**
  - On `w/api.php`: pass `gcmlimit=50` (max `50` per call for anonymous `imageinfo` batches) and loop while `"continue"` is in the JSON response (merging `data["continue"]` params into the next request).
  - If starting from Wikidata SPARQL / PetScan filenames: batch up to **50 `File:...` titles** per `w/api.php` request via pipe-separated `titles=File:A.jpg|File:B.jpg|...`.
- **Image URL Construction:**
  - Include `iiurlwidth=1400` (or `1600`) in the `imageinfo` call; the API returns `thumburl` (pre-scaled JPEG/PNG at that width, plus `thumbwidth`/`thumbheight`) and `url` (full original).
  - **Prefer `thumburl` returned by `imageinfo`** — note that if original `width < iiurlwidth`, `thumburl` may be omitted, so fall back to `url`.
  - Alternative redirect: `https://commons.wikimedia.org/wiki/Special:FilePath/{Filename}?width=1400` (redirects to thumb; slower/more HTTP hops than using `thumburl` directly).
- **Metadata Fields for `explain.md`:**
  - `ObjectName` (fallback: clean page `title` without `File:`) -> Title
  - `Artist` (or Wikidata `P170` label) -> Artist
  - `DateTimeOriginal` (or Wikidata `P571`) -> Date
  - Wikidata `P186` (material used) / `ImageDescription` -> Medium / Description
  - `Credit` (plus Wikidata `P195` collection) -> Credit / Repository
  - `LicenseShortName` -> License
  - `descriptionurl` (from `imageinfo`) -> Source URL (`https://commons.wikimedia.org/wiki/File:...`)
- **Rate Limits & Concurrency:**
  - Unauthenticated compliant clients: **~200 requests/minute** on Action API; thumbnail rendering (`upload.wikimedia.org`) also throttles bursts and penalizes non-standard thumb widths if hammered.
  - Recommended `httpx` policy: `Semaphore(2–3)` max across both `commons.wikimedia.org` and `upload.wikimedia.org`; always inspect `Retry-After` header on `429`/`503`.
- **Python Collector Gotchas:**
  1. **HTML inside `extmetadata`:** Nearly every `extmetadata` value (`Artist`, `ImageDescription`, `Credit`) is raw HTML (`<span ...>`, `<a href=...>`). Strip HTML with `BeautifulSoup` / regex before writing `explain.md`.
  2. **Original files can be 50–200 MB TIFFs/PNGs:** Always use `thumburl` (`iiurlwidth=1400`) and check `mime` (`image/jpeg`, `image/png`) rather than downloading `url` blindly.
  3. **Bad `DateTimeOriginal`:** Often reflects camera EXIF date rather than painting creation date; Wikidata SPARQL (`P571`) is vastly cleaner for `1400–1600` filtering.
  4. **Duplicate/detail crops & photographs of frames:** Commons categories include detail crops, museum wall shots, and black-and-white scans; prefer Wikidata `P18` main image per artwork Q-item to get 1 clean canonical image per work.
