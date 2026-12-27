# Renaissance Bad Apple!! — 기술 리포트

> **1400–1600년 르네상스 회화·판화·드로잉 8,024점(64,192개 멀티 크롭 패치)으로 구현한 형상 우선(Shape-First) 쿼드트리 모자이크 영상 렌더링 시스템**

---

## 1. 프로젝트 개요 및 목표

**Renaissance Bad Apple!!**는 흑백 실루엣 애니메이션 *Bad Apple!!*(480×360, 30 fps, 약 219.07초)의 각 프레임을 **알파 블렌딩 0%(`blend_alpha=0.0`)**, **색상 강제 덮어쓰기 없음(`color_mode=none`)** 조건에서 순수 르네상스 시대(1400–1600년) 퍼블릭 도메인 미술 작품만으로 재구성하는 고해상도(1920×1080, 16:9 / 1440×1080, 4:3) 영상 생성 파이프라인이다.

### 핵심 설계 목표

1. **형상 우선(Shape-First) 모자이크**: 단순 평균 밝기 매칭이 아닌, 각 쿼드트리 블록 내부의 **16×12 명도 실루엣**, **영평균 정규화 상관계수**, **방향성 `[gx, gy]` Sobel 그래디언트**를 결합해 곡선과 윤곽선을 미술 작품 내부의 구도로 재현한다.
2. **시각적 품격과 원화 보존**: 원본 르네상스 안료 색조를 최대한 살리면서도, **18개 캐릭터 전환 컷 동기화 팔레트**와 **CIELAB `(a, b)` 색조 정렬·미세 그레이딩**을 통해 흑/백 실루엣 영역의 통일감과 경계 대비를 동시에 확보한다.
3. **엄격한 중복 방지 및 다양성**: 단일 프레임 내 동일 원화(`parent_key`)의 중복 등장을 하드 차단하고, 시간 감쇠 쿨다운(`cooldown`)과 전역 사용 빈도 로그 패널티(`usage_penalty`)로 다양한 작가와 작품을 순환 노출한다.
4. **콘텐츠 안전성**: 제목 기반 블랙리스트 필터와 허용 목록(종교화·유아·푸티/케루빔 예외)을 분리하고, 독립 실행형 다크 모드 HTML 검토 갤러리를 통해 성인 나체 작품을 사전 제외한다.
5. **실측 기반 고속 병렬 렌더링**: Apple Silicon 환경에서 상주 워커 풀(`spawn`), Sobel 복잡도 기반 LJF 스케줄링, 하이브리드 썸네일 캐시, 병렬 배지 스탬핑, 하드웨어 인코더(`h264_videotoolbox`)를 결합해 전 구간(219초, 6,574프레임) 렌더링을 효율화한다.

### 최종 산출물 스펙 (`output/bad_apple_renaissance.mp4`)

| 항목 | 입력 원본 (`input/bad_apple_video.mp4`) | 최종 출력 (`output/bad_apple_renaissance.mp4`) |
| --- | --- | --- |
| 해상도 / 코덱 | 480×360, H.264 | 1920×1080 (16:9), H.264 |
| 프레임레이트 | 30 fps | 30 fps |
| 재생 길이 / 프레임 수 | 219.07초 | 219.13초 / 6,574프레임 |
| 비트레이트 / 용량 | 4.41 MB (비디오) + 3.38 MB (`.m4a` 오디오) | 약 26.26 Mbps / 691.21 MB |
| 캔버스 구성 | 순수 4:3 흑백 실루엣 | 좌측 1440×1080 모자이크 캔버스 + 우측 480×1080 동적 사이드바 |

---

## 2. 전체 파이프라인 아키텍처

프로젝트는 **수집 → 멀티 크롭 인덱싱 → 썸네일 캐시 & 제외 필터링 → 병렬 쿼드트리 렌더링 → 배지 스탬핑 및 무손실 병합**의 5단계로 구성된다.

```mermaid
flowchart TD
    subgraph S1["1. 데이터 수집 (scripts/fetch_paintings.py)"]
        NGA["NGA Open Data CSV + IIIF"]
        MET["Met Museum Open Access API v1.1"]
        AIC["Art Institute of Chicago API + IIIF"]
        NGA & MET & AIC --> RAW["data/raw/<artist_slug>/ (장변 최대 1200px)<br/>data/meta/manifest.jsonl (8,030건)"]
    end

    subgraph S2["2. 인덱싱 (scripts/build_catalog.py)"]
        RAW --> CROP["테두리 트림 + 4:3 멀티 크롭 (기본 8크롭)"]
        CROP --> CAT["data/catalog.json (64,192 패치 / 8,024 작품)<br/>catalog_shapes.npy / catalog_shapes_n.npy<br/>catalog_edges.npy / catalog_grad.npy"]
    end

    subgraph S3["3. 캐시 & 안전 필터"]
        CAT --> THUMB["scripts/build_thumbs.py<br/>data/thumbs/ (단변 360px, JPEG Q92, 8,024장)<br/>data/thumbs/index.json"]
        CAT --> EXCL["scripts/build_exclude_list.py<br/>data/meta/exclude_keys.json (227작품 제외)<br/>output/nudity_review.html"]
    end

    subgraph S4["4. 병렬 렌더링 (scripts/render_parallel.py + render_video.py)"]
        VID["input/bad_apple_video.mp4"] --> LJF["Sobel 기반 LJF 복잡도 추정 & 청크 분할"]
        CAT & THUMB & EXCL --> POOL["상주 워커 풀 (spawn, 카탈로그 1회 로드)<br/>쿼드트리 + O(1) integral2 + 방향성 Sobel 매칭<br/>Lab 팔레트 동기화 + 히스테리시스 + ThreadPool 프리페치"]
        LJF --> POOL
        POOL --> CHUNKS["청크 MP4 + *.used.json + *.cells.json"]
    end

    subgraph S5["5. 후처리 및 병합"]
        CHUNKS --> STAMP["병렬 배지 스탬핑 (ThreadPoolExecutor)<br/>CELLS / TOTAL 전역 누적 카운터 합성"]
        STAMP --> MUX["ffmpeg concat (-c:v copy) + AAC 192kbps 오디오 먹싱"]
        MUX --> OUT["output/bad_apple_renaissance.mp4"]
    end
```

### 주요 모듈 구성

| 파일 경로 | 역할 | 핵심 함수 / 클래스 / 상수 |
| --- | --- | --- |
| `scripts/fetch_paintings.py` | 3개 박물관 API/CSV 병렬 수집 및 이어받기, 작가별 `explain.md` 생성 | `YEAR_START=1400`, `YEAR_END=1600`, `load_nga_candidates`, `resolve_artist_slug`, `compute_stats_and_save`, `rebuild_explain_files` |
| `scripts/build_catalog.py` | 멀티 크롭 16×12 실루엣·Sobel 에지·방향성 `[gx, gy]` 그래디언트 인덱싱 | `SHAPE_W=16`, `SHAPE_H=12`, `detect_inner_crop`, `generate_crop_boxes`, `compute_edge_and_grad_vecs`, `index_one` |
| `scripts/build_thumbs.py` | 렌더링 가속용 하이브리드 JPEG 썸네일 캐시 및 원본 해상도 인덱스 생성 | `_build_one`, `min_side=360`, `quality=92`, `data/thumbs/index.json` |
| `scripts/build_exclude_list.py` | 제목 기반 성인 나체 블랙리스트 생성 및 독립형 HTML 검토 갤러리 출력 | `ALLOW_PATTERNS`, `REVIEW_ONLY_PATTERNS`, `EXCLUDE_PATTERNS`, `classify_title`, `render_review_html` |
| `scripts/render_video.py` | 단일/세그먼트 형상 우선 쿼드트리 모자이크 렌더링, 색채 처리, 사이드바 및 라이브 프리뷰 | `TileCache`, `compute_quadtree`, `_SCENE_PALETTE_STOPS`, `choose_tile_shape_first`, `apply_vibrance`, `align_tile_luma_lab`, `stretch_tile_contrast_lab`, `apply_palette_tint`, `render_sidebar`, `open_ffmpeg_writer`, `load_render_context`, `render_segment` |
| `scripts/render_parallel.py` | 상주 워커 풀 병렬 렌더링, LJF 스케줄링, 병렬 배지 스탬핑, 무손실 concat 및 ANSI 대시보드 | `estimate_chunk_complexities`, `_worker_main`, `compute_cumulative_counts`, `compute_cumulative_cell_counts`, `stamp_chunks_parallel`, `stamp_total_and_mux`, `render_dashboard` |

---

## 3. 데이터 수집·인덱싱·필터링

### 3.1 출처별 수집 및 카탈로그 분포

`scripts/fetch_paintings.py`는 1400–1600년(`YEAR_START=1400`, `YEAR_END=1600`) 퍼블릭 도메인/CC0 작품을 3개 기관에서 병렬 수집하고(`--max-edge 1200 --concurrency 8`), 진행 상태를 `data/meta/manifest.jsonl`에 기록해 중단 후 즉시 이어받을 수 있도록 설계되었다.

실측 데이터 기준 매니페스트(`data/meta/manifest.jsonl`)와 멀티 크롭 카탈로그(`data/catalog.json`, 8크롭/작품, 933명 작가) 분포는 다음과 같다.

| 출처 | `manifest.jsonl` 작품 수 | `catalog.json` 패치 수 (8크롭) | 비중 (패치 기준) |
| --- | ---: | ---: | ---: |
| National Gallery of Art (`nga`) | 6,034 | 48,272 | 75.2% |
| Art Institute of Chicago (`aic`) | 1,927 | 15,368 | 23.9% |
| The Metropolitan Museum of Art (`met`) | 69 | 552 | 0.9% |
| **합계** | **8,030** | **64,192 (고유 작품 8,024점)** | **100.0%** |

> 매니페스트 8,030건 중 8,024점이 유효한 크기로 카탈로그에 인덱싱되었으며, 6건은 최소 크롭 크기(48×48) 미만 또는 파일 누락/디코딩 실패 등으로 제외되었다.

### 3.2 멀티 크롭 전략 및 행렬 자산

`scripts/build_catalog.py`는 액자나 매트 여백을 먼저 제거한다(`detect_inner_crop`, 가장자리 최대 8% 이내에서 행/열 표준편차 `< 8.5`인 균일 테두리 트림). 이후 4:3 비율의 **전체 크롭 1개 + 모서리 4개(65% 스케일) + 상하좌우 중앙 4개(55% 스케일) 중 `CROPS=8`개**(`generate_crop_boxes`)를 추출한다. 이를 통해 원화 내부의 명암 곡선을 독립적인 모자이크 후보로 활용한다.

| 사전 계산 배열 파일 | 크기 | 내용 |
| --- | ---: | --- |
| `data/catalog_shapes.npy` | 47.02 MB | `[64192, 192]` float32, 16×12 정규화 명도 벡터 |
| `data/catalog_shapes_n.npy` | 47.02 MB | `[64192, 192]` float32, 영평균 단위벡터(현재 렌더러는 사용하지 않고 `catalog_shapes.npy`에서 유도) |
| `data/catalog_edges.npy` | 47.02 MB | `[64192, 192]` float32, 64×48 Sobel 크기(magnitude) 16×12 벡터 |
| `data/catalog_grad.npy` | 94.03 MB | `[64192, 384]` float32, 방향 포함 16×12 `[gx, gy]` Sobel 그래디언트 벡터 |

렌더링 시 `load_render_context()`는 `catalog_grad.npy`가 존재하면 이를 우선 로드하고, 없을 때만 `catalog_edges.npy`로 폴백한다.

### 3.3 명도(Luma) 버킷 및 히스토그램 분포

실제 `data/catalog.json`의 64,192개 패치 분포를 보면 르네상스 회화 특성상 중간 톤(`mid`)이 압도적이며, 극단적인 암부(`dark`)는 상대적으로 희소하다.

| 명도 버킷 (`bucket_of`) | 패치 수 | 비중 |
| --- | ---: | ---: |
| `dark` (`mean_luma < 60`) | 900 | 1.4% |
| `mid` (`60 <= mean_luma <= 195`) | 59,475 | 92.7% |
| `bright` (`mean_luma > 195`) | 3,817 | 5.9% |

**32단위 명도 히스토그램 (`mean_luma` 0–255)**

| 구간 | 0–31 | 32–63 | 64–95 | 96–127 | 128–159 | 160–191 | 192–223 | 224–255 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 패치 수 | 87 | 1,027 | 3,693 | 13,967 | 26,808 | 14,172 | 4,039 | 399 |

### 3.4 하이브리드 썸네일 캐시 (`data/thumbs/`)

`scripts/build_thumbs.py`는 원본 비율을 유지한 채 **단변 360px**(`--min-side 360`, 업스케일 없음) JPEG(품질 92) 썸네일 **8,024장(621.6 MB)**과 원본 크기 매핑 파일 `data/thumbs/index.json`(0.4 MB)을 생성한다.

`TileCache`는 렌더링 시 타일 크기(`tw`, `th`)에 따라 읽을 소스를 동적으로 분기한다.
- **`tw <= 360` and `th <= 270`**: `data/thumbs/` 썸네일을 사용하고, `index.json`의 원본 해상도 대비 비율(`sx`, `sy`)로 `crop_box`를 스케일링한다.
- **대형 타일 (`tw > 360` or `th > 270`)**: 원본 고해상도 이미지(`data/raw/`)를 직접 읽어 화질 손실 0%를 보장한다.

### 3.5 성인 나체 제외 블랙리스트 및 검토 갤러리

`scripts/build_exclude_list.py`는 8,024개 고유 작품의 제목만 스캔해 3단계로 분류한다.
- **`EXCLUDE_PATTERNS`**: 성인 나체 가능성이 높은 단어 경계 정규식(`nude`, `naked`, `venus`, `adam and eve`, `eve`[evening/event/ever 제외], `susanna`, `danae`, `leda`, `three graces`, `judgment of paris`, `bacchanal`, `mars and venus`, `bathing`, `bath house`, `nymph`, `toilet of venus`, `reclining woman`, `expulsion from paradise` 등)
- **`ALLOW_PATTERNS`**: 종교화·아기/푸티/케루빔 작품(`crucifixion`, `lamentation`, `pieta`, `deposition`, `flagellation`, `saint sebastian`, `putti/putto`, `cupid`, `cherub`, `infant`, `christ child`, `madonna`, `virgin and child`, `temptation of saint anthony`, `temptation of christ`, `dream of the doctor`)은 자동 제외에서 보호하고 검토 대상으로만 표시한다.
- **`REVIEW_ONLY_PATTERNS`**: 모호한 제목(`bathsheba`)은 체크 해제 상태로 검토 HTML에 노출한다.

**실측 분류 결과 (`data/meta/exclude_keys.json` 및 `output/nudity_review.html`)**

| 상태 | 작품 수 | 비고 |
| --- | ---: | --- |
| `ok` (정상 사용) | 7,757 | — |
| `exclude` (자동 제외) | **227** | 8크롭 기준 **1,816개 패치** 제외 (`output/metrics.json` 교차 검증) |
| `review_ambiguous` (모호) | 7 | `bathsheba`, 기본 미체크로 검토 HTML 표시 |
| `review_allow` (허용 보호) | 33 | 종교화·푸티/큐피드 등 충돌 건, 기본 미체크 |

주요 제외 키워드 상위 빈도(단일 작품 복수 키워드 중복 집계): `venus` (56), `nude` (45), `eve` (41), `adam and eve` (29), `judgment of paris` (17), `nymph` (17), `naked` (15), `susanna` (11), `expulsion from paradise` (10), `mars and venus` (7), `creation of eve` (6), `bacchanal` (6).

렌더링 시 `load_render_context()`가 `data/meta/exclude_keys.json`을 기본 로드해 64,192개 패치 중 1,816개 패치를 제거하고 **62,376개 패치 / 7,797개 작품**만 매칭 풀로 사용한다.

---

## 4. 핵심 영상·모자이크 알고리즘

### 4.1 정렬 다단계 쿼드트리 & Greedy 정사각 패킹 (`compute_quadtree`)

입력 프레임을 256×192 그레이스케일로 축소한 뒤 `grid_size = max_split`(Makefile 기본 `27`), `max_block_size = max(1, grid_size // min_split)`(`Makefile` 기본 `27 // 3 = 9`) 조건으로 분할한다.

- **정렬 다단계 고속 경로 (2의 거듭제곱 정렬 조건 충족 시)**: `grid_size % max_block_size == 0`이고 `max_block_size`가 2의 거듭제곱일 때 재귀 2×2 쿼드트리를 직접 수행한다.
- **비-2의 거듭제곱 Greedy 정사각 패킹 (`grid_size=27` 등)**: `grid_size`의 약수와 2의 거듭제곱(`2, 4, 8, 16, 32`)을 결합한 내림차순 정사각 크기 목록(`sizes`)을 만들고, `cv2.integral2()` 적분 영상(Summed-Area Table)으로 임의 크기 사각 패치의 표준편차를 **O(1)**에 계산한다.

```text
s1 = sum_img[y1, x1] - sum_img[y0, x1] - sum_img[y1, x0] + sum_img[y0, x0]
s2 = sqsum_img[y1, x1] - sqsum_img[y0, x1] - sqsum_img[y1, x0] + sqsum_img[y0, x0]
var = (s2 / area) - (s1 / area)^2
```

배치는 3-Pass로 수행한다.
1. **Pass 1 (시간 안정화)**: 이전 프레임(`prev_leaves`)에 존재하던 크기 `s` 타일을 우선 검사해 `std <= split_thresh`(`0.07`)이면 그대로 유지한다.
2. **Pass 2 (잔여 영역 패킹)**: 빈 영역을 스캔하며 `std <= merge_thresh`(`0.04`, 이전 병합 블록은 `split_thresh`)를 만족하는 정사각 타일을 채운다.
3. **Pass 3 (1×1 마무리)**: 남은 모든 단위 셀을 `1×1`로 채워 빈틈 없는 100% 정사각 4:3 타일링을 보장한다.

### 4.2 시간 안정화 히스테리시스 (Hold / Change / Sticky / Crossfade)

화면 깜빡임(flicker)을 억제하면서 빠른 실루엣 변화는 즉각 추적하기 위해 **블록 성격별 이중 임계값**을 적용한다.

| 파라미터 | 내부 단색 블록 (`patch_std <= 0.12`) | 경계 블록 (`patch_std > 0.12`) |
| --- | --- | --- |
| 최소 유지 프레임 (`eff_min_hold`) | `MIN_HOLD` (기본 `30`f ≈ 1.0초) | `min(MIN_HOLD, 10)` (≈ 0.33초) |
| 강제 교체 명도 변화 (`eff_change_th`) | `CHANGE_TH` (기본 `0.25`) | `min(CHANGE_TH, 0.12)` |
| 크로스페이드 (`FADE`) | `4`프레임 `cv2.addWeighted` 선형 블렌딩 | 동일 |
| 재선택 보너스 (`STICKY`) | `0.14` (유지 기간 이후 동일 타일 보너스) | 동일 |

### 4.3 명도 정렬 슬라이싱 & 방향 포함 `[gx, gy]` Sobel 그래디언트 매칭

`load_render_context()`는 모든 패치 배열을 평균 명도(`mean_norm`) 오름차순으로 단 한 번 정렬해 둔다. 매칭 시 `choose_tile_shape_first()`는 `np.searchsorted()`로 타깃 밝기 ±`0.28` 구간(최소 6,500개 후보)만 슬라이싱해 전체 스캔 대비 연산량을 크게 줄인다.

점수 함수(낮을수록 우수)는 다음 항을 결합한다.
- **형상 MSE**: `shape_weight * mse` (`shape_weight=2.2`)
- **평균 명도 차**: `mean_w * |s_means - target_mean|` (극단 명부/암부 `< 0.22` or `> 0.78`에서 `0.55 → 1.45`로 강화)
- **채도 선호**: `sat_weight * s_sats` (Makefile 기본 `-0.45`, 채도가 높은 유화 우대; 경계 블록에서는 `0.0`으로 해제해 형상에 집중)
- **경계 블록 (`target_std > 0.12`)**:
  - 영평균 정규화 상관계수 보너스: `-eff_corr_weight * corr` (내부 기준 대비 `1.5×`, Makefile `CORR=0.65`)
  - 방향 포함 `[gx, gy]` Sobel 그래디언트 정렬 보너스: `-eff_edge_weight * edge_corr` (내부 기준 대비 `1.8×`, Makefile `EDGE=0.55`). 기존 크기(magnitude) 매칭과 달리 밝은 쪽→어두운 쪽의 **기울기 방향**까지 일치시켜 실루엣 외곽선 방향성을 살린다.
- **단색 블록 (`target_std <= 0.12`)**: 내부 분산 패널티 `std_pen * s_stds`를 부과한다(어두운 단색 `1.80`, 어두운 영역 `0.90`, 일반 `0.55`).
- **최소 품질 가드**: 너무 어두운 패치(`mean_luma < MIN_TILE_LUMA=38`)와 무채색 드로잉/판화(`sat_norm < MIN_TILE_SAT=0.14`)를 하드 차단한다. 후보가 고갈될 경우에만 1단계(명도만 가드) → 2단계(미사용 전체) → 3단계(소프트 패널티) 순으로 안전 폴백한다.

### 4.4 윤곽 강도 우선 배정 & 하드 프레임 내 중복 방지

`render_segment()`는 리프 블록을 아래 키 순서로 정렬한 뒤 순차적으로 매칭한다.

```python
leaf_entries.sort(key=lambda e: (-(e[2] * e[3]), -e[10], e[1], e[0]))
```

1. **큰 블록 우선**(`-(gw * gh)`): 화면을 지배하는 대형 영역이 먼저 대표 작품을 확보한다.
2. **윤곽 강도 우선**(`-patch_std`): 동일 크기 내에서는 실루엣 경계·명암 대비가 강한 블록이 먼저 매칭되어 최적의 구도를 선점한다.
3. **좌상단 타이브레이크**(`gy, gx`).

매칭 직후 `art_used_mask[pid] = True`로 해당 `parent_key`를 즉시 잠그기 때문에 **한 프레임 안에서 동일 원화(및 동일 원화의 다른 크롭)가 중복 등장하지 않는다**. 또한 16:9 사이드바 생성 시 `len(draw_jobs) <= num_artworks`이면 `len(frame_items) == len(draw_jobs)`를 `AssertionError`로 런타임 검증한다.

---

## 5. 색채 과학 및 캐릭터 팔레트 동기화

### 5.1 역할 분리 기반 CIELAB `(a, b)` 원화 색조 매칭

프레임 내의 모든 패치는 사전에 `tile_ab = (Lab_ab - 128) / 128`로 변환되어 저장된다.
- **내부/암부 영역 (`patch_mean < 0.45`)**: `DARK_HARMONY=2.40`으로 더 강한 색조 통일을 적용해 검은 실루엣 덩어리가 시각적으로 한 그룹으로 읽히게 한다.
- **외부/명부 영역 (`patch_mean >= 0.55`)**: `HARMONY=1.60`으로 밝은 배경 톤을 유지한다.
- **경계 블록 (`is_boundary=True`)**: `harmony_w *= 0.35`, `eff_art_penalty = art_penalty * 0.35`로 완화하고 상관계수/그래디언트 가중치를 높여 색조보다 윤곽 일치를 우선한다.
- **앵커 블렌딩 (`PALETTE_W=0.90`)**: 프레임 내 동적 앵커(`inside_anchor_bgr`, `outside_anchor_bgr`)와 시간축 씬 팔레트 앵커(`scene_dark_bgr`, `scene_light_bgr`)를 혼합하며, 대형 내부 블록(`size_key >= 4`)에서는 `pw = min(1.0, pw * 1.25)`로 팔레트 결속력을 높인다.

### 5.2 타일 후처리 색채 파이프라인

매칭이 완료된 각 타일에는 다음 5단계가 순서대로 적용된다.

1. **`match_tile_color`**: `color_mode=none` 기본값에서는 원본 RGB를 그대로 통과시킨다.
2. **`apply_vibrance` (`VIBRANCE=1.50`)**: HSV 색공간에서 `V`(밝기)는 손대지 않고 `S`(채도)만 1.5배 증폭해 바랜 고전 회화에 생기를 부여한다.
3. **`align_tile_luma_lab` (`LUMA_ALIGN=0.10`)**: CIELAB `L` 채널에 단일 스칼라 노출 오프셋(`delta = (target_l - l_mean) * eff_luma_align`)을 적용한다. **경계 블록에서는 `max(luma_align, 0.35)`로 차등 강화**해 흑/백 경계의 시인성을 끌어올린다.
4. **`stretch_tile_contrast_lab` (`boundary_contrast=1.20`)**: 경계 블록에 한해 CIELAB `L` 채널을 타일 평균 중심으로 `1.20`배 확장하고 `(a, b)`는 건드리지 않는다.
5. **`apply_palette_tint` (`PALETTE_TINT=0.35`)**: CIELAB `L`을 100% 보존한 채 `(a, b)`만 해당 씬의 `dark_anchor` ↔ `light_anchor` 보간 색조로 35% 그레이딩한다.

### 5.3 Adaptive 테두리

`BORDER=adaptive` 모드에서는 타일 크기별로 테두리 두께를 조절(`1×1`: 0px, `2–4`: 1px, `>4`: 2px)하고, 타일 자체의 평균 밝기에 따라 명암을 자동 반전시킨다.
- **밝은 타일 (`mean >= 128`)**: 평균 BGR × `0.86` (차분한 음영 프레임)
- **어두운 타일 (`mean < 128`)**: `min(255, mean * 1.22 + 12)` (은은한 하이라이트 프레임)

### 5.4 18개 Bad Apple!! 캐릭터 전환 컷 동기화 표 (`_SCENE_PALETTE_STOPS`)

`scene_palette_anchors(progress)`는 부드러운 보간 대신 컷 전환 시점에 스냅(cut-snapped)되어 각 캐릭터의 테마 르네상스 안료 팔레트로 즉시 전환한다. 값은 정규화 `[0, 1]` **BGR** 기준이다.

| # | 진행률 (`progress`) | 전환 시점 | 캐릭터 / 구간 | 르네상스 안료 테마 | `dark_anchor_bgr` | `light_anchor_bgr` |
| ---: | ---: | --- | --- | --- | --- | --- |
| 1 | `0.000` | `00:00.0` | Intro / Apple | Charcoal & Bone White | `(0.15, 0.14, 0.14)` | `(0.80, 0.88, 0.92)` |
| 2 | `0.008` | `00:01.7` | Reimu | Cinnabar Vermilion | `(0.09, 0.06, 0.42)` | `(0.76, 0.82, 0.95)` |
| 3 | `0.068` | `00:14.8` | Marisa | Naples Yellow / Ochre Gold | `(0.06, 0.19, 0.30)` | `(0.52, 0.82, 0.96)` |
| 4 | `0.125` | `00:27.3` | Patchouli | Amethyst Violet | `(0.36, 0.09, 0.26)` | `(0.88, 0.80, 0.90)` |
| 5 | `0.167` | `00:36.5` | Remilia | Venetian Crimson | `(0.10, 0.04, 0.38)` | `(0.78, 0.78, 0.94)` |
| 6 | `0.192` | `00:42.1` | Sakuya | Prussian Blue & Silver | `(0.40, 0.14, 0.05)` | `(0.92, 0.88, 0.82)` |
| 7 | `0.231` | `00:50.6` | Flandre | Orpiment Gold & Rose | `(0.08, 0.16, 0.38)` | `(0.62, 0.80, 0.96)` |
| 8 | `0.257` | `00:56.2` | Youmu | Celadon Emerald | `(0.14, 0.30, 0.08)` | `(0.78, 0.90, 0.84)` |
| 9 | `0.286` | `01:02.7` | Yuyuko | Sakura Rose Pink | `(0.26, 0.10, 0.36)` | `(0.84, 0.80, 0.96)` |
| 10 | `0.381` | `01:23.5` | Mokou | Flame Burnt Sienna | `(0.05, 0.13, 0.40)` | `(0.58, 0.78, 0.95)` |
| 11 | `0.505` | `01:50.5` | Kaguya | Lacquer Plum & Ivory | `(0.28, 0.07, 0.24)` | `(0.86, 0.82, 0.90)` |
| 12 | `0.559` | `02:02.4` | Reisen | Lavender Woad | `(0.36, 0.14, 0.22)` | `(0.90, 0.82, 0.88)` |
| 13 | `0.637` | `02:19.6` | Yukari | Byzantine Violet & Gold | `(0.32, 0.06, 0.30)` | `(0.68, 0.82, 0.94)` |
| 14 | `0.673` | `02:27.3` | Tenshi | Cobalt Sky & Peach | `(0.40, 0.18, 0.06)` | `(0.92, 0.86, 0.78)` |
| 15 | `0.766` | `02:47.9` | Alice | Smalt Blue & Straw | `(0.38, 0.12, 0.08)` | `(0.72, 0.86, 0.92)` |
| 16 | `0.813` | `02:58.1` | Yuuka | Viridian & Sunflower | `(0.10, 0.28, 0.10)` | `(0.56, 0.86, 0.94)` |
| 17 | `0.930` | `03:23.7` | PC-98 Finale | Claret & Slate | `(0.18, 0.08, 0.34)` | `(0.84, 0.82, 0.86)` |
| 18 | `0.991` | `03:37.1` | Ending | Obsidian & Bone | `(0.12, 0.12, 0.12)` | `(0.82, 0.88, 0.92)` |

---

## 6. 병렬화·성능 최적화 및 실측 벤치마크

### 6.1 대상 하드웨어 프로파일

실행 머신 조회(`sysctl`) 결과, 본 시스템은 **Apple M5 Pro / 15코어 CPU / 24 GB 통합 메모리** 환경에서 동작한다.

- **메모리 예산 고려**: 정렬·필터링된 `shapes`/`grad` 행렬은 렌더링 시작 시 한 벌만 저장하고 모든 워커가 mmap으로 공유한다. 워커별 `TileCache`는 개수가 아닌 용량으로 제한한다(원본 192 MB, 썸네일 128 MB, 리사이즈 타일 128 MB). `MAX_SPLIT=128`에서 워커당 메모리는 약 1.0 GB이다(GPU 버퍼 포함). 24 GB 메모리에서 안정성과 처리량을 균형 잡기 위해 `Makefile` 기본 워커 수를 **`WORKERS=10`**, 청크 길이를 **`CHUNK_SEC=3`초**로 설정했다.

### 6.2 핵심 병렬화·최적화 기법

1. **`multiprocessing.get_context("spawn")` 상주 워커 풀**: 청크마다 새 프로세스를 띄워 카탈로그를 반복 로드하는 낭비를 제거하고, `_worker_main()`이 워커당 `load_shared_context()`를 **단 1회**만 수행한 뒤 `task_queue`에서 `None` 센티넬을 받을 때까지 청크를 연속 처리한다.
2. **스레드 충돌 제어 (Oversubscription 방지)**: 워커 스폰 **이전**에 `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`를 모두 `1`로 고정하고, 워커 내부에서 `cv2.setNumThreads(1)`을 호출해 10개 워커 간 BLAS/OpenMP 스레드 경합을 차단한다.
3. **Sobel 기반 LJF (Longest-Job-First) 스케줄링**: `estimate_chunk_complexities()`가 각 청크의 20%, 50%, 80% 지점 프레임 3장을 64×48로 축소해 평균 Sobel 그래디언트 밀도를 추정하고, 복잡한 청크부터 내림차순으로 큐에 투입해 tail latency(마지막 느린 청크 대기)를 줄인다.
4. **2-Pass `ThreadPoolExecutor` 프리페치**: `render_segment()`는 프레임 내 모든 리프의 타일을 먼저 결정(Pass 1)한 뒤, 누락된 디스크 I/O와 OpenCV 리사이즈(GIL 해제 C++ 연산)를 `TileCache.prefetch()`로 병렬 처리(`io-threads=2` 기본 병렬 모드, 단일 모드 `6`)하고 합성(Pass 2)한다.
5. **병렬 배지 스탬핑 (`stamp_chunks_parallel`)**: 워커 렌더링 단계에서는 `--no-total-text --no-cells-text`로 우측 하단 배지를 비워 둔 채 `*.used.json`과 `*.cells.json`만 기록한다. 이후 전체 청크의 정확한 전역 누적 카운트를 계산하고 `ThreadPoolExecutor`로 모든 청크에 병렬 스탬핑한다.
6. **하드웨어 가속 인코딩 (`h264_videotoolbox`) & 무손실 병합**: macOS에서 `open_ffmpeg_writer()`가 `h264_videotoolbox` 지원 여부를 자동 감지(`--codec auto`)해 사용한다. 중간 청크(`16x9`)는 고비트레이트(`45M`, `libx264` 폴백 시 `CRF 12 / ultrafast`)로 저장하고, 스탬핑된 청크는 `ffmpeg -f concat -c:v copy`로 비디오 재인코딩 없이 AAC 192 kbps 오디오만 먹싱해 이중 손실을 최소화한다.
7. **GPU 타일 매칭 (`scripts/gpu_matcher.py`)**: Apple Silicon에서는 MLX(Metal)로 타일 64개의 점수를 한 번에 계산하고, 프레임 내 중복 금지 규칙이 있는 최종 선택은 CPU가 순서대로 수행한다. MLX가 없는 환경이나 `--matcher cpu`에서는 CPU 경로를 사용한다. 점수 공식이 두 곳에 있으므로 수정 후 `uv run scripts/check_gpu_matcher.py`로 일치 여부를 확인한다.
8. **소형 타일 아틀라스 (`data/tiles/`)**: 23×17px 이하 타일을 모든 패치에 대해 미리 만들어 mmap으로 공유해 JPEG 반복 디코딩을 없앤다. 첫 렌더링 시 자동 생성되며(`MAX_SPLIT=128`: 약 25초, 718 MB), 카탈로그나 썸네일이 바뀌면 다시 만든다.
9. **워커 배분과 무관한 결과**: 청크마다 타일 캐시와 평균색을 초기화해, 워커 수가 달라도 같은 타일이 선택된다.

`MAX_SPLIT=128`, 워커 10개, 100초 지점부터 40초 구간의 전체 처리 시간은 71.5초(16.8 fps)이다.

### 6.3 실측 산출물 및 검증 지표

> **안내**: 저장소 내에 이전 단일 프로세스 버전의 전체 렌더링 타이밍 로그가 별도로 보관되어 있지 않으므로, 추측성 전/후 속도 수치는 기재하지 않는다. 아래는 현재 저장소에서 직접 검증된 **실측 지표**이다.

#### `output/metrics.json` 실측 품질·구성 지표 (30프레임 기준, `/tmp/edge_boost_64.mp4` 측정분)

| 지표 | 실측값 | 비고 |
| --- | ---: | --- |
| 테스트 프레임 / 분할 범위 | 30프레임 / `min_split=2`, `max_split=16` | `grid_size=16`, `max_block_size=8` |
| 인덱싱 썸네일 수 | 8,024 | `data/thumbs/` 전체 커버 |
| 제외 작품 / 제외 패치 | 227작품 / 1,816패치 | 전체 64,192 중 62,376패치 활성 |
| 고유 활성 작품 / 사용 작품 | 7,797 / 523 | 30프레임 동안 중복 없이 순환 |
| `luma_mae` | 42.37 | 320×240 다운샘플 기준 |
| `ssim` | 0.1474 | 원화 텍스처 보존 특성상 구조적 유사도 낮음 |
| `contrast_separation` | 167.37 | 원본 백색(`>200`) 평균 − 흑색(`<55`) 평균 |
| `flicker_rate` | 0.1416 | 프레임당 평균 교체 타일 비율 (14.2%) |
| 타일 크기별 누적 수 | `1×1`: 2,268 / `2×2`: 401 / `4×4`: 38 / `8×8`: 50 | 경계 세분화 + 내부 대형 타일 유지 |

#### 저장소 내 생성 영상 산출물 현황 (`output/`)

| 파일명 | 용량 | 용도 |
| --- | ---: | --- |
| `output/bad_apple_renaissance.mp4` | 691.21 MB | 전 구간 16:9 본 렌더링 (1920×1080, 6,574프레임) |
| `output/preview_60s.mp4` | 189.25 MB | 60초 병렬 프리뷰 |
| `output/smoke_parallel_12s.mp4` | 10.82 MB | 병렬 파이프라인 12초 스모크 테스트 |
| `output/verify_vibrant_15s.mp4` | 3.21 MB | 15초 구간 색채 검증 클립 |
| `output/verify_vibrant_70s.mp4` | 1.66 MB | 70초 구간 색채 검증 클립 |
| `output/verify_vibrant_140s.mp4` | 1.82 MB | 140초 구간 색채 검증 클립 |

---

## 7. 실시간 UI 및 관측성

### 7.1 동적 영문 사이드바 (`render_sidebar`, 480×1080)

16:9 레이아웃(`1920×1080`) 우측 480px 패널에는 다크 배경`(15, 13, 12)`과 골드·크림·뮤트 타이포그래피로 현재 프레임의 전체 사용 작품 정보를 실시간 표시한다.

- **상단 헤더**: `FRAME WORKS: <개수>  |  TILES: <타일수>/<격자²>` 및 `MM:SS/MM:SS` 타임코드
- **동적 폰트 자동 피팅 본문**: 현재 프레임의 모든 작품을 **`"번호. 제목(연도)"`** 형식(`_format_work_entry`, 제목 36자 초과 시 `…` 말줄임)으로 나열하고, `(28, 24, 21, 18, 16, 15, 14, 13, 12, 11, 10, 9, 8)` 중 **모든 작품이 패널 높이를 넘지 않는 가장 큰 폰트 크기**를 자동 선택한다.
- **하단 누적 상태 바**: 병렬 렌더링 종료 후 `stamp_chunks_parallel()`이 **전체 영상 누적 값**을 정확히 스탬핑한다.
  - 좌측: `CELLS <누적셀>/<전체셀>`
  - 우측: `TOTAL <누적고유작품>/<전체고유작품>`

### 7.2 ANSI 터미널 라이브 대시보드 (`render_dashboard`)

`scripts/render_parallel.py`는 TTY 환경에서 ANSI 컬러와 커서 제어(`\033[{prev_lines}A\033[J`)를 사용해 **다중 행 라이브 대시보드**를 출력하며, 비-TTY 파이프 환경에서는 간결한 단일 행 요약 로그로 자동 전환한다.
- **1행 요약 바**: `[parallel]` 진행 막대(24칸), 전체 퍼센트, `(완료 청크/전체 청크)`, 합산 FPS, 경과 시간, `ETA`
- **하위 워커 그리드**: 터미널 너비(`term_width`)에 맞춰 열 수를 자동 계산해 줄바꿈 깨짐 없이 각 워커(`w00`–`w09`)의 상태(`loading`, `idle`, 또는 현재 청크 `cXXX`, 6칸 진행 바, `%`, `fps`)를 정렬 표시한다.

---

## 8. 실행 가이드 및 주요 파라미터 레퍼런스

### 8.1 `Makefile` 주요 타깃

| 타깃 | 명령 요약 |
| --- | --- |
| `make help` | 사용 가능한 모든 타깃 목록 및 설명 출력 |
| `make collect` | NGA/Met/AIC 병렬 수집 및 이어받기 (`TARGET=10000`, `max-edge=1200`, `concurrency=8`) |
| `make explain` | 모든 작가 폴더의 `explain.md` 재생성 |
| `make catalog` | 멀티 크롭 16×12 실루엣 및 Sobel 그래디언트 인덱싱 (`--workers 32 --crops $(CROPS)`) |
| `make thumbs` | 하이브리드 썸네일 캐시 생성 (`data/thumbs/`, `--workers $(WORKERS)`) |
| `make live` / `make live-4x3` | 실시간 미리보기 창 실행 (16:9 사이드바 / 4:3 순수 영상, `q`: 종료, `space`: 일시정지) |
| `make preview` | 60초 병렬 프리뷰 생성 (`output/preview_60s.mp4`) |
| `make compare` / `make compare-edge` | 원본 좌우 비교(`output/compare_30s.mp4`) / Canny 윤곽선 오버레이 비교(`output/compare_edge_30s.mp4`) |
| `make render` / `make render-4x3` | 전 구간 병렬 렌더링 (`output/bad_apple_renaissance.mp4` / `_4x3.mp4`) |
| `make stats` | `manifest.jsonl` 및 `catalog.json` 요약 통계 출력 |
| `make open` | `output/*.mp4` 중 최신 생성 파일 열기 |

### 8.2 주요 파라미터 레퍼런스 (`Makefile` 기본값 vs `render_video.py` CLI 기본값)

| 파라미터 (`Makefile` 변수 / CLI 플래그) | `Makefile` 기본값 | CLI 기본값 | 설명 |
| --- | --- | --- | --- |
| `WORKERS` / `--workers` | `10` | `4` | 병렬 상주 워커 프로세스 수 |
| `CHUNK_SEC` / `--chunk-sec` | `3` | `10.0` | 목표 청크 길이(초) |
| `MIN_SPLIT` / `--min-split` | `3` | `2` | 한 변 기준 최소 분할 수 |
| `MAX_SPLIT` / `--max-split` | `27` | `16` | 한 변 기준 최대 분할 수 (`grid_size`) |
| `CROPS` / `--crops` | `8` | `5` | 작품당 추출 4:3 크롭 수 |
| `SPLIT_TH` / `--split-thresh` | `0.07` | `0.11` | 이전 병합 블록의 재분할 표준편차 임계값 |
| `MERGE_TH` / `--merge-thresh` | `0.04` | `0.06` | 신규 병합 허용 표준편차 임계값 |
| `MIN_HOLD` / `--min-hold` | `30` | `30` | 내부 단색 타일 최소 유지 프레임 수 (≈ 1.0초) |
| `CHANGE_TH` / `--change-thresh` | `0.25` | `0.25` | 유지 기간 내 강제 교체를 유발하는 명도 변화 |
| `STICKY` / `--sticky-bonus` | `0.14` | `0.14` | 유지 기간 종료 후 기존 타일 재선택 보너스 |
| `FADE` / `--fade-frames` | `4` | `4` | 타일 교체 시 크로스페이드 프레임 수 |
| `CORR` / `--corr-weight` | `0.65` | `0.32` | 경계 블록 영평균 실루엣 상관계수 가중치 |
| `EDGE` / `--edge-weight` | `0.55` | `0.25` | 방향성 `[gx, gy]` Sobel 그래디언트 매칭 가중치 |
| `COOLDOWN` / `--cooldown` | `90` | `120` | 동일 원화 재사용 쿨다운 프레임 수 |
| `USAGE_PEN` / `--usage-penalty` | `0.06` | `0.14` | 전역 사용 빈도(`log1p`) 패널티 |
| `FLAT_TOP_K` / `--flat-top-k` | `10` | `10` | 단색 블록 상위 K 후보 중 랜덤 선택 |
| `SAT` / `--sat-weight` | `-0.45` | `-0.45` | 선택 시 채도 가중치(음수=선명한 회화 우대) |
| `HARMONY` / `--region-harmony` | `1.60` | `1.60` | 명부(외부) 영역 Lab `(a, b)` 색조 결속 강도 |
| `DARK_HARMONY` / `--dark-harmony` | `2.40` | `2.40` | 암부(내부) 영역 Lab `(a, b)` 색조 결속 강도 |
| `PALETTE_W` / `--palette-weight` | `0.90` | `0.90` | 캐릭터 씬 팔레트 앵커 혼합 가중치 |
| `PALETTE_TINT` / `--palette-tint` | `0.35` | `0.35` | `L` 보존 Lab `(a, b)` 팔레트 그레이딩 강도 |
| `VIBRANCE` / `--vibrance` | `1.50` | `1.50` | HSV 채도 배수(`V` 밝기 유지) |
| `LUMA_ALIGN` / `--luma-align` | `0.10` | `0.10` | Lab `L` 노출 정렬 강도(경계 최소 `0.35`) |
| `boundary_contrast` / `--boundary-contrast` | (CLI 기본 사용) | `1.20` | 경계 블록 Lab `L` 평균 중심 대비 확장 배수 |
| `MIN_TILE_LUMA` / `--min-tile-luma` | `38` | `38.0` | 최소 허용 패치 평균 밝기(0–255) |
| `MIN_TILE_SAT` / `--min-tile-sat` | `0.14` | `0.14` | 최소 허용 패치 HSV 채도(0–1) |
| `BORDER` / `--border-style` | `adaptive` | `adaptive` | 타일 테두리 스타일 |
| `ALPHA` / `--blend-alpha` | `0.0` | `0.0` | 원본 그레이스케일 블렌딩 비율(`0.0`=순수 원화) |
| `COLOR_MODE` / `--color-mode` | `none` | `none` | 후처리 색 모드(`none`, `tone`, `bw`, `sepia`) |
| `TONE` / `--tone-strength` | `0.0` | `0.0` | `color_mode != none`일 때 톤 시프트 강도 |
| `COLOR_CONT` / `--color-cont-weight` | `0.25` | `0.25` | 이전 프레임 타일과의 RGB 연속성 가중치 |

> **참고**: `Makefile`의 `preview`, `render`, `render-4x3` 도움말 주석에는 과거 설정(`기본 WORKERS=6`)이 남아 있으나, 실제 정의된 기본 변수는 `WORKERS ?= 10`이다.

---

## 9. 품질·안전 검증 요약 및 향후 개선 과제

### 검증 요약

- **데이터 무결성**: `data/meta/manifest.jsonl`(8,030건)과 `data/catalog.json`(8,024작품, 64,192패치), `data/thumbs/`(8,024장)의 매핑이 일관되게 구축되었다.
- **안전 필터링 동작 확인**: `data/meta/exclude_keys.json`의 227개 작품이 정확히 1,816개 패치(`227 × 8`) 제외로 반영되어 `output/metrics.json`과 100% 일치한다.
- **프레임 내 중복 방지 불변식**: 16:9 사이드바 출력 시 `len(frame_items) == len(draw_jobs)` 어설션이 상시 활성화되어 있다.
- **전 구간 렌더링 완주**: `output/bad_apple_renaissance.mp4`(1920×1080, 30 fps, 6,574프레임, 219.13초, 691.21 MB) 및 다수의 구간 검증 클립이 생성되었다.

### 향후 개선 과제

1. **암부(`dark`) 카탈로그 확충**: 현재 64,192패치 중 `dark`(`mean_luma < 60`) 비율이 1.4%(900패치)에 불과하다. 바로크(키아로스쿠로) 또는 Met/AIC 추가 수집으로 저조도 구도의 표현 폭을 넓힐 여지가 있다.
2. **비전 기반 콘텐츠 필터 보조**: 현재 `build_exclude_list.py`는 제목 키워드에만 의존하므로, 제목에 명시되지 않은 나체 작품을 걸러내기 위한 경량 비전 분류기(로컬 추론) 보조 검증을 추가할 수 있다.
3. **단일 패스 벤치마크 로그 기록**: `render_parallel.py`가 실행 완료 시 총 소요 시간, 단계별 시간(`render`, `stamp`, `concat+mux`), 평균 FPS를 `output/metrics.json`과 함께 영구 저장하면 향후 최적화 효과를 정량적으로 추적할 수 있다.
4. **이중 인코딩 경량화**: 현재 16:9 병렬 파이프라인은 청크 생성 후 스탬핑을 위해 비디오를 한 번 더 인코딩(`45M` → `25M`)한다. 하단 배지 영역만 부분 오버레이/재인코딩하거나 병합 단계에서 ffmpeg 필터 그래프로 대체하는 방안을 검토할 수 있다.
5. **문서/주석 정합성 정리**: `Makefile`의 `WORKERS=6` 주석과 실제 기본값(`WORKERS ?= 10`), 그리고 `boundary_contrast`의 `Makefile` 변수 노출 여부를 일치시키는 것이 좋다.
