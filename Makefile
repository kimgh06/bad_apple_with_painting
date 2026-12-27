.PHONY: help collect explain catalog thumbs live live-4x3 preview compare compare-edge render render-4x3 render-fast render-fast-4x3 stats open

UV := uv run
TARGET ?= 20000
WORKERS ?= 10
CHUNK_SEC ?= 3
# 최소/최대 화면 분할 수 (한 변 기준: 2->4칸, 16->256칸)
MIN_SPLIT ?= 5
MAX_SPLIT ?= 128
START ?= 0
DURATION ?= 60
ALPHA ?= 0.0
BORDER ?= adaptive
COLOR_MODE ?= none
TONE ?= 0.0
SAT ?= -0.45
PALETTE_W ?= 0.90
PALETTE_TINT ?= 0.35
VIBRANCE ?= 1.50
LUMA_ALIGN ?= 0.10
MIN_HOLD ?= 30
CHANGE_TH ?= 0.25
STICKY ?= 0.14
COLOR_CONT ?= 0.25
HARMONY ?= 1.60
DARK_HARMONY ?= 2.40
FADE ?= 4

help: ## 사용 가능한 명령어 보기
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

collect: ## 르네상스(1400-1600) 이미지 병렬 수집 / 이어받기 (기본 20,000장)
	$(UV) scripts/fetch_paintings.py --target $(TARGET) --sources nga,cma,rijks,aic,met --max-edge 1200 --concurrency 8 --nga-limit 7000 --cma-limit 4000 --aic-limit 5000 --met-limit 10500

explain: ## 모든 작가 폴더의 explain.md 재생성
	$(UV) scripts/fetch_paintings.py --rebuild-explain

CROPS ?= 8
COOLDOWN ?= 90
USAGE_PEN ?= 0.06
FLAT_TOP_K ?= 10
MIN_TILE_LUMA ?= 38
MIN_TILE_SAT ?= 0.14
SPLIT_TH ?= 0.07
MERGE_TH ?= 0.04
CORR ?= 0.65
EDGE ?= 0.55

RENDER_FLAGS := --min-split $(MIN_SPLIT) --max-split $(MAX_SPLIT) --color-mode $(COLOR_MODE) --tone-strength $(TONE) --sat-weight $(SAT) --palette-weight $(PALETTE_W) --palette-tint $(PALETTE_TINT) --vibrance $(VIBRANCE) --luma-align $(LUMA_ALIGN) --blend-alpha $(ALPHA) --border-style $(BORDER) --cooldown $(COOLDOWN) --usage-penalty $(USAGE_PEN) --corr-weight $(CORR) --edge-weight $(EDGE) --min-hold $(MIN_HOLD) --change-thresh $(CHANGE_TH) --sticky-bonus $(STICKY) --color-cont-weight $(COLOR_CONT) --region-harmony $(HARMONY) --dark-harmony $(DARK_HARMONY) --fade-frames $(FADE) --flat-top-k $(FLAT_TOP_K) --min-tile-luma $(MIN_TILE_LUMA) --min-tile-sat $(MIN_TILE_SAT) --split-thresh $(SPLIT_TH) --merge-thresh $(MERGE_TH)

catalog: ## 수집 이미지 멀티 크롭 16×12 실루엣 인덱싱 (data/catalog.json + catalog_shapes.npy)
	$(UV) scripts/build_catalog.py --workers 32 --crops $(CROPS)

thumbs: ## 하이브리드 썸네일 캐시 생성 (data/thumbs/)
	$(UV) scripts/build_thumbs.py --workers $(WORKERS)

live: ## 실시간 미리보기 창 띄우기 (기본 16x16, 1초 유지 + 부드러운 전환 + 윤곽선 매칭)
	$(UV) scripts/render_video.py --live --layout 16x9 $(RENDER_FLAGS) --start-sec $(START)

live-4x3: ## 실시간 미리보기 창 띄우기 (4:3 순수 영상)
	$(UV) scripts/render_video.py --live --layout 4x3 $(RENDER_FLAGS) --start-sec $(START)

preview: ## 60초 병렬 프리뷰 mp4 생성 (output/preview_60s.mp4, 기본 WORKERS=6)
	$(UV) scripts/render_parallel.py --workers $(WORKERS) --chunk-sec $(CHUNK_SEC) --layout 16x9 $(RENDER_FLAGS) --start-sec $(START) --duration $(DURATION) --out output/preview_60s.mp4

compare: ## 원본과 좌우 나란히 대조 프리뷰 생성 (output/compare_30s.mp4)
	$(UV) scripts/render_video.py --compare side-by-side $(RENDER_FLAGS) --start-sec $(START) --duration $(DURATION) --out output/compare_30s.mp4

compare-edge: ## 원본 윤곽선 오버레이 대조 프리뷰 생성 (output/compare_edge_30s.mp4)
	$(UV) scripts/render_video.py --compare edge --layout 4x3 $(RENDER_FLAGS) --start-sec $(START) --duration $(DURATION) --out output/compare_edge_30s.mp4

render: ## 전 구간 16:9 병렬 렌더링 (기본 WORKERS=6, 고속 무손실 병합)
	$(UV) scripts/render_parallel.py --workers $(WORKERS) --chunk-sec $(CHUNK_SEC) --layout 16x9 $(RENDER_FLAGS) --out output/bad_apple_renaissance.mp4

render-4x3: ## 전 구간 4:3 병렬 렌더링 (기본 WORKERS=6, 고속 무손실 병합)
	$(UV) scripts/render_parallel.py --workers $(WORKERS) --chunk-sec $(CHUNK_SEC) --layout 4x3 $(RENDER_FLAGS) --out output/bad_apple_renaissance_4x3.mp4

stats: ## 수집 현황 및 카탈로그 명도 분포 출력
	@python3 -c "import json, pathlib; p=pathlib.Path('data/meta/manifest.jsonl'); lines=[json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []; print('manifest:', len(lines)); c=pathlib.Path('data/catalog.json'); print('catalog:', json.dumps({k:v for k,v in json.loads(c.read_text()).items() if k!='items'}, ensure_ascii=False)) if c.exists() else print('catalog: not built yet')"

open: ## 최신 생성 영상 파일 열기
	@ls -t output/*.mp4 2>/dev/null | head -n 1 | xargs -r open
