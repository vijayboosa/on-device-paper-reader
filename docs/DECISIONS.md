# Architecture Decision Log (ADRs)

This file records every major architectural decision made for the on-device scientific paper reader — **what we chose, what we rejected, why, and the measured evidence behind it** — so we can always trace back why the system is built the way it is.

---

## ADR-001: Flagship On-Device PDF → Markdown Pipeline (Step 1)

- **Date:** 2026-12-09
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)
- **Supporting Report:** [Flagship Android PDF to Markdown.md](Flagship%20Android%20PDF%20to%20Markdown.md)
- **Archived Alternative:** [On device PDF tables and figures.md](../archive/reports/On%20device%20PDF%20tables%20and%20figures.md)

### Problem
Convert full scientific PDFs on flagship Android phones into complete Markdown (`.md`) while preserving:
1. Complete text in true multi-column reading order
2. Exact heading positions and hierarchy (`#`–`####`)
3. Exact table structures (cells, numbers, `rowspan`/`colspan`, zero hallucinated digits)
4. Exact image and vector-graph positions (cropped PNGs linked inline)
5. Exact page numbers (`<!-- page: N -->`)

### Options Considered & Rejected
1. **Autoregressive specialist VLM (`PaddleOCR-VL-1.6`, 1.04 GB `.litertlm`, or `LightOnOCR-2` / `Granite-Docling`):**
   - *Why rejected as default:* On Pixel 10 (Tensor G5), single-token autoregressive decode is memory-bandwidth capped at **~18–20 tok/s** (even on the Edge TPU), and the PowerVR DXT-48-1536 GPU lags Adreno/Immortalis on OpenCL ML. A dense 1,000-token table takes ~50 s, and a full 15-page paper takes 10–15 min. Additionally, 12 GB Pixel 10 devices hit NPU `dma-buf ENOSPC` pressure when juggling multiple >1 GB `.litertlm` engines alongside Gemma 4 E2B (2.58 GB).
2. **Pure geometric / rule-based table extraction (Tabula / Camelot / column x-band clustering):**
   - *Why rejected as primary:* On `1706.03762` (4 booktabs tables), our rules baseline scored `0.00` shape match and `0.361` mean `cell_acc` (Table 2 collapsed to `0.083`). Kept only as an offline fallback when the ONNX model is unavailable.
3. **MuPDF / PyMuPDF4LLM:**
   - *Why rejected:* AGPL-3.0 copyleft license (requires commercial license from Artifex for closed distribution).
4. **General VLM reading table pixels (`Gemma 4 E2B` direct):**
   - *Why rejected:* Small VLMs hallucinate digits rather than abstain; Gemma 4 E2B has the weakest document-parsing score in the Gemma 4 family (OmniDocBench 1.5 edit distance `0.290` vs. E4B `0.181`). Reserve Gemma 4 E2B for figure description and reasoning over reconstructed Markdown/HTML tables as text.

### Decision
Use a **non-autoregressive hybrid pipeline** that runs identically across all flagship Android SoCs (Tensor G4/G5, Snapdragon 8 Gen 3 / 8 Elite, MediaTek Dimensity 9300/9400+):
- **PDF DOM extraction:** `PdfBox-Android` for glyph boxes, font sizes/weights/italics, PDF `/Outlines`, `/PageLabels`, stroked/filled vector rules, raster image XObjects, and clustered vector paths.
- **Region rendering:** Android platform PDFium (`PdfRenderer.Page.render`) at ~200 DPI (up to 1024 px) with bottom-left → top-left Y-flip.
- **Table structure:** **`TATR v1.1-all INT8`** (`Xenova/table-transformer-structure-recognition-v1.1-all`, **28.7 MB**, MIT, downloaded at runtime to `filesDir/models/`) via `com.microsoft.onnxruntime:onnxruntime-android:1.32.0` on **4-thread ARM64 XNNPACK CPU** (single forward pass, zero NPU/GPU vendor lock-in). Every cell's text is snapped verbatim from the PDF text layer → **0 hallucinated digits**. Emit GFM Markdown for `1×1` tables and valid inline HTML `<table>` when `rowspan`/`colspan` exist.
- **Reading order & headings:** XY-Cut++ (mask full-width titles/figures/tables, column-cut remaining blocks, reinsert masked elements) + 3-signal heading detection (PDF `/Outlines`, document body font mode, numbered academic sections).

### Measured Pixel 10 Evidence (`1706.03762`, 15 pages, 4 tables, 3 figures)
- **End-to-end:** `6.36 s` (`3.79 s` PdfBox parse + `315 ms` ONNX load + `24 ms` table crops + `930 ms` TATR ONNX [avg **`232 ms`/table**] + `225 ms` figure PNGs)
- **Memory:** `184 MB` total PSS (`38 MB` native PSS) — cleanly coexists with Gemma 4 E2B
- **Accuracy:** `0.997` number recall, **`0` invented numbers**, all 4 tables (`5×4`, `12×5` with spans, `21×13` with spans, `13×3`), all 15 page markers, all figures cropped cleanly.

### Option 1 Publisher-PDF Hardening (2026-12-09)
Live Pixel 10 testing on an Elsevier Procedia paper (`doc_1796795957307`) revealed four real-world publisher quirks that we hardened immediately:
1. **Duplicate overlapping text layers:** Elsevier draws Page 1 glyphs twice at nearly identical `(x, y)` coordinates (fake bold / hidden overlay), causing doubled characters (`©©c 22002200`) and doubled paragraphs. *Fix:* spatial-grid char deduplication (`dx, dy <= 0.35 * fontSize`) + overlapping identical-line deduplication.
2. **PDF ligatures (`ﬁ`, `ﬀ`, `ﬂ`, `ﬃ`, `ﬄ`):** *Fix:* normalize presentation ligatures (`U+FB00..U+FB06`) to ASCII during text extraction so both Markdown and downstream BM25 lexical search match cleanly.
3. **Italic / non-bold multi-level numbered subsections (`2.1. Self-Driving Car Systems`, `3.2.1. Pre-processing`):** *Fix:* allow numbered headings when bold, italic, or multi-level (`\d+\.\d+`) standalone short titles.
4. **PdfBox-Android double-CTM & side-by-side subfigures:** Fixed `PageGraphicsCollector` not to re-apply CTM to already-transformed `PDFGraphicsStreamEngine` path callbacks, and merged graphics in the same vertical band above a caption so `(left)/(right)` subfigures crop together cleanly.

---

## ADR-002: Structure-Aware Parent-Child Markdown Chunking & Hybrid Retrieval (Step 2)

- **Date:** 2026-12-09
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)
- **Supporting Report:** [On-Device Chunking and Hybrid Retrieval.md](On-Device%20Chunking%20and%20Hybrid%20Retrieval.md)

### Problem
Chunk converted Markdown documents and index them for on-device RAG while retaining the exact structural integrity of the PDF (sections, subsections, atomic tables, figure links, page numbers) across Pixel 10, flagship Android devices, and optionally iOS.

### Why Neither Option in the Original Prompt Is Ideal On-Device
1. **Rejected — Pure Semantic Chunking (sentence-by-sentence embedding + cosine drop splits):**
   - *Empirical evidence:* Qu et al. (*"Is Semantic Chunking Worth the Computational Cost?"*), Vectara (NAACL 2025), and the 2026 FloTorch 50-paper academic benchmark show semantic chunking **underperforms** simpler structured/recursive baselines (~54% vs. ~69% end-to-end answer accuracy). It over-fragments dense academic prose into tiny (~43-token) chunks and triggers false splits on style/formula shifts.
   - *On-device cost:* Requires 10–20× more embedding passes at ingestion (embedding every sentence — 400+ calls/paper instead of ~45).
2. **Rejected — Recursive Character Splitting + Vector Clusterization (RAPTOR-style k-means/GMM):**
   - *Structural loss:* Naive recursive splitting slices Markdown/HTML tables mid-row and detaches paragraphs from their headings and page numbers.
   - *Wasted compute:* Running vector clustering afterward to approximate a document hierarchy is slow and noisy when Step 1's `document.md` **already gives us the exact lossless PDF hierarchy tree for free**.

### Decision
Use **Structure-Aware Parent-Child Markdown Chunking + Breadcrumb Context + EmbeddingGemma 2 (Matryoshka 256-dim) + Hybrid Search (BM25 + Dense Cosine fused via RRF)**:
1. **Deterministic Markdown AST → Document Tree (0 ms):** Preserve `Document > Section > Subsection > Atomic Blocks (Prose / Indivisible Table / Indivisible Figure)` with `pageStart..pageEnd`, `headingPath`, `parentId`, `prevSiblingId`, `nextSiblingId`, and `assetPath`.
2. **Parent-Child ("Small-to-Big") Granularity:**
   - Embed **child chunks** (~250–400 tokens, ~15% prose overlap; tables and figures are NEVER split mid-block) for sharp retrieval precision.
   - Return **parent chunks** (~1,000–1,800 tokens = full subsection/section, plus linked tables/figures) to Gemma 4 E2B for grounded synthesis.
3. **Zero-Cost Breadcrumb Contextualization:** Prepend `[Paper: ... | Section: H2 > H3 | Page: N]` before embedding every child chunk — capturing most of Contextual Retrieval's accuracy gain with **0 LLM calls**.
4. **EmbeddingGemma 2 (`embeddinggemma-2-text-270m.litertlm`, 8,192-token context) with Matryoshka 256-dim:**
   - Truncating 768 → 256 dims is near-lossless for text while cutting storage/scan cost 3× (~50 KB for a 20-page paper; <0.2 ms brute-force cosine scan).
   - Runs natively via LiteRT-LM on **Android** (8–27 ms/chunk) AND **iOS Metal** (11.6 ms/chunk).
5. **Hybrid Retrieval (BM25 + Dense Cosine + RRF `k=60`):**
   - Dense vectors capture paraphrased semantics; BM25 captures exact scientific tokens (`d_model`, `ConvS2S`, `41.8`, `Table 3`, `LayerNorm`).
   - Exact O(1) structural expansion (`parentId` + sibling + referenced table/figure) replaces noisy vector clustering.
6. **Optional iOS Portability:** Pure chunking, AST tree, BM25, and RRF logic (`com.bits.paper.rag`) has zero Android dependencies (portable via Kotlin Multiplatform `commonMain` → `.xcframework`), paired with LiteRT-LM Swift/Metal and standard SQLite tables built into both Android and iOS.

### Measured Pixel 10 Evidence & Real-Device Discoveries (`1706.03762`, 15 pages)
Ran `Pixel10HybridRagInstrumentedTest` on **Google Pixel 10 (`frankel`, Android 17)** over the phone-converted `document.md` (`27` parent sections, `51` child chunks: `44` prose, `4` atomic tables, `3` atomic figures):
- **Markdown AST chunking:** `69 ms` | **BM25 index build:** `273 ms`
- **`EmbeddingGemma 2` load (GPU):** `2.22 s` | **Embed 51 chunks:** `9.68 s` (`189 ms`/chunk avg)
- **Matryoshka 256-dim vector footprint:** **`51 KB`** (`52,224` bytes for the entire 15-page paper)
- **SQLite round-trip:** `64 ms` save / `169 ms` reload
- **Live hybrid query latency:** `113 ms` query embed + **`9.5 ms`** BM25 + 256-dim cosine + RRF + parent expansion
- **Retrieval accuracy:** **10/10** on JVM lexical suite; **9/10** on full Pixel 10 Hybrid (BM25 + 256-dim EmbeddingGemma 2) — all table (`Table 1`, `Table 3`, `Table 4`), figure (`Figure 1` → `assets/p3_fig1.png`), and numeric BLEU/training queries hit `#1`; the single miss was *"What is the embedding dimension dmodel?"* where both BM25 `#1` and Dense `#1` retrieved §3.4 (*Embeddings and Softmax*, which mentions `dmodel` without repeating `512`), while `dmodel = 512` is defined in §3.1 (*Encoder and Decoder Stacks*). Notably, on Table 3, Dense `#1` rescued BM25 `#2`, empirically validating Hybrid RRF.
- **Two critical real-Android discoveries fixed during Pixel 10 testing:**
  1. **No `FTS5` in AOSP framework SQLite (`SQLITE_ERROR: no such module: fts5`):** Even on Android 17, AOSP SQLite omits `FTS5`. Removing the virtual table and computing Okapi BM25 in pure Kotlin (`<10 ms` per query) makes the SQLite persistence schema (`documents`, `parent_sections`, `child_chunks` + 256-dim `embedding BLOB`) 100% portable across Android API 24–37+ and iOS with zero native SQLite extensions.
  2. **`embeddinggemma-2-text-270m.litertlm` hard 1,024-token signature limit:** Dense HTML `<table>` markup (`Table 3` = `1,657` tokens) threw `INVALID_ARGUMENT: Input sequence length exceeds maximum supported signature length (1024)`. Fixed via `DocumentChunk.textForEmbedding(maxChars = 1800)` which strips verbose `<tr><td>` tags into compact pipe-separated text strictly for the embedder while keeping verbatim HTML intact in `rawText` for BM25 and Gemma 4 E2B.

---

## ADR-003: Unified Paper Library, Markdown-Backed Summarization & Cross-Flagship Fallback (Step 3)

- **Date:** 2026-12-09
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)

### Problem
After Steps 1 and 2, the app had separate prototype buttons (`Open PDF`, `Convert PDF to Markdown`, `Describe figure`, `Index PDF`), re-parsed PDFs on every session, ran whole-paper summarization over raw uncleaned `PdfExtractor` text rather than the clean Markdown AST, and had no GPU→CPU fallback for non-Pixel flagship drivers.

### Decisions
1. **Single Import-Once Pipeline + Persistent SQLite Library (`DB_VERSION = 2`):**
   - Importing a PDF runs Step 1 (`PdfMarkdownPipeline`) + Step 2 (`MarkdownDocumentChunker` + 256-dim `EmbeddingGemma 2` when available, with graceful BM25-only fallback if offline) and stores metadata, parent sections, child chunks, 256-dim vectors, and cached summaries in `SqliteHybridStore`.
   - Reopening a paper from the **Library** tab loads the full `HybridDocumentIndex`, `document.md`, figure PNG paths, and cached summary in `<200 ms` with zero re-parsing or re-embedding.
2. **Summarize From the Clean Markdown AST (`tree.sections`):**
   - Replaces raw `PdfExtractor` + regex `SectionSplitter` in the primary summarization flow with the deduplicated, ligature-normalized, reading-order-sorted Markdown AST sections (including exact TATR tables). Caches the generated summary in SQLite.
3. **4-Tab Material 3 Reader UI (`Library`, `Chat`, `Summary`, `Document`):**
   - Surfaces real cropped figure PNGs directly via `BitmapFactory` (zero third-party image-loader dependencies) with one-tap *"Explain with Gemma"* multimodal inspection, inline `[Section · Page N]` citations in Chat, and selectable text (`SelectionContainer`).
4. **Cross-Flagship `Backend.GPU()` → `Backend.CPU()` Fallback:**
   - Attempts `Backend.GPU()` first on both `Engine` and `EmbeddingEngine`; if `initialize()` fails on a device with an incompatible OpenCL driver, discards the uninitialized instance without calling `close()` (avoiding LiteRT-LM's double/failed-close throw) and transparently falls back to `Backend.CPU()`.

---

## ADR-004: Two-Tier AST Summarization vs. Per-Subsection 4-Slot Templates (Build 04)

- **Date:** 2026-12-09
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)

### Problem
Build 03 iterated over every single AST subsection (27 sections in `arXiv:1706.03762`, including preamble `Document`, title/author blocks, tiny subsections like `5.3 Optimizer`, and `References`) using a rigid `Problem / Method / Result / Limitation` template with `"Not stated."` fallback. On Pixel 10 GPU, this took ~4 minutes, produced walls of repetitive `"Not stated."` text, and buried the actual paper summary at the bottom.

### Decisions
1. **Separate Fast `Quick Summary` From Optional `Section Notes`:**
   - **`Quick Summary` (Default, 1 GPU call):** Uses `PaperSummaryBuilder.buildQuickSummaryContext` (pure Kotlin in `com.bits.paper.rag`) to gather high-signal AST content prioritizing `Abstract`, `Results/Experiments`, `Conclusion`, and `Method/Architecture` (~7,200 chars), generating a structured executive card (**TL;DR**, **Key Contributions**, **Main Results**, optional **Limitations**) in **21.8 s** on Pixel 10—roughly 10× faster than full-paper sequential loops.
   - **`Section Notes` (Optional, collapsible per-section bullets):** `PaperSummaryBuilder.prepareTopLevelSections` filters boilerplate (`Document` preamble, title/author header, `References`, `Acknowledgments`), merges deep subsections (`3.1`, `3.2.1`, `6.1`) into their top-level parent sections, compacts verbose HTML `<table>` markup into pipe text while keeping exact numbers, and emits 2–3 concise `- ` bullet points per section rendered in collapsible Material 3 cards.
2. **Explicit Prohibition on `"Not stated."` Filler:**
   - Prompt instructions explicitly forbid `"Not stated."` / `"Not mentioned."` and omit absent slots cleanly instead of printing synthetic placeholder headings.
3. **Zero-Migration Persistence (`PaperSummaryCodec`):**
   - Stores both tiers (`<!-- EXEC_SUMMARY -->` + `<!-- SECTION_NOTE pages=... title=... -->`) inside `SqliteHybridStore`'s existing `documents.summary TEXT` column (`DB_VERSION = 2`) with automatic plain-text fallback for any pre-Build-04 saved summaries.


