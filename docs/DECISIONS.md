# Architecture Decision Log (ADRs)

This file records every major architectural decision made for the on-device scientific paper reader — **what we chose, what we rejected, why, and the measured evidence behind it** — so we can always trace back why the system is built the way it is.

---

## ADR-001: Flagship On-Device PDF → Markdown Pipeline (Step 1)

- **Date:** 2026-12-09
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)
- **Supporting Report:** [PDF_TO_MARKDOWN_ARCHITECTURE.md](PDF_TO_MARKDOWN_ARCHITECTURE.md)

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
- **Supporting Report:** [CHUNKING_AND_RETRIEVAL.md](CHUNKING_AND_RETRIEVAL.md)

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

---

## ADR-005: Scientific Paper Conversational Tutor, Stateful GPU KV-Cache Reuse & Compile-Once Paper Knowledge Index (Build 05)

- **Date:** 2026-12-13
- **Status:** Accepted, Implemented, and Verified on Pixel 10 (`frankel`, Android 17)
- **Supporting Report:** [CONVERSATIONAL_TUTOR_ARCHITECTURE.md](CONVERSATIONAL_TUTOR_ARCHITECTURE.md)

### Problem
Live chat testing and Step 4's 6-paper error analysis exposed five coupled limitations in the single-turn extractive RAG chat flow:
1. **100% False Refusal on Pedagogical Requests (*"explain with a simpler example"*):** `GROUNDED_QA_INSTRUCTION` enforced strict literal extraction (*"Answer ONLY from the provided paper context. If not in the context, state clearly that the paper context does not contain the answer"*). Because research papers state dense equations/procedures without elementary toy examples, Gemma 4 E2B interpreted *"simpler example"* as a missing literal entity and refused.
2. **Stateless Anaphora & Meta-Query Noise:** Asking *"Can you explain that with a simpler example?"* passed raw pronouns and meta-words (`"simpler"`, `"example"`) directly to BM25 + `EmbeddingGemma 2`, drifting away from the prior turn's section toward unrelated figure captions containing the word *"example"*.
3. **Discarded GPU KV-Cache (`newConversation()` per Turn):** Recreating a fresh `Conversation` on every message forced `LiteRT-LM` to re-prefill ~1,400–1,800 evidence tokens (~2.1–2.9 s TTFT on Pixel 10 GPU) even on immediate follow-ups about the exact same section.
4. **Cross-Section Symbol Blindness & Budget Crowding:** Symbols defined once in early sections (`d_model = 512` in §3.1, `β2 = 0.999` in §1) were absent when retrieving later subsections (§3.4), and dumping full `primarySection.body` (`6,500` chars) starved secondary `topHits[1..3]` and cross-referenced tables (`Table N`, `Figure M`), while `MarkdownDocumentChunker` dropped post-`References` appendix figures/tables (`1810.04805` p. 13).
5. **Tight-Kerning Double-Letter Loss (`at ention`, `clas ification`):** `PdfToMarkdownConverter.deduplicateOverlappingChars` used a horizontal tolerance (`0.35–0.45 * fontSize` ≈ `3.5–4.5 pt`) wider than narrow glyphs (`'t'`, `'r'`, `'l'`, `'s'` ≈ `2.7 pt`), deleting the second letter of legitimate double-letter pairs.

### Options Considered & Rejected
1. **Rejected — Relaxing Grounding Globally ("Use General Knowledge When Helpful"):**
   - *Why rejected:* On a 2B parameter model (`Gemma 4 E2B`), removing epistemic boundaries causes silent fabrication of benchmark numbers and false explanations of topics absent from the paper.
2. **Rejected — Extra LLM Query-Rewriter Pass for Follow-Up Turns:**
   - *Why rejected:* Adds an extra prefill + decode pass (~3–5 s latency on mobile GPU) before retrieval even begins, when deterministic anaphora carryover + pedagogical wrapper stripping resolves follow-ups in `<0.5 ms`.
3. **Rejected — Listing All 5 Numbered `[Response Mode]` Templates Inside the System Prompt (Discovered Live on Pixel 10):**
   - *Empirical discovery:* During our first Pixel 10 GPU run of `Pixel10TutorAndKvCacheEvalTest`, placing all 5 numbered `[Response Mode: ...]` templates in `UNIFIED_SYSTEM_INSTRUCTION` caused the 2B model to echo `[Response Mode: ...]` headers and sequentially generate all 4 modes on Turn 1 (`60–78 s` instead of `10 s`). Keeping `UNIFIED_SYSTEM_INSTRUCTION` as a compact 3-sentence invariant contract and appending **only the active turn's `Turn Instruction`** inside the user prompt eliminated mode-echoing completely and cut Turn 1 generation time by **`3×–6.5×`** (`8.9–14.0 s`).

### Decisions
1. **Compile-Once `PaperKnowledgeIndex` (`<10 ms`, `0` LLM calls):**
   - Extracts paper-wide acronym definitions, symbol/hyperparameter bindings (`dmodel = 512`, `β2 = 0.999`), and `where`-clause notation definitions with Greek/subscript canonicalization (`d_model` ↔ `dmodel`, `beta2` ↔ `β2`), plus an O(1) cross-reference map for `Table N`, `Figure M`, and `Section X.Y` and a pipe-row HTML table compactor (`compactTableHtmlForLlm`).
2. **Hit-Centered Evidence Pack (`maxContextChars = 5,200`) + Post-References Appendix Recovery + Tight-Kerning Fix:**
   - `HybridRetriever` strips pedagogical wrapper noise before search, pins explicitly cross-referenced tables/figures (`+0.025f` RRF boost), centers a `58%` primary window around the winning child chunk, reserves `36%+` budget for distinct secondary chunks/tables, and prepends `[Paper Notation & Definitions]`.
   - `MarkdownDocumentChunker` recovers post-`References` appendix sections and atomic `Table`/`Figure` blocks while still dropping `[1]` bibliography prose.
   - `PdfToMarkdownConverter.deduplicateOverlappingChars` restricts x-origin duplicate tolerance to `min(1.5f, 0.35f * minGlyphWidth)`, preserving `"attention"`, `"better"`, and `"error"` while deduplicating `0.35 pt` publisher fake-bold overlays.
3. **Epistemically Split Two-Zone Conversational Tutor + `ConceptExistenceGate` + `<1 ms` Numeric Verifier:**
   - `ScientificQueryAnalyzer` routes turns across `STRICT_FACT`, `WORKED_EXAMPLE`, `INTUITION_ANALOGY`, `COMPARE`, and `OFF_PAPER_ABSTAIN` (requiring at least half of non-generic topic tokens to exist in the paper/headings/glossary via `ConceptExistenceGate` before permitting pedagogical examples).
   - Tutor modes enforce a strict two-zone output (`From the Paper` vs. `Illustrative Example (Not from Paper)`), rendered in `ChatScreen` as grounded body text above a visually distinct tinted Material 3 sub-card (`Illustrative Example · Not from Paper`), paired with `NumericGroundingVerifier` checking digits inside `From the Paper`, mode `FilterChip`s (`Auto`, `Strict Facts`, `Explain + Example`), and 1-tap `SuggestionChip` follow-ups (`Simpler example`, `Toy math walkthrough`, `Intuitive analogy`, `Define symbols`, `Compare rows`).
   - **Native Compose 2D Math & Markdown Typesetting (`ScientificMathParser` + `ScientificRichText`):** Rather than embedding heavy Chromium `WebView`s per chat bubble (which add ~50–80 MB RAM pressure alongside the 2.58 GB LLM and cause height-jump flicker during streaming), a pure-Kotlin recursive-descent LaTeX + Markdown AST parser renders 1D inline math (*Q*, *K*<sup>*T*</sup>, *d*<sub>*k*</sub>, *β*<sub>2</sub><sup>*t*</sup>, `×`, `·`, `ℝ`, accents) directly inside selectable `AnnotatedString`s and renders 2D stacked fractions (`\frac`), radicals with continuous vinculum roofs (`\sqrt`), stretchy Bezier/bracket delimiters (`\left..\right`), and column-aligned 2D matrices (`\begin{pmatrix}..\end{pmatrix}`) via native Jetpack Compose layouts across both **Chat** and **Summary** tabs (with mid-stream partial-token resilience and clean Unicode plain-text clipboard `Copy`).
4. **Section-Pinned Stateful `Conversation` GPU KV-Cache Reuse:**
   - `ChatViewModel` tracks `activeConversationKey = "$docId:${primarySection.id}"` (bounded to `< 5` turns and `< 10,500` chars). Same-section follow-ups reuse the live `LiteRT-LM` `Conversation` with a ~60-token `buildWarmFollowUpPrompt`, skipping full context re-prefill.

### Measured Evidence (6-Paper Corpus + Live Pixel 10 GPU)
- **30-Query 6-Paper Evidence-Pack Recall (`EmbeddingGemma 2` 256d + BM25):** Jumped from **`23 / 30` (`0.767`)** at `6,500` chars (Step 4) to **`29 / 30` (`0.967`, `+20.0 pts`)** at `4,616` mean prompt chars (`-29%` prompt size), achieving **`10 / 10` (`1.000`) on tables** (`+50.0 pts` over Step 4's `0.500`), **`6 / 6` (`1.000`) on figures**, and **`13 / 14` (`0.929`) on prose**.
- **6 Two-Turn Scientific Tutor Dialogues on Pixel 10 GPU (`Pixel10TutorAndKvCacheEvalTest`):** **`6 / 6` (`100%`) passed** with **`0%` False Refusal Rate** across math-heavy (*Transformer*, *Adam*, *LoRA*), conceptual (*ResNet*), and prose-procedural (*BERT MLM*, *Med-PaLM 2 Ensemble Refinement*) papers, and **`0` ungrounded numbers** inside `From the Paper` across all 6 dialogues.
- **Warm GPU KV-Cache Latency Speedup on Pixel 10:** Mean Time-to-First-Token dropped from **`2,055 ms` (cold prefill) → `632 ms` (warm KV-cache)** — a **`3.25×` speedup** (and **`2,557 ms → 375 ms`, `6.82×`** when Turn 1 prefilled longer multi-paragraph histories).
- **Off-Paper & Unanswerable Guardrails:** **`3 / 3` (`100%`)** traps (*quantum teleportation*, *CRISPR-Cas9*, *BookCorpus batch size*) abstained cleanly in `5.8–8.8 s` with zero hallucinated examples.

---

## ADR-006: Universal Paper Comprehension, Concept-Matched Non-Numeric Examples, Temporal Honesty & 2B Mathematical Scaffolding (Build 06)

- **Date:** 2026-12-13
- **Status:** Accepted and Implemented (`app-debug.apk` deployed to Pixel 10; 28/28 JVM unit & 6-paper corpus tests passing)
- **Supporting Report:** [UNIVERSAL_COMPREHENSION_AND_2B_MATH.md](UNIVERSAL_COMPREHENSION_AND_2B_MATH.md)

### Problem
Real-user testing after Build 05 highlighted four deeper requirements for an offline scientific paper reader powered by a 2.3B model (`Gemma 4 E2B`):
1. **Open-Ended & Goal-Seeking Questions (*"What is this paper trying to achieve?"*):** Natural human questions often lack technical section keywords; pure chunk retrieval misses the paper's overarching goal.
2. **Examples Beyond Fake Numbers:** Most papers include zero beginner examples inside the PDF, and forcing `2×2` numerical examples onto architectures, clinical workflows (*Med-PaLM 2*), NLP concepts, or system designs feels unnatural compared to a concrete real-world scenario or *Old-Way vs. Paper's-Way* story.
3. **Post-Publication / Live 2026 Temporal State:** Questions about live post-publication developments (*"Is this still state-of-the-art in 2026?"*, *"Did newer models beat it?"*) require an online search, so a generic *"context does not contain"* refusal feels unhelpful.
4. **2B Mathematical Strengths vs. Multi-Step Arithmetic Fragility:** Empirically (in both *GSM-Symbolic* [ICLR 2025] and our Run-1 Pixel 10 log where free-hand `2×3` matrix multiplication produced `4 + 15 + 18 = 211`), `Gemma 4 E2B` excels at conceptual equation anatomy (`MMLU 68.2%`) and 1-step basic math (`{0, 1, 2, 10}`), but commits compounding slips on multi-step matrix/decimal calculations, and previously gave dead-end refusals on background math formulas not defined verbatim in the PDF.

### Decisions
1. **Always-On `[Paper Thesis]` Card in Every Retrieval Pack (`PaperKnowledgeIndex` + `HybridRetriever`):**
   - Extracts a ~440-char `[Paper Thesis]` card once at import (`Title` + opening problem/method and closing headline finding of the `Abstract`, including inline IEEE/CVPR abstracts) with `0` LLM calls, and prepends it to **every** non-Abstract Evidence Pack while preserving `29/30` (`96.7%`, `10/10` table, `6/6` figure) 6-paper corpus recall.
2. **Concept-Matched Non-Numeric & Numeric Example Playbook (`ScientificTutorEngine`):**
   - Explicitly instructs Gemma 4 E2B **never** to look for examples inside the PDF, defaulting to **qualitative domain scenarios / input→output stories** (or *Old Approach vs. This Paper* contrasts) unless the question specifically asks for numbers (`prefersNumericExample`), in which case arithmetic is restricted to 1-step operations on `{0, 1, 2, 10}`.
3. **3-Part 2B Equation Deconstructor + `EquationOperatorGuide` + `BasicArithmeticVerifier`:**
   - Adds `EffectiveTurnMode.EQUATION_EXPLAIN` (*Plain-English Goal → Symbol & Operator Roles → Qualitative / 1-Step `{0, 1, 2, 10}` Intuition*, banning multi-row matrix arithmetic), assisted by `<1 ms` `buildEquationOperatorGuide` and verified post-generation by `<0.5 ms` `BasicArithmeticVerifier` (which deterministically catches slips like `4 + 15 + 18 = 211`).
4. **Transparent Temporal Scope (`TEMPORAL_EXTERNAL`) & Labeled Background Math Helper (`BACKGROUND_MATH`):**
   - `TEMPORAL_EXTERNAL` (`Offline Scope · Pre-Live Web` badge) reports what the paper achieved at publication time and notes that live 2026 / post-publication updates require online search.
   - `BACKGROUND_MATH` (`Background Math · Not from Paper` badge) explains mathematical equations or concepts not defined inside the active PDF using plain-English symbol roles and 1-step basic math (while declining multi-step symbolic proofs/derivations outside 2B reliability, and continuing to abstain on unrelated non-math off-paper topics).




