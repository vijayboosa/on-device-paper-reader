# On-Device Scientific Paper Reader

An offline-first Android application (BITS Pilani project) that converts scientific PDFs into faithful Markdown—preserving **exact page numbers, heading hierarchy, table structures, and figure/graph positions**—and runs on-device LLMs and embeddings locally on flagship mobile devices.

## Key Capabilities

- **Full PDF → Markdown Conversion (On-Device, ~6.4 s for 15 pages on Pixel 10)**
  - **Exact Page Numbers:** Preserves PDF page boundaries (`<!-- page: N -->`) and `/PageLabels`, stripping repeating running headers and footers.
  - **Exact Heading Hierarchy (`#` – `####`):** 3-signal fusion combining PDF `/Outlines` (bookmarks), document-wide font-size/weight/italic profiling, and multi-level numbered academic section detection.
  - **Exact Table Structures (Zero Hallucinated Digits):** Uses **TATR v1.1-all INT8** (~28.7 MB ONNX, MIT) on 4-thread ARM64 XNNPACK CPU (`onnxruntime-android`) to predict rows, columns, headers, and spanning cells (`rowspan`/`colspan`), then snaps every character verbatim from the PDF text layer. Emits GFM Markdown for `1×1` tables and valid inline HTML `<table>` for merged headers.
  - **Exact Image & Vector-Graph Positions:** Captures both embedded raster XObjects and vector-drawn charts/diagrams (clustering PDF vector paths), crops them at ~200 DPI via Android's platform PDFium (`PdfRenderer`), saves them to `assets/p<N>_fig<K>.png`, and links them inline in XY-Cut++ multi-column reading order.
  - **Publisher-PDF Hardening:** Deduplicates overlapping fake-bold/overlay text layers (e.g., Elsevier Procedia Page 1) and normalizes PDF presentation ligatures (`ﬁ`, `ﬀ`, `ﬂ`, `ﬃ`, `ﬄ`).
- **Structure-Aware Parent-Child Markdown Chunking & Hybrid RAG (On-Device)**
  - Parses `document.md` directly into a lossless hierarchical tree (`Document > Section > Subsection > Atomic Blocks`) keeping every `<table>` and `![Figure](assets/...)` 100% atomic (never split mid-block) and prepending zero-cost `[Paper | Section | Page]` breadcrumbs.
  - Embeds child chunks (~250–350 tokens) with **EmbeddingGemma 2** (`embeddinggemma-2-text-270m.litertlm`, truncated via **Matryoshka 768 → 256 dims** = **51 KB** total for a 15-page paper) and fuses **Okapi BM25 + 256-dim Dense Cosine via Reciprocal Rank Fusion (`RRF, k=60`)**.
  - Expands winning child chunks via a **Hit-Centered Evidence Pack (`maxContextChars = 5,200`, `58%` primary / `36%+` secondary budget)** with deterministic **`Table N` / `Figure M` / `Section X.Y` Cross-Reference Pinning**, **Post-References Appendix Recovery**, and a compile-once **Paper Knowledge Index** (symbol/acronym glossary + pipe-compacted tables), achieving **`29 / 30` (`96.7%`) 6-paper context recall** (`10/10` tables, `6/6` figures).
- **Scientific Paper Conversational Tutor & Section-Pinned GPU KV-Cache Reuse (Build 05)**
  - **Epistemically Split Two-Zone Explanations:** Routes queries across `STRICT_FACT`, `WORKED_EXAMPLE`, `INTUITION_ANALOGY`, `COMPARE`, and `OFF_PAPER_ABSTAIN` (`ConceptExistenceGate`), rendering grounded claims under **`From the Paper`** and worked toy examples inside a tinted **`Illustrative Example · Not from Paper`** card verified by `<1 ms` `NumericGroundingVerifier` (`6/6` two-turn tutor dialogues passed on Pixel 10 GPU with `0%` false refusals and `0` ungrounded paper numbers).
  - **Stateful GPU KV-Cache Reuse:** Reuses the active `LiteRT-LM` `Conversation` across same-section follow-ups, cutting Time-to-First-Token on Pixel 10 GPU from **`2,055 ms` → `632 ms` (`3.25×` mean speedup; up to `6.82×` / `375 ms` on longer histories)**.
  - **Interactive Tutor Controls & Native 2D Math:** Mode selector `FilterChip`s (`Auto`, `Strict Facts`, `Explain + Example`), `Clear` chat, context-aware 1-tap `SuggestionChip` follow-ups, and native Jetpack Compose 2D LaTeX equation/fraction/matrix typesetting (`ScientificMathParser`, `ScientificRichText`).
  - **Universal Paper Comprehension & 2B Math Scaffolding (Build 06):** Prepending an Always-On `[Paper Thesis]` anchor to every Evidence Pack for open-ended goal questions (*"What is this trying to achieve?"*), defaulting to **non-numeric domain scenario examples** unless numeric math is requested, decomposing complex equations via 3-part anatomy + `<1 ms` `[Equation Operator Guide]` + `BasicArithmeticVerifier`, disclosing offline boundaries on live-2026 temporal queries (`Offline Scope · Pre-Live Web`), and explaining off-paper mathematical formulas via basic intuition (`Background Math · Not from Paper`).
- **Unified 4-Tab Offline Reader UI & Persistent Paper Library**
  - **One-Click `Import PDF`:** Converts PDF → Markdown, chunks AST, embeds with `EmbeddingGemma 2`, and persists everything in SQLite (`DB_VERSION = 2`) for `<200 ms` reload across app restarts.
  - **4 Tabs:** **Library** (manage saved papers + summary status), **Chat** (grounded Q&A with `[Section · Page N]` citation badges, selectable text, & inline figure thumbnails), **Summary** (section-by-section & whole-paper synthesis from the clean Markdown AST), and **Document** (monospace Markdown viewer + cropped figure gallery with one-tap *"Explain with Gemma"*).
  - **Cross-Flagship Resilience:** Automatic `Backend.GPU()` → `Backend.CPU()` fallback for both Gemma 4 E2B and EmbeddingGemma 2 if a flagship GPU driver rejects initialization.
- **On-Device LLM & Multimodal Reasoning (`LiteRT-LM`)**
  - Runs **Gemma 4 E2B** (`gemma-4-E2B-it.litertlm`, ~2.58 GB, downloaded on demand—never packed in the APK) on GPU for streaming paper summaries, grounded Q&A, and figure explanation.

---

## App Screenshots (Builds 03–05 — Pixel 10)

Live captures from **Google Pixel 10 (`frankel`, Android 17)** running fully offline on `arXiv:1706.03762`. See **[docs/BUILD_PROGRESS.md](docs/BUILD_PROGRESS.md)** for the full build-by-build visual changelog (including Build 04 Two-Tier Smart Summary and Build 05 Two-Zone Scientific Tutor + Warm KV-Cache) and capture instructions.

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/build-03-unified-reader/01-library.png" width="150" alt="Offline Library" /><br /><sub><b>1. Library</b></sub></td>
    <td align="center"><img src="docs/screenshots/build-03-unified-reader/02-document-figures.png" width="150" alt="Document and Figures" /><br /><sub><b>2. Document &amp; Figures</b></sub></td>
    <td align="center"><img src="docs/screenshots/build-04-smart-summary/01-quick-summary.png" width="150" alt="Build 04 Quick Summary" /><br /><sub><b>3. Quick Summary</b></sub></td>
    <td align="center"><img src="docs/screenshots/build-05-scientific-tutor/02-two-zone-worked-example-warm-kv.png" width="150" alt="Build 05 Two-Zone Worked Example" /><br /><sub><b>4. Two-Zone Tutor (Warm KV)</b></sub></td>
    <td align="center"><img src="docs/screenshots/build-05-scientific-tutor/03-off-paper-guardrail-abstention.png" width="150" alt="Build 05 Off-Paper Guardrail" /><br /><sub><b>5. Off-Paper Guardrail</b></sub></td>
  </tr>
</table>

---

## System Architecture

```mermaid
flowchart LR
    PDF["Scientific PDF"] --> DOM["PDF DOM Extractor<br/>(PdfBox-Android: glyphs, fonts,<br/>outlines, rules, images, paths)"]
    PDF --> REND["Platform PDFium<br/>(Android PdfRenderer)<br/>200-DPI Region Crops"]
    DOM --> CLEAN["Publisher Cleanup<br/>(Overlap dedup + ligatures +<br/>header/footer stripping)"]
    CLEAN --> REG["Region & Heading Detector<br/>(Outlines + font tiers +<br/>caption/rule anchors)"]
    REND --> TATR["TATR v1.1 INT8 ONNX<br/>(28.7 MB, 4-thread XNNPACK)<br/>Rows / Cols / Spans"]
    TATR --> SNAP["Verbatim PDF Word Snap<br/>(0 hallucinated digits)"]
    REND --> FIGS["Cropped Figure PNGs<br/>(assets/pN_figK.png)"]
    REG --> ORDER["XY-Cut++ Reading Order"]
    SNAP --> ORDER
    FIGS --> ORDER
    ORDER --> MD["document.md + assets/<br/>(Pages, Headings, Tables, Figures)"]
    MD --> RAG["On-Device RAG & LLM<br/>(EmbeddingGemma 2 + Gemma 4 E2B<br/>via LiteRT-LM)"]
```

---

## Measured Benchmarks

### 1. Real Hardware — Google Pixel 10 (`frankel`, Tensor G5, Android 17, `arm64-v8a`)
Full 15-page conversion of *Attention Is All You Need* (`arXiv:1706.03762`, 4 tables, 3 figures, 32 headings):

| Stage | Pixel 10 Measured | Notes |
|---|---|---|
| **End-to-end (entire 15-page paper)** | **6.36 s** (`6,356 ms`) | Geometry + ONNX + 4 tables + 3 figures + `.md` write |
| PDF DOM extraction (`PdfBox-Android`, 15 pages) | `3,789 ms` | Chars, fonts, outlines, rules, raster + vector paths |
| `TATR v1.1 INT8` ONNX load | `315 ms` | 28.7 MB model, 4-thread ARM64 XNNPACK CPU |
| Table cropping (`PdfRenderer`, 4 tables) | **`24 ms` total** (`5–8 ms`/table) | Hardware PDFium tile render |
| **Table structure inference (`TATR INT8`, 4 tables)** | **`930 ms` total (`232 ms` avg)** | `[232, 237, 258, 203] ms` |
| Figure cropping & PNG export (`PdfRenderer`, 3 figs) | **`225 ms` total** | Raster + vector-cluster crops |
| **Peak memory** | **`184 MB` total PSS** | `38 MB` native PSS, `21 MB` Dalvik PSS |

### 2. Step 2 On-Device Hybrid RAG — Google Pixel 10 (`1706.03762`, 27 sections, 51 chunks)

| Stage | Pixel 10 Measured | Notes |
|---|---|---|
| Markdown AST Parent-Child chunking | **`69 ms`** | 44 prose + 4 atomic tables + 3 atomic figures |
| Pure-Kotlin Okapi BM25 index build | **`273 ms`** | Identifier-preserving scientific tokenizer |
| `EmbeddingGemma 2` load (GPU) | `2.22 s` | `embeddinggemma-2-text-270m.litertlm` |
| Embed all 51 chunks (Matryoshka 256-dim) | **`9.68 s`** (`189 ms`/chunk) | Compact table view respects 1,024-token `.litertlm` cap |
| Vector storage footprint (256-dim `float32`) | **`51 KB`** (`52,224` bytes) | 3× smaller than 768-dim |
| SQLite save / reload round-trip | **`64 ms` / `169 ms`** | Standard SQLite tables (no FTS5 dependency; Android + iOS) |
| Live hybrid query (embed + BM25 + 256d + RRF + expand) | **`113 ms` + `9.5 ms`** | **9/10** exact factual recall on real 10-query suite (10/10 BM25 JVM); routes Figure 1 straight to `assets/p3_fig1.png` |

### 3. Step 4 Multi-Paper Evaluation & Ablation Suite (Pixel 10, 6 Papers / 114 Pages)
Evaluated `1706.03762`, `1512.03385`, `1810.04805`, `2106.09685`, `1412.6980`, and `2305.09617` end-to-end on Pixel 10 (see **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**):
- **PDF → Markdown (`114` pages):** `40.19 s` total (`352.5 ms/page`, `189–353 MB` PSS, `39/39` detected tables routed through `TATR INT8`).
- **Table Extraction Ablation (`10` LaTeX truth tables):** `TATR INT8 + PDF snap` improves cell accuracy from `0.177` (`rules`) → `0.300` overall (`0.018` → **`0.929`** on BERT Table 6), `0.991` number recall, **`0` invented numbers**.
- **7-Arm Retrieval Ablation (`30` queries):** `ast_hybrid_256` lifts context recall from `0.500` (`flat_section_dense768`) → **`0.767`** (`0.929` prose, `0.792` MRR) with zero-loss Matryoshka 768→256d truncation (`64 KB` vs `192 KB`/paper), while `ast_bm25` achieves `0.767` Top-1 / `0.844` MRR.
- **Gemma 4 E2B Grounded Q&A & Quick Summary:** `13/15` (`86.7%`) answer accuracy conditioned on retrieved context, **`3/3` (`100%`)** unanswerable refusal accuracy, `6.33 s` mean QA latency, and `33.2 s` mean Quick Summary across all 6 papers (`0` `"Not stated."` lines).
- **Build 05 Evidence-Pack Hardening, Conversational Tutor & Warm GPU KV-Cache (`Pixel10TutorAndKvCacheEvalTest`):**
  - **6-Paper 30-Query Context Recall:** Lifted from `0.767` (`23/30`) → **`0.967` (`29/30`, `+20.0 pts`)** (`table: 0.500 → 1.000 [10/10]`, `figure: 0.833 → 1.000 [6/6]`, `prose: 0.929 [13/14]`) while shrinking mean prompt size by `29%` (`4,616` chars).
  - **Multi-Turn Scientific Tutor (`12` GPU turns across 6 papers):** **`6/6` (`100%`)** two-zone worked-example / analogy follow-ups passed (`0%` false refusal rate, **`0` ungrounded paper numbers**), **`3/3` (`100%`)** off-paper traps abstained cleanly, and **Warm GPU KV-Cache reuse cut Time-to-First-Token from `2,055 ms → 632 ms` (`3.25×` mean speedup; up to `6.82×` / `375 ms`)**.

### 4. Table Extraction Accuracy (`1706.03762`, 4 tables vs. LaTeX Ground Truth)

| Arm | Model Size | Speed / Table | `num_recall` | `num_invented` | Grids Produced |
|---|---|---|---|---|---|
| `rules` (geometric floor) | 0 MB | ~2 ms | `0.979` | **0** | Broken columns (`0/4` shapes, Table 2 `0.083` cell acc) |
| **`tatr` (TATR v1.1 INT8 + PDF snap)** | **28.7 MB** | **102 ms** (Mac) / **232 ms** (Pixel 10) | **`0.997`** | **0** | `5×4`, `12×5` (spans), `21×13` (spans), `13×3` |

### 5. Cross-Flagship Compatibility
The PDF → Markdown stack runs on **4-thread ARM64 XNNPACK CPU** (`onnxruntime-android`) and standard Android `PdfRenderer` (`minSdk 24`, `targetSdk 36`), avoiding SoC-specific NPU/GPU delegate fragmentation across **Pixel 9/10 (Tensor G4/G5)**, **Galaxy S24/S25/S26 & OnePlus/Xiaomi (Snapdragon 8 Gen 3 / 8 Elite)**, and **MediaTek Dimensity 9300/9400+** flagships while leaving full RAM available for Gemma 4 E2B.

---

## Repository Structure

```text
.
├── app/                                 # Android app (Kotlin, Jetpack Compose, LiteRT-LM, ONNX Runtime)
│   ├── src/main/java/com/bits/paper/
│   │   ├── pdf2md/                      # Pure-Kotlin PDF->MD engine, TATR post-processor, Android adapters
│   │   ├── rag/                         # Pure-Kotlin Markdown AST chunker, BM25 + Matryoshka 256d RRF, SQLite store
│   │   ├── ChatScreen.kt / ChatViewModel.kt
│   │   ├── ModelDownloader.kt / ModelDownloadService.kt
│   │   ├── SectionSplitter.kt / SectionRetriever.kt
│   │   └── PdfExtractor.kt / PdfFigureExtractor.kt
│   ├── src/test/                        # JVM unit tests (headings, XY-Cut++, TATR snap, publisher dedup)
│   └── src/androidTest/                 # On-device Pixel 10 & multi-paper ablation test suite
├── bench/
│   ├── tables/                          # Reproducible Python table benchmark harness (LaTeX truth, rules, TATR)
│   └── eval/                            # Multi-paper evaluation queries, table ablation script & result JSON/CSVs
├── scripts/
│   └── capture_build_screenshots.sh     # Repeatable ADB screencap tool for BUILD_PROGRESS.md
├── train/                               # LoRA fine-tuning (Gemma 4 E2B) & evaluation scripts
└── docs/
    ├── BENCHMARKS.md                    # Step 4 multi-paper empirical benchmarks & ablation tables
    ├── BUILD_PROGRESS.md                # Chronological build progress journal & visual verification
    ├── screenshots/                     # Per-build Android UI captures (e.g., build-03-unified-reader/)
    ├── DECISIONS.md                         # Architecture Decision Log (ADR-001 through ADR-006)
    ├── ROADMAP.md                           # Completed milestones & evaluation roadmap
    ├── PDF_TO_MARKDOWN_ARCHITECTURE.md      # Step 1 flagship PDF->Markdown architecture report
    ├── CHUNKING_AND_RETRIEVAL.md            # Step 2 chunking & hybrid retrieval design (Android + optional iOS)
    ├── CONVERSATIONAL_TUTOR_ARCHITECTURE.md # Build 05 two-zone scientific tutor, warm KV-cache & glossary design
    ├── UNIVERSAL_COMPREHENSION_AND_2B_MATH.md # Build 06 open-ended comprehension, non-numeric examples & 2B math scaffolding
    └── HEADINGS.md                          # Section heading detection rules
```

---

## Build, Test & Run

### Prerequisites
- Android Studio / JDK 17+ (`JAVA_HOME` set)
- Android SDK 36 (`compileSdk = 36`, `minSdk = 24`)
- Flagship Android device with USB debugging (12 GB+ RAM recommended for Gemma 4 E2B)

### Build & Unit Tests
```bash
./gradlew testDebugUnitTest
./gradlew assembleDebug
```

### Install on a Connected Device
```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```
Open the app and tap **`Import PDF`** to convert any PDF on your phone, extract tables & figures, and index it into your persistent offline library (the ~28.7 MB TATR INT8 model downloads automatically on first run into app-private storage, with automatic geometric fallback if offline). Converted outputs (`document.md` + `assets/*.png`) are saved to `filesDir/converted/` and indexed in SQLite for instant reopening across restarts.

### Run the Laptop Table Benchmark
```bash
python3 -m venv bench/.venv
bench/.venv/bin/pip install -r bench/tables/requirements.txt onnxruntime numpy pillow
bench/.venv/bin/python bench/tables/fetch.py 1706.03762
bench/.venv/bin/python bench/tables/latex_tables.py 1706.03762
bench/.venv/bin/python bench/tables/crop.py 1706.03762
bench/.venv/bin/python bench/tables/arm_rules.py 1706.03762
bench/.venv/bin/python bench/tables/score.py 1706.03762 rules
bench/.venv/bin/python -m unittest bench/tables/test_bench.py
```

---

## Architecture Documentation & Roadmap
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md):** Full Step 4 multi-paper evaluation (6 papers, 114 pages), 7-arm retrieval ablation, table ablation, and Gemma 4 E2B Q&A/summary benchmarks on Pixel 10.
- **[docs/BUILD_PROGRESS.md](docs/BUILD_PROGRESS.md):** Chronological build changelog with live Pixel 10 screenshots and UI proof per build stage.
- **[docs/DECISIONS.md](docs/DECISIONS.md):** Complete Architecture Decision Log (ADR-001 through ADR-006) documenting every technology choice, rejected alternative, and measured benchmark.
- **[docs/ROADMAP.md](docs/ROADMAP.md):** Completed milestones and optional extension plan.
- **[docs/PDF_TO_MARKDOWN_ARCHITECTURE.md](docs/PDF_TO_MARKDOWN_ARCHITECTURE.md):** Deep-dive on the flagship PDF → Markdown architecture (Step 1 — implemented & verified on Pixel 10).
- **[docs/CHUNKING_AND_RETRIEVAL.md](docs/CHUNKING_AND_RETRIEVAL.md):** Step 2 — Structure-Aware Parent-Child Markdown Chunking + Breadcrumb Context + Matryoshka 256-dim EmbeddingGemma 2 + Hybrid BM25/Dense RRF retrieval (implemented & verified on Pixel 10; pure-Kotlin core ready for Android flagships + optional iOS).
- **[docs/CONVERSATIONAL_TUTOR_ARCHITECTURE.md](docs/CONVERSATIONAL_TUTOR_ARCHITECTURE.md):** Build 05 — Epistemically Split Two-Zone Scientific Paper Tutor, Section-Pinned GPU KV-Cache Reuse, Compile-Once Paper Knowledge Index & Hit-Centered Evidence Pack.
- **[docs/UNIVERSAL_COMPREHENSION_AND_2B_MATH.md](docs/UNIVERSAL_COMPREHENSION_AND_2B_MATH.md):** Build 06 — Universal Paper Comprehension, Concept-Matched Non-Numeric Examples, Temporal Honesty & 2B Mathematical Scaffolding.
