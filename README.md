# On-Device Scientific Paper Reader

An offline-first Android application (BITS Pilani project) that converts scientific PDFs into faithful Markdown—preserving **exact page numbers, heading hierarchy, table structures, and figure/graph positions**—and runs on-device LLMs and embeddings locally on flagship mobile devices.

## Key Capabilities

- **Full PDF → Markdown Conversion (On-Device, ~6.4 s for 15 pages on Pixel 10)**
  - **Exact Page Numbers:** Preserves PDF page boundaries (`<!-- page: N -->`) and `/PageLabels`, stripping repeating running headers and footers.
  - **Exact Heading Hierarchy (`#` – `####`):** 3-signal fusion combining PDF `/Outlines` (bookmarks), document-wide font-size/weight/italic profiling, and multi-level numbered academic section detection.
  - **Exact Table Structures (Zero Hallucinated Digits):** Uses **TATR v1.1-all INT8** (~28.7 MB ONNX, MIT) on 4-thread ARM64 XNNPACK CPU (`onnxruntime-android`) to predict rows, columns, headers, and spanning cells (`rowspan`/`colspan`), then snaps every character verbatim from the PDF text layer. Emits GFM Markdown for `1×1` tables and valid inline HTML `<table>` for merged headers.
  - **Exact Image & Vector-Graph Positions:** Captures both embedded raster XObjects and vector-drawn charts/diagrams (clustering PDF vector paths), crops them at ~200 DPI via Android's platform PDFium (`PdfRenderer`), saves them to `assets/p<N>_fig<K>.png`, and links them inline in XY-Cut++ multi-column reading order.
  - **Publisher-PDF Hardening:** Deduplicates overlapping fake-bold/overlay text layers (e.g., Elsevier Procedia Page 1) and normalizes PDF presentation ligatures (`ﬁ`, `ﬀ`, `ﬂ`, `ﬃ`, `ﬄ`).
- **On-Device LLM & Multimodal Reasoning (`LiteRT-LM`)**
  - Runs **Gemma 4 E2B** (`gemma-4-E2B-it.litertlm`, ~2.58 GB, downloaded on demand—never packed in the APK) on GPU for streaming paper summaries, grounded Q&A, and figure explanation.
  - Runs **EmbeddingGemma 2** (`embeddinggemma-2-text-270m.litertlm`, ~165 MB) for local section retrieval.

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

### 2. Table Extraction Accuracy (`1706.03762`, 4 tables vs. LaTeX Ground Truth)

| Arm | Model Size | Speed / Table | `num_recall` | `num_invented` | Grids Produced |
|---|---|---|---|---|---|
| `rules` (geometric floor) | 0 MB | ~2 ms | `0.979` | **0** | Broken columns (`0/4` shapes, Table 2 `0.083` cell acc) |
| **`tatr` (TATR v1.1 INT8 + PDF snap)** | **28.7 MB** | **102 ms** (Mac) / **232 ms** (Pixel 10) | **`0.997`** | **0** | `5×4`, `12×5` (spans), `21×13` (spans), `13×3` |

### 3. Cross-Flagship Compatibility
The PDF → Markdown stack runs on **4-thread ARM64 XNNPACK CPU** (`onnxruntime-android`) and standard Android `PdfRenderer` (`minSdk 24`, `targetSdk 36`), avoiding SoC-specific NPU/GPU delegate fragmentation across **Pixel 9/10 (Tensor G4/G5)**, **Galaxy S24/S25/S26 & OnePlus/Xiaomi (Snapdragon 8 Gen 3 / 8 Elite)**, and **MediaTek Dimensity 9300/9400+** flagships while leaving full RAM available for Gemma 4 E2B.

---

## Repository Structure

```text
.
├── app/                                 # Android app (Kotlin, Jetpack Compose, LiteRT-LM, ONNX Runtime)
│   ├── src/main/java/com/bits/paper/
│   │   ├── pdf2md/                      # Pure-Kotlin PDF->MD engine, TATR post-processor, Android adapters
│   │   ├── ChatScreen.kt / ChatViewModel.kt
│   │   ├── ModelDownloader.kt / ModelDownloadService.kt
│   │   ├── SectionSplitter.kt / SectionRetriever.kt
│   │   └── PdfExtractor.kt / PdfFigureExtractor.kt
│   ├── src/test/                        # JVM unit tests (headings, XY-Cut++, TATR snap, publisher dedup)
│   └── src/androidTest/                 # On-device flagship instrumentation benchmark
├── bench/tables/                        # Reproducible Python table benchmark harness (LaTeX truth, rules, TATR)
├── train/                               # LoRA fine-tuning (Gemma 4 E2B) & evaluation scripts
└── docs/
    ├── DECISIONS.md                     # Architecture Decision Log (ADR-001, ADR-002)
    ├── PDF_TO_MARKDOWN_ARCHITECTURE.md  # Step 1 flagship PDF->Markdown architecture report
    ├── CHUNKING_AND_RETRIEVAL.md        # Step 2 chunking & hybrid retrieval design (Android + optional iOS)
    └── HEADINGS.md                      # Section heading detection rules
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
Open the app and tap **`Convert PDF to Markdown`** to convert any PDF on your phone (the ~28.7 MB TATR INT8 model downloads automatically on first run into app-private storage, with automatic geometric fallback if offline). Converted outputs (`document.md` + `assets/*.png`) are saved to `filesDir/converted/`.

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
- **[docs/DECISIONS.md](docs/DECISIONS.md):** Complete Architecture Decision Log documenting every technology choice, rejected alternative, and measured benchmark.
- **[docs/PDF_TO_MARKDOWN_ARCHITECTURE.md](docs/PDF_TO_MARKDOWN_ARCHITECTURE.md):** Deep-dive on the flagship PDF → Markdown architecture (Step 1 — implemented & verified on Pixel 10).
- **[docs/CHUNKING_AND_RETRIEVAL.md](docs/CHUNKING_AND_RETRIEVAL.md):** Next milestone — Structure-Aware Parent-Child Markdown Chunking + Breadcrumb Context + Matryoshka 256-dim EmbeddingGemma 2 + Hybrid BM25/Dense RRF retrieval (Step 2, designed for Android flagships + optional iOS).
