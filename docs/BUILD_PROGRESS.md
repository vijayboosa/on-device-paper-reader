# Build Progress & Visual Verification Journal

This journal records each milestone build of the **On-Device Scientific Paper Reader** with measured on-device verification and live Android screenshots from our flagship test device (**Google Pixel 10, `frankel`, Android 17 / API 37**). It provides a chronological visual trail of UI additions, architectural upgrades, and working on-device execution for BITS Pilani project evaluation.

---

## Screenshot Capture Convention

All build screenshots are stored under `screenshots/<build-id>/` next to this document:

```text
screenshots/
└── build-03-unified-reader/
    ├── 01-library.png              # Persistent SQLite v2 offline paper library
    ├── 02-document-figures.png     # Extracted figure carousel + verbatim Markdown + page markers
    ├── 03-chat-cited-qa.png        # Hybrid RAG Q&A with [Section · Page] badge & Gemma 4 E2B answer
    ├── 04-chat-figure-explain.png  # Multimodal Vision ("Explain with Gemma") on cropped Figure 1
    └── 05-summary.png              # Structured whole-paper synthesis from clean Markdown AST
```

### Capturing a New Build State

With an Android device connected over ADB (`USB debugging` enabled, screen unlocked on the target view):

```bash
./scripts/capture_build_screenshots.sh <build-id> <shot-name> [device-serial]

# Example for Build 04:
./scripts/capture_build_screenshots.sh build-04-dark-mode 01-library
```

The script automatically detects `adb`, writes a lossless PNG via `adb exec-out screencap -p`, validates the PNG header and pixel dimensions, and prints a ready-to-paste `<img>` snippet for the build entry below. Every screenshot is visually inspected before committing so no blank states, obscured keyboards, or personal notifications are archived.

---

## Chronological Build Log

### Build 01 — On-Device LLM Foundation (Baseline, Pre-Screenshot Archival)

- **Scope:** Initial Android project setup and `LiteRT-LM` (`com.google.ai.edge.litertlm:litertlm-android:0.18.0`) runtime integration prior to structured Markdown conversion and screenshot archival.
- **Capabilities Established:**
  - Resumable foreground downloader (`ModelDownloader`, `ModelDownloadService`) pulling `gemma-4-E2B-it.litertlm` (~2.58 GB) into app-private storage (never bundled in APK).
  - Single-owner `Engine` + streaming `Conversation.sendMessageAsync(...)` lifecycle off the main thread (`Backend.GPU()`, `libOpenCL.so` + `libvndksupport.so`).
  - Baseline raw PDF text extraction (`PdfBox-Android`), section chunking (`SectionSplitter`, `SectionRetriever`), and single-figure multimodal explanation (`PdfFigureExtractor`).

---

### Build 02 — Flagship PDF → Markdown & Structure-Aware Hybrid RAG Engine

- **Submission Commits:** `ebf75f6` (Step 1: PDF → Markdown + TATR ONNX) → `d5bf463` (Step 2: Parent-Child AST + Hybrid RAG)
- **Test Device:** Google Pixel 10 (`frankel`, Tensor G5, Android 17, `arm64-v8a`)
- **Capabilities Added:**
  - **On-Device PDF → Markdown Pipeline (`com.bits.paper.pdf2md`):**
    - Preserves `<!-- page: N -->` markers, multi-level heading hierarchy (3-signal fusion: PDF `/Outlines`, font-size/weight/italic profiling, numbered sections), and multi-column **XY-Cut++** reading order.
    - **Zero-Hallucination Tables:** Runs **TATR v1.1 INT8 ONNX** (28.7 MB) on 4-thread ARM64 XNNPACK CPU (`onnxruntime-android`) and snaps verbatim PDF word spans (`0.997` numeric recall, `0` invented digits on `1706.03762`).
    - **Figure & Vector-Graph Cropping:** Captures embedded rasters and vector-drawn charts via `PdfRenderer` (~200 DPI) into `assets/p<N>_fig<K>.png`.
    - **Publisher Hardening:** Overlapping fake-bold/layer deduplication and presentation ligature expansion (`ﬁ`, `ﬀ`, `ﬂ`, `ﬃ`, `ﬄ`).
  - **Structure-Aware Parent-Child Markdown RAG (`com.bits.paper.rag`):**
    - Parses `document.md` into an AST keeping tables and figures atomic, prepending `[Title | Section | Page]` breadcrumbs.
    - Combines **Matryoshka 256-dim `EmbeddingGemma 2`** (`embeddinggemma-2-text-270m.litertlm`, **51 KB** vector footprint for 51 chunks) with pure-Kotlin **Okapi BM25** via **Reciprocal Rank Fusion (`k=60`)** and O(1) parent-section + figure expansion.
    - Portable SQLite schema without `FTS5` dependency (Android API 24–37+ and iOS compatible).
- **Measured Benchmarks (Pixel 10, 15-page `arXiv:1706.03762`):**
  - Full PDF → Markdown conversion: **`6.36 s`** (`232 ms`/table avg, **`184 MB`** peak total PSS).
  - AST chunking + 51-chunk 256-dim embedding: **`69 ms`** + **`9.68 s`** (`113 ms` query embed + `9.5 ms` hybrid search).
  - SQLite save / reload round-trip: **`64 ms`** / **`169 ms`**.
  - On-device 10-query scientific benchmark recall: **9/10** exact section retrieval (10/10 JVM BM25).

---

### Build 03 — Unified 4-Tab Offline Reader, Persistent Library & GPU→CPU Fallback (Current)

- **Date:** `2026-12-09`
- **Submission Baseline Commit:** `6f813dd`
- **Device & Build:** Google Pixel 10 (`frankel`, Tensor G5, `1080×2424`, Android 17 / API 37), Debug APK (`./gradlew assembleDebug`)
- **Verification:**
  - `./gradlew testDebugUnitTest assembleDebug assembleDebugAndroidTest` — **PASS** (`0` compiler/deprecation warnings)
  - Connected Pixel 10 `connectedDebugAndroidTest` — **3/3 passed** (`OK (3 tests)` in `21.37 s`)
  - Cold app launch (`MainActivity`) — **`571 ms`**, zero crashes (`Gemma 4 E2B · GPU ready`)
  - Live interactive E2E run on `arXiv:1706.03762` (*Attention Is All You Need*): cited BLEU lookup (`28.4`, Page 8), multimodal Figure 1 explanation (Page 3), and full 27-section AST paper summary persisted to SQLite.

#### What Changed in This Build
- Upgraded `SqliteHybridStore` to `DB_VERSION = 2` (`summary TEXT`, `SavedPaperMeta`, `listPapers()`, `loadPaper()`, `updateSummary()`, `deletePaper()`).
- Upgraded `ChatScreen` from a single-screen text box to a **Material 3 `PrimaryTabRow` 4-tab layout** (`Library`, `Chat`, `Summary`, `Document`) with `SelectionContainer` text selection and one-tap Clipboard `Copy`.
- Added **Cropped Figure Gallery** (`LazyRow` + async `BitmapFactory` decoding) in the `Document` tab with one-tap **"Explain with Gemma"** multimodal routing.
- Added `[Title > Section > Subsection (Page N)]` citation badges and inline figure thumbnails directly in `Chat` assistant bubbles.
- Added automatic **`Backend.GPU()` → `Backend.CPU()`** fallback (without calling `close()` after a failed `initialize()`) for both Gemma 4 E2B and EmbeddingGemma 2 across diverse flagship SoCs.

#### Build 03 Visual Walkthrough (Live Pixel 10 Captures)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="screenshots/build-03-unified-reader/01-library.png" width="220" alt="Build 03 Library Tab" /><br />
      <b>1. Offline Paper Library</b><br />
      <sub>Persistent SQLite v2 library showing <code>1706.03762</code> stats (15 pages, 27 sections, 4 tables, 3 figures), <code>Hybrid BM25+256d</code> badge, one-tap Open/Delete, and <code>Gemma 4 E2B · GPU ready</code>.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-03-unified-reader/02-document-figures.png" width="220" alt="Build 03 Document Tab" /><br />
      <b>2. Document &amp; Cropped Figure Gallery</b><br />
      <sub>Horizontal gallery of TATR/PDFium cropped figures (<i>Page 3 · Figure 1</i>, <i>Page 4 · Figure 2</i>) with <i>Explain with Gemma</i> triggers and verbatim Markdown with <code>&lt;!-- page: 1 --&gt;</code> anchors.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-03-unified-reader/03-chat-cited-qa.png" width="220" alt="Build 03 Cited Chat QA" /><br />
      <b>3. Grounded Hybrid RAG Q&amp;A</b><br />
      <sub>Live query on <i>Transformer (big)</i> BLEU score retrieves Section 6.1 verbatim (<code>28.4</code> on WMT 2014 En-De) with clickable <code>Copy</code> and <code>[... &gt; 6.1 Machine Translation (Page 8)]</code> citation badge.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="33%">
      <img src="screenshots/build-03-unified-reader/04-chat-figure-explain.png" width="220" alt="Build 03 Multimodal Figure Explain" /><br />
      <b>4. Multimodal Vision Figure Explanation</b><br />
      <sub>Tapping <i>Explain with Gemma</i> feeds the cropped Figure 1 PNG directly to Gemma 4 E2B on GPU, displaying the inline figure thumbnail, <code>Page 3</code> badge, and architecture explanation.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-03-unified-reader/05-summary.png" width="220" alt="Build 03 AST Summary Tab" /><br />
      <b>5. AST Paper Synthesis &amp; Persistence</b><br />
      <sub>Structured whole-paper synthesis (<i>Problem / Method / Result / Limitation</i>) generated offline from clean Markdown AST sections and saved back to SQLite (<code>Summary saved to library.</code>).</sub>
    </td>
    <td align="center" width="33%">
      <!-- Reserved for future shot or notes -->
      <b>Build 03 Verification Summary</b><br />
      <sub>• Zero cloud API calls during inference<br/>• Total APK + model separation respected<br/>• 5 native <code>1080×2424</code> Pixel 10 captures archived</sub>
    </td>
  </tr>
</table>

---

## Template for Future Builds (Build 04+)

Copy this block whenever UI options, navigation flows, or core features are added or updated:

```markdown
### Build NN — <Short Title>

- **Date:** `YYYY-MM-DD`
- **Commit:** `<short-sha>`
- **Device & Build:** `<Device Model> (<Android Version>)`, `<gradle variant>`
- **Verification:** `<unit tests / androidTest / manual flows passed>`

#### What Changed in This Build
- <UI change or new option added>
- <Backend / latency / accuracy improvement>

#### Visual Walkthrough
| State | Screenshot | Notes |
|---|---|---|
| <Screen 1> | <img src="screenshots/build-NN-<slug>/01-<name>.png" width="220" /> | <What this state demonstrates> |
```
