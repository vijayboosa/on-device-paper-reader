# Build Progress & Visual Verification Journal

This journal records each milestone build of the **On-Device Scientific Paper Reader** with measured on-device verification and live Android screenshots from our flagship test device (**Google Pixel 10, `frankel`, Android 17 / API 37**). It provides a chronological visual trail of UI additions, architectural upgrades, and working on-device execution for BITS Pilani project evaluation.

---

## Screenshot Capture Convention

All build screenshots are stored under `screenshots/<build-id>/` next to this document:

```text
screenshots/
├── build-03-unified-reader/
│   ├── 01-library.png                          # Persistent SQLite v2 offline paper library
│   ├── 02-document-figures.png                 # Extracted figure carousel + verbatim Markdown + page markers
│   ├── 03-chat-cited-qa.png                    # Hybrid RAG Q&A with [Section · Page] badge & Gemma 4 E2B answer
│   ├── 04-chat-figure-explain.png              # Multimodal Vision ("Explain with Gemma") on cropped Figure 1
│   └── 05-summary.png                          # Structured whole-paper synthesis from clean Markdown AST
├── build-04-smart-summary/
│   ├── 01-quick-summary.png                    # Single-pass 21.8s Executive Quick Summary (TL;DR / Results)
│   ├── 02-section-notes-expanded.png           # Collapsible per-section bullet notes with page ranges
│   └── 03-library-summarized.png               # Persistent SQLite v2 Summarized badge
└── build-05-scientific-tutor/
    ├── 01-turn1-grounded-followup-chips.png    # Mode FilterChips + Turn 1 answer + 1-tap follow-up chips
    ├── 02-two-zone-worked-example-warm-kv.png  # Two-Zone From the Paper + tinted Illustrative Example + Warm KV
    └── 03-off-paper-guardrail-abstention.png   # ConceptExistenceGate Off-Paper Check abstention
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

### Build 03 — Unified 4-Tab Offline Reader, Persistent Library & GPU→CPU Fallback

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

### Build 04 — Two-Tier Smart Summary: Quick Summary & Collapsible Section Notes

- **Date:** `2026-12-09`
- **Device & Build:** Google Pixel 10 (`frankel`, Tensor G5, `1080×2424`, Android 17 / API 37), Debug APK (`./gradlew assembleDebug`)
- **Verification:**
  - `./gradlew testDebugUnitTest assembleDebug` — **PASS** (`0` warnings; includes 4 unit tests in `PaperSummaryBuilderTest`)
  - Live interactive Pixel 10 run on `arXiv:1706.03762`:
    - **`Quick Summary` (Tier 1):** Completed in **`21.8 s`** (single Gemma 4 E2B GPU pass — **~10× faster** than Build 03's ~4-minute all-subsection loop), outputting **TL;DR**, **Key Contributions**, and **Main Results** (`28.4 BLEU`, `41.8 BLEU`, `3.5 days on eight GPUs`) with **zero `"Not stated."` noise**.
    - **`Section Notes` (Tier 2):** Merged 27 raw subsections into `13` clean top-level/figure-grouped sections (dropping preambles, title/author block, and `References`), completing in **`125.4 s`** and persisting both tiers cleanly in SQLite (`Summary` + `Summarized` library badge).

#### What Changed in This Build
- Added pure-Kotlin `PaperSummaryBuilder` + `PaperSummaryCodec` (`com.bits.paper.rag`) to strip boilerplate (`Document` preamble, title/author block, `References`, `Acknowledgments`), merge nested subsections (`3.1`, `3.2.1` → `3 Model Architecture`), compact verbose HTML `<table>` tags into pipe text while keeping exact numbers, and prioritize `Abstract + Results + Conclusion + Method` for the fast executive pass.
- Replaced rigid `Problem / Method / Result / Limitation` `"Not stated."` repetition with clean **`TL;DR / Key Contributions / Main Results`** formatting (`Quick Summary`) plus **2–3 concise bullet notes per section** (`Section Notes`).
- Upgraded `SummaryTab` UI (`ChatScreen.kt`) with dual action buttons (`Quick Summary` / `Refresh Summary` and `Section Notes` / `Refresh Notes`), a styled Executive Summary Card, and **collapsible per-section cards** (`Expand all` / `Collapse all` + auto-expand during live streaming).
- Persisted both summary tiers in `SqliteHybridStore` (`documents.summary TEXT`, keeping `DB_VERSION = 2`) with backwards-compatible legacy fallback.

#### Build 04 Visual Walkthrough (Live Pixel 10 Captures)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="screenshots/build-04-smart-summary/01-quick-summary.png" width="220" alt="Build 04 Quick Summary" /><br />
      <b>1. Fast Executive Quick Summary (21.8 s)</b><br />
      <sub>Single-pass AST summary rendering bold <i>TL;DR</i>, <i>Key Contributions</i>, and <i>Main Results</i> (<code>28.4 BLEU</code>, <code>41.8 BLEU</code>) with zero <code>Not stated.</code> clutter.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-04-smart-summary/02-section-notes-expanded.png" width="220" alt="Build 04 Collapsible Section Notes" /><br />
      <b>2. Collapsible Section Notes</b><br />
      <sub>Merged top-level sections with page ranges (<code>2 Background</code>, expanded <code>3 Model Architecture · pp. 2-6</code>, <code>4 Why Self-Attention</code>) showing 3 concise bullet takeaways.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-04-smart-summary/03-library-summarized.png" width="220" alt="Build 04 Library Summarized Badge" /><br />
      <b>3. Persistent Library Status</b><br />
      <sub>SQLite v2 paper card automatically updates with both <code>Hybrid BM25+256d</code> and <code>Summarized</code> badges for instant offline reopening.</sub>
    </td>
  </tr>
</table>

---

### Build 05 — Scientific Paper Conversational Tutor, Warm GPU KV-Cache & Evidence-Pack Engine

- **Date:** `2026-12-13`
- **Device & Build:** Google Pixel 10 (`frankel`, Tensor G5, `1080×2424`, Android 17 / API 37), Debug APK (`./gradlew assembleDebug`)
- **Verification:**
  - `./gradlew testDebugUnitTest assembleDebug assembleDebugAndroidTest` — **PASS** (`0` warnings; includes 6 new unit + real 6-paper corpus tests in `ScientificTutorAndEvidenceTest`)
  - **6-Paper 30-Query Evidence-Pack Recall (`EmbeddingGemma 2` 256d + BM25 on Pixel 10 GPU):** Jumped from **`23 / 30` (`0.767`) → `29 / 30` (`0.967`)** (`table: 0.500 → 1.000`, `figure: 0.833 → 1.000`, `prose: 0.929`) while shrinking mean prompt size by `29%` (`4,616` chars).
  - **Connected Pixel 10 GPU Benchmark (`Pixel10TutorAndKvCacheEvalTest`):** **`OK (1 test)`** — **`6 / 6` (`100%`)** two-turn pedagogical dialogues passed (`0%` false refusals, `0` ungrounded paper numbers), **`3 / 3` (`100%`)** off-paper traps abstained cleanly, and **Warm GPU KV-Cache reuse cut Time-to-First-Token from `2,055 ms → 632 ms` (`3.25×` mean speedup; up to `6.82×` / `375 ms` on longer histories)**.

#### What Changed in This Build
- **Compile-Once `PaperKnowledgeIndex` (`com.bits.paper.rag`):** Harvests paper-wide acronym definitions, symbol/hyperparameter bindings (`dmodel = 512`, `β2 = 0.999`), and `where`-clauses (`<10 ms`, `0` LLM calls), builds an O(1) `Table N` / `Figure M` / `Section X.Y` cross-reference map, and compacts verbose HTML `<table>` markup into pipe rows.
- **Hit-Centered Evidence Pack & Step 5 Hardening (`HybridRetriever`, `MarkdownDocumentChunker`, `PdfToMarkdownConverter`):** Strips pedagogical meta-words before search, boosts cross-referenced tables/figures (`+0.025f` RRF), splits the `5,200`-char context budget into a `58%` hit-centered primary window + `36%+` reserved secondary/table budget, recovers post-`References` appendix figures/tables, and preserves tight-kerning double letters (`attention`, `better`, `error`).
- **Two-Zone Scientific Tutor & Epistemic Guardrails (`ScientificTutorEngine`, `ChatScreen`):** Routes turns across `STRICT_FACT`, `WORKED_EXAMPLE`, `INTUITION_ANALOGY`, `COMPARE`, and `OFF_PAPER_ABSTAIN` (`ConceptExistenceGate`), rendering grounded claims under **`From the Paper`** and pedagogical toy examples inside a visually distinct tinted **`Illustrative Example · Not from Paper`** card verified by `<1 ms` `NumericGroundingVerifier`.
- **Section-Pinned Stateful `Conversation` KV-Cache Reuse & UX Controls (`ChatViewModel`, `ChatScreen`):** Reuses the live `LiteRT-LM` GPU `Conversation` across same-section follow-ups (`Warm KV` badge + live TTFT indicator), adds **`Auto` / `Strict Facts` / `Explain + Example`** mode `FilterChip`s, a `Clear` button, and context-aware 1-tap `SuggestionChip` follow-ups (`Simpler example`, `Toy math walkthrough`, `Intuitive analogy`, `Define symbols`, `Compare rows`).
- **Native Jetpack Compose 2D Math & Markdown Typesetting (`ScientificMathParser`, `ScientificRichText`):** Renders LaTeX equations (`$...$`, `$$...$$`), 2D stacked fractions (`\frac`), continuous radical overbars (`\sqrt`), stretchy delimiters, column-aligned 2D matrices (`pmatrix` / `bmatrix`), Serif-italic math variables, superscripts/subscripts, Greek symbols, and Markdown lists/bolding natively at 60 FPS during live streaming (`0` WebViews, `0 MB` extra RAM) across both **Chat** and **Summary** tabs.

#### Build 05 Visual Walkthrough (Live Pixel 10 Captures)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="screenshots/build-05-scientific-tutor/01-turn1-grounded-followup-chips.png" width="220" alt="Build 05 Turn 1 & Follow-up Chips" /><br />
      <b>1. Mode Chips &amp; 1-Tap Scientific Follow-Ups</b><br />
      <sub>Chat tab showing <code>Auto / Strict Facts / Explain + Example</code> selector chips, crisp Turn 1 formula extraction from §3.2, and context-aware <code>Simpler example</code> / <code>Toy math walkthrough</code> / <code>Define terms</code> chips.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-05-scientific-tutor/02-two-zone-worked-example-warm-kv.png" width="220" alt="Build 05 Two-Zone Worked Example on Warm KV" /><br />
      <b>2. Two-Zone Worked Example &amp; Warm GPU KV-Cache</b><br />
      <sub>Tapping <i>Simpler example</i> hits the warm GPU KV-cache (<code>Worked Example</code> · <code>Warm KV · 0.9s</code> TTFT), separating verbatim equation facts (<i>From the Paper</i>) from the tinted <i>Illustrative Example · Not from Paper</i> toy vector trace.</sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/build-05-scientific-tutor/03-off-paper-guardrail-abstention.png" width="220" alt="Build 05 Off-Paper Guardrail Abstention" /><br />
      <b>3. Concept-Existence Off-Paper Guardrail</b><br />
      <sub>Asking for a simpler example of <i>quantum teleportation</i> triggers <code>ConceptExistenceGate</code> (<code>Off-Paper Check</code> · <code>Not in Attention Is All You Need</code>), cleanly refusing instead of hallucinating.</sub>
    </td>
  </tr>
</table>

---

### Build 06 — Universal Paper Comprehension, Non-Numeric Scenario Examples & 2B Math Scaffolding (Current)

- **Date:** `2026-12-13`
- **Device & Build:** Google Pixel 10 (`frankel`, Tensor G5, Android 17 / API 37), Debug APK (`./gradlew assembleDebug`)
- **Verification:**
  - `./gradlew testDebugUnitTest assembleDebug assembleDebugAndroidTest` — **PASS** (`28/28` unit & 6-paper corpus tests passed, `0` warnings; `29/30` [`96.7%`] 6-paper Evidence-Pack recall preserved with Always-On `[Paper Thesis]` anchor).
  - Installed on Pixel 10 (`57091FDCR001L2`) and verified open-ended goal + non-numeric clinical scenario examples (`Med-PaLM 2`), 2026 temporal/offline scope answers, and 3-part Equation (1) deconstruction (`0` arithmetic slips) live on GPU prior to USB cable disconnect (full 5-scenario suite ready in `Pixel10Build06UniversalEvalTest`).

#### What Changed in This Build
- **Always-On `[Paper Thesis]` Anchor (`PaperKnowledgeIndex`, `HybridRetriever`):** Compiles a ~440-char thesis card (`Title + Core Problem/Method + Headline Finding`) once at import (`0` LLM calls) and prepends it to every non-Abstract Evidence Pack so open-ended questions (*"What is this trying to achieve?"*, *"Why did they design it this way?"*) always have global paper context.
- **Concept-Matched Non-Numeric vs. 1-Step Numeric Examples (`ScientificTutorEngine`):** Synthesizes concrete real-world scenarios or *Old-Way vs. Paper's-Way* stories by default (never looking for examples inside the PDF or forcing fake numbers onto qualitative ideas), reserving 1-step `{0, 1, 2, 10}` micro-math strictly for quantitative formula requests.
- **3-Part 2B Equation Deconstructor & Arithmetic Verifier (`EQUATION_EXPLAIN`, `BasicArithmeticVerifier`):** Explains equations via *Overall Goal → Symbol/Operator Roles* (backed by `<1 ms` `[Equation Operator Guide]`) *→ Qualitative / 1-Step `{0, 1, 2, 10}` Intuition*, avoiding multi-row matrix arithmetic slips and checking any `a op b = c` math in `<0.5 ms`.
- **Temporal Scope Honesty (`TEMPORAL_EXTERNAL`) & Off-Paper Background Math (`BACKGROUND_MATH`):** Transparently pairs at-publication findings with an offline notice on live-2026/post-publication questions (`Offline Scope · Pre-Live Web`), and explains off-paper mathematical formulas/concepts using basic intuition under a clear `Background Math · Not from Paper` badge.

---

## Template for Future Builds (Build 05+)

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
