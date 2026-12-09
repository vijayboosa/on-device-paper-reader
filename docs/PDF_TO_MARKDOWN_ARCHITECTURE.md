# Flagship Android PDF-to-Markdown Architecture

**Target:** Full on-device PDF → Markdown conversion on flagship Android devices (Pixel 10 Tensor G5, Snapdragon 8 Elite, Dimensity 9400+; 12–16 GB RAM; `minSdk 24`, `targetSdk 36`) that preserves:

1. **Complete text content** in true reading order (single- and multi-column)
2. **Exact heading positions & hierarchy** (`#`, `##`, `###`, …)
3. **Exact table structures** (cells, multi-level headers, `rowspan`/`colspan`, zero hallucinated digits)
4. **Exact image & vector-figure positions** (cropped PNGs linked inline at their exact document position with captions)
5. **Exact page numbers** (`<!-- page: N -->` markers at every page boundary, with running headers/footers stripped)

Previous research (`archive/reports/On device PDF tables and figures.md`) focused on an autoregressive specialist VLM (`PaddleOCR-VL-1.6`, 1.04 GB `.litertlm`) for tables. This report replaces that recommendation with a **cross-flagship, non-autoregressive architecture** optimized for real mobile hardware constraints.

---

## 1. Why Autoregressive VLMs Lose on Flagship Phones (Especially Pixel 10)

| Hardware / Runtime Fact | Consequence for PDF → Markdown |
|---|---|
| **Pixel 10 Tensor G5 GPU is PowerVR DXT-48-1536** | Lags Qualcomm Adreno and MediaTek Immortalis on OpenCL/Vulkan ML compute; heavy VLM decode throttles fast. |
| **Hard ~18–20 tok/s autoregressive decode ceiling on Tensor G5** | Even on the Tensor G5 NPU (7.6× faster prefill at ~1,955 tok/s, 0.18 s TTFT), single-token decode is memory-bandwidth bound (~18–20 tok/s). Emitting a 1,000-token results table takes **~50 s**; emitting a 15-page paper (~15k tokens) takes **12–15 min**. |
| **Base 12 GB Pixel 10 NPU `dma-buf` limit** | Large multimodal `.litertlm` graphs on NPU can hit `FAILED_PRECONDITION (dma-buf ENOSPC)` on 12 GB devices. Swapping a 1.04 GB table VLM in/out alongside 2.58 GB Gemma 4 E2B adds ~5 s startup overhead per swap and risks OOM kills. |
| **Cross-flagship consistency (Pixel, Samsung, OnePlus, Xiaomi)** | NPU delegates (`litert-npu-runtime-google-tensor`, QNN, Neuron) fragment across SoCs and reject custom ops/quantization. **ARM64 CPU with XNNPACK** (`onnxruntime-android`) runs identically and fast on every flagship (Cortex-X4 / Oryon / X925 cores). |

**Design Rule:** Keep **Gemma 4 E2B (LiteRT-LM)** exclusively for *understanding, summarizing, and answering questions* over clean Markdown. Do **PDF → Markdown conversion** with deterministic PDF geometry + tiny **non-autoregressive** ONNX vision models (<35 MB total, ~100–150 MB peak RAM, seconds per whole paper).

---

## 2. Five-Stage Flagship On-Device Pipeline

| Stage | Method | Runtime / Model | Expected Flagship Latency |
|---|---|---|---|
| **1. PDF DOM + Render** | Extract per-page glyph/word boxes, font size/weight/flags, PDF `/Outlines` (bookmarks), stroked/filled vector lines, raster image XObjects, and vector path clusters via PDFBox / Android 16 `PdfRenderer`. Render tight regions at 200 DPI via `PdfRenderer.Page.render(Bitmap, Rect, Matrix, int)`. | PDFBox-Android + Platform `PdfRenderer` | ~5–15 ms / page |
| **2. Page Numbers & Running Margin Cleanup** | Emit `<!-- page: N -->` at every page boundary. Detect and strip repeating top/bottom header/footer bands across pages. | Pure Kotlin | <1 ms / page |
| **3. Heading Hierarchy & Exact Positions** | 3-signal fusion: (a) PDF `/Outlines` (bookmarks) matched to `(page, y)` line coordinates, (b) document-wide font-size / bold / spacing clustering relative to body mode size, (c) numbered/titled academic heuristics. Assigns `#` / `##` / `###` at exact positions. | Pure Kotlin | ~1 ms / page |
| **4. Region Detection & Reading Order (XY-Cut++)** | Detect tables (caption anchor + horizontal/booktabs rules + column alignment) and figures (caption anchor + raster XObjects + vector path clusters). Mask full-width titles/figures/tables, recursively **XY-Cut++** remaining text columns, and reinsert figures/tables at their exact reading-order slot. Crop figures to `assets/p{page}_fig{i}.png` and emit `![Caption](assets/p{page}_fig{i}.png)`. | Pure Kotlin (+ optional `PP-DocLayout-S/M` ONNX for borderless/non-standard layouts) | ~5–50 ms / page |
| **5. Table Structure + PDF Text Snap** | Crop table body at 200 DPI → run **`TATR v1.1-all INT8`** (`model_quantized.onnx`, ~30 MB, MIT, single-pass DETR predicting `row`, `column`, `column header`, `spanning cell` boxes) via `onnxruntime-android` (4-thread XNNPACK CPU). Snap every PDF word inside the crop into its `(row, col, rowspan, colspan)` cell by IoU/containment. Emit GFM Markdown if `1×1` cells only, or valid inline HTML `<table>` with `rowspan`/`colspan` when merged headers exist. Fallback to geometric rules when offline/un-downloaded. | `onnxruntime-android` + `TATR v1.1 INT8` (~30 MB, runtime-downloaded) | **~150–350 ms / table** |

**Zero-Hallucination Guarantee:** Every digit, unit, `±`, and Greek letter in every table cell comes verbatim from the PDF text layer—never from an autoregressive decoder.

---

## 3. Why `TATR v1.1 INT8` (+ Optional `PP-DocLayout-S/M`) Fits Flagships Best

- **Single forward pass (non-autoregressive):** Outputs bounding boxes for rows, columns, column headers, and spanning cells in one pass (`logits` + `pred_boxes`). Latency is independent of how many cells or digits are in the table.
- **Direct spatial alignment to PDF words:** Unlike OTSL/VLM token outputs that have no cell coordinates and require fuzzy string alignment, TATR outputs normalized `[cx, cy, w, h]` boxes that map directly onto PDF word coordinates via IoU/containment.
- **Tiny footprint & permissive license:** ~30 MB INT8 ONNX, MIT-licensed, downloaded on demand into app storage (never bundled in the APK).
- **Universal flagship acceleration:** Runs via `onnxruntime-android` XNNPACK multi-threaded ARM64 CPU on Pixel 10, Galaxy S25/S26, OnePlus, and Xiaomi flagships with zero SoC-specific driver issues, and stays well under 150 MB RAM so Gemma 4 E2B stays resident.

---

## 4. Verification Plan

1. **Laptop benchmark (`bench/tables/arm_tatr.py`):** Run `Xenova/table-transformer-structure-recognition-v1.1-all` (`model_quantized.onnx`) + PDF word IoU snap on `1706.03762` (all 4 tables) and score against ground-truth LaTeX with `bench/tables/score.py`.
2. **Android implementation (`app/src/main/java/com/bits/paper/pdf2md/`):** Pure-Kotlin document IR, heading detector, XY-Cut++ reading order, figure/table detector, TATR DETR post-processor + PDF word snapper, Markdown/HTML emitter, plus Android `PdfBox` + `PdfRenderer` + `onnxruntime-android` adapters and UI integration (`Convert to MD`).
3. **End-to-end verification:** Run `./gradlew testDebugUnitTest` (converting the real `1706.03762` PDF via the exact Kotlin engine and asserting page numbers, headings, figure positions, and tables) and `./gradlew assembleDebug`.
