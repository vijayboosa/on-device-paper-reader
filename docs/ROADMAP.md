# Project Roadmap & Status

## End Goal

Build and empirically evaluate an **offline-first, on-device Scientific Paper Reader for flagship Android devices** (with a cross-platform pure-Kotlin core portable to optional iOS) that delivers:

1. **Zero-Hallucination PDF → Markdown Conversion:** Preserve exact page numbers, heading hierarchy, multi-column reading order, raster + vector figures, and table structures (with every digit snapped verbatim from the PDF text layer).
2. **Structure-Preserving On-Device RAG:** Retain the exact PDF hierarchy tree via Structure-Aware Parent-Child Markdown chunking + Matryoshka 256-dim `EmbeddingGemma 2` + Hybrid Okapi BM25/Dense RRF retrieval persisted in SQLite.
3. **Grounded Multimodal Local Reasoning:** Stream paper summaries, figure explanations, and cited Q&A locally via **Gemma 4 E2B** (`LiteRT-LM`) with exact `(Section, Page N)` citations.

---

## Completed Milestones

- [x] **Foundation:** Single-module Kotlin + Jetpack Compose Android app (`minSdk 24`, `targetSdk 36`), resumable downloads for `gemma-4-E2B-it.litertlm` and `embeddinggemma-2-text-270m.litertlm`, GPU streaming via `LiteRT-LM 0.19.0`.
- [x] **Step 1 — Flagship PDF → Markdown Pipeline (Verified on Pixel 10):** `PdfBox-Android` + `PdfRenderer` + `TATR v1.1 INT8` ONNX (28.7 MB, 4-thread XNNPACK) + verbatim PDF word snap + XY-Cut++ reading order + publisher dedup/ligature/italic-heading hardening. *Measured on Pixel 10:* `6.36 s` for 15 pages (`1706.03762`), `232 ms`/table avg, `184 MB` PSS, `0.997` number recall, `0` invented numbers.
- [x] **Step 2 — Structure-Aware Parent-Child Chunking & Hybrid RAG (Verified on Pixel 10):** Pure-Kotlin Markdown AST tree (`com.bits.paper.rag`), atomic tables & figures, zero-cost breadcrumbs, Matryoshka 256-dim `EmbeddingGemma 2` (`51 KB` for 15 pages), Okapi BM25 + Dense Cosine RRF, SQLite persistence. *Measured on Pixel 10:* `69 ms` chunking, `9.5 ms` hybrid query, `9/10` exact factual recall on real queries.

---

## Active & Upcoming Milestones

- [x] **Step 3 — Unified Demo App & Persistent Paper Library (Verified on Pixel 10):**
  - One-click PDF import (`Import PDF` -> convert -> chunk -> embed -> persist in SQLite v2 once; instant `<200 ms` reload across restarts).
  - Markdown-AST-backed whole-paper summarization (persisted to SQLite).
  - Clean 4-tab Material 3 UI: **Library**, **Chat** (with `[Section · Page N]` citation badges, `SelectionContainer`, & inline figure thumbnails), **Summary**, and **Document** (Markdown viewer + cropped figure gallery with one-tap *"Explain with Gemma"*).
  - Cross-flagship resilience: automatic `Backend.GPU()` → `Backend.CPU()` fallback on driver failure for both LLM and Embedding engines.
- [ ] **Step 4 — Multi-Paper Evaluation & Ablation Suite (BITS Thesis Benchmarks):**
  - 5–10 papers spanning arXiv LaTeX, Elsevier/IEEE/Springer, and PubMed Central.
  - Table extraction ablation (`rules` vs. `TATR INT8 + PDF snap`).
  - Retrieval ablation (flat section vs. recursive vs. Parent-Child Markdown; BM25 vs. Dense 768d/256d vs. Hybrid RRF).
  - End-to-end Gemma 4 E2B factual accuracy & hallucination evaluation on Pixel 10.
- [ ] **Step 5 — Targeted Edge-Case Hardening:**
  - Scanned PDF OCR fallback (on-device ML Kit Text Recognition when `<200 chars/page`).
  - Optional `PP-DocLayout-S` (4.8 MB ONNX) for uncaptioned borderless tables/charts.
  - Same-parent/sibling section expansion for cross-section technical definitions.
- [ ] **Step 6 — Optional Fine-Tuning Extension & Final Submission:**
  - LoRA fine-tuning on Gemma 4 E2B (`train/lora_e2b.py`, CUDA machine) + Base E2B vs. LoRA E2B (and E2B vs. E4B) comparison.
  - Export final `docs/BENCHMARKS.md` tables and demo visuals for the BITS Pilani report & viva.
