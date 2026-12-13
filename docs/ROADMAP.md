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
- [x] **Step 4 — Multi-Paper Evaluation & Ablation Suite (Completed on Pixel 10 — [BENCHMARKS.md](BENCHMARKS.md)):**
  - Evaluated 6 diverse papers (`1706.03762`, `1512.03385`, `1810.04805`, `2106.09685`, `1412.6980`, `2305.09617`; `114` pages total) end-to-end on **Pixel 10**: `40.19 s` PDF→MD (`352 ms/page`, `39/39` tables via `TATR INT8`).
  - Table structure ablation (10 LaTeX truth tables): `TATR INT8 + PDF snap` achieves `0.991` number recall, `0` invented digits, `0.300` vs `0.177` mean cell accuracy (`0.929` vs `0.018` on BERT Table 6).
  - 7-arm retrieval ablation (30 queries): `ast_bm25` leads Top-1/MRR (`0.767` / `0.844`), `ast_hybrid_256` delivers `0.767` recall (`0.929` prose, `0.792` MRR, vs `0.500` legacy flat sections) with zero-loss Matryoshka 768d→256d compression (`64 KB` vs `192 KB`).
  - End-to-end Gemma 4 E2B (`GPU`): `13/15` (`86.7%`) answer accuracy when context retrieved, **`3/3` (`100%`)** unanswerable refusal accuracy, `6.33 s` mean QA time, and `33.2 s` mean Quick Summary across all 6 papers (`0` `"Not stated."` lines).
- [x] **Step 5 — Conversational Scientific Tutor, Warm KV-Cache & Retrieval/Glyph Hardening (Build 05 — Verified on Pixel 10):**
  - [x] **Hit-Centered Evidence Pack + Cross-Reference Pinning + Symbol Glossary (`PaperKnowledgeIndex`, `HybridRetriever`):** Lifted 6-paper 30-query recall from **`0.767` (`23/30`) → `0.967` (`29/30`)** (`table: 0.500 → 1.000`, `figure: 0.833 → 1.000`) while cutting mean prompt length by `29%` (`4,616` chars).
  - [x] **Post-References Appendix Recovery (`MarkdownDocumentChunker`):** Preserves post-`References` appendix sections and atomic `Table`/`Figure` blocks (`1810.04805` p. 13 Fig. 3) while dropping `[1]` bibliography citations.
  - [x] **Tight-Kerning Double-Letter Preservation (`PdfToMarkdownConverter`):** Constrains `deduplicateOverlappingChars` horizontal tolerance to `min(1.5f, 0.35f * minGlyphWidth)` so narrow repeated letters (`tt`, `rr`, `ss`, `ff`, `ll`) are preserved while fake-bold publisher overlays are deduplicated.
  - [x] **Two-Zone Scientific Conversational Tutor & Section-Pinned GPU KV-Cache Reuse (`ScientificTutorEngine`, `ChatViewModel`, `ChatScreen`):** `6/6` (`100%`) two-turn tutor dialogues passed on Pixel 10 GPU (`0%` false refusal rate, `0` ungrounded paper numbers), `3/3` (`100%`) off-paper guardrail abstentions (`ConceptExistenceGate`), **`2,055 ms → 632 ms` (`3.25×`, up to `6.82×`)** warm KV-cache TTFT speedup, and native Jetpack Compose 2D LaTeX equation/fraction/matrix rendering (`ScientificMathParser`, `ScientificRichText`).
  - [x] **Universal Paper Comprehension, Non-Numeric Scenario Examples & 2B Math Scaffolding (Build 06):** Always-On `[Paper Thesis]` anchor in every retrieval pack, concept-matched qualitative/scenario vs. 1-step `{0, 1, 2, 10}` numeric examples, 3-part `EQUATION_EXPLAIN` + `<1 ms` `[Equation Operator Guide]` + `BasicArithmeticVerifier`, `TEMPORAL_EXTERNAL` (post-publication / 2026 live-web scope disclosure), and `BACKGROUND_MATH` helper for off-paper mathematical concepts.
  - [ ] *(Optional future PDF layout extensions)* Scanned-PDF ML Kit OCR fallback (`<200 chars/page`) + optional `PP-DocLayout-S` (`4.8 MB` ONNX) for borderless shaded tables (`2305.09617`) and side-by-side two-column tables (`1512.03385`).
- [ ] **Step 6 — Optional Fine-Tuning Extension & Final Submission:**
  - LoRA fine-tuning on Gemma 4 E2B (`train/lora_e2b.py`, CUDA machine) + Base E2B vs. LoRA E2B (and E2B vs. E4B) comparison.
  - Export final `docs/BENCHMARKS.md` tables and demo visuals for the BITS Pilani report & viva.
