# On-Device Chunking & Hybrid Retrieval for Scientific Papers (Android Flagships + Optional iOS)

**Date:** 2026-12-09  
**Target:** Pixel 10 (Tensor G5, 12 GB), flagship Android (Snapdragon 8 Elite, Dimensity 9400+), and optional iOS (iPhone 15 Pro+ / Apple Silicon).  
**Input:** Structured Markdown (`document.md` + `assets/p<N>_fig<K>.png`) produced by Step 1 (`PdfToMarkdownConverter`).

---

## 1. Evaluating the Two Candidate Ideas Against 2025–2026 Evidence

### Candidate A: Pure Semantic Chunking
*Method:* Run the embedding model on every sentence (or sliding sentence window) and insert chunk boundaries where cosine similarity drops below a percentile threshold.

- **Empirical findings:**
  - *Qu et al. ("Is Semantic Chunking Worth the Computational Cost?")* found that semantic chunking rarely justifies its ingestion cost over well-tuned recursive/structured baselines across document retrieval, evidence retrieval, and generation.
  - *Vectara (NAACL 2025)* confirmed chunk boundaries matter as much as the embedding model, yet semantic boundary detection showed inconsistent ROI on homogeneous documents.
  - *FloTorch 2026 Academic Paper Benchmark* (50 papers, ~905k tokens) reported **~69%** end-to-end answer accuracy for tuned recursive splitting vs. **~54%** for semantic chunking and **~51%** for proposition chunking — largely because semantic splitters over-fragment dense technical prose (~43 tokens/chunk) and lose surrounding context.
- **Mobile cost:** A 15-page paper has ~350–500 sentences. Embedding every sentence burns **10–20× more compute and battery** during ingestion before indexing even begins.

### Candidate B: Recursive Character Splitting + Vector Clusterization
*Method:* Split text with a generic recursive character splitter, embed chunks, then run k-means / GMM / hierarchical vector clustering (RAPTOR-style) to reconstruct document structure.

- **Structural damage:** Blind recursive splitting slices Markdown and HTML `<table>` blocks mid-row (corrupting header-to-value alignment) and separates paragraphs from their section headings and page numbers.
- **Redundant approximation:** Vector clustering tries to *guess* a hierarchy from noisy flat vectors after discarding the **exact, lossless PDF hierarchy** (`#` / `##` / `###` / `<!-- page: N -->` / atomic tables / figure captions) that Step 1 already extracted.

---

## 2. Recommended Architecture: Structure-Aware Parent-Child Markdown Chunking + Hybrid BM25/Dense RRF

Instead of discarding structure and clustering vectors, keep the **exact Markdown AST tree** and combine four lightweight techniques that run in milliseconds on any flagship phone:

### Stage 1: Deterministic Markdown AST → Document Tree (`0 ms`)
Parse `document.md` directly into typed nodes:
- **Document root** (`# Title`)
- **Section / Subsection nodes** (`##`, `###`, `####`), storing `headingPath` (e.g., `6 Results > 6.1 Machine Translation`), `pageStart`, `pageEnd`, `parentSectionId`
- **Atomic blocks** inside each section:
  - `PROSE` (paragraphs & bullet lists)
  - `TABLE` (caption + full GFM or HTML `<table>`, **never split mid-table**)
  - `FIGURE` (caption + `assets/p<N>_fig<K>.png` path, **never split**)

### Stage 2: Parent-Child ("Small-to-Big") Chunking + Zero-Cost Breadcrumbs
- **Child chunks (for embedding & search):**
  - Prose blocks within a section are grouped into **~250–400 token** child chunks with **~15% overlap** (respecting paragraph/sentence boundaries).
  - Every `TABLE` block is kept intact as a dedicated atomic child chunk (linked to its parent section).
  - Every `FIGURE` block is kept intact as a dedicated atomic child chunk carrying `assetPath` (so visual questions like *"What does Figure 1 show?"* retrieve the exact PNG crop for Gemma 4 E2B vision).
  - **Breadcrumb prefix** prepended before embedding (0 LLM cost):
    ```text
    [Paper: Attention Is All You Need | Section: 6 Results > 6.1 Machine Translation | Page: 8]
    ...
    ```
- **Parent chunks (for LLM generation):**
  - Each child points to its **parent section/subsection** (~1,000–1,800 tokens). When a child wins retrieval, the retriever returns the parent context (or parent + neighboring siblings + referenced table) to Gemma 4 E2B so answers have full context and exact page citations.

### Stage 3: `EmbeddingGemma 2` (Matryoshka 256-dim)
- **Model:** `embeddinggemma-2-text-270m.litertlm` (already integrated via LiteRT-LM; **8,192-token context**, ~165–191 MB RAM).
- **Matryoshka truncation (`768 → 256` dims):** Near-lossless for text retrieval per Google AI Edge benchmarks; cuts RAM, SQLite storage, and cosine scan time by **3×**.
  - A 20-page paper (~50 child chunks × 256 `float32`) takes **~50 KB** total (or **~12.5 KB** in `int8`) and brute-force cosine search takes **<0.2 ms**.
- **Measured mobile speed (Google AI Edge benchmarks for EmbeddingGemma 2 text):**
  - Pixel 11 Pro TPU: `8.3 ms` | Galaxy S26 Ultra GPU/CPU: `25.9–27.1 ms` | iPhone 18 Pro GPU: `11.6 ms`.

### Stage 4: Hybrid Retrieval (BM25 + Dense Cosine + RRF `k=60`)
Scientific queries frequently mix semantic intent (*"how does the model prevent attending to future tokens?"*) with exact technical tokens (*`d_model`*, *`BLEU 41.8`*, *`ConvS2S`*, *`Table 3`*, *`MPU-6050`*):
1. **Lexical BM25** (pure Kotlin in-memory or SQLite `FTS5` with identifier-preserving tokenization) ranks exact terms, numbers, acronyms, and table/figure references.
2. **Dense Cosine Similarity** over Matryoshka 256-dim `EmbeddingGemma 2` vectors ranks conceptual matches.
3. **Reciprocal Rank Fusion (RRF):**
   $$\text{RRF}(d) = \frac{1}{60 + r_{\text{BM25}}(d)} + \frac{1}{60 + r_{\text{dense}}(d)}$$
4. **Structural Expansion (O(1)):** Map top child hits → parent section (deduplicated) + any linked table/figure referenced in the query or section, citing exact `(Section, Page N)` back to the user.

---

## 3. Cross-Platform Architecture (Android Flagships + Optional iOS)

| Component | Android (Pixel 10, Galaxy, OnePlus, Dimensity) | Optional iOS (iPhone 15 Pro+) |
|---|---|---|
| Markdown AST + Parent-Child Chunker + BM25 + RRF | Pure Kotlin (portable to KMP `commonMain`) | Same KMP module (`.xcframework`) or lightweight Swift port |
| Embedding Model | LiteRT-LM Android (`embeddinggemma-2-text-270m.litertlm`) | LiteRT-LM iOS Swift package + Metal GPU (same `.litertlm` file) |
| Local Persistence | SQLite (`FTS5` + 256-dim vector BLOBs) | Built-in iOS SQLite (`FTS5` + 256-dim vector BLOBs, same schema) |
| Local LLM | LiteRT-LM Android (`gemma-4-E2B-it.litertlm`) | LiteRT-LM iOS Metal (`gemma-4-E2B-it.litertlm`) |

---

## 4. Expected Flagship Performance (15-Page Paper, ~50 Child Chunks)

- **Chunking + Tree + BM25 Index:** `<15 ms`
- **Embedding ~50 child chunks (`EmbeddingGemma 2`):** `~0.5 – 1.5 s`
- **Hybrid Query (query embed + BM25 + 256-dim cosine + RRF + parent expansion):** `<30 ms`
- **Storage per paper:** `~50 KB` vectors + `~40 KB` Markdown text
