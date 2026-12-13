# Universal Paper Comprehension, Concept-Matched Examples & 2B Mathematical Scaffolding

**Target Stack & Hardware:** Flagship Android (`Google Pixel 10` Tensor G5, Snapdragon 8 Gen 3 / 8 Elite, Dimensity 9300/9400+, 12 GB+ RAM), `LiteRT-LM 0.19.0`, **`Gemma 4 E2B`** (`gemma-4-E2B-it.litertlm`, 2.3B effective parameters) + **`EmbeddingGemma 2`** (`embeddinggemma-2-text-270m.litertlm`, Matryoshka 256-dim), pure-Kotlin AST & Hybrid RAG (`com.bits.paper.rag`).

---

## 1. Executive Summary: Bridging the Gap Between "Chunk Lookup" and "True Research Paper Understanding"

A scientific paper reader fails user expectations whenever it behaves like a brittle `Ctrl+F` keyword matcher that:
1. Answers narrow metric lookups, yet fumbles open-ended human questions (*"What exactly is this paper trying to achieve?"*, *"Why did they design it this way?"*, *"How would this work in practice?"*).
2. Looks *inside* the PDF for beginner examples (which conference papers almost never include) or forces awkward fake numbers (`2×2` matrices) onto qualitative architectures, clinical workflows, or system designs where a **concrete scenario example** is far clearer.
3. Attempts free-hand multi-step calculations when explaining complex mathematical equations—exposing the known arithmetic fragility of 2B-parameter Small Language Models (SLMs)—or refuses helpful background math intuition (*"What does softmax / KL-divergence mean in this equation?"*) simply because the textbook definition is not restated verbatim in the PDF.

Drawing on **2024–2026 literature** (*QASPER*, *ScholarPhi*, *PaperPlain*, *Astute RAG*, Apple's *GSM-Symbolic* [ICLR 2025], and Google DeepMind's *Gemma 4* technical evaluation [April 2026]) plus **direct empirical failure analysis of our own Pixel 10 GPU logs** (`bench/eval/results/build05_tutor_kv_eval.json`), this report establishes a 5-pillar architecture (**Build 06**) tailored specifically to what a **2.3B on-device model (`Gemma 4 E2B`)** does exceptionally well—and how deterministic Kotlin scaffolding compensates for what a 2B model cannot do reliably on its own.

---

## 2. Empirical & Literature Findings

### 2.1 Why Open-Ended Paper Questions Fail in Standard Chunk-RAG (*QASPER* & Synthesis RAG)

1. **The "Nameless & Jargon-Free Question" Problem (*QASPER*, Dasigi et al., NAACL 2021):**
   In full-paper QA benchmarks (*QASPER*, *QASA*), over **45% of reader questions are abstractive or intent-seeking** (*"What problem are the authors trying to solve?"*, *"Why does this method avoid recurrence?"*, *"What happens if the input sequence is very long?"*). Unlike expert search queries, natural reader questions rarely contain exact section-heading tokens. Pure chunk retrieval (BM25 + vector search) often pulls a narrow mid-paper experimental paragraph that shares surface verbs (*"trying"*, *"achieve"*) while omitting the paper's overarching thesis.
2. **Source-Aware Parametric + Contextual Reasoning (*Astute RAG*, Wang et al., ACL 2025; *Open-Ended Synthesis RAG*, 2025):**
   Forcing strict extractive-only rules (*"only state what is explicitly written"*) causes **factual bias / over-refusal** on inferential, synthesis, and pedagogical questions. Conversely, unconstrained generation causes hallucinated metrics. State-of-the-art 2025 RAG resolves this by **separating provenance**:
   - **Empirical claims & numbers about the paper** must come strictly from `[Paper Evidence]`.
   - **Logical bridging, plain-English explanation, synthesized examples, and foundational background definitions** should leverage the LLM's parametric comprehension (`Gemma 4 E2B` scores **68.2% on MMLU**, reflecting strong foundational STEM/CS/biomedical domain literacy) while explicitly labeling its provenance.

### 2.2 Temporal & Offline Epistemic Boundaries ("2026 Live World State vs. Offline PDF")

An offline reader operating in 2026 faces two fundamentally different kinds of "missing information":
- **Type A — Unreported Within-Paper Facts:** E.g., *"What BLEU score did this paper achieve on Japanese?"* (when the paper only evaluated English-to-German and English-to-French). Here, the paper is the ground truth, and the answer is: *this paper did not test or report Japanese.*
- **Type B — Post-Publication / Live External State:** E.g., *"Is this still state-of-the-art today in 2026?"*, *"How many citations or follow-up versions came out after this paper?"*, *"Did a paper four months ago beat this?"*. A generic *"The paper context does not contain the answer"* feels robotic and unhelpful. Instead, the assistant should:
  1. State what benchmark standing or comparison the paper reported **at the time it was written**, and
  2. Explicitly note that because it runs **100% offline over this PDF**, checking post-publication developments or live 2026 standings requires an online web/literature search.

### 2.3 Why Pedagogical Examples Must Match Concept Modality (Not Just "Plug In Fake Numbers")

Academic papers omit elementary examples due to strict page limits, so an AI reader must **always synthesize examples rather than search the PDF for them**. However, our Build 05 analysis and *PaperPlain* (August et al., ACM TOCHI 2023) show that **numerical plug-in is only one of four example archetypes**—and is actively harmful when forced onto non-quantitative ideas:

| Paper / Question Type | Wrong Example Strategy | Right Example Archetype | Concrete Illustration |
|---|---|---|---|
| **Paper Goal / Motivation** (*"What is this trying to achieve?"*) | Plugging random numbers into a sub-layer formula | **Contrastive Scenario (Old Way vs. This Paper)** | *RNN reads a sentence word-by-word like a tape; Transformer reads the whole sentence at once and links `"it"` → `"animal"` in one parallel step.* |
| **Workflow / Architecture / Clinical / Systems** (*Med-PaLM 2*, *BERT MLM*) | Demanding an equation or inventing fake percentages | **Concrete Domain Story (Input → Process → Output)** | *A doctor asks a clinical question → Med-PaLM 2 drafts 3 independent reasoning paths → conditions on all 3 to refine and vote on the final diagnosis.* |
| **Conceptual Design Choice** (*ResNet shortcut $F(x)+x$*, *LoRA adapters*) | Multi-row matrix multiplication with arbitrary numbers | **Structural Analogy + 1-Line Boundary** | *Instead of redrawing an entire city map ($W_0$), LoRA places a thin transparent overlay ($BA$) capturing only the new road changes.* |
| **Quantitative Formula / Update Rule** (*Dot-product, Adam bias term*) | Multi-step decimal/matrix arithmetic | **1-Step Elementary Micro-Math (`{0, 1, 2, 10}`)** | *At step $t=1$ with $\beta_1 = 0.9$: $(1 - 0.9^1) = 0.1$, so dividing $m_1$ by $0.1$ scales the zero-biased initial average up by $10\times$.* |

### 2.4 What a 2B Model (`Gemma 4 E2B`) Can and Cannot Do in Mathematics

Combining **Google DeepMind's Gemma 4 E2B benchmarks (April 2026)**, **Apple's *GSM-Symbolic* (ICLR 2025)**, and **our own Pixel 10 GPU transcripts** (`build05_tutor_kv_eval.json`) yields a crystal-clear capability boundary for `gemma-4-E2B-it.litertlm` (2.3B effective parameters):

1. **Where `Gemma 4 E2B` Excels (High Reliability):**
   - **Conceptual STEM & Notation Literacy (`MMLU = 68.2%`):** Recognizes standard mathematical operators ($\text{softmax}$, $\sum$, $\prod$, $\int$, $\mathbb{E}[\cdot]$, $\nabla$, $\arg\max$, $D_{\text{KL}}$, $L_2$ norms, low-rank matrices) and explains *what role each term plays* in an equation (*ScholarPhi* equation-anatomy paradigm).
   - **Qualitative / Directional Sensitivity Reasoning:** Accurately explains *what happens when a variable grows large, shrinks to zero, or equals 1* (e.g., why large $d_k$ pushes unscaled dot-products into flat softmax saturation).
   - **Single-Step Elementary Arithmetic (`GSM8K ≈ 65–68%`):** Reliably computes 1-step integer/tenths operations (`1×3 + 2×4 = 3 + 8 = 11`, `1 - 0.9 = 0.1`, `0.001 × 4 = 0.004`).

2. **Where `Gemma 4 E2B` Fails Unassisted (Observed Directly on Pixel 10):**
   - **Compounding Multi-Step Arithmetic & Matrix Multiplication:** In our Run 1 Pixel 10 log (`2106.09685`), when Gemma 4 E2B multiplied a $2\times 3$ matrix by a $3\times 1$ vector, it wrote $4 + 15 + 18 = \mathbf{211}$ (instead of $37$) and then $211 + 3 = \mathbf{14}$. In `1706.03762` Run 1, dividing a $2\times 2$ matrix by $\sqrt{2}$ produced garbled tokens (`3.5.5`, `31.1\sqrt{2}`).
   - **Unstated Multi-Step Symbolic Proofs / Complex Off-Paper Calculus:** Per *GSM-Symbolic* (ICLR 2025), 2B models perform probabilistic pattern matching rather than multi-step symbolic algebra verification; asking a 2B model to free-hand solve complex integrals, PDEs, or formal proofs not in the document produces plausible-sounding algebraic slips.

3. **The Solution for Complex Math on a 2B Model:**
   - **Never ask the 2B model to perform multi-step decimal/matrix calculations in its head.**
   - Instead, explain complex equations through **Equation Anatomy (Goal → Term-by-Term Role → Boundary-Case / 1-Step `{0, 1, 2, 10}` Intuition)**, backed by a deterministic Kotlin **`EquationInspector`** (which injects paper-wide symbol definitions + standard operator meanings) and a **`BasicArithmeticVerifier`** (which checks any `A op B = C` arithmetic written in an example!).
   - When the user asks a **math question NOT in the document**:
     - If it is a **foundational math/ML concept explanation** (*"Explain what KL divergence / softmax / eigenvalues / chain rule means with a simple example"*), answer it helpfully under a transparent **`Background Math Concept · General Knowledge`** badge using qualitative intuition + 1-step `{0, 1, 2, 10}` math!
     - If it asks to **compute/derive a complex off-paper math problem** (*"Compute the closed-form integral of..."*, *"Prove convergence of..."*), explain the high-level meaning of the symbols/equation qualitatively and honestly note that exact multi-step symbolic solving is outside the offline 2B reading assistant's scope.

---

## 3. Proposed Build 06 Architecture: Universal Paper Q&A & 2B Math Scaffolding

```mermaid
flowchart TD
    Q["Any User Question About Paper or Equation"] --> ROUTER["Universal Scientific Intent & Scope Analyzer<br/>(Pure Kotlin, <1 ms)"]
    THESIS["Compile-Once Paper Thesis Card (~420 chars)<br/>(Title + Core Goal + Method + Domain)"] --> PACK["Universal Evidence Pack (5,200 chars)<br/>Always includes Paper Thesis + Symbol Glossary<br/>+ Retrieved Sections / Tables / Equations"]
    ROUTER --> PACK
    ROUTER --> EQ["Deterministic EquationInspector (<1 ms)<br/>Extracts symbols, shapes & operator roles"]
    EQ --> PACK
    PACK --> MODE{"Epistemic & Pedagogical Route"}
    MODE -->|"1. Direct / Open-Ended Paper Q&A"| M1["Grounded Comprehension & Synthesis<br/>(Answers 'what/why/goal/implication' from Thesis + Evidence)"]
    MODE -->|"2. Example Request (Non-Numeric or Numeric)"| M2["Concept-Matched Example Generator<br/>(Domain Scenario / Old-vs-New Contrast / 1-Step Basic Math)"]
    MODE -->|"3. Complex Equation Explanation"| M3["3-Part Equation Deconstructor<br/>(Plain Goal + Symbol Roles + {0,1,2,10} Boundary Intuition)"]
    MODE -->|"4. Post-Cutoff / Live 2026 State"| M4["Temporal Scope Answer<br/>(Paper's At-Publication Standing + Offline Notice)"]
    MODE -->|"5. Off-Paper Math / Background Concept"| M5["Labeled Background Helper<br/>([Background Concept · Not from Paper] + Basic Intuition)"]
    M1 & M2 & M3 & M4 & M5 --> VERIFY["Post-Checks (<1 ms)<br/>NumericGroundingVerifier + BasicArithmeticVerifier"]
```

### Concrete Engineering Upgrades (Build 06)

1. **Always-On `[Paper Thesis Card]` in Every Retrieval Pack (`PaperKnowledgeIndex` + `HybridRetriever`):**
   - Compile a ~400-char `[Paper Thesis]` summary card once at import (`Title`, `Abstract Goal & Method`, `Main Domain/Result`) with `0` LLM calls.
   - Prepend `[Paper Thesis]` to **every** `retrieve()` Evidence Pack (~8% of budget). Result: *any* question (*"What is this trying to achieve?"*, *"How does this relate to the paper's goal?"*, *"Give me an example"*) always knows what the paper as a whole is about, even without matching an overview regex!
2. **Concept-Matched Non-Numeric & Numeric Example Playbook (`ScientificTutorEngine`):**
   - Stop treating all examples as numerical formulas. Instruct Gemma 4 E2B to **never look for an example inside the PDF**, and instead choose the cleanest human teaching vehicle:
     - **Scenario / Workflow Story** for architectures, NLP/vision/medical/systems methods, and whole-paper goals.
     - **Old-Way vs. Paper's-Way Contrast** for *"what is this trying to achieve / why is it needed?"* questions.
     - **1-Step Basic Math (`{0, 1, 2, 10}` only)** strictly when illustrating a quantitative formula.
3. **Complex Equation Deconstructor + `EquationInspector` + `BasicArithmeticVerifier`:**
   - Dedicated **`EQUATION_EXPLAIN`** playbook (`"explain this equation / formula"`, `"break down Equation (1)"`, or queries containing mathematical expressions):
     1. **What It Computes** (1 plain sentence).
     2. **Piece-by-Piece Meaning** (each symbol & operator explained in plain words using `[Paper Notation & Definitions]`).
     3. **Simple Intuition** (what happens when terms grow/shrink, using at most 1-step basic arithmetic with `{0, 1, 2, 10}` — **banning multi-row matrix multiplication and decimal roots/exponentials** so the 2B model never makes `4+15+18=211` errors).
   - Pure-Kotlin `BasicArithmeticVerifier` checks simple `a + b = c` / `a × b = c` statements in generated examples.
4. **Smart Handling of Temporal ("2026 / Current SOTA") & Background Math Questions:**
   - **Temporal / External Web Queries** (*"current state in 2026"*, *"newer papers since then"*, *"citations today"*): Reports what the paper achieved at publication time and transparently notes that live post-publication updates require an online search.
   - **Off-Paper Background Math / Concept Queries** (*"explain this equation / what is softmax / KL divergence / dot product"* even when the textbook definition isn't inside the PDF): Instead of a dead-end refusal, answers with basic intuition under a clear **`Background Math Concept · Not from Paper`** badge (while refusing multi-step complex symbolic solving outside 2B reliability).
