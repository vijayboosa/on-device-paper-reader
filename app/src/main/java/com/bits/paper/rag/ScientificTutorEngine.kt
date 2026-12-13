package com.bits.paper.rag

import kotlin.math.abs
import kotlin.math.roundToLong

enum class ScientificQueryMode {
    EXTRACTIVE_FACT,
    WORKED_EXAMPLE,
    INTUITION_ANALOGY,
    EQUATION_EXPLAIN,
    COMPARE_SYNTHESIZE,
    TEMPORAL_EXTERNAL,
}

enum class ChatModePreference(val label: String) {
    AUTO("Auto"),
    STRICT_FACTS("Strict Facts"),
    EXPLAIN_TUTOR("Explain + Example"),
}

enum class EffectiveTurnMode(val wireTag: String) {
    STRICT_FACT("STRICT_FACT"),
    WORKED_EXAMPLE("WORKED_EXAMPLE"),
    INTUITION_ANALOGY("INTUITION_ANALOGY"),
    EQUATION_EXPLAIN("EQUATION_EXPLAIN"),
    COMPARE("COMPARE"),
    TEMPORAL_EXTERNAL("TEMPORAL_EXTERNAL"),
    BACKGROUND_MATH("BACKGROUND_MATH"),
    OFF_PAPER_ABSTAIN("OFF_PAPER_ABSTAIN"),
}

data class QueryAnalysis(
    val rawQuestion: String,
    val detectedMode: ScientificQueryMode,
    val isReferentialFollowUp: Boolean,
    val cleanedRetrievalQuery: String,
    val topicTokens: List<String>,
    val isDocumentOverview: Boolean = false,
    val prefersNumericExample: Boolean = false,
    val isMathOrEquationQuery: Boolean = false,
    val requestsComplexMathDerivation: Boolean = false,
)

data class ParsedTutorReply(
    val paperZone: String,
    val illustrativeZone: String?,
) {
    val hasTwoZones: Boolean get() = !illustrativeZone.isNullOrBlank()
}

data class FollowUpChip(
    val label: String,
    val prompt: String,
)

/**
 * Zero-LLM (<0.5 ms) scientific query intent classifier, anaphora carryover detector,
 * temporal/math scope analyzer, and retrieval query de-noiser tailored for research papers.
 */
object ScientificQueryAnalyzer {

    private val WORKED_EXAMPLE_REGEX = Regex(
        """\b(?:simpler?\s+examples?|simple\s+examples?|concrete\s+examples?|specific\s+examples?|any\s+examples?|""" +
            """toy\s+examples?|worked\s+examples?|numeric(?:al)?\s+examples?|real[- ]world\s+examples?|""" +
            """(?:with|using|via)\s+(?:any\s+|an?\s+)(?:[a-z-]+,?\s+){0,3}examples?|""" +
            """(?:give|provide|show|create|make|share)\s+(?:me\s+)?(?:any\s+|an?\s+)(?:[a-z-]+,?\s+){0,3}examples?|""" +
            """for\s+example|step[- ]by[- ]step|walk(?:\s+me)?\s+through|plug(?:ging)?\s+in\s+numbers?|""" +
            """toy\s+math|small\s+numbers?|illustrate\s+(?:how|this|that|it|with))\b""",
        RegexOption.IGNORE_CASE,
    )

    private val EXPLICIT_NUMERIC_EXAMPLE_REGEX = Regex(
        """\b(?:numeric(?:al)?|numbers?|toy\s+math|matrices|matrix\s+dimensions?|vectors?|plug(?:ging)?\s+in|t\s*=\s*\d+|2x2|step\s+t)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val INTUITION_ANALOGY_REGEX = Regex(
        """\b(?:analog(?:y|ies)|intuition|intuitively|eli5|like\s+i(?:'m|\s+am)\s+(?:five|5)|""" +
            """in\s+simple\s+terms|in\s+plain\s+(?:english|language|words)|easier\s+to\s+understand|""" +
            """for\s+a\s+beginner|layman(?:'s)?|explain\s+(?:it\s+|that\s+|this\s+)?more\s+simply|""" +
            """explain\s+(?:it\s+|that\s+|this\s+)?simply)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val EQUATION_EXPLAIN_REGEX = Regex(
        """(?:\b(?:explain|break\s+down|walk\s+through|help\s+me\s+understand|meaning\s+of|what\s+(?:is|does))\b.*\b(?:equation|eq\.|formula|mathematical\s+expression|math\s+behind)\b|""" +
            """\b(?:equation|eq\.|formula)\s*\(?\d+[a-z]?\)?\s*(?:mean|work|compute|do)\b|""" +
            """\\(?:frac|sqrt|sum|prod|int|nabla|mathbb|mathcal)\b)""",
        RegexOption.IGNORE_CASE,
    )

    private val GENERAL_MATH_CONCEPT_REGEX = Regex(
        """(?:\b(?:equation|formula|math(?:ematical)?|calculus|derivative|gradient|integral|jacobian|hessian|""" +
            """eigenvalue|eigenvector|svd|matrix|matrices|dot\s+product|cross\s+product|softmax|sigmoid|""" +
            """kl\s+divergence|cross[- ]entropy|bayes|markov|fourier|laplace|norm|variance|covariance|""" +
            """logarithm|exponential|probability\s+distribution|theorem|lemma)\b|""" +
            """\\(?:frac|sqrt|sum|prod|int|nabla)\b|[∑∏∫√∇])""",
        RegexOption.IGNORE_CASE,
    )

    private val COMPLEX_MATH_DERIVATION_REGEX = Regex(
        """\b(?:prove\s+that|formal\s+proof|derive\s+the|closed[- ]form\s+solution|solve\s+(?:this|the)\s+(?:differential|integral|pde|ode)|""" +
            """compute\s+the\s+(?:exact\s+)?(?:integral|eigenvalues|inverse\s+of))\b""",
        RegexOption.IGNORE_CASE,
    )

    private val TEMPORAL_EXTERNAL_REGEX = Regex(
        """(?:\b(?:still|currently|today|nowadays|right\s+now)\s+(?:the\s+)?(?:state[- ]of[- ]the[- ]art|sota|best|leading|widely\s+used)\b|""" +
            """\b(?:current|latest|today's)\s+(?:state(?:\s+of\s+the\s+art)?|sota|status|standing|citations?)\b|""" +
            """\bin\s+202[5-9]\b|""" +
            """\bhow\s+many\s+citations\s+does\s+(?:this|it)\s+have\b|""" +
            """\b(?:newer|recent|later|subsequent|follow[- ]up)\s+(?:papers?|models?|versions?|methods?|works?)\s+(?:since|after|that\s+beat|outperform|surpass|replace)\b|""" +
            """\bwhat\s+(?:has\s+)?(?:happened|changed|come\s+out)\s+(?:since|after)\s+(?:this\s+paper|publication)\b)""",
        RegexOption.IGNORE_CASE,
    )

    private val COMPARE_REGEX = Regex(
        """\b(?:compare|comparison|difference\s+between|differ(?:s)?\s+from|versus|vs\.?|trade-?offs?|compare\s+(?:top\s+)?rows)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val EXPLICIT_NUMBERED_TARGET_REGEX = Regex(
        """\b(?:Tables?|Fig(?:ure|\.)?s?|Sections?|Sec\.|Equations?|Eq\.|Algorithms?|Alg\.)\s*\(?(\d+|[IVXLCDM]+)\)?\b""",
        RegexOption.IGNORE_CASE,
    )

    private val ANAPHORA_PRONOUN_REGEX = Regex(
        """\b(?:it|this|that|these|those|above|previous|same)\b""",
        RegexOption.IGNORE_CASE,
    )

    // Refers to the entire active document ("this doc", "this paper") rather than the prior chat turn's section
    private val WHOLE_DOC_NOUN_REGEX = Regex(
        """\b(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val DOCUMENT_OVERVIEW_REGEX = Regex(
        """(?:\bwhat\s+is\s+(?:this|the)(?:\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\s+about\b|""" +
            """\bwhat\s+(?:exactly\s+)?(?:is|are)\s+(?:this|the|they|the\s+authors?)(?:\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\s+trying\s+to\s+(?:achieve|accomplish|solve|do|show|prove)\b|""" +
            """\bwhat\s+(?:does|is)\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\s+(?:propos(?:e|ing)|present(?:ing)?|introduc(?:e|ing)|do(?:ing)?|solv(?:e|ing)|show(?:ing)?|cover(?:ing)?|achiev(?:e|ing))\b|""" +
            """\bexplain\s+(?:what\s+)?(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)(?:'s\s+(?:core\s+|main\s+)?(?:method|idea|approach|research|goal))?\b|""" +
            """\b(?:give|tell|provide|write)?\s*(?:me\s+)?(?:an?\s+)?(?:brief\s+|short\s+|quick\s+|high[- ]level\s+)?(?:overview|summary|tl;?dr|gist|big\s+picture)(?:\s+of\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\b|""" +
            """\bwhat\s+(?:is|are)\s+the\s+(?:main|core|key|central|primary|overall)\s+(?:idea|goal|aim|objective|purpose|contribution|problem|topic|thesis|takeaway|focus|motivation)s?(?:\s+of\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\b|""" +
            """\bwhat\s+problem\s+does\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\s+(?:solve|address|tackle)\b|""" +
            """\bwhy\s+(?:did\s+the\s+authors?|was\s+this\s+paper)\s+(?:write|create|build|propose|introduce)\b|""" +
            """\bsummarize\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\b)""",
        RegexOption.IGNORE_CASE,
    )

    // Pedagogical/conversational wrapper phrases stripped ONLY from the search index query
    private val WRAPPER_PHRASES = listOf(
        Regex("""\b(?:can|could|would)\s+you\s+(?:please\s+)?""", RegexOption.IGNORE_CASE),
        Regex("""\bplease\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:with|using|via|by\s+giving)\s+(?:any\s+|an?\s+)(?:simpler?|simple|easy|concrete|specific|small|toy|worked|numerical|real[- ]world)?\s*(?:example|analogy|walkthrough)s?\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:give|provide|show|create|make)\s+(?:me\s+)?(?:any\s+|an?\s+)(?:simpler?|simple|easy|concrete|specific|small|toy|worked|numerical|real[- ]world)?\s*(?:example|analogy|walkthrough|intuition)s?\s*(?:of|for|about|on)?\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:simpler?|simple|toy|worked|numerical)\s+(?:math\s+)?(?:example|walkthrough)s?\s*(?:of|for|about|on)?\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:intuitive\s+)?analog(?:y|ies)\s*(?:of|for|about|on)?\b""", RegexOption.IGNORE_CASE),
        Regex("""\bin\s+(?:simple(?:r)?|plain|easy|layman(?:'s)?)\s+(?:terms|english|language|words)\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:like\s+i(?:'m|\s+am)\s+(?:5|five)|eli5|for\s+a\s+beginner)\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:step[- ]by[- ]step|walk(?:\s+me)?\s+through|break(?:\s+it|\s+this|\s+that)?\s+down)\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:more\s+simply|simply|intuitively|easier\s+to\s+understand)\b""", RegexOption.IGNORE_CASE),
        Regex("""^\s*(?:explain|describe|clarify|simplify|illustrate|define|show\s+me|tell\s+me\s+about)\b""", RegexOption.IGNORE_CASE),
    )

    private val GENERIC_META_TOKENS = setOf(
        "explain", "explanation", "describe", "clarify", "simplify", "simpler", "simple",
        "example", "examples", "toy", "worked", "numerical", "number", "numbers", "math", "mathematical",
        "analogy", "analogies", "intuition", "intuitive", "plain", "english", "terms",
        "step", "steps", "walk", "walkthrough", "through", "mean", "means", "meaning",
        "concept", "idea", "method", "mechanism", "formula", "equation", "section", "paper",
        "doc", "document", "pdf", "article", "research", "study", "work", "manuscript",
        "about", "overview", "summary", "summarize", "tldr", "gist", "trying", "achieve", "accomplish",
        "goal", "aim", "objective", "purpose", "provide", "specific", "create", "complex",
        "part", "point", "above", "previous", "same", "more", "easier", "understand",
        "give", "show", "tell", "help", "define", "symbols", "symbol", "rows", "row",
        "top", "key", "compare", "comparison", "why", "work", "works", "used", "using",
        "small", "tiny", "concrete", "everyday", "real", "world", "beginner", "eli5",
    )

    fun analyze(rawQuestion: String, hasPriorTurn: Boolean): QueryAnalysis {
        val trimmed = rawQuestion.trim()
        val prefersNumeric = EXPLICIT_NUMERIC_EXAMPLE_REGEX.containsMatchIn(trimmed)
        val isMathQuery = GENERAL_MATH_CONCEPT_REGEX.containsMatchIn(trimmed)
        val isComplexDerivation = COMPLEX_MATH_DERIVATION_REGEX.containsMatchIn(trimmed)

        val mode = when {
            TEMPORAL_EXTERNAL_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.TEMPORAL_EXTERNAL
            WORKED_EXAMPLE_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.WORKED_EXAMPLE
            INTUITION_ANALOGY_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.INTUITION_ANALOGY
            EQUATION_EXPLAIN_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.EQUATION_EXPLAIN
            COMPARE_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.COMPARE_SYNTHESIZE
            else -> ScientificQueryMode.EXTRACTIVE_FACT
        }

        val cleaned = cleanQueryForRetrieval(trimmed)
        val topicTokens = ScientificTokenizer.tokenize(cleaned)
            .filterNot { it in GENERIC_META_TOKENS }
            .distinct()

        val hasExplicitTarget = EXPLICIT_NUMBERED_TARGET_REGEX.containsMatchIn(trimmed)
        val isDocOverview = !hasExplicitTarget && DOCUMENT_OVERVIEW_REGEX.containsMatchIn(trimmed)
        val mentionsWholeDoc = WHOLE_DOC_NOUN_REGEX.containsMatchIn(trimmed)
        // Strip whole-doc noun phrases ("this doc", "this paper") before checking for anaphoric pronouns ("that", "it", "this")
        val textWithoutDocNoun = WHOLE_DOC_NOUN_REGEX.replace(trimmed, " ")
        val hasAnaphoricPronoun = ANAPHORA_PRONOUN_REGEX.containsMatchIn(textWithoutDocNoun)

        val isReferential = hasPriorTurn && !hasExplicitTarget && !isDocOverview && !mentionsWholeDoc && (
            topicTokens.isEmpty() ||
                (hasAnaphoricPronoun && topicTokens.size <= 1) ||
                (mode != ScientificQueryMode.EXTRACTIVE_FACT && topicTokens.isEmpty())
            )

        return QueryAnalysis(
            rawQuestion = trimmed,
            detectedMode = mode,
            isReferentialFollowUp = isReferential,
            cleanedRetrievalQuery = cleaned.ifBlank { trimmed },
            topicTokens = topicTokens,
            isDocumentOverview = isDocOverview,
            prefersNumericExample = prefersNumeric,
            isMathOrEquationQuery = isMathQuery,
            requestsComplexMathDerivation = isComplexDerivation,
        )
    }

    /**
     * Strips conversational/pedagogical wrapper phrases ("with a simpler example", "in simple terms")
     * strictly for BM25/Dense search so retrieval targets the scientific concept rather than
     * unrelated figure captions containing the word "example".
     */
    fun cleanQueryForRetrieval(rawQuestion: String): String {
        var working = rawQuestion.trim()
        for (rx in WRAPPER_PHRASES) {
            working = rx.replace(working, " ")
        }
        working = working
            .replace(Regex("""\b(?:that|this|it)\b""", RegexOption.IGNORE_CASE), " ")
            .replace(Regex("""[?!.,;:]+$"""), "")
            .replace(Regex("""\s+"""), " ")
            .trim()
        return if (working.length >= 2) working else rawQuestion.trim()
    }

    fun resolveEffectiveMode(
        analysis: QueryAnalysis,
        preference: ChatModePreference,
        conceptGrounded: Boolean,
        contextHasMath: Boolean,
    ): EffectiveTurnMode {
        if (analysis.detectedMode == ScientificQueryMode.TEMPORAL_EXTERNAL) {
            return EffectiveTurnMode.TEMPORAL_EXTERNAL
        }

        val desired = when (preference) {
            ChatModePreference.STRICT_FACTS -> ScientificQueryMode.EXTRACTIVE_FACT
            ChatModePreference.EXPLAIN_TUTOR -> when (analysis.detectedMode) {
                ScientificQueryMode.INTUITION_ANALOGY -> ScientificQueryMode.INTUITION_ANALOGY
                ScientificQueryMode.WORKED_EXAMPLE -> ScientificQueryMode.WORKED_EXAMPLE
                ScientificQueryMode.EQUATION_EXPLAIN -> ScientificQueryMode.EQUATION_EXPLAIN
                else -> if (contextHasMath) ScientificQueryMode.WORKED_EXAMPLE else ScientificQueryMode.INTUITION_ANALOGY
            }
            ChatModePreference.AUTO -> analysis.detectedMode
        }

        // Off-paper routing:
        //  - If the user asks about a mathematical equation or foundational math concept NOT defined
        //    verbatim in the active paper, help them understand it via basic-math intuition under a
        //    transparent `BACKGROUND_MATH` badge instead of a dead-end refusal!
        //  - If the user asks for an example/analogy of an unrelated non-math topic (e.g. CRISPR-Cas9
        //    on an optimization paper, or quantum teleportation on ResNet), abstain cleanly!
        if (!conceptGrounded) {
            if (analysis.isMathOrEquationQuery &&
                preference != ChatModePreference.STRICT_FACTS
            ) {
                return EffectiveTurnMode.BACKGROUND_MATH
            }
            if (desired == ScientificQueryMode.WORKED_EXAMPLE ||
                desired == ScientificQueryMode.INTUITION_ANALOGY ||
                desired == ScientificQueryMode.EQUATION_EXPLAIN
            ) {
                return EffectiveTurnMode.OFF_PAPER_ABSTAIN
            }
        }

        return when (desired) {
            ScientificQueryMode.EXTRACTIVE_FACT -> EffectiveTurnMode.STRICT_FACT
            ScientificQueryMode.WORKED_EXAMPLE -> EffectiveTurnMode.WORKED_EXAMPLE
            ScientificQueryMode.INTUITION_ANALOGY -> EffectiveTurnMode.INTUITION_ANALOGY
            ScientificQueryMode.EQUATION_EXPLAIN -> EffectiveTurnMode.EQUATION_EXPLAIN
            ScientificQueryMode.COMPARE_SYNTHESIZE -> EffectiveTurnMode.COMPARE
            ScientificQueryMode.TEMPORAL_EXTERNAL -> EffectiveTurnMode.TEMPORAL_EXTERNAL
        }
    }
}

/**
 * Verifies that a user's explanation request actually corresponds to a concept present in the
 * active paper before claiming paper-grounded provenance.
 */
object ConceptExistenceGate {
    private val GENERIC_ACADEMIC_WORDS = setOf(
        "state", "guide", "model", "models", "system", "systems", "method", "methods",
        "process", "data", "step", "steps", "value", "values", "level", "form", "part",
        "task", "tasks", "score", "scores", "network", "networks", "function", "paper",
        "equation", "formula", "matrix", "vector", "theorem", "proof", "complex",
        // LaTeX command words that otherwise collide with ordinary English words ("parallel", "sum", "log")
        "frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "parallel", "log", "ln", "exp",
        "sin", "cos", "tan", "min", "max", "left", "right", "cdot", "times", "text", "tex",
        "mathrm", "mathbf", "mathbb", "mathcal", "operatorname", "begin", "end",
    )

    fun isConceptGroundedInPaper(
        analysis: QueryAnalysis,
        retrieved: RetrievedContext,
        tree: DocumentTree,
    ): Boolean {
        if (analysis.isDocumentOverview || retrieved.contextKey == HybridDocumentIndex.OVERVIEW_CONTEXT_KEY) {
            return true
        }
        if (analysis.isReferentialFollowUp) return true
        // Explicit numbered target ("Equation (1)", "Table 3", "Figure 2") present in query
        if (Regex("""\b(?:Table|Fig(?:ure|\.)?|Section|Sec\.|Equation|Eq\.)\s*\(?\d+""", RegexOption.IGNORE_CASE)
                .containsMatchIn(analysis.rawQuestion)
        ) {
            return true
        }
        if (analysis.topicTokens.isEmpty()) return true

        // Check ONLY actual paper text (primary section + top retrieved chunks), never synthetic [Equation Operator Guide] hints!
        val rawPaperEvidence = buildString {
            appendLine(retrieved.primarySection.body)
            retrieved.hits.forEach { appendLine(it.chunk.rawText) }
        }
        val evidenceTokens = ScientificTokenizer.tokenize(rawPaperEvidence).toHashSet()
        val evidenceCanonical = evidenceTokens.map { PaperKnowledgeIndex.canonicalSymbolKey(it) }.toHashSet()
        val headingTokens = tree.sections
            .flatMap { ScientificTokenizer.tokenize(it.title) }
            .toHashSet()
        val defKeys = retrieved.matchedDefinitions.map { it.canonicalKey }.toHashSet()

        val specificTopicTokens = analysis.topicTokens.filterNot { it in GENERIC_ACADEMIC_WORDS }
            .ifEmpty { analysis.topicTokens }

        val matchedTopicCount = specificTopicTokens.count { tok ->
            val canon = PaperKnowledgeIndex.canonicalSymbolKey(tok)
            tok in evidenceTokens ||
                tok in headingTokens ||
                canon in evidenceCanonical ||
                canon in defKeys
        }
        val requiredMatches = (specificTopicTokens.size + 1) / 2
        if (matchedTopicCount >= requiredMatches) return true

        val topDenseScore = retrieved.hits.firstOrNull()?.denseScore ?: 0f
        return matchedTopicCount >= 1 && topDenseScore >= 0.72f
    }
}

object ScientificPromptBuilder {

    /**
     * Compact, invariant system contract kept identical across Turn 1 and warm-KV-cache follow-up
     * turns so the `Conversation` never needs re-initialization when switching between modes.
     */
    val UNIFIED_SYSTEM_INSTRUCTION = """
        You are an offline scientific research-paper reading assistant and tutor.
        Ground all factual claims and numbers about the active paper strictly in the provided [Paper Evidence] (and attached figure if present), never inventing paper metrics.
        Follow the Turn Instruction at the end of each user message and answer ONLY for that single request.
    """.trimIndent()

    private fun turnInstructionFor(
        mode: EffectiveTurnMode,
        isOverviewContext: Boolean,
        prefersNumericExample: Boolean,
        requestsComplexDerivation: Boolean,
    ): String = when (mode) {
        EffectiveTurnMode.STRICT_FACT -> if (isOverviewContext) {
            "Turn Instruction: Explain clearly in 3-5 sentences what this research paper is about and trying to achieve — " +
                "the core problem it addresses, the main architecture or method it proposes, and its headline findings — using the [Paper Evidence] above. " +
                "Reply in plain paragraphs ONLY; do NOT output 'From the Paper' or 'Illustrative Example' headings on this turn."
        } else {
            "Turn Instruction: Answer clearly in 2-5 ordinary sentences based on the [Paper Evidence] above (including [Paper Thesis] and retrieved sections). " +
                "Cite exact numbers, formulas, and facts when present, and synthesize how or why the paper's mechanism works if the question is conceptual. " +
                "Reply in plain paragraphs ONLY; do NOT output 'From the Paper' or 'Illustrative Example' headings unless asked. " +
                "If the paper genuinely does not test or cover the requested detail, state clearly in 1-2 sentences that this paper does not report it."
        }

        EffectiveTurnMode.WORKED_EXAMPLE -> if (isOverviewContext) {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain clearly what this research paper is about and trying to achieve — the core problem, the main method or architecture, and its headline result — in 3-4 sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Do NOT look for an example inside the PDF. Create one concrete, easy-to-follow real-world scenario or 'Old Approach vs. This Paper's Approach' walkthrough showing what the paper's core idea actually does on a relatable sample task (such as a sample sentence, clinical/domain case, image, or system workflow — no fake numbers needed unless helpful). NEVER refuse or claim the evidence lacks a procedure or example."
        } else if (prefersNumericExample) {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain the exact formula, update rule, or mechanism and its symbol meanings in 2-4 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Walk through one short, 1-step basic arithmetic example using ONLY tiny simple numbers (such as 0, 1, 2, or 10, or a 2-element vector) to show how the formula works. Keep calculations strictly to simple 1-step addition/multiplication so every number is 100% exact — avoid multi-row matrix multiplications or complex decimal roots."
        } else {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain the concept, mechanism, procedure, or formula in 2-4 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Do NOT search the PDF for an example — create one yourself matched to the concept: if it is an architecture, workflow, or qualitative idea, walk through a concrete real-world scenario or sample input -> output story (no fake numbers required); if it is an equation, use tiny 1-step numbers (like 0, 1, 2, or 10) to show how it behaves. NEVER refuse or claim the evidence lacks an example."
        }

        EffectiveTurnMode.INTUITION_ANALOGY -> if (isOverviewContext) {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain clearly what this research paper is trying to achieve and its core idea in 3-4 sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Give one concrete, intuitive everyday analogy or mini story illustrating the paper's core idea so anyone can grasp it, ending with one sentence noting where the analogy stops compared to the actual model."
        } else {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain the core concept and why the authors introduce it in 2-3 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Give one short, concrete intuition or everyday analogy clarifying how the mechanism works, ending with one sentence noting where the analogy stops compared to the actual model."
        }

        EffectiveTurnMode.EQUATION_EXPLAIN ->
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "First state in 1 plain sentence what the equation computes overall (input -> output), then explain what each symbol and operator in the equation does using the [Paper Evidence] and any [Paper Notation & Definitions] / [Equation Operator Guide] above.\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Give a simple basic-math intuition for why the equation is structured this way — explain what happens qualitatively when a key term grows large vs. zero, using at most 1-step basic arithmetic with tiny numbers (0, 1, 2, or 10). Do NOT attempt multi-row matrix multiplication, multi-step decimal roots/exponentials, or formal proofs."

        EffectiveTurnMode.COMPARE ->
            "Turn Instruction: Compare the requested methods, sections, or table rows concisely using ONLY exact facts and numbers from the [Paper Evidence]. Reply without an 'Illustrative Example' heading unless asked."

        EffectiveTurnMode.TEMPORAL_EXTERNAL ->
            "Turn Instruction: Answer in 2-4 helpful sentences: first state what benchmark results, baselines, or state-of-the-art claims this paper reported at the time it was written using ONLY the [Paper Evidence]; second, state clearly that because this reader operates 100% offline on the PDF, checking post-publication developments, newer papers, or live 2026 standings requires an online search."

        EffectiveTurnMode.BACKGROUND_MATH -> if (requestsComplexDerivation) {
            "Turn Instruction: Note in 1 sentence that this mathematical problem is not derived inside the active paper. " +
                "Then explain in plain English what the mathematical terms/equation mean conceptually using basic intuition, and state honestly that multi-step symbolic proofs or complex numerical derivations are outside this offline 2B reading assistant's reliable arithmetic scope."
        } else {
            "Turn Instruction: Note briefly in 1 sentence that this mathematical expression or concept is general background knowledge not defined directly in the active paper. " +
                "Then break down what each symbol or operator means in plain English and illustrate the intuition using simple 1-step basic math (e.g., 0, 1, 2, or 10) without complex multi-step calculations."
        }

        EffectiveTurnMode.OFF_PAPER_ABSTAIN ->
            "Turn Instruction: State clearly in 1-2 sentences that the active paper does not cover this topic, so no paper-grounded explanation or example can be provided."
    }

    fun buildFirstTurnPrompt(
        evidenceText: String,
        question: String,
        mode: EffectiveTurnMode,
        isOverviewContext: Boolean = false,
        prefersNumericExample: Boolean = false,
        requestsComplexDerivation: Boolean = false,
    ): String = buildString {
        if (mode != EffectiveTurnMode.BACKGROUND_MATH) {
            appendLine("[Paper Evidence]")
            appendLine(evidenceText.trim())
            appendLine()
        }
        appendLine("Question: ${question.trim()}")
        appendLine()
        append(
            turnInstructionFor(
                mode = mode,
                isOverviewContext = isOverviewContext,
                prefersNumericExample = prefersNumericExample,
                requestsComplexDerivation = requestsComplexDerivation,
            )
        )
    }

    /**
     * Compact (~45-95 token) follow-up prompt sent into an already-warm GPU KV-cache
     * when the active `Conversation` already holds `[Paper Evidence]` for this section.
     */
    fun buildWarmFollowUpPrompt(
        question: String,
        mode: EffectiveTurnMode,
        extraDefinitions: String = "",
        isOverviewContext: Boolean = false,
        prefersNumericExample: Boolean = false,
        requestsComplexDerivation: Boolean = false,
    ): String = buildString {
        if (extraDefinitions.isNotBlank()) {
            appendLine(extraDefinitions.trim())
            appendLine()
        }
        appendLine("Follow-up Question (use the [Paper Evidence] earlier in this conversation): ${question.trim()}")
        appendLine()
        append(
            turnInstructionFor(
                mode = mode,
                isOverviewContext = isOverviewContext,
                prefersNumericExample = prefersNumericExample,
                requestsComplexDerivation = requestsComplexDerivation,
            )
        )
    }

    private val HTML_TAG_STRIP_REGEX = Regex("""</?[a-zA-Z!][^>]*>""")

    fun hasMathOrEquations(text: String): Boolean {
        val noHtml = HTML_TAG_STRIP_REGEX.replace(text, " ")
        return Regex("""(?:=|\bO\(|\bsoftmax\b|[α-ωΑ-Ω∑∏√]|_[0-9a-zA-Z]|\^[0-9a-zA-Z])""").containsMatchIn(noHtml)
    }
}

object TutorResponseParser {
    private val MODE_TAG_HEADER = Regex(
        """^\s*\[Response Mode:[^\]]*]\s*$""",
        RegexOption.IGNORE_CASE,
    )
    private val FROM_PAPER_HEADER = Regex(
        """^\s*(?:#{1,3}\s*)?(?:\*\*)?From the Paper(?:\*\*)?\s*:?\s*$""",
        RegexOption.IGNORE_CASE,
    )
    private val ILLUSTRATIVE_HEADER = Regex(
        """^\s*(?:#{1,3}\s*)?(?:\*\*)?(?:Illustrative Example|Simpler? Example|Worked (?:Toy )?Example|Intuitive Analogy|Simple Intuition)(?:\s*\([^)]*\))?(?:\*\*)?\s*:?\s*$""",
        RegexOption.IGNORE_CASE,
    )

    fun parse(rawText: String): ParsedTutorReply {
        if (rawText.isBlank()) return ParsedTutorReply("", null)
        val lines = rawText.lines()
        val paperLines = mutableListOf<String>()
        val exampleLines = mutableListOf<String>()
        var inExample = false

        for (line in lines) {
            val trimmed = line.trim()
            if (MODE_TAG_HEADER.matches(trimmed)) continue
            if (!inExample && FROM_PAPER_HEADER.matches(trimmed)) {
                continue
            }
            if (!inExample && ILLUSTRATIVE_HEADER.matches(trimmed)) {
                inExample = true
                continue
            }
            if (inExample) {
                exampleLines += line
            } else {
                paperLines += line
            }
        }

        val paperClean = paperLines.joinToString("\n").trim()
        val rawExample = exampleLines.joinToString("\n").trim().takeIf { it.isNotEmpty() }
        // Guardrail: never surface a broken self-refusing Illustrative Example box in the UI
        val exampleClean = rawExample?.takeUnless { EXAMPLE_SELF_REFUSAL_REGEX.containsMatchIn(it) }
        return ParsedTutorReply(
            paperZone = paperClean.ifEmpty { if (exampleClean == null) rawText.trim() else "" },
            illustrativeZone = exampleClean,
        )
    }

    private val EXAMPLE_SELF_REFUSAL_REGEX = Regex(
        """\b(?:does not contain a (?:procedure|formula|specific|simpler|concrete)|cannot illustrate a method|cannot be constructed using)\b""",
        RegexOption.IGNORE_CASE,
    )
}

/**
 * Fast (<1 ms) post-generation numeric verifier checking ONLY the `From the Paper` zone
 * against numbers present in the retrieved paper evidence (while permitting toy numbers
 * inside the fenced `Illustrative Example` zone).
 */
object NumericGroundingVerifier {
    private val METRIC_NUM_REGEX = Regex("""(?<![A-Za-z0-9_])(\d+\.\d+%?|\d{2,}(?:,\d{3})+|\d{3,}%?)(?![A-Za-z0-9_])""")
    private val STRUCTURAL_REF_REGEX = Regex(
        """\b(?:Page|Pages|Table|Figure|Fig\.|Section|Sec\.|Equation|Eq\.|Layer|Step)\s+\d+(?:\.\d+)*\b""",
        RegexOption.IGNORE_CASE,
    )

    fun findUngroundedPaperNumbers(paperZone: String, evidenceText: String): List<String> {
        if (paperZone.isBlank() || evidenceText.isBlank()) return emptyList()
        val scrubbedZone = STRUCTURAL_REF_REGEX.replace(paperZone, " ")
        val normEvidence = evidenceText.replace(",", "")

        val ungrounded = LinkedHashSet<String>()
        for (m in METRIC_NUM_REGEX.findAll(scrubbedZone)) {
            val rawNum = m.groupValues[1]
            val cleanNum = rawNum.trimEnd('%').replace(",", "")
            // Ignore plausible publication years (1985..2030) in citation mentions
            val asInt = cleanNum.toIntOrNull()
            if (asInt != null && asInt in 1985..2030 && !rawNum.endsWith("%")) continue
            if (!normEvidence.contains(cleanNum)) {
                ungrounded += rawNum
            }
        }
        return ungrounded.toList()
    }
}

/**
 * Deterministic (<0.5 ms) basic arithmetic verifier for 2B SLM illustrative examples:
 * catches mental-arithmetic slips (like `4 + 15 + 18 = 211` or `3 * 4 = 15`) inside
 * generated toy examples before the user trusts a miscalculated number.
 */
object BasicArithmeticVerifier {
    private val EXPR_EQ_RESULT_REGEX = Regex(
        """(?<![A-Za-z0-9_.\^])(-?\d+(?:\.\d+)?(?:\s*(?:\+|-|−|\*|×|\\times|\\cdot|/)\s*-?\d+(?:\.\d+)?)+)\s*=\s*(-?\d+(?:\.\d+)?)(?!\.\d|[A-Za-z0-9_\^%])"""
    )
    private val OP_TOKEN_REGEX = Regex("""(-?\d+(?:\.\d+)?)|(\+|-|−|\*|×|\\times|\\cdot|/)""")

    fun findArithmeticSlips(exampleText: String): List<String> {
        if (exampleText.isBlank()) return emptyList()
        val slips = mutableListOf<String>()
        for (m in EXPR_EQ_RESULT_REGEX.findAll(exampleText)) {
            val lhs = m.groupValues[1]
            val rhsStr = m.groupValues[2]
            val rhs = rhsStr.toDoubleOrNull() ?: continue
            val expected = evalSimpleArithmetic(lhs) ?: continue
            val tol = if (rhsStr.contains('.')) 0.06 else 0.001
            if (abs(expected - rhs) > tol) {
                val fmtExpected = if (abs(expected - expected.roundToLong()) < 1e-6) {
                    expected.roundToLong().toString()
                } else {
                    String.format(java.util.Locale.US, "%.3f", expected).trimEnd('0').trimEnd('.')
                }
                slips += "${lhs.replace("\\times", "×").replace("\\cdot", "·").trim()} = $rhsStr (expected $fmtExpected)"
            }
        }
        return slips
    }

    private fun evalSimpleArithmetic(expr: String): Double? {
        val tokens = OP_TOKEN_REGEX.findAll(expr).map { it.value }.toList()
        if (tokens.size < 3 || tokens.size % 2 == 0) return null
        val values = mutableListOf<Double>()
        val ops = mutableListOf<Char>()
        for (i in tokens.indices) {
            if (i % 2 == 0) {
                values += tokens[i].toDoubleOrNull() ?: return null
            } else {
                val op = when (tokens[i]) {
                    "+" -> '+'
                    "-", "−" -> '-'
                    "*", "×", "\\times", "\\cdot" -> '*'
                    "/" -> '/'
                    else -> return null
                }
                ops += op
            }
        }
        // Pass 1: * and /
        var idx = 0
        while (idx < ops.size) {
            val op = ops[idx]
            if (op == '*' || op == '/') {
                val a = values[idx]
                val b = values[idx + 1]
                if (op == '/' && abs(b) < 1e-12) return null
                values[idx] = if (op == '*') a * b else a / b
                values.removeAt(idx + 1)
                ops.removeAt(idx)
            } else {
                idx++
            }
        }
        // Pass 2: + and -
        var acc = values.firstOrNull() ?: return null
        for (j in ops.indices) {
            acc = if (ops[j] == '+') acc + values[j + 1] else acc - values[j + 1]
        }
        return acc
    }
}

object FollowUpChipSuggester {
    fun suggest(
        lastMode: EffectiveTurnMode,
        evidenceText: String,
        isOverviewContext: Boolean = false,
    ): List<FollowUpChip> {
        if (isOverviewContext && lastMode == EffectiveTurnMode.STRICT_FACT) {
            return listOf(
                FollowUpChip(
                    "Explain with an example",
                    "Explain what this paper's core method does with a concrete, simple example.",
                ),
                FollowUpChip(
                    "Intuitive analogy",
                    "Give me a simple intuitive analogy for the core idea of this paper.",
                ),
                FollowUpChip(
                    "Main results",
                    "What are the main quantitative benchmark results reported in this paper?",
                ),
            )
        }
        val hasMath = ScientificPromptBuilder.hasMathOrEquations(evidenceText)
        val hasTable = evidenceText.contains("| ") || evidenceText.contains("<table", ignoreCase = true)

        return when (lastMode) {
            EffectiveTurnMode.WORKED_EXAMPLE,
            EffectiveTurnMode.EQUATION_EXPLAIN -> buildList {
                add(FollowUpChip("Intuitive analogy", "Give me an intuitive everyday analogy for that."))
                add(FollowUpChip("Define symbols", "Define every mathematical symbol or term used above from the paper."))
                if (hasTable) {
                    add(FollowUpChip("Compare rows", "Compare the key rows and numbers in that table."))
                } else {
                    add(FollowUpChip("Key numbers", "List the exact numbers and hyperparameters mentioned in this section."))
                }
            }
            EffectiveTurnMode.INTUITION_ANALOGY -> buildList {
                add(
                    FollowUpChip(
                        if (hasMath) "Explain equation" else "Concrete example",
                        if (hasMath) "Break down the equation in this section piece by piece with basic intuition."
                        else "Give me a concrete scenario example of how that works.",
                    )
                )
                add(FollowUpChip("Define terms", "Define the technical terms in this section from the paper."))
                add(FollowUpChip("Key facts", "What exact experimental facts or claims does this section state?"))
            }
            else -> buildList {
                add(
                    FollowUpChip(
                        "Give an example",
                        "Can you provide a simple, concrete example of that?",
                    )
                )
                if (hasMath) {
                    add(
                        FollowUpChip(
                            "Break down equation",
                            "Explain the mathematical equation in this section piece by piece in simple terms.",
                        )
                    )
                } else if (hasTable) {
                    add(
                        FollowUpChip(
                            "Compare rows",
                            "Compare the most important rows and numbers in this table.",
                        )
                    )
                } else {
                    add(
                        FollowUpChip(
                            "Intuitive analogy",
                            "Give me a simple intuitive analogy for that.",
                        )
                    )
                }
                add(
                    FollowUpChip(
                        "Define terms",
                        "Define the key symbols and technical terms in this section.",
                    )
                )
            }
        }
    }
}
