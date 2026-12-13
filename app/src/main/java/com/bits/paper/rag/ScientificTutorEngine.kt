package com.bits.paper.rag

enum class ScientificQueryMode {
    EXTRACTIVE_FACT,
    WORKED_EXAMPLE,
    INTUITION_ANALOGY,
    COMPARE_SYNTHESIZE,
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
    COMPARE("COMPARE"),
    OFF_PAPER_ABSTAIN("OFF_PAPER_ABSTAIN"),
}

data class QueryAnalysis(
    val rawQuestion: String,
    val detectedMode: ScientificQueryMode,
    val isReferentialFollowUp: Boolean,
    val cleanedRetrievalQuery: String,
    val topicTokens: List<String>,
    val isDocumentOverview: Boolean = false,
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
 * and retrieval query de-noiser tailored for research-paper reading.
 */
object ScientificQueryAnalyzer {

    private val WORKED_EXAMPLE_REGEX = Regex(
        """\b(?:simpler?\s+examples?|simple\s+examples?|concrete\s+examples?|toy\s+examples?|worked\s+examples?|numeric(?:al)?\s+examples?|""" +
            """(?:with|using|via)\s+an?\s+(?:[a-z-]+,?\s+){0,3}examples?|give\s+(?:me\s+)?an?\s+(?:[a-z-]+,?\s+){0,3}examples?|""" +
            """for\s+example|step[- ]by[- ]step|walk(?:\s+me)?\s+through|plug(?:ging)?\s+in\s+numbers?|""" +
            """toy\s+math|small\s+numbers?|illustrate\s+how)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val INTUITION_ANALOGY_REGEX = Regex(
        """\b(?:analog(?:y|ies)|intuition|intuitively|eli5|like\s+i(?:'m|\s+am)\s+(?:five|5)|""" +
            """in\s+simple\s+terms|in\s+plain\s+(?:english|language|words)|easier\s+to\s+understand|""" +
            """for\s+a\s+beginner|layman(?:'s)?|explain\s+(?:it\s+|that\s+|this\s+)?more\s+simply|""" +
            """explain\s+(?:it\s+|that\s+|this\s+)?simply)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val COMPARE_REGEX = Regex(
        """\b(?:compare|comparison|difference\s+between|differ(?:s)?\s+from|versus|vs\.?|trade-?offs?|compare\s+(?:top\s+)?rows)\b""",
        RegexOption.IGNORE_CASE,
    )

    private val EXPLICIT_NUMBERED_TARGET_REGEX = Regex(
        """\b(?:Tables?|Fig(?:ure|\.)?s?|Sections?|Sec\.|Equations?|Eq\.|Algorithms?|Alg\.)\s*(\d+|[IVXLCDM]+)\b""",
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
        """(?:\bwhat\s+is\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\s+about\b|""" +
            """\bwhat\s+(?:does|is)\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\s+(?:propos(?:e|ing)|present(?:ing)?|introduc(?:e|ing)|do(?:ing)?|solv(?:e|ing)|show(?:ing)?|cover(?:ing)?)\b|""" +
            """\bexplain\s+(?:what\s+)?(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)(?:'s\s+(?:core\s+|main\s+)?(?:method|idea|approach|research))?\b|""" +
            """\b(?:give|tell|provide|write)?\s*(?:me\s+)?(?:an?\s+)?(?:brief\s+|short\s+|quick\s+|high[- ]level\s+)?(?:overview|summary|tl;?dr|gist|big\s+picture)(?:\s+of\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\b|""" +
            """\bwhat\s+(?:is|are)\s+the\s+(?:main|core|key|central|primary)\s+(?:idea|goal|purpose|contribution|problem|topic|thesis|takeaway|focus)s?(?:\s+of\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript))?\b|""" +
            """\bwhat\s+problem\s+does\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\s+(?:solve|address|tackle)\b|""" +
            """\bsummarize\s+(?:this|the)\s+(?:doc|document|paper|pdf|article|research|study|work|manuscript)\b)""",
        RegexOption.IGNORE_CASE,
    )

    // Pedagogical/conversational wrapper phrases stripped ONLY from the search index query
    private val WRAPPER_PHRASES = listOf(
        Regex("""\b(?:can|could|would)\s+you\s+(?:please\s+)?""", RegexOption.IGNORE_CASE),
        Regex("""\bplease\b""", RegexOption.IGNORE_CASE),
        Regex("""\b(?:with|using|via|by\s+giving)\s+an?\s+(?:simpler?|simple|easy|concrete|small|toy|worked|numerical)?\s*(?:example|analogy|walkthrough)s?\b""", RegexOption.IGNORE_CASE),
        Regex("""\bgive\s+(?:me\s+)?an?\s+(?:simpler?|simple|easy|concrete|small|toy|worked|numerical)?\s*(?:example|analogy|walkthrough|intuition)s?\s*(?:of|for|about|on)?\b""", RegexOption.IGNORE_CASE),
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
        "example", "examples", "toy", "worked", "numerical", "number", "numbers", "math",
        "analogy", "analogies", "intuition", "intuitive", "plain", "english", "terms",
        "step", "steps", "walk", "walkthrough", "through", "mean", "means", "meaning",
        "concept", "idea", "method", "mechanism", "formula", "equation", "section", "paper",
        "doc", "document", "pdf", "article", "research", "study", "work", "manuscript",
        "about", "overview", "summary", "summarize", "tldr", "gist",
        "part", "point", "above", "previous", "same", "more", "easier", "understand",
        "give", "show", "tell", "help", "define", "symbols", "symbol", "rows", "row",
        "top", "key", "compare", "comparison", "why", "work", "works", "used", "using",
        "small", "tiny", "concrete", "everyday", "real", "world", "beginner", "eli5",
    )

    fun analyze(rawQuestion: String, hasPriorTurn: Boolean): QueryAnalysis {
        val trimmed = rawQuestion.trim()
        val mode = when {
            WORKED_EXAMPLE_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.WORKED_EXAMPLE
            INTUITION_ANALOGY_REGEX.containsMatchIn(trimmed) -> ScientificQueryMode.INTUITION_ANALOGY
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
        val desired = when (preference) {
            ChatModePreference.STRICT_FACTS -> ScientificQueryMode.EXTRACTIVE_FACT
            ChatModePreference.EXPLAIN_TUTOR -> when (analysis.detectedMode) {
                ScientificQueryMode.INTUITION_ANALOGY -> ScientificQueryMode.INTUITION_ANALOGY
                ScientificQueryMode.WORKED_EXAMPLE -> ScientificQueryMode.WORKED_EXAMPLE
                else -> if (contextHasMath) ScientificQueryMode.WORKED_EXAMPLE else ScientificQueryMode.INTUITION_ANALOGY
            }
            ChatModePreference.AUTO -> analysis.detectedMode
        }

        // Concept-Existence Gate: never invent teaching examples for off-paper topics!
        if ((desired == ScientificQueryMode.WORKED_EXAMPLE || desired == ScientificQueryMode.INTUITION_ANALOGY) &&
            !conceptGrounded
        ) {
            return EffectiveTurnMode.OFF_PAPER_ABSTAIN
        }

        return when (desired) {
            ScientificQueryMode.EXTRACTIVE_FACT -> EffectiveTurnMode.STRICT_FACT
            ScientificQueryMode.WORKED_EXAMPLE -> EffectiveTurnMode.WORKED_EXAMPLE
            ScientificQueryMode.INTUITION_ANALOGY -> EffectiveTurnMode.INTUITION_ANALOGY
            ScientificQueryMode.COMPARE_SYNTHESIZE -> EffectiveTurnMode.COMPARE
        }
    }
}

/**
 * Verifies that a user's explanation request actually corresponds to a concept present in the
 * active paper before allowing pedagogical example/analogy generation.
 */
object ConceptExistenceGate {
    private val GENERIC_ACADEMIC_WORDS = setOf(
        "state", "guide", "model", "models", "system", "systems", "method", "methods",
        "process", "data", "step", "steps", "value", "values", "level", "form", "part",
        "task", "tasks", "score", "scores", "network", "networks", "function", "paper",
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
        if (analysis.topicTokens.isEmpty()) return true

        val evidenceTokens = ScientificTokenizer.tokenize(retrieved.expandedContextText).toHashSet()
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
        // Require at least half of the distinct concept tokens to appear in the retrieved evidence/headings/glossary
        val requiredMatches = (specificTopicTokens.size + 1) / 2
        if (matchedTopicCount >= requiredMatches) return true

        // Allow strong dense semantic match when user paraphrases without exact lexical overlap
        val topDenseScore = retrieved.hits.firstOrNull()?.denseScore ?: 0f
        return matchedTopicCount >= 1 && topDenseScore >= 0.72f
    }
}

object ScientificPromptBuilder {

    /**
     * Compact, invariant system contract kept identical across Turn 1 and warm-KV-cache follow-up
     * turns so the `Conversation` never needs re-initialization when switching between strict facts
     * and worked examples on the same paper section.
     *
     * IMPORTANT (Gemma 4 E2B 2B-model finding): Never list multiple numbered mode templates inside
     * the system prompt — a 2B model will echo the template headers and generate all modes sequentially.
     * Instead, keep the invariant grounding contract here and pass ONLY the active turn's instruction
     * in the user turn below.
     */
    val UNIFIED_SYSTEM_INSTRUCTION = """
        You are an offline scientific research-paper reading assistant and tutor.
        Ground every claim about the paper strictly in the provided [Paper Evidence] (and attached figure if present), citing exact symbols and numbers without inventing paper results.
        Follow the Turn Instruction at the end of each user message and answer ONLY for that single request.
    """.trimIndent()

    private fun turnInstructionFor(
        mode: EffectiveTurnMode,
        isOverviewContext: Boolean,
    ): String = when (mode) {
        EffectiveTurnMode.STRICT_FACT -> if (isOverviewContext) {
            "Turn Instruction: Explain clearly in 3-5 sentences what this research paper is about — the core problem it addresses, " +
                "the main architecture or method it proposes, and its headline findings — using ONLY the [Paper Evidence] above. " +
                "Reply in plain paragraphs ONLY; do NOT output 'From the Paper' or 'Illustrative Example' headings on this turn."
        } else {
            "Turn Instruction: Answer concisely in 2-5 ordinary sentences using ONLY the [Paper Evidence] above. " +
                "Cite exact numbers, formulas, and facts from the evidence. " +
                "Reply in plain paragraphs ONLY; do NOT output 'From the Paper' or 'Illustrative Example' headings unless asked. " +
                "If the [Paper Evidence] does not contain the answer, state clearly in 1-2 sentences that the paper context does not contain it."
        }

        EffectiveTurnMode.WORKED_EXAMPLE -> if (isOverviewContext) {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain clearly what this research paper is about — the core problem it addresses, the main architecture or method it introduces, and its headline findings — in 3-4 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Create one concrete, easy-to-follow real-world mini example or input -> output scenario showing what this paper's core method actually does on a sample task (for example, how it processes a short sample sentence, image, or training step in practice compared to older methods). Invent simple illustrative inputs freely from your understanding of the paper's research — NEVER refuse or claim the evidence lacks a procedure or example."
        } else {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain the mechanism, concept, procedure, formula, or table finding in 2-4 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Walk through one short, concrete worked toy example — using tiny numbers or 2x2 matrices when an equation is present, a sample sentence / trace when procedural, OR a concrete mini input -> output scenario showing what the concept or architecture does in practice when no equation is present. Invent simple toy inputs freely to illustrate how the paper's idea works — NEVER refuse or claim the evidence lacks a procedure or example."
        }

        EffectiveTurnMode.INTUITION_ANALOGY -> if (isOverviewContext) {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain clearly what this research paper is about — the problem it solves and the main idea it proposes — in 3-4 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Give one concrete, intuitive everyday analogy or mini scenario illustrating the paper's core idea so anyone can grasp how it works, ending with one sentence noting where the analogy stops compared to the actual model. NEVER refuse to give an example."
        } else {
            "Turn Instruction: Reply using ONLY these two plain-text section headings (no markdown # or **):\n" +
                "From the Paper\n" +
                "Explain the core concept and why the authors introduce it in 2-3 clear sentences using ONLY the [Paper Evidence].\n\n" +
                "Illustrative Example (Not from Paper)\n" +
                "Give one short, concrete intuition or everyday analogy clarifying how the mechanism works, ending with one sentence noting where the analogy stops compared to the actual model."
        }

        EffectiveTurnMode.COMPARE ->
            "Turn Instruction: Compare the requested methods, sections, or table rows concisely using ONLY exact facts and numbers from the [Paper Evidence]. Reply without an 'Illustrative Example' heading unless asked."

        EffectiveTurnMode.OFF_PAPER_ABSTAIN ->
            "Turn Instruction: State clearly in 1-2 sentences that the active paper does not cover this topic, so no paper-grounded explanation or example can be provided."
    }

    fun buildFirstTurnPrompt(
        evidenceText: String,
        question: String,
        mode: EffectiveTurnMode,
        isOverviewContext: Boolean = false,
    ): String = buildString {
        appendLine("[Paper Evidence]")
        appendLine(evidenceText.trim())
        appendLine()
        appendLine("Question: ${question.trim()}")
        appendLine()
        append(turnInstructionFor(mode, isOverviewContext))
    }

    /**
     * Compact (~45-85 token) follow-up prompt sent into an already-warm GPU KV-cache
     * when the active `Conversation` already holds `[Paper Evidence]` for this section.
     */
    fun buildWarmFollowUpPrompt(
        question: String,
        mode: EffectiveTurnMode,
        extraDefinitions: String = "",
        isOverviewContext: Boolean = false,
    ): String = buildString {
        if (extraDefinitions.isNotBlank()) {
            appendLine(extraDefinitions.trim())
            appendLine()
        }
        appendLine("Follow-up Question (use the [Paper Evidence] earlier in this conversation): ${question.trim()}")
        appendLine()
        append(turnInstructionFor(mode, isOverviewContext))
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
        """^\s*(?:#{1,3}\s*)?(?:\*\*)?(?:Illustrative Example|Simpler? Example|Worked (?:Toy )?Example|Intuitive Analogy)(?:\s*\([^)]*\))?(?:\*\*)?\s*:?\s*$""",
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
            EffectiveTurnMode.WORKED_EXAMPLE -> buildList {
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
                        if (hasMath) "Toy math example" else "Concrete example",
                        if (hasMath) "Walk through that formula step by step with tiny toy numbers."
                        else "Explain that step by step with a concrete simpler example.",
                    )
                )
                add(FollowUpChip("Define terms", "Define the technical terms in this section from the paper."))
                add(FollowUpChip("Key facts", "What exact experimental facts or claims does this section state?"))
            }
            else -> buildList {
                add(
                    FollowUpChip(
                        "Simpler example",
                        "Explain that with a simpler worked example.",
                    )
                )
                if (hasMath) {
                    add(
                        FollowUpChip(
                            "Toy math walkthrough",
                            "Walk through the equation above step by step using tiny toy numbers.",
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
