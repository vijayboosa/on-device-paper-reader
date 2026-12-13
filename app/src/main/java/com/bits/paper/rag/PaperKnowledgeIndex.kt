package com.bits.paper.rag

import kotlin.math.max
import kotlin.math.min

data class SymbolDefinition(
    val symbol: String,
    val canonicalKey: String,
    val snippet: String,
    val sectionTitle: String,
    val page: Int,
)

/**
 * Compile-once (<10 ms, 0 LLM calls) structural knowledge index over a scientific paper's
 * [DocumentTree], inspired by ScholarPhi (Head et al., CHI 2021) and cross-reference RAG:
 *  1. Harvests paper-wide acronym definitions, symbol/hyperparameter bindings (`dmodel = 512`,
 *     `β2 = 0.999`), and `where`-clause notation definitions with Greek/subscript canonicalization.
 *  2. Builds an O(1) cross-reference map for `Table N`, `Figure M`, and `Section X.Y` targets.
 *  3. Compacts verbose HTML `<table>` markup into token-efficient pipe rows without losing digits.
 */
class PaperKnowledgeIndex private constructor(
    val paperTitle: String,
    val paperThesisCard: String,
    val definitions: List<SymbolDefinition>,
    private val defsByKey: Map<String, SymbolDefinition>,
    private val tableChunksById: Map<String, List<DocumentChunk>>,
    private val figureChunksById: Map<String, List<DocumentChunk>>,
    private val sectionChunksByNum: Map<String, List<DocumentChunk>>,
) {
    val indexedTableCount: Int get() = tableChunksById.size
    val indexedFigureCount: Int get() = figureChunksById.size
    val indexedSectionCount: Int get() = sectionChunksByNum.size

    /**
     * Builds a deterministic `<1 ms` operator & symbol cheat-sheet when explaining mathematical
     * equations so the 2B model focuses on accurate conceptual roles instead of guessing notation.
     */
    fun buildEquationOperatorGuide(query: String, evidenceSnippet: String, maxItems: Int = 4): String {
        val combined = "$query\n${evidenceSnippet.take(1600)}"
        val hints = mutableListOf<String>()
        for ((rx, explanation) in STANDARD_MATH_OPERATORS) {
            if (rx.containsMatchIn(combined)) {
                hints += "- $explanation"
                if (hints.size >= maxItems) break
            }
        }
        return if (hints.isEmpty()) "" else "[Equation Operator Guide]\n" + hints.joinToString("\n")
    }

    /**
     * Finds paper-defined symbols, hyperparameters, or acronyms referenced in [query] or [evidenceSnippet].
     */
    fun lookupRelevantDefinitions(
        query: String,
        evidenceSnippet: String,
        maxItems: Int = 5,
    ): List<SymbolDefinition> {
        if (definitions.isEmpty()) return emptyList()
        val matched = LinkedHashMap<String, SymbolDefinition>()

        // 1. Prioritize symbols/acronyms mentioned directly in the user's question
        for (candidate in extractCandidateKeys(query)) {
            val def = defsByKey[candidate] ?: continue
            matched.putIfAbsent(def.canonicalKey, def)
            if (matched.size >= maxItems) return matched.values.toList()
        }

        // 2. Supplement with symbols appearing in the primary retrieved passage
        for (candidate in extractCandidateKeys(evidenceSnippet.take(1600))) {
            val def = defsByKey[candidate] ?: continue
            // Skip single-letter symbols from body scan unless also in query (avoids noise on 'A' or 'N')
            if (def.canonicalKey.length == 1 && !def.symbol.any { it.code > 127 }) continue
            matched.putIfAbsent(def.canonicalKey, def)
            if (matched.size >= maxItems) break
        }
        return matched.values.toList()
    }

    fun formatDefinitionsBlock(defs: List<SymbolDefinition>, maxChars: Int = 360): String {
        if (defs.isEmpty()) return ""
        val sb = StringBuilder("[Paper Notation & Definitions]\n")
        for (d in defs) {
            val line = "- ${d.symbol}: ${d.snippet} (p. ${d.page})\n"
            if (sb.length + line.length > maxChars) break
            sb.append(line)
        }
        return if (sb.lines().size <= 2) "" else sb.toString().trimEnd()
    }

    /**
     * Resolves explicit `Table N`, `Figure M`, and `Section X.Y` references in [query] (first)
     * and outgoing references in [primaryHitText] (second) in O(1).
     */
    fun resolveCrossReferences(
        query: String,
        primaryHitText: String = "",
        maxTargets: Int = 3,
    ): List<DocumentChunk> {
        val results = LinkedHashMap<String, DocumentChunk>()

        fun collectFrom(text: String, includeSections: Boolean) {
            for (m in TABLE_REF_REGEX.findAll(text)) {
                val key = normalizeRefNumber(m.groupValues[1])
                tableChunksById[key]?.forEach { ch ->
                    if (results.size < maxTargets) results.putIfAbsent(ch.id, ch)
                }
            }
            for (m in FIGURE_REF_REGEX.findAll(text)) {
                val key = normalizeRefNumber(m.groupValues[1])
                figureChunksById[key]?.forEach { ch ->
                    if (results.size < maxTargets) results.putIfAbsent(ch.id, ch)
                }
            }
            if (includeSections) {
                for (m in SECTION_REF_REGEX.findAll(text)) {
                    val key = m.groupValues[1].trimEnd('.')
                    sectionChunksByNum[key]?.take(2)?.forEach { ch ->
                        if (results.size < maxTargets) results.putIfAbsent(ch.id, ch)
                    }
                }
            }
        }

        collectFrom(query, includeSections = true)
        if (results.size < maxTargets && primaryHitText.isNotBlank()) {
            collectFrom(primaryHitText.take(1500), includeSections = false)
        }
        return results.values.toList()
    }

    companion object {
        private val HTML_TAG_REGEX = Regex("""</?[a-zA-Z][^>]*>""")
        private val HTML_ROW_CLOSE = Regex("""</tr>\s*""", RegexOption.IGNORE_CASE)
        private val HTML_CELL_CLOSE = Regex("""</t[hd]>\s*""", RegexOption.IGNORE_CASE)
        private val HTML_TABLE_WRAP = Regex("""</?(?:table|thead|tbody|tfoot)[^>]*>""", RegexOption.IGNORE_CASE)
        private val MULTI_SPACE = Regex("""[ \t]+""")
        private val MULTI_NL = Regex("""\n{3,}""")

        // Acronym definition: "Low-Rank Adaptation (LoRA)", "Multi-Head Attention (MHA)"
        private val ACRONYM_DEF_REGEX = Regex(
            """\b([A-Z][A-Za-z0-9-]+(?:\s+(?:of|for|in|and|to|with|on|by|the|[A-Z][A-Za-z0-9-]+)){1,6})\s*\(([A-Z][A-Za-z0-9-]{1,8})\)"""
        )

        // Symbol binding: "dmodel = 512", "d_model = 512", "β1 = 0.9", "H = 768", "r = 8"
        private val SYMBOL_BINDING_REGEX = Regex(
            """(?:^|[\s(,;])((?:d_?model|d_?[kv]|d_?ff|warmup_steps|learning_rate|[A-Za-z]_[A-Za-z0-9]+|[α-ωΑ-Ω][0-9_t]*|beta_?[12]?|alpha|epsilon|gamma|lambda|[NHLArhk]))\s*=\s*([-+]?\d+(?:[.,]\d+)?%?(?:\s*[×x·*]\s*10[−-]?\d+|[MBk])?)"""
        )

        // Where-clause definition: "where Q, K, V are..." or "where dk denotes..."
        private val WHERE_CLAUSE_REGEX = Regex(
            """\bwhere\s+([A-Za-zα-ωΑ-Ω][A-Za-z0-9_α-ωΑ-Ω]{0,10})\s+(?:is|denotes|represents|indicates)\s+([^.;\n]{8,95})""",
            RegexOption.IGNORE_CASE,
        )

        private val STANDARD_MATH_OPERATORS: List<Pair<Regex, String>> = listOf(
            Regex("""\bsoftmax\b""", RegexOption.IGNORE_CASE) to
                "softmax(z): normalizes raw scores into positive attention/probability weights that sum to 1.",
            Regex("""(?:\^T\b|ᵀ)""") to
                "X^T (transpose): flips rows and columns so inner dimensions align for dot-product similarity.",
            Regex("""(?:\\sqrt|√)""") to
                "√x (square root): scales down variance/magnitude (e.g., √d_k prevents large dot-products from saturating softmax).",
            Regex("""(?:\\sum\b|∑)""") to
                "∑ (summation): adds the expression across all indexed items.",
            Regex("""(?:\\prod\b|∏)""") to
                "∏ (product): multiplies the indexed terms together (often joint probability across steps).",
            Regex("""(?:\\int\b|∫)""") to
                "∫ (integral): accumulates continuous values / area over the variable's domain.",
            Regex("""(?:\bE\[|\\mathbb\{E\}|𝔼\[)""") to
                "E[X] (expected value): probability-weighted long-run average of X.",
            Regex("""(?:\bKL\b|D_?\{?KL)""") to
                "KL divergence: measures how much one probability distribution diverges from a reference (>= 0; 0 when equal).",
            Regex("""(?:\\nabla\b|∇)""") to
                "∇ (gradient): derivative vector pointing in the direction of steepest increase of the loss/function.",
            Regex("""(?:\barg\s*max\b|\bargmax\b|\barg\s*min\b|\bargmin\b)""", RegexOption.IGNORE_CASE) to
                "argmax / argmin: selects the input choice that maximizes / minimizes the score.",
            Regex("""(?:\\in\s*(?:\\mathbb\{R\}|R|ℝ)\^|∈\s*ℝ)""") to
                "X ∈ ℝ^(a×b): real-valued matrix/vector with shape (a rows × b columns).",
            Regex("""(?:\\odot\b|⊙|\belement-?wise\b)""", RegexOption.IGNORE_CASE) to
                "⊙ (element-wise operation): combines matching coordinates one-by-one without row×column summing.",
            Regex("""(?:\blog\b|\bln\b)""", RegexOption.IGNORE_CASE) to
                "log / ln: turns products into sums (log(1)=0; probabilities near 0 have large negative log).",
        )

        private val TABLE_REF_REGEX = Regex("""\bTables?\s+(\d+|[IVXLCDM]+)\b""", RegexOption.IGNORE_CASE)
        private val TABLE_CAPTION_START_REGEX = Regex(
            """^(?:\*\*)?Tables?\s+(\d+|[IVXLCDM]+)\b[.:]?""",
            setOf(RegexOption.IGNORE_CASE, RegexOption.MULTILINE),
        )
        private val FIGURE_REF_REGEX = Regex("""\bFig(?:ure|\.)?s?\s+(\d+|[IVXLCDM]+)\b""", RegexOption.IGNORE_CASE)
        private val SECTION_REF_REGEX = Regex("""\b(?:Section|Sec\.|§)\s*(\d+(?:\.\d+)*)\b""", RegexOption.IGNORE_CASE)
        private val HEADING_NUM_PREFIX = Regex("""^(\d+(?:\.\d+)*)\b""")

        private val QUERY_TOKEN_REGEX = Regex("""[A-Za-zα-ωΑ-Ω][A-Za-z0-9_α-ωΑ-Ω-]{0,18}""")

        private val GREEK_NAME_TO_SYMBOL = mapOf(
            "alpha" to "α",
            "beta" to "β",
            "beta1" to "β1",
            "beta2" to "β2",
            "gamma" to "γ",
            "delta" to "δ",
            "epsilon" to "ε",
            "lambda" to "λ",
            "mu" to "μ",
            "sigma" to "σ",
            "tau" to "τ",
            "theta" to "θ",
        )

        private val COMMON_STOP_SYMBOLS = setOf(
            "the", "and", "for", "with", "from", "this", "that", "table", "figure", "fig", "sec", "page",
        )

        fun canonicalSymbolKey(raw: String): String {
            val cleaned = raw.trim()
                .lowercase()
                .replace("_", "")
                .replace("-", "")
            return GREEK_NAME_TO_SYMBOL[cleaned] ?: cleaned
        }

        private fun extractCandidateKeys(text: String): List<String> {
            val keys = LinkedHashSet<String>()
            for (m in QUERY_TOKEN_REGEX.findAll(text)) {
                val tok = m.value
                val key = canonicalSymbolKey(tok)
                if (key.isNotEmpty() && key !in COMMON_STOP_SYMBOLS) {
                    keys += key
                }
            }
            return keys.toList()
        }

        private fun normalizeRefNumber(raw: String): String = when (raw.uppercase()) {
            "I" -> "1"
            "II" -> "2"
            "III" -> "3"
            "IV" -> "4"
            "V" -> "5"
            "VI" -> "6"
            "VII" -> "7"
            "VIII" -> "8"
            "IX" -> "9"
            "X" -> "10"
            else -> raw.trim()
        }

        /**
         * Converts verbose HTML `<table><tr><td>` markup into compact pipe-separated rows
         * (`~45-55%` fewer tokens for Gemma 4 E2B prefill while preserving 100% of numbers).
         */
        fun compactTableHtmlForLlm(text: String): String {
            if (!text.contains("<table", ignoreCase = true) && !text.contains("<td", ignoreCase = true)) {
                return text
            }
            val lines = text
                .replace(HTML_TABLE_WRAP, "\n")
                .replace(HTML_ROW_CLOSE, "\n")
                .replace(HTML_CELL_CLOSE, " | ")
                .replace(HTML_TAG_REGEX, "")
                .lines()
                .map { ln ->
                    val collapsed = ln.replace(MULTI_SPACE, " ").trim().trimEnd('|').trim()
                    if (collapsed.contains(" | ")) "| $collapsed |" else collapsed
                }
            return lines.joinToString("\n")
                .replace(MULTI_NL, "\n\n")
                .trim()
        }

        fun build(tree: DocumentTree): PaperKnowledgeIndex {
            val defsByKey = LinkedHashMap<String, SymbolDefinition>()
            val tableMap = LinkedHashMap<String, MutableList<DocumentChunk>>()
            val figureMap = LinkedHashMap<String, MutableList<DocumentChunk>>()
            val sectionMap = LinkedHashMap<String, MutableList<DocumentChunk>>()

            val sectionById = tree.sectionById

            // 1. Harvest acronym, symbol-binding, and where-clause definitions across sections
            for (sec in tree.sections) {
                if (sec.body.isBlank()) continue
                val cleanBody = HTML_TAG_REGEX.replace(sec.body, " ").replace(MULTI_SPACE, " ")

                for (m in ACRONYM_DEF_REGEX.findAll(cleanBody)) {
                    val expansion = m.groupValues[1].trim()
                    val acronym = m.groupValues[2].trim()
                    if (acronym.all { it.isDigit() }) continue
                    val key = canonicalSymbolKey(acronym)
                    if (key in COMMON_STOP_SYMBOLS || key in defsByKey) continue
                    defsByKey[key] = SymbolDefinition(
                        symbol = acronym,
                        canonicalKey = key,
                        snippet = expansion,
                        sectionTitle = sec.title,
                        page = sec.pageStart,
                    )
                }

                for (m in SYMBOL_BINDING_REGEX.findAll(cleanBody)) {
                    val sym = m.groupValues[1].trim()
                    val value = m.groupValues[2].trim()
                    val key = canonicalSymbolKey(sym)
                    if (key in COMMON_STOP_SYMBOLS || key in defsByKey) continue
                    val start = max(0, m.range.first - 28)
                    val end = min(cleanBody.length, m.range.last + 48)
                    val clause = cleanBody.substring(start, end).trim()
                    defsByKey[key] = SymbolDefinition(
                        symbol = "$sym = $value",
                        canonicalKey = key,
                        snippet = clause,
                        sectionTitle = sec.title,
                        page = sec.pageStart,
                    )
                }

                for (m in WHERE_CLAUSE_REGEX.findAll(cleanBody)) {
                    val sym = m.groupValues[1].trim()
                    val desc = m.groupValues[2].trim()
                    val key = canonicalSymbolKey(sym)
                    if (key in COMMON_STOP_SYMBOLS || key in defsByKey) continue
                    defsByKey[key] = SymbolDefinition(
                        symbol = sym,
                        canonicalKey = key,
                        snippet = desc,
                        sectionTitle = sec.title,
                        page = sec.pageStart,
                    )
                }
            }

            // 2. Index cross-references for atomic Table, Figure, and numbered Section chunks
            val chunkById = tree.chunkById
            for (ch in tree.chunks) {
                val sec = sectionById[ch.parentSectionId]
                if (sec != null) {
                    val numMatch = HEADING_NUM_PREFIX.find(sec.title.trim())
                    if (numMatch != null) {
                        sectionMap.getOrPut(numMatch.groupValues[1]) { mutableListOf() }.add(ch)
                    }
                }

                when (ch.kind) {
                    ChunkKind.TABLE -> {
                        val compact = compactTableHtmlForLlm(ch.rawText)
                        var nums = TABLE_REF_REGEX.findAll(compact)
                            .map { normalizeRefNumber(it.groupValues[1]) }
                            .distinct()
                            .toList()
                        if (nums.isEmpty()) {
                            val prevTail = ch.prevChunkId?.let { chunkById[it]?.rawText?.takeLast(260) }.orEmpty()
                            nums = TABLE_REF_REGEX.findAll(prevTail)
                                .map { normalizeRefNumber(it.groupValues[1]) }
                                .distinct()
                                .toList()
                        }
                        for (n in nums) {
                            tableMap.getOrPut(n) { mutableListOf() }.add(ch)
                        }
                    }
                    ChunkKind.FIGURE -> {
                        val nums = FIGURE_REF_REGEX.findAll(ch.rawText)
                            .map { normalizeRefNumber(it.groupValues[1]) }
                            .distinct()
                            .toList()
                        for (n in nums) {
                            figureMap.getOrPut(n) { mutableListOf() }.add(ch)
                        }
                    }
                    ChunkKind.PROSE -> {
                        // Also index caption-led or borderless table chunks starting with "Table N"
                        val capMatch = TABLE_CAPTION_START_REGEX.find(ch.rawText.take(300))
                        if (capMatch != null) {
                            val n = normalizeRefNumber(capMatch.groupValues[1])
                            tableMap.getOrPut(n) { mutableListOf() }.add(ch)
                        }
                    }
                }
            }

            val thesisCard = extractPaperThesisCard(tree)

            return PaperKnowledgeIndex(
                paperTitle = tree.title,
                paperThesisCard = thesisCard,
                definitions = defsByKey.values.toList(),
                defsByKey = defsByKey,
                tableChunksById = tableMap,
                figureChunksById = figureMap,
                sectionChunksByNum = sectionMap,
            )
        }

        private fun extractPaperThesisCard(tree: DocumentTree, maxSummaryChars: Int = 440): String {
            if (tree.sections.isEmpty()) return ""
            val abstractSec = tree.sections.firstOrNull {
                it.title.equals("Abstract", ignoreCase = true) ||
                    it.title.contains("abstract", ignoreCase = true)
            } ?: tree.sections.firstOrNull {
                it.pageStart == 1 && Regex("""\babstract\b""", RegexOption.IGNORE_CASE).containsMatchIn(it.body)
            }
            val candidateBody = when {
                abstractSec != null && abstractSec.body.isNotBlank() -> {
                    val idx = Regex("""\babstract\b[\s:—–-]*""", RegexOption.IGNORE_CASE)
                        .find(abstractSec.body)
                        ?.takeIf { !abstractSec.title.contains("abstract", ignoreCase = true) }
                        ?.range?.last
                    if (idx != null && idx + 1 < abstractSec.body.length) {
                        abstractSec.body.substring(idx + 1)
                    } else {
                        abstractSec.body
                    }
                }
                else -> {
                    // Fallback for papers without an explicit "Abstract" heading (e.g., clinical/title preprints)
                    val introOrFirst = tree.sections.firstOrNull {
                        val low = it.title.lowercase()
                        low.contains("introduction") || (it.pageStart == 1 && it.body.length >= 160)
                    } ?: tree.sections.first()
                    introOrFirst.body
                }
            }
            val cleaned = compactTableHtmlForLlm(candidateBody)
                .lineSequence()
                .map { it.trim() }
                .filter { line ->
                    line.isNotEmpty() &&
                        !line.startsWith("![") &&
                        !line.startsWith("<!--") &&
                        !line.contains("@") // skip raw author email lines on title page fallback
                }
                .joinToString(" ")
                .replace(MULTI_SPACE, " ")
                .trim()

            if (cleaned.isEmpty()) return "[Paper Thesis]\nPaper: ${tree.title}"

            val summary = if (cleaned.length <= maxSummaryChars) {
                cleaned
            } else {
                // Keep opening (problem + method) and closing (headline result/conclusion) of the Abstract!
                val headBudget = (maxSummaryChars * 0.60f).toInt()
                val tailBudget = maxSummaryChars - headBudget - 5
                val headEnd = cleaned.lastIndexOf(' ', headBudget).takeIf { it > headBudget / 2 } ?: headBudget
                val tailStartRaw = (cleaned.length - tailBudget).coerceAtLeast(headEnd)
                val tailStart = cleaned.indexOf(' ', tailStartRaw).takeIf { it in tailStartRaw..(tailStartRaw + 40) }
                    ?: tailStartRaw
                cleaned.substring(0, headEnd).trimEnd() + " ... " + cleaned.substring(tailStart).trimStart()
            }

            return "[Paper Thesis]\nPaper: ${tree.title}\nCore Goal & Finding: $summary"
        }
    }
}
