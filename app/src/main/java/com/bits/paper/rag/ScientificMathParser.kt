package com.bits.paper.rag

/**
 * Pure-Kotlin Markdown + LaTeX mathematical AST parser tailored for scientific LLM responses
 * (such as Gemma 4 E2B). Zero Android dependencies so it runs in <1 ms during live token streaming,
 * is 100% unit-testable on the JVM, and never hangs or crashes on incomplete mid-stream tokens.
 */
sealed interface RichBlock {
    data class Heading(val level: Int, val spans: List<InlineSpan>) : RichBlock
    data class Paragraph(val spans: List<InlineSpan>) : RichBlock {
        val has2DMath: Boolean get() = spans.any { it is InlineSpan.Inline2DMath }
    }
    data class BulletItem(
        val marker: String,
        val indentLevel: Int,
        val spans: List<InlineSpan>,
    ) : RichBlock {
        val has2DMath: Boolean get() = spans.any { it is InlineSpan.Inline2DMath }
    }
    data class DisplayEquation(
        val node: MathNode,
        val equationTag: String? = null,
    ) : RichBlock
}

sealed interface InlineSpan {
    data class Text(
        val text: String,
        val bold: Boolean = false,
        val italic: Boolean = false,
        val monospace: Boolean = false,
        val script: ScriptLevel = ScriptLevel.NORMAL,
    ) : InlineSpan

    data class Inline2DMath(val node: MathNode) : InlineSpan
}

enum class ScriptLevel {
    NORMAL,
    SUPERSCRIPT,
    SUBSCRIPT,
}

enum class MatrixBracket {
    PAREN,      // pmatrix: ( )
    SQUARE,     // bmatrix: [ ]
    CURLY,      // Bmatrix: { }
    PIPE,       // vmatrix: | |
    DOUBLE_PIPE,// Vmatrix: || ||
    NONE,       // matrix
}

sealed interface MathNode {
    data class Row(val children: List<MathNode>) : MathNode
    data class TextRun(
        val text: String,
        val italic: Boolean = false,
        val bold: Boolean = false,
    ) : MathNode
    data class Fraction(val numerator: MathNode, val denominator: MathNode) : MathNode
    data class Sqrt(val radicand: MathNode, val index: MathNode? = null) : MathNode
    data class SubSup(
        val base: MathNode,
        val sub: MathNode? = null,
        val sup: MathNode? = null,
    ) : MathNode
    data class Delimited(
        val left: String,
        val right: String,
        val body: MathNode,
    ) : MathNode
    data class Matrix(
        val rows: List<List<MathNode>>,
        val bracket: MatrixBracket,
    ) : MathNode
}

object ScientificMathParser {

    private val GREEK_AND_SYMBOLS: Map<String, String> = mapOf(
        // Lowercase Greek
        "alpha" to "α", "beta" to "β", "gamma" to "γ", "delta" to "δ",
        "epsilon" to "ε", "varepsilon" to "ε", "zeta" to "ζ", "eta" to "η",
        "theta" to "θ", "vartheta" to "ϑ", "iota" to "ι", "kappa" to "κ",
        "lambda" to "λ", "mu" to "μ", "nu" to "ν", "xi" to "ξ",
        "pi" to "π", "rho" to "ρ", "varrho" to "ρ", "sigma" to "σ",
        "varsigma" to "ς", "tau" to "τ", "upsilon" to "υ", "phi" to "φ",
        "varphi" to "ϕ", "chi" to "χ", "psi" to "ψ", "omega" to "ω",
        // Uppercase Greek
        "Gamma" to "Γ", "Delta" to "Δ", "Theta" to "Θ", "Lambda" to "Λ",
        "Xi" to "Ξ", "Pi" to "Π", "Sigma" to "Σ", "Upsilon" to "Υ",
        "Phi" to "Φ", "Psi" to "Ψ", "Omega" to "Ω",
        // Operators & relations
        "times" to "×", "cdot" to "·", "cdots" to "⋯", "ldots" to "…", "dots" to "…",
        "div" to "÷", "pm" to "±", "mp" to "∓", "ast" to "∗", "star" to "⋆",
        "oplus" to "⊕", "otimes" to "⊗", "odot" to "⊙",
        "le" to "≤", "leq" to "≤", "ge" to "≥", "geq" to "≥",
        "ne" to "≠", "neq" to "≠", "approx" to "≈", "sim" to "∼",
        "simeq" to "≃", "equiv" to "≡", "propto" to "∝",
        "in" to "∈", "notin" to "∉", "subset" to "⊂", "subseteq" to "⊆",
        "cup" to "∪", "cap" to "∩", "emptyset" to "∅",
        "forall" to "∀", "exists" to "∃", "nabla" to "∇", "partial" to "∂",
        "infty" to "∞", "ell" to "ℓ", "hbar" to "ℏ",
        "to" to "→", "rightarrow" to "→", "leftarrow" to "←",
        "Rightarrow" to "⇒", "Leftarrow" to "⇐", "leftrightarrow" to "↔",
        "Leftrightarrow" to "⇔", "mapsto" to "↦", "uparrow" to "↑", "downarrow" to "↓",
        "sum" to "∑", "prod" to "∏", "int" to "∫",
        "langle" to "⟨", "rangle" to "⟩", "lfloor" to "⌊", "rfloor" to "⌋",
        "lceil" to "⌈", "rceil" to "⌉", "mid" to "|", "parallel" to "∥",
        "quad" to "  ", "qquad" to "   ", "," to " ", ";" to " ", ":" to " ", "!" to "",
    )

    private val BLACKBOARD_BOLD: Map<Char, String> = mapOf(
        'R' to "ℝ", 'N' to "ℕ", 'Z' to "ℤ", 'Q' to "ℚ",
        'C' to "ℂ", 'E' to "𝔼", 'P' to "ℙ", 'I' to "𝕀",
    )

    private val UPRIGHT_FUNCTIONS = setOf(
        "softmax", "Attention", "MultiHead", "Concat", "LayerNorm", "FFN", "ReLU", "GELU",
        "sin", "cos", "tan", "tanh", "sinh", "cosh", "log", "ln", "exp",
        "min", "max", "argmin", "argmax", "sup", "inf", "lim", "det", "dim", "rank", "diag", "tr",
    )

    private val TEXT_WRAPPER_COMMANDS = setOf(
        "text", "tex", "textrm", "textup", "textnormal", "operatorname", "mathrm", "mbox",
    )

    private val BOLD_WRAPPER_COMMANDS = setOf(
        "mathbf", "textbf", "bm", "boldsymbol",
    )

    private val ITALIC_WRAPPER_COMMANDS = setOf(
        "mathit", "textit", "emph",
    )

    private val ACCENT_COMBINING: Map<String, String> = mapOf(
        "hat" to "\u0302", "widehat" to "\u0302",
        "tilde" to "\u0303", "widetilde" to "\u0303",
        "bar" to "\u0304", "overline" to "\u0304",
        "vec" to "\u20D7", "overrightarrow" to "\u20D7",
        "dot" to "\u0307", "ddot" to "\u0308",
    )

    private val BULLET_LINE_REGEX = Regex("""^(\s*)(?:([-*•])|(\d+[.)]))\s+(.*)$""")
    private val STEP_HEADER_REGEX = Regex("""^(\s*)((?:Step|Stage|Path)\s+\d+\s*:)\s*(.*)$""", RegexOption.IGNORE_CASE)
    private val HEADING_LINE_REGEX = Regex("""^(#{1,4})\s+(.*)$""")
    private val TRAILING_EQ_TAG_REGEX = Regex("""^\s*(\(\d+[a-z]?\))\s*([.,;:]?)\s*(.*)$""")

    /**
     * Parses a multi-line LLM response (Markdown + inline `$...$` + display `$$...$$`) into
     * structured [RichBlock] items ready for native Jetpack Compose rendering.
     */
    fun parseBlocks(rawText: String): List<RichBlock> {
        if (rawText.isBlank()) return emptyList()
        val normalized = normalizeDelimiters(rawText)
        val blocks = mutableListOf<RichBlock>()

        // First split out explicit display math blocks $$ ... $$ across lines
        var cursor = 0
        while (cursor < normalized.length) {
            val dispStart = normalized.indexOf("$$", cursor)
            if (dispStart < 0) {
                parseLineBlocks(normalized.substring(cursor), blocks)
                break
            }
            if (dispStart > cursor) {
                parseLineBlocks(normalized.substring(cursor, dispStart), blocks)
            }
            val dispEnd = normalized.indexOf("$$", dispStart + 2)
            val mathBody = if (dispEnd >= 0) {
                cursor = dispEnd + 2
                normalized.substring(dispStart + 2, dispEnd)
            } else {
                cursor = normalized.length
                normalized.substring(dispStart + 2)
            }
            if (mathBody.isNotBlank()) {
                val (cleanBody, tag) = extractTrailingTag(mathBody.trim())
                blocks += RichBlock.DisplayEquation(parseMathNode(cleanBody), tag)
            }
        }
        return blocks
    }

    /**
     * Converts raw LaTeX + Markdown text into clean, human-readable Unicode plain text
     * (ideal for clipboard Copy and fallback display).
     */
    fun toPlainReadableText(rawText: String): String {
        val blocks = parseBlocks(rawText)
        if (blocks.isEmpty()) return rawText.trim()
        return blocks.joinToString("\n") { block ->
            when (block) {
                is RichBlock.Heading -> spansToPlain(block.spans)
                is RichBlock.Paragraph -> spansToPlain(block.spans)
                is RichBlock.BulletItem -> {
                    val indent = "  ".repeat(block.indentLevel)
                    "$indent${block.marker} ${spansToPlain(block.spans)}"
                }
                is RichBlock.DisplayEquation -> {
                    val eq = mathNodeToPlain(block.node)
                    if (block.equationTag != null) "  $eq  ${block.equationTag}" else "  $eq"
                }
            }
        }.trim()
    }

    private fun normalizeDelimiters(input: String): String =
        input
            .replace("\r\n", "\n")
            .replace("\\[", "$$")
            .replace("\\]", "$$")
            .replace("\\(", "$")
            .replace("\\)", "$")
            .replace("\\/", "/")

    private fun extractTrailingTag(math: String): Pair<String, String?> {
        val tagRegex = Regex("""^(.*?)\s+(\(\d+[a-z]?\))$""", RegexOption.DOT_MATCHES_ALL)
        val m = tagRegex.matchEntire(math) ?: return math to null
        return m.groupValues[1].trim() to m.groupValues[2]
    }

    private fun parseLineBlocks(segment: String, out: MutableList<RichBlock>) {
        // Pre-merge multi-line inline `$ ... \begin{...} ... \end{...} ... $` onto a single logical line
        val logicalLines = mergeMultilineMathLines(segment.lines())
        for (rawLine in logicalLines) {
            val trimmed = rawLine.trim()
            if (trimmed.isEmpty()) continue

            val headingMatch = HEADING_LINE_REGEX.matchEntire(trimmed)
            if (headingMatch != null) {
                val level = headingMatch.groupValues[1].length
                val spans = parseInlineSpans(headingMatch.groupValues[2].trim())
                if (spans.isNotEmpty()) out += RichBlock.Heading(level, spans)
                continue
            }

            val bulletMatch = BULLET_LINE_REGEX.matchEntire(rawLine)
            if (bulletMatch != null) {
                val leadingSpaces = bulletMatch.groupValues[1].length
                val markerRaw = bulletMatch.groupValues[2].ifEmpty { bulletMatch.groupValues[3] }
                val marker = if (markerRaw == "-" || markerRaw == "*") "•" else markerRaw
                val body = bulletMatch.groupValues[4].trim()
                appendSpansWithPromotedEquations(
                    rawLine = body,
                    out = out,
                    asBullet = marker to (leadingSpaces / 2).coerceIn(0, 3),
                )
                continue
            }

            val stepMatch = STEP_HEADER_REGEX.matchEntire(rawLine)
            if (stepMatch != null) {
                val indent = (stepMatch.groupValues[1].length / 2).coerceIn(0, 3)
                val stepPrefix = "**${stepMatch.groupValues[2]}** ${stepMatch.groupValues[3].trim()}"
                appendSpansWithPromotedEquations(
                    rawLine = stepPrefix,
                    out = out,
                    asBullet = "•" to indent,
                )
                continue
            }

            appendSpansWithPromotedEquations(rawLine = trimmed, out = out, asBullet = null)
        }
    }

    private fun mergeMultilineMathLines(lines: List<String>): List<String> {
        val merged = mutableListOf<String>()
        val buf = StringBuilder()
        var openEnvDepth = 0
        var unclosedDollar = false

        for (line in lines) {
            if (buf.isEmpty()) {
                buf.append(line)
            } else {
                buf.append(' ').append(line.trim())
            }
            val begins = Regex("""\\begin\{""").findAll(line).count()
            val ends = Regex("""\\end\{""").findAll(line).count()
            openEnvDepth = (openEnvDepth + begins - ends).coerceAtLeast(0)
            val dollarCount = countUnescapedDollars(line)
            if (dollarCount % 2 == 1) unclosedDollar = !unclosedDollar

            if (openEnvDepth == 0 && !unclosedDollar) {
                merged += buf.toString()
                buf.setLength(0)
            }
        }
        if (buf.isNotEmpty()) merged += buf.toString()
        return merged
    }

    private fun countUnescapedDollars(s: String): Int {
        var count = 0
        var i = 0
        while (i < s.length) {
            if (s[i] == '\\' && i + 1 < s.length) {
                i += 2
                continue
            }
            if (s[i] == '$') count++
            i++
        }
        return count
    }

    /**
     * Parses a logical line into inline spans, promoting large standalone/full equations with
     * `\frac` or `\begin{...matrix}` (e.g. `... as $\text{Attention}(Q,K,V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$ (1), where ...`)
     * into dedicated horizontally-scrollable [RichBlock.DisplayEquation] cards while keeping compact
     * fractions/matrices inline.
     */
    private fun appendSpansWithPromotedEquations(
        rawLine: String,
        out: MutableList<RichBlock>,
        asBullet: Pair<String, Int>?,
    ) {
        val spans = parseInlineSpans(rawLine)
        if (spans.isEmpty()) return

        // If the entire line is just a single 2D math expression (optionally followed by `(1)` or `.`), render as DisplayEquation
        if (asBullet == null) {
            val nonBlank = spans.filterNot { it is InlineSpan.Text && it.text.isBlank() }
            if (nonBlank.size == 1 && nonBlank[0] is InlineSpan.Inline2DMath) {
                out += RichBlock.DisplayEquation((nonBlank[0] as InlineSpan.Inline2DMath).node)
                return
            }
            if (nonBlank.size == 2 && nonBlank[0] is InlineSpan.Inline2DMath && nonBlank[1] is InlineSpan.Text) {
                val tail = (nonBlank[1] as InlineSpan.Text).text.trim()
                val tagM = Regex("""^(\(\d+[a-z]?\))?[.,;:]?$""").matchEntire(tail)
                if (tagM != null) {
                    val tag = tagM.groupValues[1].takeIf { it.isNotEmpty() }
                    out += RichBlock.DisplayEquation((nonBlank[0] as InlineSpan.Inline2DMath).node, tag)
                    return
                }
            }
        }

        // Promote heavy multi-term 2D equations embedded inside long prose paragraphs into their own DisplayEquation block
        if (asBullet == null && spans.any { it is InlineSpan.Inline2DMath && isLargeStandaloneEquation(it.node) }) {
            val currentSpans = mutableListOf<InlineSpan>()
            var idx = 0
            while (idx < spans.size) {
                val sp = spans[idx]
                if (sp is InlineSpan.Inline2DMath && isLargeStandaloneEquation(sp.node)) {
                    flushParagraphSpans(currentSpans, out)
                    var tag: String? = null
                    if (idx + 1 < spans.size && spans[idx + 1] is InlineSpan.Text) {
                        val nextText = spans[idx + 1] as InlineSpan.Text
                        val m = TRAILING_EQ_TAG_REGEX.matchEntire(nextText.text)
                        if (m != null) {
                            tag = m.groupValues[1]
                            val remainder = m.groupValues[3].trimStart()
                            if (remainder.isNotEmpty()) {
                                spansToReplaceNext(spans, idx + 1, nextText.copy(text = remainder))
                            } else {
                                idx++ // consumed whole trailing tag span
                            }
                        } else if (nextText.text.trim() in setOf(".", ",", ";", ":")) {
                            idx++ // absorb lone punctuation after promoted equation
                        }
                    }
                    out += RichBlock.DisplayEquation(sp.node, tag)
                } else {
                    currentSpans += sp
                }
                idx++
            }
            flushParagraphSpans(currentSpans, out)
            return
        }

        if (asBullet != null) {
            out += RichBlock.BulletItem(asBullet.first, asBullet.second, spans)
        } else {
            out += RichBlock.Paragraph(spans)
        }
    }

    private fun spansToReplaceNext(spans: List<InlineSpan>, index: Int, replacement: InlineSpan) {
        if (spans is MutableList<InlineSpan>) {
            spans[index] = replacement
        }
    }

    private fun flushParagraphSpans(buf: MutableList<InlineSpan>, out: MutableList<RichBlock>) {
        if (buf.isEmpty()) return
        val trimmed = trimLeadingPunctuationAndWhitespace(buf.toList())
        buf.clear()
        if (trimmed.isNotEmpty()) {
            out += RichBlock.Paragraph(trimmed)
        }
    }

    private fun trimLeadingPunctuationAndWhitespace(spans: List<InlineSpan>): List<InlineSpan> {
        if (spans.isEmpty()) return emptyList()
        val result = spans.toMutableList()
        val first = result.first()
        if (first is InlineSpan.Text) {
            val cleaned = first.text.trimStart(' ', ',', ';')
            if (cleaned.isEmpty()) {
                result.removeAt(0)
            } else if (cleaned != first.text) {
                result[0] = first.copy(text = cleaned)
            }
        }
        return result.filterNot { it is InlineSpan.Text && it.text.isEmpty() }
    }

    private fun isLargeStandaloneEquation(node: MathNode): Boolean {
        val plainLen = mathNodeToPlain(node).length
        val hasMatrix = containsMatrix(node)
        val hasFrac = containsFraction(node)
        return (hasMatrix && plainLen >= 22) || (hasFrac && plainLen >= 20)
    }

    private fun containsMatrix(node: MathNode): Boolean = when (node) {
        is MathNode.Matrix -> true
        is MathNode.Row -> node.children.any(::containsMatrix)
        is MathNode.Fraction -> containsMatrix(node.numerator) || containsMatrix(node.denominator)
        is MathNode.Sqrt -> containsMatrix(node.radicand)
        is MathNode.SubSup -> containsMatrix(node.base)
        is MathNode.Delimited -> containsMatrix(node.body)
        is MathNode.TextRun -> false
    }

    private fun containsFraction(node: MathNode): Boolean = when (node) {
        is MathNode.Fraction -> true
        is MathNode.Row -> node.children.any(::containsFraction)
        is MathNode.Sqrt -> containsFraction(node.radicand)
        is MathNode.SubSup -> containsFraction(node.base)
        is MathNode.Delimited -> containsFraction(node.body)
        is MathNode.Matrix -> node.rows.any { r -> r.any(::containsFraction) }
        is MathNode.TextRun -> false
    }

    /**
     * Parses inline Markdown (`**bold**`, `*italic*`, `` `code` ``) and inline `$ ... $` math
     * (plus bare LaTeX escapes outside `$...$`) into a flat list of [InlineSpan]s.
     */
    fun parseInlineSpans(line: String): MutableList<InlineSpan> {
        val out = mutableListOf<InlineSpan>()
        var i = 0
        val plainBuf = StringBuilder()

        fun flushPlain() {
            if (plainBuf.isNotEmpty()) {
                parseMarkdownFormattingAndBareLatex(plainBuf.toString(), out)
                plainBuf.setLength(0)
            }
        }

        while (i < line.length) {
            val c = line[i]
            // Inline code `...` takes precedence over $
            if (c == '`') {
                val endTick = line.indexOf('`', i + 1)
                if (endTick > i) {
                    flushPlain()
                    out += InlineSpan.Text(line.substring(i + 1, endTick), monospace = true)
                    i = endTick + 1
                    continue
                }
            }
            // Escaped dollar \$
            if (c == '\\' && i + 1 < line.length && line[i + 1] == '$') {
                plainBuf.append('$')
                i += 2
                continue
            }
            // Inline math $ ... $
            if (c == '$') {
                val closeIdx = findClosingDollar(line, i + 1)
                // Verify it doesn't look like a currency price "$100 and $200"
                val mathContent = if (closeIdx >= 0) {
                    line.substring(i + 1, closeIdx)
                } else {
                    // Mid-stream unclosed `$` at end of message: render math gracefully live!
                    line.substring(i + 1)
                }
                val looksLikeCurrency = closeIdx >= 0 &&
                    mathContent.firstOrNull()?.isDigit() == true &&
                    mathContent.contains(" and ") &&
                    !mathContent.any { it == '\\' || it == '=' || it == '^' || it == '_' }

                if (!looksLikeCurrency && mathContent.isNotBlank()) {
                    flushPlain()
                    appendParsedMathToInlineSpans(mathContent.trim(), out)
                    i = if (closeIdx >= 0) closeIdx + 1 else line.length
                    continue
                }
            }
            plainBuf.append(c)
            i++
        }
        flushPlain()
        return mergeAdjacentTextSpans(out)
    }

    private fun findClosingDollar(s: String, start: Int): Int {
        var idx = start
        while (idx < s.length) {
            if (s[idx] == '\\' && idx + 1 < s.length) {
                idx += 2
                continue
            }
            if (s[idx] == '$') return idx
            idx++
        }
        return -1
    }

    private fun parseMarkdownFormattingAndBareLatex(text: String, out: MutableList<InlineSpan>) {
        // Replace bare LaTeX commands if Gemma emitted e.g. \frac or \text or \beta_2 outside $...$
        if (text.contains('\\')) {
            val bareLatexRegex = Regex(
                """\\(?:frac|sqrt|text|tex|mathrm|mathbf|mathbb|operatorname|begin)\b|\\[A-Za-z]{2,}"""
            )
            if (bareLatexRegex.containsMatchIn(text)) {
                var cursor = 0
                val tokenRegex = Regex(
                    """\\begin\{[A-Za-z]+matrix\}.*?\\end\{[A-Za-z]+matrix\}|\\(?:frac|sqrt|text|tex|textrm|mathrm|mathbf|textbf|mathbb|operatorname)\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}(?:\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\})?|\\[A-Za-z]+(?:\^[A-Za-z0-9]+|_[A-Za-z0-9]+)*"""
                )
                for (m in tokenRegex.findAll(text)) {
                    if (m.range.first > cursor) {
                        parsePureMarkdownSpans(text.substring(cursor, m.range.first), out)
                    }
                    appendParsedMathToInlineSpans(m.value, out)
                    cursor = m.range.last + 1
                }
                if (cursor < text.length) {
                    parsePureMarkdownSpans(text.substring(cursor), out)
                }
                return
            }
        }
        parsePureMarkdownSpans(text, out)
    }

    private fun parsePureMarkdownSpans(text: String, out: MutableList<InlineSpan>) {
        var i = 0
        val buf = StringBuilder()
        fun flushNormal() {
            if (buf.isNotEmpty()) {
                out += InlineSpan.Text(buf.toString())
                buf.setLength(0)
            }
        }
        while (i < text.length) {
            if (text.startsWith("**", i)) {
                val end = text.indexOf("**", i + 2)
                if (end > i + 2) {
                    flushNormal()
                    out += InlineSpan.Text(text.substring(i + 2, end), bold = true)
                    i = end + 2
                    continue
                }
            }
            if (text[i] == '*' && (i + 1 < text.length && text[i + 1] != ' ')) {
                val end = text.indexOf('*', i + 1)
                if (end > i + 1 && text[end - 1] != ' ') {
                    flushNormal()
                    out += InlineSpan.Text(text.substring(i + 1, end), italic = true)
                    i = end + 1
                    continue
                }
            }
            buf.append(text[i])
            i++
        }
        flushNormal()
    }

    private fun appendParsedMathToInlineSpans(latex: String, out: MutableList<InlineSpan>) {
        val node = parseMathNode(latex)
        if (requires2DLayout(node)) {
            out += InlineSpan.Inline2DMath(node)
        } else {
            flatten1DMathNode(node, ScriptLevel.NORMAL, out)
        }
    }

    /**
     * Returns true ONLY when the math AST genuinely requires a 2D vertical layout
     * (stacked fraction, matrix grid, radical over a compound multi-term expression,
     * or big operator like ∑ with both lower and upper limits).
     * Simple terms (`Q K^T`, `d_k`, `\sqrt{d_k}`, `\beta_2^t`, `(1 \times 3) = 3`) flatten
     * into 1D [InlineSpan.Text] with native Compose superscript/subscript baseline shifts!
     */
    fun requires2DLayout(node: MathNode): Boolean = when (node) {
        is MathNode.Fraction -> true
        is MathNode.Matrix -> true
        is MathNode.Sqrt -> {
            node.index != null || requires2DLayout(node.radicand) || mathNodeToPlain(node.radicand).length > 4
        }
        is MathNode.Row -> node.children.any(::requires2DLayout)
        is MathNode.Delimited -> requires2DLayout(node.body)
        is MathNode.SubSup -> {
            requires2DLayout(node.base) ||
                (node.sub != null && requires2DLayout(node.sub)) ||
                (node.sup != null && requires2DLayout(node.sup)) ||
                (node.base is MathNode.TextRun && node.base.text in setOf("∑", "∏", "∫") && (node.sub != null || node.sup != null))
        }
        is MathNode.TextRun -> false
    }

    private fun flatten1DMathNode(
        node: MathNode,
        script: ScriptLevel,
        out: MutableList<InlineSpan>,
    ) {
        when (node) {
            is MathNode.TextRun -> {
                if (node.text.isNotEmpty()) {
                    out += InlineSpan.Text(
                        text = node.text,
                        bold = node.bold,
                        italic = node.italic && script == ScriptLevel.NORMAL,
                        script = script,
                    )
                }
            }
            is MathNode.Row -> node.children.forEach { flatten1DMathNode(it, script, out) }
            is MathNode.Delimited -> {
                if (node.left.isNotEmpty()) out += InlineSpan.Text(node.left, script = script)
                flatten1DMathNode(node.body, script, out)
                if (node.right.isNotEmpty()) out += InlineSpan.Text(node.right, script = script)
            }
            is MathNode.Sqrt -> {
                out += InlineSpan.Text("√", script = script)
                val plain = mathNodeToPlain(node.radicand)
                val needParens = plain.length > 2 && plain.any { it == '+' || it == '-' || it == ' ' }
                if (needParens) out += InlineSpan.Text("(", script = script)
                flatten1DMathNode(node.radicand, script, out)
                if (needParens) out += InlineSpan.Text(")", script = script)
            }
            is MathNode.SubSup -> {
                flatten1DMathNode(node.base, script, out)
                val subLevel = if (script == ScriptLevel.NORMAL) ScriptLevel.SUBSCRIPT else script
                val supLevel = if (script == ScriptLevel.NORMAL) ScriptLevel.SUPERSCRIPT else script
                node.sub?.let { flatten1DMathNode(it, subLevel, out) }
                node.sup?.let { flatten1DMathNode(it, supLevel, out) }
            }
            is MathNode.Fraction, is MathNode.Matrix -> {
                out += InlineSpan.Inline2DMath(node)
            }
        }
    }

    private fun mergeAdjacentTextSpans(spans: List<InlineSpan>): MutableList<InlineSpan> {
        val merged = mutableListOf<InlineSpan>()
        for (sp in spans) {
            val prev = merged.lastOrNull()
            if (sp is InlineSpan.Text && prev is InlineSpan.Text &&
                prev.bold == sp.bold &&
                prev.italic == sp.italic &&
                prev.monospace == sp.monospace &&
                prev.script == sp.script
            ) {
                merged[merged.lastIndex] = prev.copy(text = prev.text + sp.text)
            } else {
                merged += sp
            }
        }
        return merged
    }

    // =========================================================================
    // Recursive-Descent LaTeX Math Expression Parser
    // =========================================================================

    fun parseMathNode(latex: String): MathNode {
        val parser = MathExprParser(latex.trim())
        return parser.parseExpression(stopAtRightCommand = false)
    }

    private class MathExprParser(private val src: String) {
        var pos: Int = 0

        fun parseExpression(stopAtRightCommand: Boolean): MathNode {
            val items = mutableListOf<MathNode>()
            while (pos < src.length) {
                skipWhitespace()
                if (pos >= src.length) break

                if (stopAtRightCommand && src.startsWith("\\right", pos) &&
                    (pos + 6 >= src.length || !src[pos + 6].isLetter())
                ) {
                    break
                }

                val c = src[pos]
                if (c == '}') break

                var atom = parseAtom() ?: break

                // Attach trailing _sub and/or ^sup in either order
                var sub: MathNode? = null
                var sup: MathNode? = null
                while (pos < src.length) {
                    skipWhitespace()
                    if (pos < src.length && src[pos] == '_' && sub == null) {
                        pos++
                        sub = parseScriptArgument()
                    } else if (pos < src.length && src[pos] == '^' && sup == null) {
                        pos++
                        sup = parseScriptArgument()
                    } else if (pos < src.length && src[pos] == '\'' && sup == null) {
                        val primes = StringBuilder()
                        while (pos < src.length && src[pos] == '\'') {
                            primes.append('′')
                            pos++
                        }
                        sup = MathNode.TextRun(primes.toString())
                    } else {
                        break
                    }
                }
                if (sub != null || sup != null) {
                    atom = MathNode.SubSup(atom, sub = sub, sup = sup)
                }
                items += atom
            }
            return simplifyRow(items)
        }

        private fun parseScriptArgument(): MathNode {
            skipWhitespace()
            if (pos >= src.length) return MathNode.TextRun("")
            return if (src[pos] == '{') {
                parseBracedGroup()
            } else {
                parseAtom() ?: MathNode.TextRun("")
            }
        }

        private fun parseBracedGroup(): MathNode {
            if (pos < src.length && src[pos] == '{') pos++
            val inner = parseExpression(stopAtRightCommand = false)
            if (pos < src.length && src[pos] == '}') pos++
            return inner
        }

        private fun readRawBracedText(): String {
            skipWhitespace()
            if (pos >= src.length) return ""
            if (src[pos] != '{') {
                val ch = src[pos].toString()
                pos++
                return ch
            }
            pos++ // skip '{'
            var depth = 1
            val start = pos
            while (pos < src.length && depth > 0) {
                val ch = src[pos]
                if (ch == '\\' && pos + 1 < src.length) {
                    pos += 2
                    continue
                }
                if (ch == '{') depth++
                else if (ch == '}') depth--
                if (depth > 0) pos++
            }
            val content = src.substring(start, pos)
            if (pos < src.length && src[pos] == '}') pos++
            return content
        }

        private fun parseAtom(): MathNode? {
            skipWhitespace()
            if (pos >= src.length) return null
            val c = src[pos]

            if (c == '{') return parseBracedGroup()
            if (c == '}') return null

            if (c == '\\') {
                return parseBackslashCommand()
            }

            // Numbers (e.g. 0.999, 512, 11)
            if (c.isDigit()) {
                val start = pos
                while (pos < src.length && (src[pos].isDigit() || (src[pos] == '.' && pos + 1 < src.length && src[pos + 1].isDigit()))) {
                    pos++
                }
                return MathNode.TextRun(src.substring(start, pos))
            }

            // Words or single variables
            if (c.isLetter()) {
                // Check if an unescaped upright function name starts here (e.g. softmax(...))
                for (fn in UPRIGHT_FUNCTIONS) {
                    if (src.startsWith(fn, pos) && (pos + fn.length >= src.length || !src[pos + fn.length].isLetter())) {
                        pos += fn.length
                        return MathNode.TextRun(fn, italic = false)
                    }
                }
                pos++
                return MathNode.TextRun(c.toString(), italic = true)
            }

            // Binary operators with clean spacing
            pos++
            val formattedOp = when (c) {
                '=' -> " = "
                '+' -> " + "
                '-' -> " − "
                '*' -> " ∗ "
                '/' -> " / "
                ',' -> ", "
                ':' -> if (pos < src.length && src[pos] == '=') {
                    pos++
                    " ≔ "
                } else {
                    ": "
                }
                '<' -> " < "
                '>' -> " > "
                else -> c.toString()
            }
            return MathNode.TextRun(formattedOp, italic = false)
        }

        private fun parseBackslashCommand(): MathNode {
            pos++ // skip '\'
            if (pos >= src.length) return MathNode.TextRun("")

            // Single non-letter escaped symbol: \{, \}, \%, \_, \, \; \: \! \|
            if (!src[pos].isLetter()) {
                val sym = src[pos]
                pos++
                val mapped = when (sym) {
                    '{', '}', '%', '_', '&', '#' -> sym.toString()
                    '|' -> "∥"
                    ' ', ',', ';' -> " "
                    '!' -> ""
                    else -> sym.toString()
                }
                return MathNode.TextRun(mapped)
            }

            val start = pos
            while (pos < src.length && src[pos].isLetter()) pos++
            val cmd = src.substring(start, pos)

            when (cmd) {
                "frac", "dfrac", "tfrac", "cfrac" -> {
                    val num = parseScriptArgument()
                    val den = parseScriptArgument()
                    return MathNode.Fraction(num, den)
                }

                "sqrt" -> {
                    skipWhitespace()
                    var indexNode: MathNode? = null
                    if (pos < src.length && src[pos] == '[') {
                        pos++
                        val idxEnd = src.indexOf(']', pos)
                        val idxStr = if (idxEnd >= 0) {
                            val s = src.substring(pos, idxEnd)
                            pos = idxEnd + 1
                            s
                        } else {
                            val s = src.substring(pos)
                            pos = src.length
                            s
                        }
                        if (idxStr.isNotBlank()) indexNode = parseMathNode(idxStr)
                    }
                    val radicand = parseScriptArgument()
                    return MathNode.Sqrt(radicand, indexNode)
                }

                "left" -> {
                    val leftDelim = readDelimiterToken()
                    val body = parseExpression(stopAtRightCommand = true)
                    var rightDelim = ""
                    skipWhitespace()
                    if (src.startsWith("\\right", pos)) {
                        pos += 6
                        rightDelim = readDelimiterToken()
                    }
                    val cleanL = if (leftDelim == ".") "" else leftDelim
                    val cleanR = if (rightDelim == ".") "" else rightDelim
                    return MathNode.Delimited(cleanL, cleanR, body)
                }

                "right" -> {
                    val d = readDelimiterToken()
                    return MathNode.TextRun(if (d == ".") "" else d)
                }

                "begin" -> {
                    val envName = readRawBracedText().trim()
                    val endTag = "\\end{$envName}"
                    val endIdx = src.indexOf(endTag, pos)
                    val envBody = if (endIdx >= 0) {
                        val s = src.substring(pos, endIdx)
                        pos = endIdx + endTag.length
                        s
                    } else {
                        val s = src.substring(pos)
                        pos = src.length
                        s
                    }
                    if (envName.endsWith("matrix") || envName == "array") {
                        return parseMatrixBody(envBody, envName)
                    }
                    return parseMathNode(envBody)
                }

                "mathbb" -> {
                    val raw = readRawBracedText().trim()
                    val mapped = raw.map { ch -> BLACKBOARD_BOLD[ch] ?: ch.toString() }.joinToString("")
                    return MathNode.TextRun(mapped, bold = true)
                }

                "mathcal", "mathscr", "mathfrak" -> {
                    val raw = readRawBracedText().trim()
                    return MathNode.TextRun(raw, italic = true, bold = cmd == "mathfrak")
                }

                in TEXT_WRAPPER_COMMANDS -> {
                    val raw = cleanInnerTextEscapes(readRawBracedText())
                    return MathNode.TextRun(raw, italic = false)
                }

                in BOLD_WRAPPER_COMMANDS -> {
                    val raw = cleanInnerTextEscapes(readRawBracedText())
                    return MathNode.TextRun(raw, bold = true, italic = false)
                }

                in ITALIC_WRAPPER_COMMANDS -> {
                    val raw = cleanInnerTextEscapes(readRawBracedText())
                    return MathNode.TextRun(raw, italic = true)
                }

                in ACCENT_COMBINING -> {
                    val comb = ACCENT_COMBINING.getValue(cmd)
                    val inner = mathNodeToPlain(parseScriptArgument()).trim()
                    val accented = if (inner.isEmpty()) "" else inner[0].toString() + comb + inner.substring(1)
                    return MathNode.TextRun(accented, italic = inner.length == 1 && inner[0].isLetter())
                }

                "binom", "tbinom", "dbinom" -> {
                    val top = parseScriptArgument()
                    val bot = parseScriptArgument()
                    return MathNode.Matrix(
                        rows = listOf(listOf(top), listOf(bot)),
                        bracket = MatrixBracket.PAREN,
                    )
                }

                "limits", "nolimits", "displaystyle", "textstyle", "scriptstyle" -> {
                    return MathNode.TextRun("")
                }
            }

            if (cmd in UPRIGHT_FUNCTIONS) {
                return MathNode.TextRun(cmd, italic = false)
            }

            GREEK_AND_SYMBOLS[cmd]?.let { sym ->
                val needsSpace = cmd in setOf(
                    "times", "cdot", "div", "pm", "mp", "oplus", "otimes",
                    "le", "leq", "ge", "geq", "ne", "neq", "approx", "sim", "simeq", "equiv", "propto",
                    "in", "notin", "subset", "subseteq", "cup", "cap",
                    "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow", "leftrightarrow", "Leftrightarrow", "mapsto",
                )
                val italicGreek = sym.length == 1 && sym[0] in 'α'..'ω'
                return MathNode.TextRun(if (needsSpace) " $sym " else sym, italic = italicGreek)
            }

            // Unknown command: strip backslash so user never sees `\foo`
            return MathNode.TextRun(cmd, italic = false)
        }

        private fun readDelimiterToken(): String {
            skipWhitespace()
            if (pos >= src.length) return ""
            if (src[pos] == '\\') {
                pos++
                if (pos >= src.length) return ""
                if (!src[pos].isLetter()) {
                    val ch = src[pos]
                    pos++
                    return if (ch == '|') "∥" else ch.toString()
                }
                val s = pos
                while (pos < src.length && src[pos].isLetter()) pos++
                val name = src.substring(s, pos)
                return GREEK_AND_SYMBOLS[name] ?: ""
            }
            val ch = src[pos].toString()
            pos++
            return ch
        }

        private fun parseMatrixBody(body: String, envName: String): MathNode.Matrix {
            val bracket = when (envName) {
                "pmatrix" -> MatrixBracket.PAREN
                "bmatrix" -> MatrixBracket.SQUARE
                "Bmatrix" -> MatrixBracket.CURLY
                "vmatrix" -> MatrixBracket.PIPE
                "Vmatrix" -> MatrixBracket.DOUBLE_PIPE
                else -> MatrixBracket.NONE
            }
            // Strip optional {ccc} column alignment spec in \begin{array}{ccc}
            var working = body.trim()
            if (envName == "array" && working.startsWith("{")) {
                val close = working.indexOf('}')
                if (close > 0) working = working.substring(close + 1).trim()
            }
            val rawRows = working.split(Regex("""\\\\"""))
                .map { it.trim() }
                .filter { it.isNotEmpty() }

            val parsedRows = rawRows.map { rowStr ->
                rowStr.split('&').map { cellStr ->
                    parseMathNode(cellStr.trim())
                }
            }.ifEmpty { listOf(listOf(MathNode.TextRun(""))) }

            val maxCols = parsedRows.maxOf { it.size }
            val normalizedRows = parsedRows.map { r ->
                if (r.size == maxCols) r else r + List(maxCols - r.size) { MathNode.TextRun("") }
            }
            return MathNode.Matrix(normalizedRows, bracket)
        }

        private fun cleanInnerTextEscapes(raw: String): String =
            raw.replace("\\_", "_")
                .replace("\\%", "%")
                .replace("\\&", "&")
                .replace("\\{", "{")
                .replace("\\}", "}")

        private fun skipWhitespace() {
            while (pos < src.length && src[pos].isWhitespace()) pos++
        }
    }

    private fun simplifyRow(items: List<MathNode>): MathNode {
        val nonEmpty = items.filterNot { it is MathNode.TextRun && it.text.isEmpty() }
        if (nonEmpty.isEmpty()) return MathNode.TextRun("")
        val merged = mutableListOf<MathNode>()
        for (item in nonEmpty) {
            val prev = merged.lastOrNull()
            if (item is MathNode.TextRun && prev is MathNode.TextRun &&
                prev.italic == item.italic && prev.bold == item.bold
            ) {
                val combined = (prev.text + item.text).replace(Regex(""" {2,}"""), " ")
                merged[merged.lastIndex] = prev.copy(text = combined)
            } else {
                merged += item
            }
        }
        return if (merged.size == 1) merged[0] else MathNode.Row(merged)
    }

    // =========================================================================
    // Plain-Text Serializers
    // =========================================================================

    private fun spansToPlain(spans: List<InlineSpan>): String =
        spans.joinToString("") { sp ->
            when (sp) {
                is InlineSpan.Text -> when (sp.script) {
                    ScriptLevel.NORMAL -> sp.text
                    ScriptLevel.SUPERSCRIPT -> toUnicodeSuperscriptOrFallback(sp.text)
                    ScriptLevel.SUBSCRIPT -> toUnicodeSubscriptOrFallback(sp.text)
                }
                is InlineSpan.Inline2DMath -> mathNodeToPlain(sp.node)
            }
        }

    fun mathNodeToPlain(node: MathNode): String = when (node) {
        is MathNode.TextRun -> node.text
        is MathNode.Row -> node.children.joinToString("") { mathNodeToPlain(it) }.replace(Regex(""" {2,}"""), " ").trim()
        is MathNode.Fraction -> {
            val n = mathNodeToPlain(node.numerator)
            val d = mathNodeToPlain(node.denominator)
            val nWrap = if (n.length > 2 && n.contains(' ')) "($n)" else n
            val dWrap = if (d.length > 2 && d.contains(' ')) "($d)" else d
            "$nWrap/$dWrap"
        }
        is MathNode.Sqrt -> {
            val r = mathNodeToPlain(node.radicand)
            if (r.length <= 2) "√$r" else "√($r)"
        }
        is MathNode.SubSup -> buildString {
            append(mathNodeToPlain(node.base))
            node.sub?.let { append(toUnicodeSubscriptOrFallback(mathNodeToPlain(it))) }
            node.sup?.let { append(toUnicodeSuperscriptOrFallback(mathNodeToPlain(it))) }
        }
        is MathNode.Delimited -> "${node.left}${mathNodeToPlain(node.body)}${node.right}"
        is MathNode.Matrix -> {
            val (l, r) = when (node.bracket) {
                MatrixBracket.PAREN -> "(" to ")"
                MatrixBracket.SQUARE -> "[" to "]"
                MatrixBracket.CURLY -> "{" to "}"
                MatrixBracket.PIPE -> "|" to "|"
                MatrixBracket.DOUBLE_PIPE -> "∥" to "∥"
                MatrixBracket.NONE -> "[" to "]"
            }
            val rowsStr = node.rows.joinToString("; ") { row ->
                row.joinToString(", ") { mathNodeToPlain(it) }
            }
            "$l$rowsStr$r"
        }
    }

    private val SUPERSCRIPT_MAP = mapOf(
        '0' to '⁰', '1' to '¹', '2' to '²', '3' to '³', '4' to '⁴',
        '5' to '⁵', '6' to '⁶', '7' to '⁷', '8' to '⁸', '9' to '⁹',
        '+' to '⁺', '-' to '⁻', '−' to '⁻', '=' to '⁼', '(' to '⁽', ')' to '⁾',
        'n' to 'ⁿ', 'i' to 'ⁱ', 'T' to 'ᵀ', 't' to 'ᵗ', 'k' to 'ᵏ', 'd' to 'ᵈ', 'r' to 'ʳ',
    )

    private val SUBSCRIPT_MAP = mapOf(
        '0' to '₀', '1' to '₁', '2' to '₂', '3' to '₃', '4' to '₄',
        '5' to '₅', '6' to '₆', '7' to '₇', '8' to '₈', '9' to '₉',
        '+' to '₊', '-' to '₋', '−' to '₋', '=' to '₌', '(' to '₍', ')' to '₎',
        'a' to 'ₐ', 'e' to 'ₑ', 'h' to 'ₕ', 'i' to 'ᵢ', 'j' to 'ⱼ', 'k' to 'ₖ',
        'l' to 'ₗ', 'm' to 'ₘ', 'n' to 'ₙ', 'o' to 'ₒ', 'p' to 'ₚ', 'r' to 'ᵣ',
        's' to 'ₛ', 't' to 'ₜ', 'u' to 'ᵤ', 'v' to 'ᵥ', 'x' to 'ₓ',
    )

    private fun toUnicodeSuperscriptOrFallback(s: String): String {
        val clean = s.trim()
        if (clean.isEmpty()) return ""
        if (clean.all { it in SUPERSCRIPT_MAP }) {
            return clean.map { SUPERSCRIPT_MAP.getValue(it) }.joinToString("")
        }
        return if (clean.length == 1) "^$clean" else "^($clean)"
    }

    private fun toUnicodeSubscriptOrFallback(s: String): String {
        val clean = s.trim()
        if (clean.isEmpty()) return ""
        if (clean.all { it in SUBSCRIPT_MAP }) {
            return clean.map { SUBSCRIPT_MAP.getValue(it) }.joinToString("")
        }
        return if (clean.length == 1) "_$clean" else "_($clean)"
    }
}
