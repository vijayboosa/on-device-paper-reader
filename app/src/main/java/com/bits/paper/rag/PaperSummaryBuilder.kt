package com.bits.paper.rag

import kotlin.math.max
import kotlin.math.min

data class SummaryInputSection(
    val title: String,
    val pageStart: Int,
    val pageEnd: Int,
    val body: String,
)

data class SectionNote(
    val title: String,
    val pageStart: Int,
    val pageEnd: Int,
    val bullets: String,
)

data class StructuredPaperSummary(
    val executiveSummary: String = "",
    val sectionNotes: List<SectionNote> = emptyList(),
) {
    val isBlank: Boolean
        get() = executiveSummary.isBlank() && sectionNotes.all { it.bullets.isBlank() }

    /**
     * Renders a clean, clipboard-ready plain text representation of both tiers.
     */
    fun toPlainText(): String = buildString {
        if (executiveSummary.isNotBlank()) {
            append(executiveSummary.trim())
        }
        val validNotes = sectionNotes.filter { it.bullets.isNotBlank() }
        if (validNotes.isNotEmpty()) {
            if (isNotEmpty()) append("\n\n---\n\n")
            append("Section Notes\n\n")
            validNotes.forEachIndexed { idx, note ->
                if (idx > 0) append("\n\n")
                val pageSpan = if (note.pageStart == note.pageEnd) {
                    "p. ${note.pageStart}"
                } else {
                    "pp. ${note.pageStart}-${note.pageEnd}"
                }
                append(note.title).append(" (").append(pageSpan).append(")\n")
                append(note.bullets.trim())
            }
        }
    }
}

/**
 * Pure-Kotlin AST context selector for two-tier scientific paper summarization
 * (portable across Android and optional iOS via Kotlin Multiplatform).
 */
object PaperSummaryBuilder {

    private val leadingNumberPrefix = Regex("""^(?:[IVXLCDM]+|\d+(?:\.\d+)*|[A-Z])\.?\s+""")
    private val boilerplatePrefixes = listOf(
        "references",
        "bibliography",
        "acknowledgment",
        "acknowledgement",
        "funding",
        "ethics statement",
        "ethics",
        "broader impact",
        "author contribution",
        "competing interest",
        "conflict of interest",
        "appendix",
        "supplementary",
    )

    private val htmlTableOpenClose = Regex("""</?(?:table|thead|tbody|tfoot|caption)[^>]*>""", RegexOption.IGNORE_CASE)
    private val htmlRowClose = Regex("""</tr>\s*""", RegexOption.IGNORE_CASE)
    private val htmlCellClose = Regex("""</t[hd]>\s*""", RegexOption.IGNORE_CASE)
    private val anyHtmlTag = Regex("""</?[a-zA-Z][^>]*>""")
    private val markdownImageRegex = Regex("""!\[([^\]]*)]\([^)]+\)""")
    private val extraSpacesRegex = Regex("""[ \t]+""")
    private val extraBlankLinesRegex = Regex("""\n{3,}""")

    /**
     * Filters boilerplate sections (preambles, title/author blocks, References, Acknowledgments)
     * and merges deep subsections into their top-level parent sections.
     */
    fun prepareTopLevelSections(
        tree: DocumentTree,
        maxSectionChars: Int = 4200,
    ): List<SummaryInputSection> {
        if (tree.sections.isEmpty()) return emptyList()

        val sectionById = tree.sectionById
        val grouped = LinkedHashMap<String, MutableSummaryGroup>()
        var currentTopKey: String? = null

        for (sec in tree.sections) {
            if (isBoilerplate(sec, tree.title)) {
                // Stop accumulating under a previous section once back-matter starts
                currentTopKey = null
                continue
            }

            val topSection = resolveTopLevelSection(sec, tree.title, sectionById)
            val key = topSection?.id ?: currentTopKey ?: sec.id
            val groupTitle = topSection?.title ?: grouped[key]?.title ?: sec.title

            val group = grouped.getOrPut(key) {
                currentTopKey = key
                MutableSummaryGroup(
                    title = groupTitle,
                    pageStart = topSection?.pageStart ?: sec.pageStart,
                    pageEnd = topSection?.pageEnd ?: sec.pageEnd,
                )
            }
            group.pageStart = min(group.pageStart, sec.pageStart)
            group.pageEnd = max(group.pageEnd, sec.pageEnd)

            val cleanedBody = compactMarkupForLlm(sec.body)
            if (cleanedBody.isNotBlank()) {
                if (sec.id != key) {
                    group.parts += "### ${sec.title}\n$cleanedBody"
                } else {
                    group.parts += cleanedBody
                }
            }
        }

        val results = mutableListOf<SummaryInputSection>()
        for (group in grouped.values) {
            val combined = group.parts.joinToString("\n\n").trim()
            val nonWhitespaceCount = combined.count { !it.isWhitespace() }
            if (nonWhitespaceCount < 45) continue
            results += SummaryInputSection(
                title = group.title,
                pageStart = group.pageStart,
                pageEnd = group.pageEnd,
                body = combined.take(maxSectionChars),
            )
        }
        return results
    }

    /**
     * Builds a single high-signal prompt context (~10-15 s GPU pass) prioritizing
     * Abstract, Results/Evaluation, Conclusion, and Method/Introduction from the AST.
     */
    fun buildQuickSummaryContext(
        tree: DocumentTree,
        maxChars: Int = 7200,
    ): String {
        val topSections = prepareTopLevelSections(tree, maxSectionChars = maxChars)
        val header = "Paper Title: ${tree.title}\nTotal Pages: ${tree.pageCount}\n\n"
        if (topSections.isEmpty()) {
            val fallbackBody = tree.sections.joinToString("\n\n") { compactMarkupForLlm(it.body) }.trim()
            return (header + fallbackBody).take(maxChars)
        }

        val normalized = topSections.map { sec ->
            sec to normalizeHeading(sec.title)
        }

        val usedTitles = HashSet<String>()
        val selected = mutableListOf<SummaryInputSection>()
        var remaining = maxChars - header.length

        fun pickMatching(budgetChars: Int, vararg keywords: String) {
            if (remaining < 140) return
            for ((sec, norm) in normalized) {
                if (sec.title in usedTitles) continue
                if (keywords.any { kw -> norm.contains(kw) }) {
                    val overhead = sec.title.length + 24
                    val cap = min(budgetChars, remaining - overhead)
                    if (cap < 80) return
                    usedTitles += sec.title
                    val clipped = sec.body.take(cap)
                    selected += sec.copy(body = clipped)
                    remaining -= (clipped.length + overhead)
                    break
                }
            }
        }

        // Scale per-slot target caps cleanly if caller passes a smaller maxChars budget
        val scale = (maxChars.toFloat() / 7200f).coerceIn(0.25f, 1.0f)
        // Priority 1: Abstract
        pickMatching((1600 * scale).toInt(), "abstract")
        // Priority 2: Quantitative Results / Experiments
        pickMatching((2000 * scale).toInt(), "result", "experiment", "evaluation", "empirical")
        // Priority 3: Conclusion / Discussion
        pickMatching((1500 * scale).toInt(), "conclusion", "discussion", "summary", "future work")
        // Priority 4: Method / Model Architecture / Design / Approach
        pickMatching((1600 * scale).toInt(), "architecture", "method", "approach", "model", "system", "framework", "design")
        // Priority 5: Introduction (only with remaining budget so Results/Conclusion are never crowded out)
        pickMatching((1000 * scale).toInt(), "introduction", "overview")

        // Fallback for non-standard section titles: ensure early, middle, and late sections are covered
        if (selected.isEmpty()) {
            val indices = linkedSetOf(0, topSections.size / 2, topSections.lastIndex)
            val perBucket = max(200, (maxChars - header.length) / indices.size - 40)
            for (idx in indices) {
                if (remaining < 120) break
                val sec = topSections[idx]
                val overhead = sec.title.length + 24
                val cap = min(perBucket, remaining - overhead)
                if (cap < 80) break
                usedTitles += sec.title
                val clipped = sec.body.take(cap)
                selected += sec.copy(body = clipped)
                remaining -= (clipped.length + overhead)
            }
        } else {
            // Fill any leftover budget with remaining top-level sections in document order
            for (sec in topSections) {
                if (remaining < 240) break
                if (sec.title in usedTitles) continue
                val overhead = sec.title.length + 24
                val cap = min(remaining - overhead, min(sec.body.length, 900))
                if (cap >= 140) {
                    usedTitles += sec.title
                    val clipped = sec.body.take(cap)
                    selected += sec.copy(body = clipped)
                    remaining -= (clipped.length + overhead)
                }
            }
        }

        // Emit selected sections in natural document order so the model reads coherently
        val orderByTitle = topSections.mapIndexed { idx, s -> s.title to idx }.toMap()
        val ordered = selected.sortedBy { orderByTitle[it.title] ?: Int.MAX_VALUE }

        val sb = StringBuilder(header)
        for (sec in ordered) {
            val block = "## ${sec.title} (pp. ${sec.pageStart}-${sec.pageEnd})\n${sec.body}\n\n"
            if (sb.length + block.length <= maxChars) {
                sb.append(block)
            } else {
                val room = maxChars - sb.length
                if (room > sec.title.length + 120) {
                    sb.append(block.take(room))
                }
                break
            }
        }
        return sb.toString().trim()
    }

    internal fun compactMarkupForLlm(raw: String): String {
        if (raw.isBlank()) return ""
        var text = raw
        if (text.contains("<table", ignoreCase = true) || text.contains("<td", ignoreCase = true)) {
            text = text
                .replace(htmlTableOpenClose, "\n")
                .replace(htmlRowClose, "\n")
                .replace(htmlCellClose, " | ")
                .replace(anyHtmlTag, "")
        }
        text = text.replace(markdownImageRegex) { match ->
            val alt = match.groupValues[1].trim()
            if (alt.isNotBlank()) "Figure: $alt" else ""
        }
        return text
            .replace(extraSpacesRegex, " ")
            .replace(extraBlankLinesRegex, "\n\n")
            .trim()
    }

    private fun resolveTopLevelSection(
        sec: DocumentSection,
        docTitle: String,
        sectionById: Map<String, DocumentSection>,
    ): DocumentSection? {
        if (sec.level <= 2 && !isDocumentRootTitle(sec, docTitle)) return sec

        // Walk up parentSectionId chain to find the highest non-root content section (prefer level 2)
        var cursor: DocumentSection? = sec
        var candidate: DocumentSection? = null
        while (cursor != null) {
            if (!isDocumentRootTitle(cursor, docTitle)) {
                candidate = cursor
                if (cursor.level <= 2) return cursor
            }
            cursor = cursor.parentSectionId?.let { sectionById[it] }
        }
        return candidate
    }

    private fun isBoilerplate(sec: DocumentSection, docTitle: String): Boolean {
        if (sec.title.equals("Document", ignoreCase = true)) return true
        if (isDocumentRootTitle(sec, docTitle)) return true
        val norm = normalizeHeading(sec.title)
        return boilerplatePrefixes.any { prefix -> norm.startsWith(prefix) }
    }

    private fun isDocumentRootTitle(sec: DocumentSection, docTitle: String): Boolean =
        sec.level == 1 && (sec.title.equals(docTitle, ignoreCase = true) || sec.id == "sec_0")

    private fun normalizeHeading(title: String): String {
        val lower = title.trim().lowercase()
        return lower.replace(leadingNumberPrefix, "").trim()
    }

    private data class MutableSummaryGroup(
        val title: String,
        var pageStart: Int,
        var pageEnd: Int,
        val parts: MutableList<String> = mutableListOf(),
    )
}

/**
 * Lossless text codec storing both [StructuredPaperSummary] tiers inside
 * `SqliteHybridStore`'s existing `documents.summary` column (DB v2) while
 * staying backwards-compatible with plain-text legacy summaries.
 */
object PaperSummaryCodec {
    private const val EXEC_MARKER = "<!-- EXEC_SUMMARY -->"
    private val sectionHeaderRegex = Regex("""^<!-- SECTION_NOTE pages=(\d+)-(\d+) title=(.+) -->$""")

    fun encode(summary: StructuredPaperSummary): String = buildString {
        if (summary.executiveSummary.isNotBlank()) {
            appendLine(EXEC_MARKER)
            appendLine(summary.executiveSummary.trim())
        }
        for (note in summary.sectionNotes) {
            if (note.bullets.isBlank()) continue
            val safeTitle = note.title.replace("\n", " ").replace("-->", "- ->").trim()
            appendLine("<!-- SECTION_NOTE pages=${note.pageStart}-${note.pageEnd} title=$safeTitle -->")
            appendLine(note.bullets.trim())
        }
    }.trim()

    fun decode(raw: String?): StructuredPaperSummary {
        val text = raw?.trim().orEmpty()
        if (text.isEmpty()) return StructuredPaperSummary()

        if (!text.contains(EXEC_MARKER) && !text.contains("<!-- SECTION_NOTE ")) {
            // Legacy plain-text summary stored prior to Build 04
            return StructuredPaperSummary(executiveSummary = text)
        }

        val execLines = mutableListOf<String>()
        val notes = mutableListOf<SectionNote>()
        var inExec = false
        var currentTitle: String? = null
        var currentStart = 1
        var currentEnd = 1
        val currentBullets = mutableListOf<String>()

        fun flushSection() {
            val t = currentTitle
            if (t != null) {
                notes += SectionNote(
                    title = t,
                    pageStart = currentStart,
                    pageEnd = currentEnd,
                    bullets = currentBullets.joinToString("\n").trim(),
                )
            }
            currentTitle = null
            currentBullets.clear()
        }

        for (line in text.lines()) {
            val trimmed = line.trim()
            if (trimmed == EXEC_MARKER) {
                flushSection()
                inExec = true
                continue
            }
            val match = sectionHeaderRegex.matchEntire(trimmed)
            if (match != null) {
                inExec = false
                flushSection()
                currentStart = match.groupValues[1].toIntOrNull() ?: 1
                currentEnd = match.groupValues[2].toIntOrNull() ?: currentStart
                currentTitle = match.groupValues[3].trim()
                continue
            }
            if (inExec) {
                execLines += line
            } else if (currentTitle != null) {
                currentBullets += line
            }
        }
        flushSection()

        return StructuredPaperSummary(
            executiveSummary = execLines.joinToString("\n").trim(),
            sectionNotes = notes.filter { it.bullets.isNotBlank() },
        )
    }
}
