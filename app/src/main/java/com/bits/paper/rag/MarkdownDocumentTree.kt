package com.bits.paper.rag

import kotlin.math.max
import kotlin.math.min

enum class ChunkKind {
    PROSE,
    TABLE,
    FIGURE,
}

data class DocumentSection(
    val id: String,
    val title: String,
    val level: Int,
    val headingPath: List<String>,
    val pageStart: Int,
    val pageEnd: Int,
    val parentSectionId: String?,
    val body: String,
    val childChunkIds: List<String>,
    val tableChunkIds: List<String>,
    val figureChunkIds: List<String>,
) {
    val breadcrumb: String get() = headingPath.joinToString(" > ")
}

data class DocumentChunk(
    val id: String,
    val parentSectionId: String,
    val kind: ChunkKind,
    val headingPath: List<String>,
    val pageStart: Int,
    val pageEnd: Int,
    val prevChunkId: String?,
    val nextChunkId: String?,
    val rawText: String,
    val contextualText: String,
    val assetPath: String? = null,
) {
    val breadcrumb: String get() = headingPath.joinToString(" > ")

    /**
     * Compact text safe for mobile EmbeddingGemma 2's 1024-token `.litertlm` signature limit.
     * Strips verbose HTML table tags (`<tr><td><th>`) into compact pipe-separated text while
     * keeping [rawText] 100% verbatim for BM25 and Gemma 4 E2B generation.
     */
    fun textForEmbedding(maxChars: Int = 1800): String {
        val clean = if (kind == ChunkKind.TABLE && contextualText.contains("<table", ignoreCase = true)) {
            contextualText
                .replace(Regex("""</tr>\s*""", RegexOption.IGNORE_CASE), "\n")
                .replace(Regex("""</t[hd]>\s*""", RegexOption.IGNORE_CASE), " | ")
                .replace(Regex("""</?[a-zA-Z][^>]*>"""), "")
                .replace(Regex("""[ \t]+"""), " ")
                .replace(Regex("""\n{3,}"""), "\n\n")
                .trim()
        } else {
            contextualText
        }
        return clean.take(maxChars)
    }
}

data class DocumentTree(
    val docId: String,
    val title: String,
    val pageCount: Int,
    val sections: List<DocumentSection>,
    val chunks: List<DocumentChunk>,
) {
    val sectionById: Map<String, DocumentSection> by lazy { sections.associateBy { it.id } }
    val chunkById: Map<String, DocumentChunk> by lazy { chunks.associateBy { it.id } }
}

/**
 * Pure-Kotlin structure-aware Parent-Child Markdown chunker (cross-platform ready for KMP / iOS).
 *
 * Parses `document.md` produced by [com.bits.paper.pdf2md.PdfToMarkdownConverter]:
 *  - Tracks exact page markers (`<!-- page: N -->`)
 *  - Builds a hierarchical section tree (`#` .. `######`) preserving full heading breadcrumbs
 *  - Keeps every `<table>` (HTML or GFM) and every `![Figure](assets/...)` 100% atomic (never split)
 *  - Splits long prose within a section on paragraph/sentence boundaries with ~15% overlap
 *  - Prepends zero-cost structural breadcrumbs before embedding/BM25 indexing
 */
class MarkdownDocumentChunker(
    private val targetChildChars: Int = 1200,
    private val overlapChars: Int = 180,
    private val maxParentChars: Int = 6500,
    private val includeReferences: Boolean = false,
) {
    private val pageMarkerRegex = Regex("""^<!--\s*page:\s*(\d+)(?:\s*\([^)]*\))?\s*-->$""")
    private val headingRegex = Regex("""^(#{1,6})\s+(.+?)\s*$""")
    private val figureImgRegex = Regex("""^!\[(.*)]\(([^)]+)\)\s*$""")
    private val boldTableCaptionRegex = Regex("""^\*\*(?:Table|TABLE)\s+.+\*\*$""")
    private val droppedSectionTitles = setOf("references", "bibliography")
    private val appendixHeadingRegex = Regex(
        """^(?:appendix|appendices|supplement(?:al|ary)?\b|[A-Z](?:\.\d+)*\.?\s+[A-Z]).*""",
        RegexOption.IGNORE_CASE,
    )

    private sealed class RawBlock {
        abstract val pageStart: Int
        abstract val pageEnd: Int
        abstract val text: String

        data class Prose(override val pageStart: Int, override val pageEnd: Int, override val text: String) : RawBlock()
        data class Table(override val pageStart: Int, override val pageEnd: Int, override val text: String) : RawBlock()
        data class Figure(
            override val pageStart: Int,
            override val pageEnd: Int,
            override val text: String,
            val assetPath: String,
        ) : RawBlock()
    }

    private data class MutableSection(
        val id: String,
        val title: String,
        val level: Int,
        val headingPath: List<String>,
        var pageStart: Int,
        var pageEnd: Int,
        val parentSectionId: String?,
        val blocks: MutableList<RawBlock> = mutableListOf(),
    )

    fun chunk(markdown: String, docId: String = "doc", fallbackTitle: String = "Document"): DocumentTree {
        val lines = markdown.lines()
        var currentPage = 1
        var maxPage = 1
        var docTitle: String? = null

        val sections = mutableListOf<MutableSection>()
        // Stack of active headings for hierarchy tracking: (level, section)
        val headingStack = ArrayDeque<Pair<Int, MutableSection>>()

        fun ensureActiveSection(): MutableSection {
            if (sections.isEmpty()) {
                val root = MutableSection(
                    id = "sec_0",
                    title = docTitle ?: fallbackTitle,
                    level = 1,
                    headingPath = listOf(docTitle ?: fallbackTitle),
                    pageStart = currentPage,
                    pageEnd = currentPage,
                    parentSectionId = null,
                )
                sections += root
                headingStack.addLast(1 to root)
            }
            return sections.last()
        }

        var i = 0
        while (i < lines.size) {
            val raw = lines[i]
            val trimmed = raw.trim()

            if (trimmed.isEmpty()) {
                i++
                continue
            }

            // 1. Page boundary marker
            val pageMatch = pageMarkerRegex.matchEntire(trimmed)
            if (pageMatch != null) {
                currentPage = pageMatch.groupValues[1].toIntOrNull() ?: currentPage
                maxPage = max(maxPage, currentPage)
                i++
                continue
            }

            // 2. Markdown heading (`#` .. `######`)
            val headMatch = headingRegex.matchEntire(trimmed)
            if (headMatch != null) {
                val level = headMatch.groupValues[1].length
                val title = headMatch.groupValues[2].trim()
                if (level == 1 && docTitle == null) {
                    docTitle = title
                }
                while (headingStack.isNotEmpty() && headingStack.last().first >= level) {
                    headingStack.removeLast()
                }
                // If an Appendix/Supplementary heading follows `## References` at a deeper level
                // (e.g. `### A.1 ...`), pop `References` so the appendix is not dropped.
                if (appendixHeadingRegex.matches(title)) {
                    while (headingStack.isNotEmpty() &&
                        headingStack.last().second.title.trim().lowercase() in droppedSectionTitles
                    ) {
                        headingStack.removeLast()
                    }
                }
                val parentSec = headingStack.lastOrNull()?.second
                val path = (parentSec?.headingPath ?: emptyList()) + title
                val sec = MutableSection(
                    id = "sec_${sections.size}",
                    title = title,
                    level = level,
                    headingPath = path,
                    pageStart = currentPage,
                    pageEnd = currentPage,
                    parentSectionId = parentSec?.id,
                )
                sections += sec
                headingStack.addLast(level to sec)
                i++
                continue
            }

            val sec = ensureActiveSection()
            sec.pageEnd = max(sec.pageEnd, currentPage)

            // 3. Atomic Figure block (`![caption](assets/...)` + optional italic caption line)
            val figMatch = figureImgRegex.matchEntire(trimmed)
            if (figMatch != null) {
                val alt = figMatch.groupValues[1]
                val assetPath = figMatch.groupValues[2]
                val startPage = currentPage
                val sb = StringBuilder(trimmed)
                if (i + 1 < lines.size) {
                    val nextTrim = lines[i + 1].trim()
                    if (nextTrim.startsWith("*") && nextTrim.endsWith("*") && nextTrim.length > 2) {
                        sb.append('\n').append(nextTrim)
                        i++
                    }
                }
                // Keep clean text representation for embedding/BM25
                val text = if (alt.isNotBlank() && !sb.contains(alt)) "$alt\n$sb" else sb.toString()
                sec.blocks += RawBlock.Figure(startPage, currentPage, text, assetPath)
                i++
                continue
            }

            // 4. Atomic Table block (optional **Table N...** caption + HTML <table> or GFM pipe table)
            val startsHtmlTable = trimmed.startsWith("<table", ignoreCase = true)
            val startsGfmTable = isGfmTableRow(trimmed) && i + 1 < lines.size && isGfmSeparator(lines[i + 1].trim())
            val startsTableCaption = boldTableCaptionRegex.matches(trimmed) &&
                lookAheadStartsTable(lines, i + 1)

            if (startsHtmlTable || startsGfmTable || startsTableCaption) {
                val startPage = currentPage
                val sb = StringBuilder()
                if (startsTableCaption) {
                    sb.append(trimmed).append("\n\n")
                    i++
                    while (i < lines.size && lines[i].trim().isEmpty()) i++
                }
                if (i < lines.size && lines[i].trim().startsWith("<table", ignoreCase = true)) {
                    while (i < lines.size) {
                        val ln = lines[i]
                        sb.append(ln).append('\n')
                        i++
                        if (ln.contains("</table>", ignoreCase = true)) break
                    }
                } else {
                    while (i < lines.size && isGfmTableRow(lines[i].trim())) {
                        sb.append(lines[i].trim()).append('\n')
                        i++
                    }
                }
                sec.blocks += RawBlock.Table(startPage, currentPage, sb.toString().trim())
                continue
            }

            // 5. Prose paragraph (lines until blank line or structural element)
            val startPage = currentPage
            val para = StringBuilder()
            while (i < lines.size) {
                val ln = lines[i].trim()
                if (ln.isEmpty() ||
                    pageMarkerRegex.matches(ln) ||
                    headingRegex.matches(ln) ||
                    figureImgRegex.matches(ln) ||
                    ln.startsWith("<table", ignoreCase = true) ||
                    boldTableCaptionRegex.matches(ln)
                ) {
                    break
                }
                if (para.isNotEmpty()) para.append(' ')
                para.append(ln)
                i++
            }
            if (para.isNotEmpty()) {
                sec.blocks += RawBlock.Prose(startPage, currentPage, para.toString())
            }
        }

        val resolvedTitle = docTitle ?: fallbackTitle

        // Build final parent sections and atomic/overlapped child chunks
        val finalSections = mutableListOf<DocumentSection>()
        val finalChunks = mutableListOf<DocumentChunk>()

        for (sec in sections) {
            if (sec.blocks.isEmpty()) continue
            val droppedRefSection = !includeReferences && isDroppedSection(sec)
            val activeBlocks = if (droppedRefSection) {
                // Drop bibliography prose citations, but keep post-References appendix tables & figures
                // (e.g. NAACL/CVPR preprints where full-page figures/tables follow References).
                sec.blocks.filter { it is RawBlock.Table || it is RawBlock.Figure }
            } else {
                sec.blocks
            }
            if (activeBlocks.isEmpty()) continue
            val effectiveTitle = if (droppedRefSection) "Supplementary Figures & Tables" else sec.title
            val effectivePath = if (droppedRefSection) {
                sec.headingPath.filterNot { it.trim().lowercase() in droppedSectionTitles } + effectiveTitle
            } else {
                sec.headingPath
            }

            val sectionChildIds = mutableListOf<String>()
            val sectionTableIds = mutableListOf<String>()
            val sectionFigureIds = mutableListOf<String>()

            // Buffer prose blocks to group them into ~targetChildChars chunks without ever
            // breaking across atomic tables or figures.
            val proseBuffer = mutableListOf<RawBlock.Prose>()

            fun flushProseBuffer() {
                if (proseBuffer.isEmpty()) return
                val combined = proseBuffer.joinToString("\n\n") { it.text }
                val pStart = proseBuffer.first().pageStart
                val pEnd = proseBuffer.last().pageEnd
                val pieces = splitProseWithOverlap(combined, targetChildChars, overlapChars)
                for (piece in pieces) {
                    val cid = "chk_${finalChunks.size}"
                    val contextual = buildBreadcrumbPrefix(resolvedTitle, effectivePath, pStart, pEnd) + piece
                    finalChunks += DocumentChunk(
                        id = cid,
                        parentSectionId = sec.id,
                        kind = ChunkKind.PROSE,
                        headingPath = effectivePath,
                        pageStart = pStart,
                        pageEnd = pEnd,
                        prevChunkId = null,
                        nextChunkId = null,
                        rawText = piece,
                        contextualText = contextual,
                    )
                    sectionChildIds += cid
                }
                proseBuffer.clear()
            }

            for (block in activeBlocks) {
                when (block) {
                    is RawBlock.Prose -> proseBuffer += block
                    is RawBlock.Table -> {
                        flushProseBuffer()
                        val cid = "chk_${finalChunks.size}"
                        val contextual = buildBreadcrumbPrefix(
                            resolvedTitle,
                            effectivePath,
                            block.pageStart,
                            block.pageEnd,
                            extraTag = "Table",
                        ) + block.text
                        finalChunks += DocumentChunk(
                            id = cid,
                            parentSectionId = sec.id,
                            kind = ChunkKind.TABLE,
                            headingPath = effectivePath,
                            pageStart = block.pageStart,
                            pageEnd = block.pageEnd,
                            prevChunkId = null,
                            nextChunkId = null,
                            rawText = block.text,
                            contextualText = contextual,
                        )
                        sectionChildIds += cid
                        sectionTableIds += cid
                    }
                    is RawBlock.Figure -> {
                        flushProseBuffer()
                        val cid = "chk_${finalChunks.size}"
                        val contextual = buildBreadcrumbPrefix(
                            resolvedTitle,
                            effectivePath,
                            block.pageStart,
                            block.pageEnd,
                            extraTag = "Figure",
                        ) + block.text
                        finalChunks += DocumentChunk(
                            id = cid,
                            parentSectionId = sec.id,
                            kind = ChunkKind.FIGURE,
                            headingPath = effectivePath,
                            pageStart = block.pageStart,
                            pageEnd = block.pageEnd,
                            prevChunkId = null,
                            nextChunkId = null,
                            rawText = block.text,
                            contextualText = contextual,
                            assetPath = block.assetPath,
                        )
                        sectionChildIds += cid
                        sectionFigureIds += cid
                    }
                }
            }
            flushProseBuffer()

            val fullBody = activeBlocks.joinToString("\n\n") { it.text }.take(maxParentChars)
            val blockPageStart = activeBlocks.minOf { it.pageStart }
            val blockPageEnd = activeBlocks.maxOf { it.pageEnd }
            finalSections += DocumentSection(
                id = sec.id,
                title = effectiveTitle,
                level = sec.level,
                headingPath = effectivePath,
                pageStart = if (droppedRefSection) blockPageStart else sec.pageStart,
                pageEnd = if (droppedRefSection) blockPageEnd else sec.pageEnd,
                parentSectionId = sec.parentSectionId,
                body = fullBody,
                childChunkIds = sectionChildIds,
                tableChunkIds = sectionTableIds,
                figureChunkIds = sectionFigureIds,
            )
        }

        // Link prev/next sibling pointers across the linear reading order of chunks
        val linkedChunks = finalChunks.mapIndexed { idx, chunk ->
            chunk.copy(
                prevChunkId = finalChunks.getOrNull(idx - 1)?.id,
                nextChunkId = finalChunks.getOrNull(idx + 1)?.id,
            )
        }

        return DocumentTree(
            docId = docId,
            title = resolvedTitle,
            pageCount = maxPage,
            sections = finalSections,
            chunks = linkedChunks,
        )
    }

    private fun isDroppedSection(sec: MutableSection): Boolean =
        sec.headingPath.any { it.trim().lowercase() in droppedSectionTitles }

    private fun buildBreadcrumbPrefix(
        docTitle: String,
        headingPath: List<String>,
        pageStart: Int,
        pageEnd: Int,
        extraTag: String? = null,
    ): String {
        val sectionPath = headingPath.drop(if (headingPath.size > 1 && headingPath.first() == docTitle) 1 else 0)
            .joinToString(" > ")
            .ifBlank { docTitle }
        val pageLabel = if (pageStart == pageEnd) "Page $pageStart" else "Pages $pageStart-$pageEnd"
        val kindTag = if (extraTag != null) " | Type: $extraTag" else ""
        return "[Paper: $docTitle | Section: $sectionPath | $pageLabel$kindTag]\n"
    }

    internal fun splitProseWithOverlap(text: String, maxChars: Int, overlap: Int): List<String> {
        val clean = text.trim()
        if (clean.length <= maxChars) return listOf(clean)

        val pieces = mutableListOf<String>()
        var start = 0
        while (start < clean.length) {
            val hardEnd = min(clean.length, start + maxChars)
            val end = if (hardEnd == clean.length) {
                hardEnd
            } else {
                findCleanSplitPoint(clean, start, hardEnd)
            }
            val piece = clean.substring(start, end).trim()
            if (piece.isNotEmpty()) pieces += piece
            if (end >= clean.length) break
            val nextStart = max(start + 1, end - overlap)
            // Snap overlap start forward to a word boundary
            val spaceIdx = clean.indexOf(' ', nextStart)
            start = if (spaceIdx in nextStart until end) spaceIdx + 1 else nextStart
        }
        return pieces
    }

    private fun findCleanSplitPoint(text: String, start: Int, hardEnd: Int): Int {
        val minPreferred = start + ((hardEnd - start) * 0.55f).toInt()
        // 1. Prefer paragraph break
        val paraBreak = text.lastIndexOf("\n\n", hardEnd)
        if (paraBreak >= minPreferred) return paraBreak
        // 2. Prefer sentence end (`. `, `? `, `! `)
        for (i in hardEnd - 1 downTo minPreferred) {
            val c = text[i]
            if ((c == '.' || c == '?' || c == '!') && (i + 1 >= text.length || text[i + 1].isWhitespace())) {
                return i + 1
            }
        }
        // 3. Fallback to word space
        val space = text.lastIndexOf(' ', hardEnd)
        return if (space >= minPreferred) space else hardEnd
    }

    private fun isGfmTableRow(line: String): Boolean =
        line.startsWith("|") && line.endsWith("|") && line.count { it == '|' } >= 2

    private fun isGfmSeparator(line: String): Boolean =
        line.contains('-') && line.matches(Regex("""^\|?[\s:|-]+\|?$"""))

    private fun lookAheadStartsTable(lines: List<String>, fromIdx: Int): Boolean {
        var j = fromIdx
        while (j < lines.size && lines[j].trim().isEmpty()) j++
        if (j >= lines.size) return false
        val next = lines[j].trim()
        return next.startsWith("<table", ignoreCase = true) ||
            (isGfmTableRow(next) && j + 1 < lines.size && isGfmSeparator(lines[j + 1].trim()))
    }
}
