package com.bits.paper.pdf2md

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Callback invoked to render/save a cropped figure image and return its Markdown relative path
 * (e.g. `assets/p3_fig1.png`).
 */
fun interface FigureCropWriter {
    fun saveFigureCrop(pageIndex: Int, pageNumber: Int, figureIndexOnPage: Int, cropRect: PdfRect): String
}

/**
 * Pure-Kotlin flagship-optimized PDF -> Markdown converter.
 *
 * Preserves:
 *  - Exact page numbers (`<!-- page: N -->`)
 *  - Exact heading positions and hierarchy (`#`, `##`, `###`, ...) via PDF outlines + font profile
 *  - Exact table structures via non-autoregressive ONNX structure prediction + verbatim PDF word snap
 *  - Exact figure/image positions (both raster XObjects and vector plots) via caption/graphic anchors
 *  - True multi-column reading order via XY-Cut++ (masking cross-column regions before column split)
 */
class PdfToMarkdownConverter(
    private val tablePredictor: TableStructurePredictor = TableStructurePredictor { _, _, _, _ -> emptyList() },
    private val figureWriter: FigureCropWriter = FigureCropWriter { _, pageNum, figIdx, _ ->
        "assets/p${pageNum}_fig${figIdx}.png"
    },
    private val forceHtmlTables: Boolean = false,
) {

    private val tableCaptionRegex = Regex("""^(?:Table|TABLE)\s+(\d+|[IVXLCDM]+)\s*[.:]\s*.*""")
    private val figureCaptionRegex = Regex("""^(?:Figure|Fig\.?|FIGURE)\s+(\d+|[IVXLCDM]+)\s*[.:]\s*.*""")
    private val numberedHeadingRegex = Regex("""^(\d+(?:\.\d+)*)\.?\s+([A-Z].*)""")
    private val romanHeadingRegex = Regex("""^([IVX]+)\.\s+([A-Z].*)""")
    private val knownSectionWords = setOf(
        "abstract", "introduction", "related work", "background", "method", "methods",
        "methodology", "approach", "model", "model architecture", "experiments", "results",
        "discussion", "conclusion", "conclusions", "references", "bibliography",
        "acknowledgements", "acknowledgments", "appendix", "ethics statement",
        "limitations", "broader impact",
    )

    fun convert(doc: PdfDocumentData): MarkdownDocument {
        if (doc.pages.isEmpty()) {
            return MarkdownDocument("", 0, emptyList(), emptyList(), emptyList())
        }

        // 1. Deduplicate overlapping publisher text layers, normalize ligatures, then build words & lines
        val cleanedPages = doc.pages.map { page ->
            page.copy(chars = deduplicateOverlappingChars(page.chars))
        }
        val pageLines = cleanedPages.map { deduplicateOverlappingLines(buildLines(it.chars)) }
        val pageWords = cleanedPages.map { buildWords(it.chars) }

        // 2. Document-wide typography stats (body font size) and repeating headers/footers
        val bodyFontSize = computeBodyFontSize(cleanedPages)
        val runningMargins = detectRunningHeadersFooters(cleanedPages, pageLines)

        val allHeadings = mutableListOf<ConvertedHeading>()
        val allTables = mutableListOf<ConvertedTable>()
        val allFigures = mutableListOf<ConvertedFigure>()
        val md = StringBuilder()

        cleanedPages.forEachIndexed { pIdx, page ->
            if (pIdx > 0) md.append("\n\n")
            val labelSuffix = page.pageLabel?.takeIf { it != page.pageNumber.toString() }?.let { " ($it)" } ?: ""
            md.append("<!-- page: ${page.pageNumber}$labelSuffix -->\n\n")

            val lines = pageLines[pIdx].filterNot { isRunningHeaderFooter(it, page, runningMargins) }
            val words = pageWords[pIdx].filter { w ->
                lines.any { ln -> ln.rect.intersects(w.rect, slack = 1.5f) }
            }

            if (lines.isEmpty() && page.graphics.isEmpty()) {
                md.append("*[Page ${page.pageNumber}: no extractable text layer]*")
                return@forEachIndexed
            }

            // 3. Detect captions, tables, and figures on this page
            val pageBlocks = extractPageElements(
                page = page,
                lines = lines,
                words = words,
                outlines = doc.outlines.filter { it.pageIndex == pIdx },
                bodyFontSize = bodyFontSize,
                pageIndex = pIdx,
                outHeadings = allHeadings,
                outTables = allTables,
                outFigures = allFigures,
            )

            // 4. Order blocks via XY-Cut++ (mask full-width elements, cut columns, reinsert)
            val ordered = orderBlocksXyCutPlusPlus(pageBlocks, page.width)

            // 5. Render blocks into Markdown with clean paragraphs & de-hyphenation
            val pageMd = renderPageBlocks(ordered, bodyFontSize)
            md.append(pageMd)
        }

        return MarkdownDocument(
            markdown = md.toString().trim() + "\n",
            pageCount = doc.pages.size,
            headings = allHeadings,
            tables = allTables,
            figures = allFigures,
        )
    }

    // -------------------------------------------------------------------------
    // Publisher PDF cleanup: ligature normalization + duplicate glyph/line removal
    // -------------------------------------------------------------------------

    internal fun deduplicateOverlappingChars(chars: List<PdfChar>): List<PdfChar> {
        if (chars.isEmpty()) return emptyList()
        val cell = 4f
        val grid = HashMap<Long, MutableList<PdfChar>>()
        val kept = ArrayList<PdfChar>(chars.size)

        fun bucketKey(bx: Int, by: Int): Long = (bx.toLong() shl 32) or (by.toLong() and 0xFFFFFFFFL)

        for (raw in chars) {
            val normalizedText = normalizeLigatures(raw.text)
            val ch = if (normalizedText == raw.text) raw else raw.copy(text = normalizedText)
            if (ch.isSpace) {
                kept += ch
                continue
            }
            val yTol = max(1.5f, 0.25f * max(ch.fontSize, 4f))
            val bx = (ch.rect.x0 / cell).toInt()
            val by = (ch.rect.y0 / cell).toInt()
            var duplicate = false
            outer@ for (dx in -1..1) {
                for (dy in -1..1) {
                    val list = grid[bucketKey(bx + dx, by + dy)] ?: continue
                    for (prev in list) {
                        if (prev.text == ch.text && abs(prev.rect.y0 - ch.rect.y0) <= yTol) {
                            // True fake-bold/shadow overlays sit at nearly the exact same x0
                            // (<35% of narrow glyph width), whereas consecutive double letters
                            // ("tt", "rr", "ss", "ll", "ff") advance by ~1.0x glyph width.
                            val minW = max(1.2f, min(prev.rect.width, ch.rect.width))
                            val xTol = min(1.5f, 0.35f * minW)
                            if (abs(prev.rect.x0 - ch.rect.x0) <= xTol) {
                                duplicate = true
                                break@outer
                            }
                        }
                    }
                }
            }
            if (!duplicate) {
                kept += ch
                grid.getOrPut(bucketKey(bx, by)) { mutableListOf() }.add(ch)
            }
        }
        return kept
    }

    internal fun deduplicateOverlappingLines(lines: List<PdfLine>): List<PdfLine> {
        if (lines.size <= 1) return lines
        val kept = mutableListOf<PdfLine>()
        for (line in lines) {
            val norm = line.text.replace(Regex("""\s+"""), " ").trim()
            val isDup = kept.any { prev ->
                val yClose = abs(prev.rect.cy - line.rect.cy) <= max(6f, max(prev.fontSize, line.fontSize) * 0.9f)
                if (!yClose) return@any false
                val horizOverlap = min(prev.rect.x1, line.rect.x1) - max(prev.rect.x0, line.rect.x0)
                val minW = max(1f, min(prev.rect.width, line.rect.width))
                if (horizOverlap / minW < 0.5f) return@any false
                val prevNorm = prev.text.replace(Regex("""\s+"""), " ").trim()
                prevNorm == norm
            }
            if (!isDup) kept += line
        }
        return kept
    }

    private fun normalizeLigatures(text: String): String {
        var needsFix = false
        for (c in text) {
            if (c in '\uFB00'..'\uFB06') {
                needsFix = true
                break
            }
        }
        if (!needsFix) return text
        val sb = StringBuilder(text.length + 2)
        for (c in text) {
            when (c) {
                '\uFB00' -> sb.append("ff")
                '\uFB01' -> sb.append("fi")
                '\uFB02' -> sb.append("fl")
                '\uFB03' -> sb.append("ffi")
                '\uFB04' -> sb.append("ffl")
                '\uFB05', '\uFB06' -> sb.append("st")
                else -> sb.append(c)
            }
        }
        return sb.toString()
    }

    // -------------------------------------------------------------------------
    // Word & line reconstruction (baseline clustering + gap splitting)
    // -------------------------------------------------------------------------

    internal fun buildWords(chars: List<PdfChar>): List<PdfWord> {
        val visible = chars.filterNot { it.isSpace }
        if (visible.isEmpty()) return emptyList()
        val medH = medianHeight(visible)
        val medFont = visible.map { max(1f, it.fontSize) }.sorted().let { it[it.size / 2] }
        // Standard TeX/Times inter-word space is ~0.25-0.30 em; kerning is <0.10 em.
        val gapLimit = max(1.4f, 0.18f * medFont)
        val lineGroups = clusterCharsIntoLines(visible, 0.65f * medH)

        // Attach explicit whitespace chars to nearest vertical line
        val spaces = chars.filter { it.isSpace }
        for (sp in spaces) {
            var bestIdx = -1
            var bestGap = Float.POSITIVE_INFINITY
            lineGroups.forEachIndexed { i, grp ->
                val y0 = grp.minOf { it.rect.y0 }
                val y1 = grp.maxOf { it.rect.y1 }
                if (sp.rect.cy in (y0 - 1f)..(y1 + 1f)) {
                    val gap = abs((y0 + y1) / 2f - sp.rect.cy)
                    if (gap < bestGap) {
                        bestGap = gap
                        bestIdx = i
                    }
                }
            }
            if (bestIdx >= 0) lineGroups[bestIdx].add(sp)
        }

        val words = mutableListOf<PdfWord>()
        for (grp in lineGroups) {
            words += splitLineIntoWords(grp, gapLimit)
        }
        return mergeAdjacentSuperscripts(words, 0.75f * medH, max(0.8f, 0.10f * medFont))
    }

    internal fun buildLines(chars: List<PdfChar>): List<PdfLine> {
        val words = buildWords(chars)
        if (words.isEmpty()) return emptyList()
        val medH = words.map { max(1f, it.rect.height) }.sorted().let { it[it.size / 2] }
        val lineTol = 0.65f * medH

        // Group words by vertical center, then split wide horizontal column gaps
        val yGroups = mutableListOf<MutableList<PdfWord>>()
        for (w in words.sortedWith(compareByDescending<PdfWord> { it.rect.cy }.thenBy { it.rect.x0 })) {
            val target = yGroups.firstOrNull { grp ->
                val meanY = grp.map { it.rect.cy }.average().toFloat()
                abs(w.rect.cy - meanY) <= lineTol
            }
            if (target != null) target += w else yGroups += mutableListOf(w)
        }

        val lines = mutableListOf<PdfLine>()
        val columnSplitGap = max(24f, 2.4f * medH)
        for (grp in yGroups) {
            val sorted = grp.sortedBy { it.rect.x0 }
            val segments = mutableListOf<MutableList<PdfWord>>()
            for (w in sorted) {
                val lastSeg = segments.lastOrNull()
                if (lastSeg != null && w.rect.x0 - lastSeg.last().rect.x1 <= columnSplitGap) {
                    lastSeg += w
                } else {
                    segments += mutableListOf(w)
                }
            }
            for (seg in segments) {
                lines += makeLine(seg)
            }
        }
        return lines.sortedWith(compareByDescending<PdfLine> { it.rect.cy }.thenBy { it.rect.x0 })
    }

    private fun makeLine(words: List<PdfWord>): PdfLine {
        val rect = words.map { it.rect }.reduce { a, b -> a.union(b) }
        val totalChars = words.sumOf { it.text.length }.coerceAtLeast(1)
        val weightedSize = words.sumOf { it.fontSize.toDouble() * it.text.length }.toFloat() / totalChars
        val boldChars = words.filter { it.isBold }.sumOf { it.text.length }
        val italicChars = words.filter { it.isItalic }.sumOf { it.text.length }
        return PdfLine(
            text = words.joinToString(" ") { it.text }.trim(),
            words = words,
            rect = rect,
            fontSize = weightedSize,
            isBold = boldChars * 2 >= totalChars,
            isItalic = italicChars * 2 >= totalChars,
        )
    }

    private fun clusterCharsIntoLines(chars: List<PdfChar>, tolerance: Float): MutableList<MutableList<PdfChar>> {
        val groups = mutableListOf<MutableList<PdfChar>>()
        val means = mutableListOf<Float>()
        for (ch in chars.sortedWith(compareByDescending<PdfChar> { it.rect.y0 }.thenBy { it.rect.x0 })) {
            var bestIdx = -1
            var bestDelta = Float.POSITIVE_INFINITY
            val start = max(0, groups.size - 4)
            for (idx in start until groups.size) {
                val d = abs(ch.rect.y0 - means[idx])
                if (d <= tolerance && d < bestDelta) {
                    bestDelta = d
                    bestIdx = idx
                }
            }
            if (bestIdx < 0) {
                groups += mutableListOf(ch)
                means += ch.rect.y0
            } else {
                groups[bestIdx] += ch
                means[bestIdx] += (ch.rect.y0 - means[bestIdx]) / groups[bestIdx].size
            }
        }
        return groups
    }

    private fun splitLineIntoWords(line: List<PdfChar>, gapLimit: Float): List<PdfWord> {
        val out = mutableListOf<PdfWord>()
        val run = mutableListOf<PdfChar>()
        for (ch in line.sortedBy { it.rect.x0 }) {
            val split = ch.isSpace || (run.isNotEmpty() && ch.rect.x0 - run.last().rect.x1 > gapLimit)
            if (split && run.isNotEmpty()) {
                out += joinChars(run)
                run.clear()
            }
            if (!ch.isSpace) run += ch
        }
        if (run.isNotEmpty()) out += joinChars(run)
        return out
    }

    private fun mergeAdjacentSuperscripts(words: List<PdfWord>, verticalTol: Float, gapLimit: Float): List<PdfWord> {
        val merged = mutableListOf<PdfWord>()
        for (word in words.sortedBy { it.rect.x0 }) {
            val start = max(0, merged.size - 6)
            var matchIdx = -1
            for (i in merged.lastIndex downTo start) {
                val cand = merged[i]
                if (abs(cand.rect.y0 - word.rect.y0) > verticalTol) continue
                val gap = max(max(cand.rect.x0 - word.rect.x1, word.rect.x0 - cand.rect.x1), 0f)
                if (gap <= gapLimit) {
                    matchIdx = i
                    break
                }
            }
            if (matchIdx < 0) {
                merged += word
            } else {
                val cand = merged[matchIdx]
                val (left, right) = if (cand.rect.x0 <= word.rect.x0) cand to word else word to cand
                merged[matchIdx] = PdfWord(
                    text = left.text + right.text,
                    rect = left.rect.union(right.rect),
                    fontSize = max(left.fontSize, right.fontSize),
                    fontName = left.fontName,
                    isBold = left.isBold || right.isBold,
                    isItalic = left.isItalic && right.isItalic,
                )
            }
        }
        return merged
    }

    private fun joinChars(run: List<PdfChar>): PdfWord {
        val rect = run.map { it.rect }.reduce { a, b -> a.union(b) }
        val boldCount = run.count { it.isBold }
        val italicCount = run.count { it.isItalic }
        return PdfWord(
            text = run.joinToString("") { it.text },
            rect = rect,
            fontSize = run.maxOf { it.fontSize },
            fontName = run.first().fontName,
            isBold = boldCount * 2 >= run.size,
            isItalic = italicCount * 2 >= run.size,
        )
    }

    private fun medianHeight(chars: List<PdfChar>): Float {
        val hs = chars.map { max(1f, it.rect.height) }.sorted()
        return if (hs.isEmpty()) 10f else hs[hs.size / 2]
    }

    // -------------------------------------------------------------------------
    // Document typography & running header/footer detection
    // -------------------------------------------------------------------------

    private fun computeBodyFontSize(pages: List<PdfPageData>): Float {
        val buckets = mutableMapOf<Int, Int>()
        for (page in pages) {
            for (ch in page.chars) {
                if (ch.isSpace || ch.fontSize <= 1f) continue
                val key = (ch.fontSize * 2f).roundToInt() // 0.5pt buckets
                buckets[key] = (buckets[key] ?: 0) + 1
            }
        }
        val mode = buckets.maxByOrNull { it.value }?.key ?: 20
        return mode / 2f
    }

    private fun detectRunningHeadersFooters(
        pages: List<PdfPageData>,
        pageLines: List<List<PdfLine>>,
    ): Set<String> {
        if (pages.size < 3) return emptySet()
        val freq = mutableMapOf<String, Int>()
        pages.forEachIndexed { idx, page ->
            val topCutoff = page.height * 0.90f
            val bottomCutoff = page.height * 0.10f
            val seenOnPage = mutableSetOf<String>()
            for (ln in pageLines[idx]) {
                if (ln.rect.y0 >= topCutoff || ln.rect.y1 <= bottomCutoff) {
                    val norm = normalizeMarginKey(ln.text)
                    if (norm.isNotEmpty() && seenOnPage.add(norm)) {
                        freq[norm] = (freq[norm] ?: 0) + 1
                    }
                }
            }
        }
        val minPages = max(3, (pages.size * 0.4f).roundToInt())
        return freq.filterValues { it >= minPages }.keys
    }

    private fun isRunningHeaderFooter(line: PdfLine, page: PdfPageData, runningKeys: Set<String>): Boolean {
        val inTopMargin = line.rect.y0 >= page.height * 0.91f
        val inBottomMargin = line.rect.y1 <= page.height * 0.09f
        if (!inTopMargin && !inBottomMargin) return false
        val trimmed = line.text.trim()
        // Standalone page number in header/footer margin
        if (trimmed.matches(Regex("""^\d{1,4}$""")) && trimmed.toIntOrNull() in 1..9999) {
            return true
        }
        if (trimmed.matches(Regex("""^(?:Page\s+)?\d+\s*(?:of\s*\d+)?$""", RegexOption.IGNORE_CASE))) {
            return true
        }
        return normalizeMarginKey(trimmed) in runningKeys
    }

    private fun normalizeMarginKey(text: String): String =
        text.replace(Regex("""\d+"""), "#").replace(Regex("""\s+"""), " ").trim().lowercase()

    // -------------------------------------------------------------------------
    // Page elements: tables, figures, headings, paragraphs
    // -------------------------------------------------------------------------

    private sealed class PageBlock {
        abstract val rect: PdfRect
        abstract val fullWidth: Boolean

        data class HeadingBlock(
            override val rect: PdfRect,
            override val fullWidth: Boolean,
            val level: Int,
            val title: String,
        ) : PageBlock()

        data class TableBlock(
            override val rect: PdfRect,
            override val fullWidth: Boolean,
            val caption: String,
            val rendered: String,
        ) : PageBlock()

        data class FigureBlock(
            override val rect: PdfRect,
            override val fullWidth: Boolean,
            val caption: String,
            val imagePath: String,
        ) : PageBlock()

        data class TextLineBlock(
            val line: PdfLine,
            override val fullWidth: Boolean,
        ) : PageBlock() {
            override val rect: PdfRect get() = line.rect
        }
    }

    private fun extractPageElements(
        page: PdfPageData,
        lines: List<PdfLine>,
        words: List<PdfWord>,
        outlines: List<OutlineNode>,
        bodyFontSize: Float,
        pageIndex: Int,
        outHeadings: MutableList<ConvertedHeading>,
        outTables: MutableList<ConvertedTable>,
        outFigures: MutableList<ConvertedFigure>,
    ): List<PageBlock> {
        val consumedLineIndices = mutableSetOf<Int>()
        val blocks = mutableListOf<PageBlock>()

        // --- A. Detect Tables (caption + horizontal rules / tabular bands) ---
        val hRules = page.rules.filter { it.isHorizontal && it.rect.width >= page.width * 0.22f }
        var tableCounter = 0

        lines.forEachIndexed { idx, line ->
            if (idx in consumedLineIndices) return@forEachIndexed
            if (!tableCaptionRegex.matches(line.text)) return@forEachIndexed

            val (captionText, captionIndices, captionRect) = collectCaption(lines, idx, consumedLineIndices, hRules)
            val bodyRect = findTableBodyRect(page, captionRect, lines, hRules, captionIndices)
            if (bodyRect == null) return@forEachIndexed

            consumedLineIndices += captionIndices
            lines.forEachIndexed { li, ln ->
                if (bodyRect.containsCenterOf(ln.rect, slack = 2f)) consumedLineIndices += li
            }

            val tableWords = words.filter { bodyRect.containsCenterOf(it.rect, slack = 2f) }
            if (tableWords.isEmpty()) return@forEachIndexed

            val dets = tablePredictor.predict(pageIndex, bodyRect, page.width, page.height)
            val modelGrid = if (dets.isNotEmpty()) {
                TatrPostProcessor.snapWordsToGrid(dets, tableWords, bodyRect)
            } else {
                null
            }
            val usedModel = modelGrid != null
            val grid = modelGrid ?: GeometricTableBuilder.build(tableWords)
            val rendered = TableRenderer.render(grid, forceHtml = forceHtmlTables)
            if (rendered.isBlank()) return@forEachIndexed

            tableCounter++
            val unionRect = captionRect.union(bodyRect)
            outTables += ConvertedTable(
                pageNumber = page.pageNumber,
                indexOnPage = tableCounter,
                caption = captionText,
                cropRect = bodyRect,
                grid = grid,
                usedModel = usedModel,
            )
            blocks += PageBlock.TableBlock(
                rect = unionRect,
                fullWidth = unionRect.width >= page.width * 0.52f,
                caption = captionText,
                rendered = rendered,
            )
        }

        // --- B. Detect Figures (caption + raster images / vector path clusters) ---
        var figCounter = 0
        val usedGraphics = mutableSetOf<Int>()

        lines.forEachIndexed { idx, line ->
            if (idx in consumedLineIndices) return@forEachIndexed
            if (!figureCaptionRegex.matches(line.text)) return@forEachIndexed

            val (captionText, captionIndices, captionRect) = collectCaption(lines, idx, consumedLineIndices, hRules)
            val figRect = findFigureGraphicRect(page, captionRect, page.graphics, usedGraphics)
            if (figRect == null) return@forEachIndexed

            consumedLineIndices += captionIndices
            // Consume any axis/diagram text labels sitting strictly inside the figure graphic region
            lines.forEachIndexed { li, ln ->
                if (figRect.containsCenterOf(ln.rect, slack = 1f)) consumedLineIndices += li
            }

            figCounter++
            val relPath = figureWriter.saveFigureCrop(pageIndex, page.pageNumber, figCounter, figRect)
            val unionRect = captionRect.union(figRect)
            outFigures += ConvertedFigure(
                pageNumber = page.pageNumber,
                indexOnPage = figCounter,
                caption = captionText,
                cropRect = figRect,
                relativePath = relPath,
            )
            blocks += PageBlock.FigureBlock(
                rect = unionRect,
                fullWidth = unionRect.width >= page.width * 0.52f,
                caption = captionText,
                imagePath = relPath,
            )
        }

        // Also capture uncaptioned large raster figures (e.g., cover graphics or diagrams without "Figure N:")
        page.graphics.forEachIndexed { gIdx, g ->
            if (gIdx in usedGraphics) return@forEachIndexed
            if (g.kind != GraphicKind.RASTER_IMAGE) return@forEachIndexed
            if (g.rect.width < page.width * 0.18f || g.rect.height < 60f) return@forEachIndexed
            if (blocks.any { it.rect.intersects(g.rect, slack = 4f) }) return@forEachIndexed

            usedGraphics += gIdx
            figCounter++
            val relPath = figureWriter.saveFigureCrop(pageIndex, page.pageNumber, figCounter, g.rect)
            val caption = "Figure (Page ${page.pageNumber})"
            outFigures += ConvertedFigure(
                pageNumber = page.pageNumber,
                indexOnPage = figCounter,
                caption = caption,
                cropRect = g.rect,
                relativePath = relPath,
            )
            blocks += PageBlock.FigureBlock(
                rect = g.rect,
                fullWidth = g.rect.width >= page.width * 0.52f,
                caption = caption,
                imagePath = relPath,
            )
        }

        // --- C. Classify Remaining Lines into Headings vs. Body Text ---
        val remaining = lines.indices.filterNot { it in consumedLineIndices }
        val consumedHeading = mutableSetOf<Int>()

        for (i in remaining) {
            if (i in consumedHeading) continue
            val line = lines[i]
            val headingLevel = classifyHeading(
                line = line,
                pageIndex = pageIndex,
                page = page,
                outlines = outlines,
                bodyFontSize = bodyFontSize,
            )
            if (headingLevel != null) {
                // Merge a wrapped multi-line document title (level 1, same large font right underneath)
                var titleText = line.text
                var unionRect = line.rect
                consumedHeading += i
                if (headingLevel == 1) {
                    for (j in remaining) {
                        if (j <= i || j in consumedHeading) continue
                        val next = lines[j]
                        val vGap = unionRect.y0 - next.rect.y1
                        if (vGap in -2f..(line.fontSize * 1.4f) &&
                            abs(next.fontSize - line.fontSize) <= 1.2f &&
                            abs(next.rect.cx - unionRect.cx) <= page.width * 0.15f
                        ) {
                            titleText = "$titleText ${next.text}"
                            unionRect = unionRect.union(next.rect)
                            consumedHeading += j
                        }
                    }
                }
                val clean = titleText.replace(Regex("""\s+"""), " ").trim()
                outHeadings += ConvertedHeading(page.pageNumber, headingLevel, clean)
                blocks += PageBlock.HeadingBlock(
                    rect = unionRect,
                    fullWidth = headingLevel == 1 || unionRect.width >= page.width * 0.55f ||
                        isCentered(unionRect, page.width),
                    level = headingLevel,
                    title = clean,
                )
            } else {
                blocks += PageBlock.TextLineBlock(
                    line = line,
                    fullWidth = line.rect.width >= page.width * 0.58f,
                )
            }
        }

        return blocks
    }

    private fun collectCaption(
        lines: List<PdfLine>,
        startIdx: Int,
        alreadyConsumed: Set<Int>,
        hRules: List<VectorRule>,
    ): Triple<String, Set<Int>, PdfRect> {
        val first = lines[startIdx]
        val indices = linkedSetOf(startIdx)
        val parts = mutableListOf(first.text)
        var rect = first.rect
        val maxGap = max(14f, first.fontSize * 1.55f)

        for (j in (startIdx + 1) until lines.size) {
            if (j in alreadyConsumed) continue
            val cand = lines[j]
            val gap = rect.y0 - cand.rect.y1
            if (gap < -2f || gap > maxGap) continue
            // Stop immediately if a horizontal table rule (e.g. \toprule) separates caption from next line
            val crossedRule = hRules.any { r ->
                r.rect.cy in (cand.rect.y1 - 2f)..(rect.y0 + 2f) &&
                    min(rect.x1, r.rect.x1) - max(rect.x0, r.rect.x0) > 20f
            }
            if (crossedRule) break
            // Same horizontal column band and similar caption font size
            val horizOverlap = min(rect.x1, cand.rect.x1) - max(rect.x0, cand.rect.x0)
            if (horizOverlap < -20f) continue
            if (abs(cand.fontSize - first.fontSize) > 1.5f) continue
            if (tableCaptionRegex.matches(cand.text) || figureCaptionRegex.matches(cand.text)) break
            if (numberedHeadingRegex.matches(cand.text) && cand.isBold) break

            indices += j
            parts += cand.text
            rect = rect.union(cand.rect)
            if (indices.size >= 6) break
        }
        val text = joinDeHyphenated(parts)
        return Triple(text, indices, rect)
    }

    private fun findTableBodyRect(
        page: PdfPageData,
        captionRect: PdfRect,
        lines: List<PdfLine>,
        hRules: List<VectorRule>,
        captionIndices: Set<Int>,
    ): PdfRect? {
        // Prefer booktabs/ruled horizontal lines immediately below the caption (standard ML/LaTeX),
        // or immediately above the caption (IEEE / journal styles).
        val belowRules = hRules.filter { it.rect.cy < captionRect.y0 + 4f && captionRect.y0 - it.rect.cy < page.height * 0.65f }
            .sortedByDescending { it.rect.cy }
        val aboveRules = hRules.filter { it.rect.cy > captionRect.y1 - 4f && it.rect.cy - captionRect.y1 < page.height * 0.65f }
            .sortedBy { it.rect.cy }

        val belowGroup = selectAdjacentRuleCluster(belowRules, captionRect.y0, searchBelow = true)
        val aboveGroup = selectAdjacentRuleCluster(aboveRules, captionRect.y1, searchBelow = false)

        val chosenRules = when {
            belowGroup.size >= 2 -> belowGroup
            aboveGroup.size >= 2 -> aboveGroup
            belowGroup.size == 1 -> belowGroup
            aboveGroup.size == 1 -> aboveGroup
            else -> emptyList()
        }

        if (chosenRules.size >= 2) {
            val topY = chosenRules.maxOf { it.rect.y1 } + 3f
            val botY = chosenRules.minOf { it.rect.y0 } - 3f
            var x0 = chosenRules.minOf { it.rect.x0 } - 4f
            var x1 = chosenRules.maxOf { it.rect.x1 } + 4f
            val insideLines = lines.filterIndexed { i, ln ->
                i !in captionIndices && ln.rect.cy in botY..topY && ln.rect.x1 >= x0 - 15f && ln.rect.x0 <= x1 + 15f
            }
            if (insideLines.isNotEmpty()) {
                x0 = min(x0, insideLines.minOf { it.rect.x0 } - 4f)
                x1 = max(x1, insideLines.maxOf { it.rect.x1 } + 4f)
                val y0 = min(botY, insideLines.minOf { it.rect.y0 } - 3f)
                val y1 = max(topY, insideLines.maxOf { it.rect.y1 } + 3f)
                return PdfRect(
                    x0 = x0.coerceIn(0f, page.width),
                    y0 = y0.coerceIn(0f, page.height),
                    x1 = x1.coerceIn(0f, page.width),
                    y1 = y1.coerceIn(0f, page.height),
                )
            }
        }

        // Borderless fallback: gather compact tabular lines directly below caption until a wide gap or heading
        val candidates = lines.filterIndexed { i, ln ->
            i !in captionIndices && ln.rect.y1 <= captionRect.y0 + 2f &&
                ln.rect.x1 >= captionRect.x0 - 40f && ln.rect.x0 <= captionRect.x1 + 40f
        }.sortedByDescending { it.rect.cy }

        if (candidates.isEmpty()) return null
        val picked = mutableListOf<PdfLine>()
        var cursorY = captionRect.y0
        for (ln in candidates) {
            val gap = cursorY - ln.rect.y1
            if (gap > (if (picked.isEmpty()) 48f else 22f)) break
            if (numberedHeadingRegex.matches(ln.text) && ln.isBold) break
            if (tableCaptionRegex.matches(ln.text) || figureCaptionRegex.matches(ln.text)) break
            picked += ln
            cursorY = min(cursorY, ln.rect.y0)
            if (picked.size >= 30) break
        }
        return if (picked.size >= 2) {
            picked.map { it.rect }.reduce { a, b -> a.union(b) }.expand(4f)
        } else {
            null
        }
    }

    private fun selectAdjacentRuleCluster(
        rules: List<VectorRule>,
        anchorY: Float,
        searchBelow: Boolean,
    ): List<VectorRule> {
        if (rules.isEmpty()) return emptyList()
        val firstDist = if (searchBelow) anchorY - rules.first().rect.cy else rules.first().rect.cy - anchorY
        if (firstDist > 55f) return emptyList()

        val cluster = mutableListOf(rules.first())
        val refX0 = rules.first().rect.x0
        val refX1 = rules.first().rect.x1
        for (r in rules.drop(1)) {
            val horizOverlap = min(refX1, r.rect.x1) - max(refX0, r.rect.x0)
            if (horizOverlap < (refX1 - refX0) * 0.4f) continue
            val gap = abs(cluster.last().rect.cy - r.rect.cy)
            if (gap > 260f) break
            cluster += r
        }
        return cluster
    }

    private fun findFigureGraphicRect(
        page: PdfPageData,
        captionRect: PdfRect,
        graphics: List<GraphicBox>,
        usedGraphics: MutableSet<Int>,
    ): PdfRect? {
        // Figures almost always sit directly ABOVE the caption; check below only if nothing above.
        val matchingAbove = graphics.indices.filter { idx ->
            if (idx in usedGraphics) return@filter false
            val g = graphics[idx].rect
            val gapAbove = g.y0 - captionRect.y1
            val horizOverlap = min(g.x1, captionRect.x1 + 60f) - max(g.x0, captionRect.x0 - 60f)
            gapAbove in -12f..(page.height * 0.65f) && horizOverlap > 0f && g.width >= 30f && g.height >= 25f
        }
        val chosen = if (matchingAbove.isNotEmpty()) {
            // Take the graphic closest above the caption plus any sibling subfigures in the same
            // vertical figure band (handles side-by-side "(left) ... (right) ..." subfigures).
            val closest = matchingAbove.minBy { graphics[it].rect.y0 - captionRect.y1 }
            var box = graphics[closest].rect
            val picked = mutableSetOf(closest)
            var changed = true
            while (changed) {
                changed = false
                for (idx in matchingAbove) {
                    if (idx in picked) continue
                    val cand = graphics[idx].rect
                    val sameVerticalBand = cand.y0 <= box.y1 + 24f && cand.y1 >= box.y0 - 24f
                    if (box.expand(32f).intersects(cand) || sameVerticalBand) {
                        box = box.union(cand)
                        picked += idx
                        changed = true
                    }
                }
            }
            usedGraphics += picked
            box
        } else {
            val matchingBelow = graphics.indices.filter { idx ->
                if (idx in usedGraphics) return@filter false
                val g = graphics[idx].rect
                val gapBelow = captionRect.y0 - g.y1
                val horizOverlap = min(g.x1, captionRect.x1 + 60f) - max(g.x0, captionRect.x0 - 60f)
                gapBelow in -12f..(page.height * 0.5f) && horizOverlap > 0f && g.width >= 30f && g.height >= 25f
            }
            if (matchingBelow.isEmpty()) return null
            val closest = matchingBelow.minBy { captionRect.y0 - graphics[it].rect.y1 }
            usedGraphics += closest
            graphics[closest].rect
        }
        return chosen.expand(6f).let {
            PdfRect(
                x0 = it.x0.coerceIn(0f, page.width),
                y0 = it.y0.coerceIn(0f, page.height),
                x1 = it.x1.coerceIn(0f, page.width),
                y1 = it.y1.coerceIn(0f, page.height),
            )
        }
    }

    // -------------------------------------------------------------------------
    // 3-signal Heading Detection (Outlines + Font Profile + Numbered Academic)
    // -------------------------------------------------------------------------

    private fun classifyHeading(
        line: PdfLine,
        pageIndex: Int,
        page: PdfPageData,
        outlines: List<OutlineNode>,
        bodyFontSize: Float,
    ): Int? {
        val text = line.text.trim()
        if (text.isEmpty() || text.length > 110) return null
        if (tableCaptionRegex.matches(text) || figureCaptionRegex.matches(text)) return null
        if (text.endsWith('.') && !text.endsWith("...")) return null

        // Signal 1: Exact PDF Outline (bookmark) match on this page
        val normLine = normalizeHeadingKey(text)
        val lineIsNumbered = numberedHeadingRegex.matches(text)
        val matchedOutline = outlines.firstOrNull { node ->
            val nodeIsNumbered = numberedHeadingRegex.matches(node.title.trim())
            if (nodeIsNumbered && !lineIsNumbered) return@firstOrNull false
            val normNode = normalizeHeadingKey(node.title)
            normNode.isNotEmpty() && normNode == normLine
        }
        if (matchedOutline != null) {
            return (matchedOutline.level + 1).coerceIn(1, 6)
        }

        // Reject obvious non-headings (equations, URLs, emails, author blocks, pure numbers)
        if (text.contains('@') || text.startsWith("http", ignoreCase = true)) return null
        if (!text.any { it.isLetter() }) return null
        if (text.count { it == ',' } >= 2) return null

        // Signal 2: Document title on page 1 (significantly larger font than body)
        if (pageIndex == 0 && line.fontSize >= bodyFontSize * 1.32f && line.rect.y0 >= page.height * 0.55f &&
            !text.startsWith("arXiv:", ignoreCase = true)
        ) {
            return 1
        }

        val isProminentFont = line.fontSize >= bodyFontSize * 1.08f || (line.isBold && line.fontSize >= bodyFontSize * 0.96f)

        // Signal 3a: Numbered academic heading (1 Introduction -> ##, 2.1. Lane Detection -> ###, 3.2.1 -> ####)
        // Supports bold, italic (e.g., Elsevier Procedia subsections), and standalone multi-level numbered titles.
        val numMatch = numberedHeadingRegex.matchEntire(text)
        if (numMatch != null) {
            val numberPart = numMatch.groupValues[1]
            val titlePart = numMatch.groupValues[2]
            val depth = numberPart.split('.').size
            val styleOk = isProminentFont || line.isItalic ||
                (depth >= 2 && titlePart.length <= 75 && !titlePart.contains(';'))
            if (styleOk && titlePart.length <= 85 && !titlePart.contains('=') && !titlePart.contains('[')) {
                return (depth + 1).coerceIn(2, 6)
            }
        }

        // Signal 3b: Roman numeral heading (I. INTRODUCTION -> ##)
        val romanMatch = romanHeadingRegex.matchEntire(text)
        if (romanMatch != null && (isProminentFont || line.isItalic)) {
            return 2
        }

        // Signal 3c: Known section word (Abstract, References, Conclusion, Appendix)
        val lower = text.lowercase()
        if (lower in knownSectionWords && (isProminentFont || line.isItalic || lower == "abstract" || isCentered(line.rect, page.width))) {
            return 2
        }

        // Signal 3d: Unnumbered clearly larger bold heading
        if (line.isBold && line.fontSize >= bodyFontSize * 1.16f && text.length <= 75) {
            return if (line.fontSize >= bodyFontSize * 1.35f) 2 else 3
        }

        return null
    }

    private fun normalizeHeadingKey(s: String): String =
        s.replace(Regex("""^\d+(?:\.\d+)*\.?\s*"""), "")
            .replace(Regex("""[^a-zA-Z0-9]+"""), " ")
            .trim()
            .lowercase()

    private fun isCentered(rect: PdfRect, pageWidth: Float): Boolean =
        abs(rect.cx - pageWidth / 2f) <= pageWidth * 0.08f

    // -------------------------------------------------------------------------
    // XY-Cut++ Multi-Column Reading Order
    // -------------------------------------------------------------------------

    private fun orderBlocksXyCutPlusPlus(blocks: List<PageBlock>, pageWidth: Float): List<PageBlock> {
        if (blocks.size <= 1) return blocks

        // Mask full-width / cross-column elements (titles, spanning figures/tables, full-width lines)
        val masked = blocks.filter { it.fullWidth }.sortedByDescending { it.rect.y1 }
        val narrow = blocks.filterNot { it.fullWidth }

        if (narrow.isEmpty()) return masked

        // Detect two-column gutter among narrow blocks
        val gutterX = findColumnGutter(narrow, pageWidth)
        val orderedNarrow = if (gutterX != null) {
            // Split narrow blocks into horizontal bands separated by full-width masked elements
            // so a 2-column section above a full-width figure is read left->right before the figure,
            // and the 2-column section below it is read left->right after the figure!
            return interleaveWithBands(masked, narrow, gutterX)
        } else {
            narrow.sortedWith(compareByDescending<PageBlock> { it.rect.cy }.thenBy { it.rect.x0 })
        }

        return (masked + orderedNarrow).sortedByDescending { it.rect.cy }
    }

    private fun interleaveWithBands(
        masked: List<PageBlock>,
        narrow: List<PageBlock>,
        gutterX: Float,
    ): List<PageBlock> {
        // Horizontal cut boundaries defined by full-width masked blocks (sorted top-to-bottom)
        val result = mutableListOf<PageBlock>()
        var bandTop = Float.POSITIVE_INFINITY

        for (m in masked) {
            val bandBottom = m.rect.y1
            val inBand = narrow.filter { it.rect.cy < bandTop && it.rect.cy >= bandBottom }
            result += sortTwoColumnBand(inBand, gutterX)
            result += m
            bandTop = m.rect.y0
        }
        val tail = narrow.filter { it.rect.cy < bandTop }
        result += sortTwoColumnBand(tail, gutterX)
        return result
    }

    private fun sortTwoColumnBand(band: List<PageBlock>, gutterX: Float): List<PageBlock> {
        if (band.isEmpty()) return emptyList()
        val left = band.filter { it.rect.cx < gutterX }.sortedByDescending { it.rect.cy }
        val right = band.filter { it.rect.cx >= gutterX }.sortedByDescending { it.rect.cy }
        return left + right
    }

    private fun findColumnGutter(narrow: List<PageBlock>, pageWidth: Float): Float? {
        if (narrow.size < 6) return null
        val midMin = pageWidth * 0.42f
        val midMax = pageWidth * 0.58f
        val leftCount = narrow.count { it.rect.x1 <= midMax }
        val rightCount = narrow.count { it.rect.x0 >= midMin }
        if (leftCount < 3 || rightCount < 3) return null

        // Scan x across [42%, 58%] for a gap with zero (or minimal) block crossings
        var bestX: Float? = null
        var minCrossings = Int.MAX_VALUE
        var x = midMin
        while (x <= midMax) {
            val crossings = narrow.count { it.rect.x0 < x && it.rect.x1 > x }
            if (crossings < minCrossings) {
                minCrossings = crossings
                bestX = x
            }
            x += 2f
        }
        return if (bestX != null && minCrossings <= max(1, narrow.size / 20)) bestX else null
    }

    // -------------------------------------------------------------------------
    // Markdown Rendering with Paragraph Merging & De-hyphenation
    // -------------------------------------------------------------------------

    private fun renderPageBlocks(blocks: List<PageBlock>, bodyFontSize: Float): String {
        val parts = mutableListOf<String>()
        val paraLines = mutableListOf<PdfLine>()

        fun flushParagraph() {
            if (paraLines.isEmpty()) return
            parts += joinDeHyphenated(paraLines.map { it.text })
            paraLines.clear()
        }

        for (block in blocks) {
            when (block) {
                is PageBlock.HeadingBlock -> {
                    flushParagraph()
                    val hashes = "#".repeat(block.level.coerceIn(1, 6))
                    parts += "$hashes ${block.title}"
                }

                is PageBlock.TableBlock -> {
                    flushParagraph()
                    val sb = StringBuilder()
                    if (block.caption.isNotBlank()) {
                        sb.append("**").append(block.caption).append("**\n\n")
                    }
                    sb.append(block.rendered)
                    parts += sb.toString()
                }

                is PageBlock.FigureBlock -> {
                    flushParagraph()
                    val alt = block.caption.replace("[", "\\[").replace("]", "\\]")
                    parts += "![$alt](${block.imagePath})\n*${block.caption}*"
                }

                is PageBlock.TextLineBlock -> {
                    val prev = paraLines.lastOrNull()
                    if (prev != null && shouldStartNewParagraph(prev, block.line, bodyFontSize)) {
                        flushParagraph()
                    }
                    paraLines += block.line
                }
            }
        }
        flushParagraph()
        return parts.joinToString("\n\n")
    }

    private fun shouldStartNewParagraph(prev: PdfLine, next: PdfLine, bodyFontSize: Float): Boolean {
        val vGap = prev.rect.y0 - next.rect.y1
        // Column jump (next is higher than prev) or big vertical paragraph spacing
        if (vGap < -bodyFontSize * 0.5f || vGap > bodyFontSize * 1.15f) return true
        // Bullet / list item start
        val trimmed = next.text.trim()
        if (trimmed.startsWith("•") || trimmed.startsWith("- ") || trimmed.startsWith("* ")) return true
        if (Regex("""^\[\d+\]\s+""").containsMatchIn(trimmed)) return true
        // Indented new paragraph following a sentence-ending line
        val indent = next.rect.x0 - prev.rect.x0
        if (indent > bodyFontSize * 0.8f && prev.text.trimEnd().endsWith('.')) return true
        return false
    }

    private fun joinDeHyphenated(lines: List<String>): String {
        val sb = StringBuilder()
        for (raw in lines) {
            val line = raw.trim()
            if (line.isEmpty()) continue
            if (sb.isEmpty()) {
                sb.append(line)
            } else if (sb.length >= 2 && sb.last() == '-' && sb[sb.length - 2].isLetter() && line.first().isLowerCase()) {
                sb.deleteCharAt(sb.length - 1)
                sb.append(line)
            } else {
                sb.append(' ').append(line)
            }
        }
        return sb.toString()
    }
}
