package com.bits.paper.pdf2md

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Detection output from TATR v1.1-all in normalized [0, 1] crop coordinates,
 * top-left image origin (x0 < x1 left-to-right, y0 < y1 top-to-bottom).
 */
data class TatrDetection(
    val classId: Int,
    val score: Float,
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float,
)

data class TableCell(
    val row: Int,
    val col: Int,
    val rowSpan: Int,
    val colSpan: Int,
    val isHeader: Boolean,
    val text: String,
)

data class TableGrid(
    val rowCount: Int,
    val colCount: Int,
    val cells: List<TableCell>,
) {
    val hasSpans: Boolean
        get() = cells.any { it.rowSpan > 1 || it.colSpan > 1 }
}

/**
 * Optional on-device table structure predictor (e.g., TATR v1.1 INT8 on ONNX Runtime).
 * Returns detections in normalized [0, 1] top-left crop coordinates, or empty list to fall back.
 */
fun interface TableStructurePredictor {
    fun predict(pageIndex: Int, cropRect: PdfRect, pageWidth: Float, pageHeight: Float): List<TatrDetection>
}

object TatrClasses {
    const val TABLE = 0
    const val COLUMN = 1
    const val ROW = 2
    const val COLUMN_HEADER = 3
    const val PROJECTED_ROW_HEADER = 4
    const val SPANNING_CELL = 5
    const val NO_OBJECT = 6
}

object TatrPostProcessor {

    /**
     * Decodes raw DETR outputs (`logits` [Q][7] and `predBoxes` [Q][4] in [cx, cy, w, h])
     * from a padded crop image back into normalized [0, 1] unpadded crop coordinates.
     */
    fun decodeDetections(
        logits: Array<FloatArray>,
        predBoxes: Array<FloatArray>,
        origWidth: Int,
        origHeight: Int,
        padPx: Int,
        threshold: Float = 0.5f,
    ): List<TatrDetection> {
        val paddedW = (origWidth + 2 * padPx).toFloat()
        val paddedH = (origHeight + 2 * padPx).toFloat()
        val out = mutableListOf<TatrDetection>()

        for (q in logits.indices) {
            val row = logits[q]
            if (row.size < 7) continue
            val probs = softmax(row)
            var bestCls = 0
            var bestProb = probs[0]
            for (c in 1 until probs.size) {
                if (probs[c] > bestProb) {
                    bestProb = probs[c]
                    bestCls = c
                }
            }
            if (bestCls == TatrClasses.NO_OBJECT || bestProb < threshold) continue

            val box = predBoxes[q]
            val cx = box[0]
            val cy = box[1]
            val w = box[2]
            val h = box[3]

            val px0 = (cx - w / 2f) * paddedW
            val py0 = (cy - h / 2f) * paddedH
            val px1 = (cx + w / 2f) * paddedW
            val py1 = (cy + h / 2f) * paddedH

            val x0 = ((px0 - padPx) / origWidth.toFloat()).coerceIn(0f, 1f)
            val y0 = ((py0 - padPx) / origHeight.toFloat()).coerceIn(0f, 1f)
            val x1 = ((px1 - padPx) / origWidth.toFloat()).coerceIn(0f, 1f)
            val y1 = ((py1 - padPx) / origHeight.toFloat()).coerceIn(0f, 1f)

            if (x1 > x0 && y1 > y0) {
                out += TatrDetection(bestCls, bestProb, x0, y0, x1, y1)
            }
        }
        return out
    }

    /**
     * Snaps verbatim PDF words inside [cropRect] into TATR row/column/spanning-cell detections.
     * Guarantees zero hallucinated digits because every character comes from [words].
     */
    fun snapWordsToGrid(
        detections: List<TatrDetection>,
        words: List<PdfWord>,
        cropRect: PdfRect,
    ): TableGrid? {
        val rows = nms1D(detections.filter { it.classId == TatrClasses.ROW }, byY = true)
        val cols = nms1D(detections.filter { it.classId == TatrClasses.COLUMN }, byY = false)
        if (rows.isEmpty() || cols.isEmpty()) return null

        val headers = detections.filter { it.classId == TatrClasses.COLUMN_HEADER }
        val spans = detections.filter {
            it.classId == TatrClasses.SPANNING_CELL || it.classId == TatrClasses.PROJECTED_ROW_HEADER
        }.sortedByDescending { it.score }

        val nRows = rows.size
        val nCols = cols.size

        // Identify header rows
        val headerRows = mutableSetOf<Int>()
        rows.forEachIndexed { rIdx, r ->
            val rh = max(1e-6f, r.y1 - r.y0)
            if (headers.any { h -> max(0f, min(r.y1, h.y1) - max(r.y0, h.y0)) / rh >= 0.5f }) {
                headerRows += rIdx
            }
        }
        if (headerRows.isEmpty()) headerRows += 0

        // Map spanning cells onto non-overlapping (r0..r1, c0..c1) rectangles
        val anchorOf = mutableMapOf<Pair<Int, Int>, Pair<Int, Int>>()
        val spanShape = mutableMapOf<Pair<Int, Int>, Pair<Int, Int>>() // (r0,c0) -> (rowSpan, colSpan)

        for (sp in spans) {
            val coveredR = rows.indices.filter { ri ->
                val r = rows[ri]
                max(0f, min(sp.y1, r.y1) - max(sp.y0, r.y0)) / max(1e-6f, r.y1 - r.y0) >= 0.5f
            }
            val coveredC = cols.indices.filter { ci ->
                val c = cols[ci]
                max(0f, min(sp.x1, c.x1) - max(sp.x0, c.x0)) / max(1e-6f, c.x1 - c.x0) >= 0.5f
            }
            if (coveredR.isEmpty() || coveredC.isEmpty()) continue
            val r0 = coveredR.min()
            val r1 = coveredR.max()
            val c0 = coveredC.min()
            val c1 = coveredC.max()
            if (r0 == r1 && c0 == c1) continue

            val covered = buildList {
                for (r in r0..r1) for (c in c0..c1) add(r to c)
            }
            if (covered.any { it in anchorOf }) continue
            val anchor = r0 to c0
            covered.forEach { anchorOf[it] = anchor }
            spanShape[anchor] = (r1 - r0 + 1) to (c1 - c0 + 1)
        }

        // Build normalized [0, 1] top-left box for each logical cell anchor
        data class NormBox(val x0: Float, val y0: Float, val x1: Float, val y1: Float)
        val cellBoxes = linkedMapOf<Pair<Int, Int>, NormBox>()
        for (r in 0 until nRows) {
            for (c in 0 until nCols) {
                val anchor = anchorOf[r to c] ?: (r to c)
                if (anchor in cellBoxes) continue
                val (rs, cs) = spanShape[anchor] ?: (1 to 1)
                val (ar, ac) = anchor
                cellBoxes[anchor] = NormBox(
                    x0 = cols[ac].x0,
                    y0 = rows[ar].y0,
                    x1 = cols[ac + cs - 1].x1,
                    y1 = rows[ar + rs - 1].y1,
                )
            }
        }

        // Convert PDF words (bottom-left origin) to normalized top-left [0, 1] crop coordinates
        data class NormWord(val text: String, val x0: Float, val y0: Float, val x1: Float, val y1: Float)
        val bw = max(1e-6f, cropRect.width)
        val bh = max(1e-6f, cropRect.height)
        val normWords = words.map { w ->
            NormWord(
                text = w.text,
                x0 = (w.rect.x0 - cropRect.x0) / bw,
                y0 = (cropRect.y1 - w.rect.y1) / bh,
                x1 = (w.rect.x1 - cropRect.x0) / bw,
                y1 = (cropRect.y1 - w.rect.y0) / bh,
            )
        }

        val cellWords = cellBoxes.keys.associateWith { mutableListOf<NormWord>() }

        for (w in normWords) {
            val wArea = max(1e-9f, (w.x1 - w.x0) * (w.y1 - w.y0))
            val wcx = (w.x0 + w.x1) / 2f
            val wcy = (w.y0 + w.y1) / 2f

            var bestAnchor: Pair<Int, Int>? = null
            var bestOverlap = 0f
            for ((anchor, box) in cellBoxes) {
                val ix = max(0f, min(w.x1, box.x1) - max(w.x0, box.x0))
                val iy = max(0f, min(w.y1, box.y1) - max(w.y0, box.y0))
                val overlap = (ix * iy) / wArea
                if (overlap > bestOverlap) {
                    bestOverlap = overlap
                    bestAnchor = anchor
                }
            }
            if (bestAnchor == null || bestOverlap < 0.05f) {
                var bestDist = Float.POSITIVE_INFINITY
                for ((anchor, box) in cellBoxes) {
                    val dx = max(max(box.x0 - wcx, 0f), wcx - box.x1)
                    val dy = max(max(box.y0 - wcy, 0f), wcy - box.y1)
                    val dist = dx * dx + dy * dy
                    if (dist < bestDist) {
                        bestDist = dist
                        bestAnchor = anchor
                    }
                }
            }
            if (bestAnchor != null) {
                cellWords[bestAnchor]?.add(w)
            }
        }

        val cells = mutableListOf<TableCell>()
        for (r in 0 until nRows) {
            for (c in 0 until nCols) {
                val anchor = anchorOf[r to c] ?: (r to c)
                if (anchor != (r to c)) continue
                val (rs, cs) = spanShape[anchor] ?: (1 to 1)
                val items = cellWords[anchor].orEmpty()
                val joined = joinCellWords(items.map { Triple(it.text, (it.y0 + it.y1) / 2f, it.x0) to (it.y1 - it.y0) })
                cells += TableCell(
                    row = r,
                    col = c,
                    rowSpan = rs,
                    colSpan = cs,
                    isHeader = r in headerRows,
                    text = joined,
                )
            }
        }
        return TableGrid(rowCount = nRows, colCount = nCols, cells = cells)
    }

    private fun joinCellWords(items: List<Pair<Triple<String, Float, Float>, Float>>): String {
        if (items.isEmpty()) return ""
        val heights = items.map { max(1e-4f, it.second) }.sorted()
        val tol = 0.6f * heights[heights.size / 2]

        val lines = mutableListOf<MutableList<Triple<String, Float, Float>>>()
        for ((w, _) in items.sortedWith(compareBy<Pair<Triple<String, Float, Float>, Float>> { it.first.second }.thenBy { it.first.third })) {
            var placed = false
            for (line in lines) {
                val meanY = line.map { it.second }.average().toFloat()
                if (abs(w.second - meanY) <= tol) {
                    line += w
                    placed = true
                    break
                }
            }
            if (!placed) lines += mutableListOf(w)
        }
        lines.sortBy { ln -> ln.map { it.second }.average() }
        return lines.joinToString(" ") { ln ->
            ln.sortedBy { it.third }.joinToString(" ") { it.first }
        }.trim()
    }

    internal fun nms1D(boxes: List<TatrDetection>, byY: Boolean, iouThreshold: Float = 0.45f): List<TatrDetection> {
        val ordered = boxes.sortedByDescending { it.score }
        val kept = mutableListOf<TatrDetection>()
        for (cand in ordered) {
            val c0 = if (byY) cand.y0 else cand.x0
            val c1 = if (byY) cand.y1 else cand.x1
            val dup = kept.any { k ->
                val k0 = if (byY) k.y0 else k.x0
                val k1 = if (byY) k.y1 else k.x1
                val inter = max(0f, min(c1, k1) - max(c0, k0))
                val minLen = max(1e-6f, min(c1 - c0, k1 - k0))
                val union = max(1e-6f, (c1 - c0) + (k1 - k0) - inter)
                inter / union > iouThreshold || inter / minLen > 0.7f
            }
            if (!dup) kept += cand
        }
        kept.sortBy { if (byY) (it.y0 + it.y1) / 2f else (it.x0 + it.x1) / 2f }
        return kept
    }

    private fun softmax(logits: FloatArray): FloatArray {
        val maxVal = logits.maxOrNull() ?: 0f
        val exps = FloatArray(logits.size)
        var sum = 0f
        for (i in logits.indices) {
            val e = exp((logits[i] - maxVal).toDouble()).toFloat()
            exps[i] = e
            sum += e
        }
        if (sum > 0f) {
            for (i in exps.indices) exps[i] /= sum
        }
        return exps
    }
}

/**
 * Deterministic fallback table builder used when ONNX structure model is absent or returns empty.
 * Clusters rows by vertical center and merges overlapping word x-intervals into columns.
 */
object GeometricTableBuilder {

    fun build(words: List<PdfWord>): TableGrid {
        if (words.isEmpty()) return TableGrid(0, 0, emptyList())
        val heights = words.map { max(1f, it.rect.height) }.sorted()
        val rowTol = 0.55f * heights[heights.size / 2]

        // Group rows top-to-bottom (descending cy)
        val rows = mutableListOf<MutableList<PdfWord>>()
        for (w in words.sortedByDescending { it.rect.cy }) {
            val target = rows.lastOrNull()?.takeIf { grp ->
                abs(w.rect.cy - grp.map { it.rect.cy }.average().toFloat()) <= rowTol
            }
            if (target != null) target += w else rows += mutableListOf(w)
        }

        // Merge overlapping x-intervals into column bands
        val colBands = mutableListOf<Pair<Float, Float>>()
        for (w in words.sortedBy { it.rect.x0 }) {
            if (colBands.isEmpty() || w.rect.x0 > colBands.last().second + 1.5f) {
                colBands += w.rect.x0 to w.rect.x1
            } else {
                val (a, b) = colBands.removeAt(colBands.lastIndex)
                colBands += a to max(b, w.rect.x1)
            }
        }
        if (colBands.isEmpty()) return TableGrid(0, 0, emptyList())

        val cells = mutableListOf<TableCell>()
        rows.forEachIndexed { rIdx, rowWords ->
            val buckets = Array(colBands.size) { mutableListOf<PdfWord>() }
            for (w in rowWords.sortedBy { it.rect.x0 }) {
                val cIdx = colBands.indexOfFirst { (x0, x1) -> w.rect.cx in x0..x1 }
                    .takeIf { it >= 0 }
                    ?: colBands.indices.minByOrNull { i ->
                        val (x0, x1) = colBands[i]
                        abs(w.rect.cx - (x0 + x1) / 2f)
                    } ?: 0
                buckets[cIdx] += w
            }
            buckets.forEachIndexed { cIdx, list ->
                cells += TableCell(
                    row = rIdx,
                    col = cIdx,
                    rowSpan = 1,
                    colSpan = 1,
                    isHeader = rIdx == 0,
                    text = list.sortedBy { it.rect.x0 }.joinToString(" ") { it.text }.trim(),
                )
            }
        }
        return TableGrid(rowCount = rows.size, colCount = colBands.size, cells = cells)
    }
}

object TableRenderer {

    /**
     * Emits standard GFM Markdown when every cell is 1x1, or clean inline HTML <table>
     * (valid inside Markdown) whenever merged headers / rowspan / colspan are present.
     */
    fun render(grid: TableGrid, forceHtml: Boolean = false): String {
        if (grid.rowCount == 0 || grid.colCount == 0 || grid.cells.isEmpty()) return ""
        return if (forceHtml || grid.hasSpans) renderHtml(grid) else renderGfm(grid)
    }

    fun renderGfm(grid: TableGrid): String {
        val matrix = Array(grid.rowCount) { Array(grid.colCount) { "" } }
        for (cell in grid.cells) {
            if (cell.row in 0 until grid.rowCount && cell.col in 0 until grid.colCount) {
                matrix[cell.row][cell.col] = escapeGfm(cell.text)
            }
        }
        val sb = StringBuilder()
        sb.append("| ").append(matrix[0].joinToString(" | ")).append(" |\n")
        sb.append("| ").append(Array(grid.colCount) { "---" }.joinToString(" | ")).append(" |")
        for (r in 1 until grid.rowCount) {
            sb.append("\n| ").append(matrix[r].joinToString(" | ")).append(" |")
        }
        return sb.toString()
    }

    fun renderHtml(grid: TableGrid): String {
        val byRow = grid.cells.groupBy { it.row }
        val sb = StringBuilder("<table>\n")
        for (r in 0 until grid.rowCount) {
            val rowCells = byRow[r].orEmpty().sortedBy { it.col }
            if (rowCells.isEmpty()) continue
            sb.append("  <tr>\n")
            for (cell in rowCells) {
                val tag = if (cell.isHeader) "th" else "td"
                sb.append("    <").append(tag)
                if (cell.colSpan > 1) sb.append(" colspan=\"").append(cell.colSpan).append('"')
                if (cell.rowSpan > 1) sb.append(" rowspan=\"").append(cell.rowSpan).append('"')
                sb.append('>').append(escapeHtml(cell.text)).append("</").append(tag).append(">\n")
            }
            sb.append("  </tr>\n")
        }
        sb.append("</table>")
        return sb.toString()
    }

    private fun escapeGfm(text: String): String =
        text.replace("|", "\\|").replace("\n", " ").replace(Regex("\\s+"), " ").trim()

    private fun escapeHtml(text: String): String =
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")
}
