package com.bits.paper.pdf2md

import android.content.Context
import android.graphics.Path
import android.graphics.PointF
import android.net.Uri
import com.bits.paper.PdfExtractor
import com.bits.paper.PdfNoTextException
import com.tom_roush.pdfbox.contentstream.PDFGraphicsStreamEngine
import com.tom_roush.pdfbox.cos.COSName
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.PDPage
import com.tom_roush.pdfbox.pdmodel.graphics.image.PDImage
import com.tom_roush.pdfbox.pdmodel.interactive.documentnavigation.outline.PDOutlineItem
import com.tom_roush.pdfbox.text.PDFTextStripper
import com.tom_roush.pdfbox.text.TextPosition
import java.io.IOException
import java.io.Writer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Extracts structured page geometry (characters with font metadata, vector rules,
 * raster images, clustered vector graphics, and PDF outline bookmarks) on Android
 * via PdfBox-Android.
 */
object AndroidPdfGeometryExtractor {

    const val MAX_PAGES = 60

    fun extract(context: Context, uri: Uri, maxPages: Int = MAX_PAGES): PdfDocumentData {
        PdfExtractor.initOnce(context)
        return context.contentResolver.openInputStream(uri)?.use { input ->
            PDDocument.load(input).use { doc ->
                extractDocument(doc, maxPages)
            }
        } ?: throw IOException("Could not open the PDF.")
    }

    private fun extractDocument(document: PDDocument, maxPages: Int): PdfDocumentData {
        val totalPages = document.numberOfPages
        if (totalPages <= 0) throw PdfNoTextException()

        val pagesToRead = min(totalPages, maxPages)
        val outlines = extractOutlines(document, pagesToRead)
        val pageLabels = extractPageLabels(document, pagesToRead)
        val pages = mutableListOf<PdfPageData>()

        for (pageIndex in 0 until pagesToRead) {
            val pdPage = document.getPage(pageIndex)
            val box = pdPage.cropBox ?: pdPage.mediaBox
            val width = box.width
            val height = box.height

            val chars = extractPageChars(document, pageIndex + 1, height)
            val graphics = PageGraphicsCollector(pdPage, width, height).collect()

            pages += PdfPageData(
                pageIndex = pageIndex,
                pageNumber = pageIndex + 1,
                width = width,
                height = height,
                chars = chars,
                rules = graphics.rules,
                graphics = graphics.graphics,
                pageLabel = pageLabels.getOrNull(pageIndex),
            )
        }

        val title = document.documentInformation?.title?.takeIf { it.isNotBlank() }
        return PdfDocumentData(pages = pages, outlines = outlines, title = title)
    }

    private fun extractPageChars(document: PDDocument, oneBasedPage: Int, pageHeight: Float): List<PdfChar> {
        val chars = mutableListOf<PdfChar>()
        val stripper = object : PDFTextStripper() {
            override fun processTextPosition(text: TextPosition) {
                // Skip vertical margin watermarks (e.g., rotated arXiv stamps)
                if (abs(text.dir) > 1f) return
                val unicode = text.unicode ?: return
                if (unicode.isEmpty()) return
                val x0 = text.xDirAdj
                val w = max(text.widthDirAdj, 0.5f)
                val fontSize = max(text.fontSizeInPt, text.heightDir)
                val h = max(text.heightDir, fontSize * 0.7f)
                // TextPosition.yDirAdj is measured downward from page top to baseline.
                val y0 = (pageHeight - text.yDirAdj).coerceIn(0f, pageHeight)
                val y1 = (y0 + h).coerceIn(y0, pageHeight)
                val fontName = text.font?.name.orEmpty()
                val upper = fontName.uppercase()
                val isBold = upper.contains("BOLD") || upper.contains("CMBX") || upper.contains("BX") ||
                    upper.contains("MEDI") || upper.contains("DEMI") || upper.contains("HEAVY") ||
                    upper.contains("BLACK")
                val isItalic = upper.contains("ITALIC") || upper.contains("OBLIQUE") ||
                    upper.contains("CMTI") || upper.contains("SLANT")

                chars += PdfChar(
                    text = unicode,
                    rect = PdfRect(x0, y0, x0 + w, y1),
                    fontSize = fontSize,
                    fontName = fontName,
                    isBold = isBold,
                    isItalic = isItalic,
                )
            }
        }
        stripper.startPage = oneBasedPage
        stripper.endPage = oneBasedPage
        stripper.writeText(document, NullWriter)
        return chars
    }

    private fun extractOutlines(document: PDDocument, pagesToRead: Int): List<OutlineNode> {
        val root = document.documentCatalog?.documentOutline ?: return emptyList()
        val result = mutableListOf<OutlineNode>()
        fun walk(item: PDOutlineItem?, level: Int) {
            var cursor = item
            while (cursor != null) {
                val title = cursor.title?.trim().orEmpty()
                if (title.isNotEmpty()) {
                    val destPage = try {
                        cursor.findDestinationPage(document)
                    } catch (_: Exception) {
                        null
                    }
                    val pageIdx = if (destPage != null) document.pages.indexOf(destPage) else -1
                    if (pageIdx in 0 until pagesToRead) {
                        result += OutlineNode(title = title, level = level, pageIndex = pageIdx)
                    }
                }
                walk(cursor.firstChild, level + 1)
                cursor = cursor.nextSibling
            }
        }
        walk(root.firstChild, 1)
        return result
    }

    private fun extractPageLabels(document: PDDocument, pagesToRead: Int): List<String?> {
        return try {
            val labels = document.documentCatalog?.pageLabels?.labelsByPageIndices
            if (labels != null) {
                (0 until pagesToRead).map { idx -> labels.getOrNull(idx) }
            } else {
                emptyList()
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private data class CollectedGraphics(
        val rules: List<VectorRule>,
        val graphics: List<GraphicBox>,
    )

    private class PageGraphicsCollector(
        page: PDPage,
        private val pageWidth: Float,
        private val pageHeight: Float,
    ) : PDFGraphicsStreamEngine(page) {

        private val rules = mutableListOf<VectorRule>()
        private val rasterImages = mutableListOf<GraphicBox>()
        private val vectorPaths = mutableListOf<PdfRect>()

        private var curMinX = Float.POSITIVE_INFINITY
        private var curMinY = Float.POSITIVE_INFINITY
        private var curMaxX = Float.NEGATIVE_INFINITY
        private var curMaxY = Float.NEGATIVE_INFINITY
        private var curPoint: PointF? = null
        private var hasPathPoints = false

        fun collect(): CollectedGraphics {
            try {
                processPage(page)
            } catch (_: Exception) {
                // Keep whatever graphics were extracted before any malformed operator.
            }
            val clusters = clusterVectorPaths(vectorPaths)
            return CollectedGraphics(rules = rules, graphics = rasterImages + clusters)
        }

        private fun recordPoint(x: Float, y: Float) {
            // PdfBox-Android's PDFGraphicsStreamEngine operators (MoveTo, LineTo, CurveTo,
            // AppendRectangleToPath) already transform coordinates by the CTM before invoking callbacks.
            curMinX = min(curMinX, x)
            curMinY = min(curMinY, y)
            curMaxX = max(curMaxX, x)
            curMaxY = max(curMaxY, y)
            curPoint = PointF(x, y)
            hasPathPoints = true
        }

        private fun flushPath() {
            if (!hasPathPoints) return
            val rect = PdfRect(
                x0 = curMinX.coerceIn(0f, pageWidth),
                y0 = curMinY.coerceIn(0f, pageHeight),
                x1 = curMaxX.coerceIn(0f, pageWidth),
                y1 = curMaxY.coerceIn(0f, pageHeight),
            )
            resetPath()

            val w = rect.width
            val h = rect.height
            // Ignore full-page background boxes
            if (w >= pageWidth * 0.94f && h >= pageHeight * 0.94f) return

            if (h <= 4.5f && w >= 18f) {
                rules += VectorRule(rect, isHorizontal = true, isVertical = false)
            } else if (w <= 4.5f && h >= 18f) {
                rules += VectorRule(rect, isHorizontal = false, isVertical = true)
            } else if (w >= 4f && h >= 4f) {
                vectorPaths += rect
            }
        }

        private fun resetPath() {
            curMinX = Float.POSITIVE_INFINITY
            curMinY = Float.POSITIVE_INFINITY
            curMaxX = Float.NEGATIVE_INFINITY
            curMaxY = Float.NEGATIVE_INFINITY
            curPoint = null
            hasPathPoints = false
        }

        override fun appendRectangle(p0: PointF, p1: PointF, p2: PointF, p3: PointF) {
            recordPoint(p0.x, p0.y)
            recordPoint(p1.x, p1.y)
            recordPoint(p2.x, p2.y)
            recordPoint(p3.x, p3.y)
        }

        override fun drawImage(pdImage: PDImage) {
            val ctm = graphicsState.currentTransformationMatrix
            val p00 = ctm.transformPoint(0f, 0f)
            val p10 = ctm.transformPoint(1f, 0f)
            val p01 = ctm.transformPoint(0f, 1f)
            val p11 = ctm.transformPoint(1f, 1f)
            val xs = listOf(p00.x, p10.x, p01.x, p11.x)
            val ys = listOf(p00.y, p10.y, p01.y, p11.y)
            val rect = PdfRect(
                x0 = xs.min().coerceIn(0f, pageWidth),
                y0 = ys.min().coerceIn(0f, pageHeight),
                x1 = xs.max().coerceIn(0f, pageWidth),
                y1 = ys.max().coerceIn(0f, pageHeight),
            )
            if (rect.width >= 20f && rect.height >= 20f) {
                rasterImages += GraphicBox(rect, GraphicKind.RASTER_IMAGE)
            }
        }

        override fun moveTo(x: Float, y: Float) = recordPoint(x, y)
        override fun lineTo(x: Float, y: Float) = recordPoint(x, y)
        override fun curveTo(x1: Float, y1: Float, x2: Float, y2: Float, x3: Float, y3: Float) {
            recordPoint(x1, y1)
            recordPoint(x2, y2)
            recordPoint(x3, y3)
        }

        override fun getCurrentPoint(): PointF? = curPoint
        override fun closePath() = Unit
        override fun endPath() = resetPath()
        override fun strokePath() = flushPath()
        override fun fillPath(windingRule: Path.FillType) = flushPath()
        override fun fillAndStrokePath(windingRule: Path.FillType) = flushPath()
        override fun clip(windingRule: Path.FillType) = Unit
        override fun shadingFill(shadingName: COSName) = Unit

        private fun clusterVectorPaths(paths: List<PdfRect>): List<GraphicBox> {
            if (paths.isEmpty()) return emptyList()
            val clusters = mutableListOf<PdfRect>()
            for (p in paths) {
                var box = p
                var merged = true
                while (merged) {
                    merged = false
                    val it = clusters.iterator()
                    while (it.hasNext()) {
                        val existing = it.next()
                        if (existing.expand(16f).intersects(box)) {
                            box = existing.union(box)
                            it.remove()
                            merged = true
                        }
                    }
                }
                clusters += box
            }
            return clusters
                .filter { it.width >= 45f && it.height >= 35f && abs(it.area) >= 1600f }
                .map { GraphicBox(it, GraphicKind.VECTOR_CLUSTER) }
        }
    }

    private object NullWriter : Writer() {
        override fun write(cbuf: CharArray, off: Int, len: Int) = Unit
        override fun flush() = Unit
        override fun close() = Unit
    }
}
