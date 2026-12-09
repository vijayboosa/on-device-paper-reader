package com.bits.paper.pdf2md

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.File
import java.io.Writer
import java.nio.FloatBuffer
import java.util.zip.InflaterInputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import org.apache.pdfbox.contentstream.PDFStreamEngine
import org.apache.pdfbox.contentstream.operator.Operator
import org.apache.pdfbox.cos.COSBase
import org.apache.pdfbox.cos.COSName
import org.apache.pdfbox.cos.COSNumber
import org.apache.pdfbox.pdmodel.PDDocument
import org.apache.pdfbox.pdmodel.PDPage
import org.apache.pdfbox.pdmodel.graphics.image.PDImageXObject
import org.apache.pdfbox.pdmodel.interactive.documentnavigation.outline.PDOutlineItem
import org.apache.pdfbox.text.PDFTextStripper
import org.apache.pdfbox.text.TextPosition
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class PdfToMarkdownConverterTest {

    @Test
    fun twoColumnXyCutPreservesReadingOrderAndMaskedFigurePosition() {
        val chars = mutableListOf<PdfChar>()
        fun addText(text: String, x: Float, y: Float, size: Float = 10f, bold: Boolean = false) {
            var cx = x
            for (ch in text) {
                val w = size * 0.55f
                chars += PdfChar(
                    text = ch.toString(),
                    rect = PdfRect(cx, y, cx + w, y + size),
                    fontSize = size,
                    isBold = bold,
                )
                cx += w
            }
        }

        addText("Paper Title Here", 200f, 740f, size = 16f, bold = true)
        addText("1 Introduction", 50f, 690f, size = 12f, bold = true)
        addText("Left upper paragraph one.", 50f, 665f)
        addText("Left upper line two.", 50f, 650f)
        addText("Left upper line three.", 50f, 635f)
        addText("Right upper paragraph one.", 330f, 690f)
        addText("Right upper line two.", 330f, 675f)
        addText("Right upper line three.", 330f, 660f)

        val figGraphic = GraphicBox(PdfRect(60f, 430f, 540f, 560f), GraphicKind.VECTOR_CLUSTER)
        addText("Figure 1: Architecture overview of the model.", 120f, 410f, size = 9.5f)

        addText("Left lower text after fig.", 50f, 360f)
        addText("Right lower text at end.", 330f, 360f)

        val page = PdfPageData(
            pageIndex = 0,
            pageNumber = 1,
            width = 600f,
            height = 800f,
            chars = chars,
            graphics = listOf(figGraphic),
        )
        val result = PdfToMarkdownConverter().convert(PdfDocumentData(listOf(page)))
        val md = result.markdown

        assertTrue(md.contains("<!-- page: 1 -->"))
        assertTrue(md.contains("# Paper Title Here"))
        assertTrue(md.contains("## 1 Introduction"))
        assertTrue(md.contains("![Figure 1: Architecture overview of the model.](assets/p1_fig1.png)"))

        val idxIntro = md.indexOf("## 1 Introduction")
        val idxLeftUpper = md.indexOf("Left upper paragraph one.")
        val idxRightUpper = md.indexOf("Right upper paragraph one.")
        val idxFig = md.indexOf("![Figure 1:")
        val idxLeftLower = md.indexOf("Left lower text after fig.")
        val idxRightLower = md.indexOf("Right lower text at end.")

        assertTrue(
            "Expected Intro < LeftUpper < RightUpper < Figure < LeftLower < RightLower in:\n$md",
            idxIntro < idxLeftUpper &&
                idxLeftUpper < idxRightUpper &&
                idxRightUpper < idxFig &&
                idxFig < idxLeftLower &&
                idxLeftLower < idxRightLower
        )
    }

    @Test
    fun tatrPostProcessorSnapsWordsAndRendersSpansAsHtmlTable() {
        val cropRect = PdfRect(100f, 500f, 400f, 600f)
        val words = listOf(
            PdfWord("Model", PdfRect(110f, 555f, 160f, 575f), 10f),
            PdfWord("BLEU", PdfRect(230f, 580f, 270f, 595f), 10f),
            PdfWord("EN-DE", PdfRect(205f, 552f, 245f, 567f), 10f),
            PdfWord("EN-FR", PdfRect(305f, 552f, 345f, 567f), 10f),
            PdfWord("Transformer", PdfRect(110f, 515f, 175f, 530f), 10f),
            PdfWord("28.4", PdfRect(210f, 515f, 240f, 530f), 10f),
            PdfWord("41.8", PdfRect(310f, 515f, 340f, 530f), 10f),
        )
        val dets = listOf(
            TatrDetection(TatrClasses.ROW, 0.99f, 0.0f, 0.0f, 1.0f, 0.25f),
            TatrDetection(TatrClasses.ROW, 0.99f, 0.0f, 0.26f, 1.0f, 0.55f),
            TatrDetection(TatrClasses.ROW, 0.99f, 0.0f, 0.60f, 1.0f, 0.95f),
            TatrDetection(TatrClasses.COLUMN, 0.99f, 0.0f, 0.0f, 0.32f, 1.0f),
            TatrDetection(TatrClasses.COLUMN, 0.99f, 0.33f, 0.0f, 0.66f, 1.0f),
            TatrDetection(TatrClasses.COLUMN, 0.99f, 0.67f, 0.0f, 1.0f, 1.0f),
            TatrDetection(TatrClasses.COLUMN_HEADER, 0.98f, 0.0f, 0.0f, 1.0f, 0.55f),
            TatrDetection(TatrClasses.SPANNING_CELL, 0.95f, 0.33f, 0.0f, 1.0f, 0.25f),
            TatrDetection(TatrClasses.SPANNING_CELL, 0.95f, 0.0f, 0.0f, 0.32f, 0.55f),
        )

        val grid = TatrPostProcessor.snapWordsToGrid(dets, words, cropRect)!!
        assertEquals(3, grid.rowCount)
        assertEquals(3, grid.colCount)
        assertTrue(grid.hasSpans)

        val rendered = TableRenderer.render(grid)
        assertTrue(rendered.contains("<th rowspan=\"2\">Model</th>"))
        assertTrue(rendered.contains("<th colspan=\"2\">BLEU</th>"))
        assertTrue(rendered.contains("<td>28.4</td>"))
        assertTrue(rendered.contains("<td>41.8</td>"))
    }

    @Test
    fun stripsRunningHeadersAndPreservesPageNumbers() {
        fun makePage(n: Int): PdfPageData {
            val chars = mutableListOf<PdfChar>()
            fun add(text: String, x: Float, y: Float, size: Float = 10f) {
                var cx = x
                for (ch in text) {
                    chars += PdfChar(ch.toString(), PdfRect(cx, y, cx + 5f, y + size), size)
                    cx += 5f
                }
            }
            add("Proceedings of NIPS 2017", 180f, 760f, 9f)
            add("Body paragraph on page $n.", 72f, 500f, 10f)
            add("$n", 295f, 35f, 9f)
            return PdfPageData(n - 1, n, 600f, 800f, chars)
        }

        val doc = PdfDocumentData((1..4).map(::makePage))
        val result = PdfToMarkdownConverter().convert(doc)

        for (p in 1..4) {
            assertTrue(result.markdown.contains("<!-- page: $p -->"))
            assertTrue(result.markdown.contains("Body paragraph on page $p."))
        }
        assertFalse(result.markdown.contains("Proceedings of NIPS 2017"))
    }

    @Test
    fun deduplicatesOverlappingPublisherGlyphsNormalizesLigaturesAndPromotesItalicSubsections() {
        val chars = mutableListOf<PdfChar>()
        fun addText(
            text: String,
            x: Float,
            y: Float,
            size: Float = 10f,
            bold: Boolean = false,
            italic: Boolean = false,
            dxOffset: Float = 0f,
            dyOffset: Float = 0f,
        ) {
            var cx = x + dxOffset
            for (ch in text) {
                val w = size * 0.55f
                chars += PdfChar(
                    text = ch.toString(),
                    rect = PdfRect(cx, y + dyOffset, cx + w, y + dyOffset + size),
                    fontSize = size,
                    isBold = bold,
                    isItalic = italic,
                )
                cx += w
            }
        }

        // Duplicate H1 title drawn twice (Elsevier Page 1 overlay style)
        addText("Design and implementation of self-driving car", 72f, 730f, size = 15f, bold = true)
        addText("Design and implementation of self-driving car", 72f, 730f, size = 15f, bold = true, dxOffset = 0.4f, dyOffset = 0.2f)
        // Author list with large font & commas must NOT become H1
        addText("Mahmoud Fathy, Nada Ashraf, Omar Ismail, Sarah Fouad", 72f, 700f, size = 14f)
        // Fake-bold doubled characters + ligature
        addText("The classi\uFB01cation is di\uFB00erent.", 72f, 650f, size = 10f)
        addText("The classi\uFB01cation is di\uFB00erent.", 72f, 650f, size = 10f, dxOffset = 0.5f, dyOffset = 0.3f)
        // Italic numbered subsections (Elsevier style)
        addText("2. Related Work", 72f, 610f, size = 11f, bold = true)
        addText("2.1. Self-Driving Car Systems", 72f, 585f, size = 10f, italic = true)
        addText("Body text under subsection.", 72f, 565f, size = 10f)
        addText("3.2.1. Pre-processing", 72f, 535f, size = 10f, italic = true)
        addText("More body text here.", 72f, 515f, size = 10f)

        val page = PdfPageData(0, 1, 600f, 800f, chars)
        val result = PdfToMarkdownConverter().convert(PdfDocumentData(listOf(page)))
        val md = result.markdown

        // Title appears exactly once
        assertEquals(1, Regex("# Design and implementation of self-driving car").findAll(md).count())
        // Author list is NOT an H1 heading
        assertFalse("Author line should not be H1:\n$md", md.contains("# Mahmoud Fathy"))
        // Ligatures expanded & no doubled glyphs or doubled lines
        assertTrue("Expected ligatures normalized:\n$md", md.contains("The classification is different."))
        assertEquals(1, Regex("The classification is different\\.").findAll(md).count())
        // Italic numbered subsections promoted to ### and ####
        assertTrue("Expected ### 2.1. Self-Driving Car Systems:\n$md", md.contains("### 2.1. Self-Driving Car Systems"))
        assertTrue("Expected #### 3.2.1. Pre-processing:\n$md", md.contains("#### 3.2.1. Pre-processing"))
    }

    @Test
    fun convertsRealTransformerPaper1706WithTatrOnnx() {
        val repoRoot = File(System.getProperty("user.dir")).let { cwd ->
            if (File(cwd, "bench/data/1706.03762/paper.pdf").exists()) cwd else cwd.parentFile
        }
        val pdfFile = File(repoRoot, "bench/data/1706.03762/paper.pdf")
        val modelFile = File(repoRoot, "bench/data/models/tatr_v1.1_int8.onnx")
        val cropsDir = File(repoRoot, "bench/data/1706.03762/crops")
        assumeTrue("1706.03762 PDF not present", pdfFile.isFile)
        assumeTrue("TATR ONNX model not present", modelFile.isFile)

        // Map page index -> pre-rendered table crop PNG from bench/data/1706.03762/crops/
        val pageToCropPng = mapOf(
            5 to File(cropsDir, "1.png"), // page 6, Table 1
            7 to File(cropsDir, "2.png"), // page 8, Table 2
            8 to File(cropsDir, "3.png"), // page 9, Table 3
            9 to File(cropsDir, "4.png"), // page 10, Table 4
        )

        val outDir = File(repoRoot, "bench/data/1706.03762/kotlin_md").apply { mkdirs() }

        val tStart = System.currentTimeMillis()
        PDDocument.load(pdfFile).use { pdDoc ->
            val docData = extractDesktopDocument(pdDoc)
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }

            env.createSession(modelFile.absolutePath, opts).use { session ->
                val predictor = TableStructurePredictor { pageIdx, _, _, _ ->
                    val png = pageToCropPng[pageIdx]
                    if (png != null && png.isFile) {
                        val rgb = decodeRgbPng(png)
                        runJvmTatr(env, session, rgb)
                    } else {
                        emptyList()
                    }
                }
                val converter = PdfToMarkdownConverter(tablePredictor = predictor)
                val result = converter.convert(docData)
                val elapsedMs = System.currentTimeMillis() - tStart

                val mdFile = File(outDir, "document.md")
                mdFile.writeText(result.markdown, Charsets.UTF_8)

                println(
                    "Kotlin PDF->MD on 1706.03762: ${result.pageCount} pages, " +
                        "${result.headings.size} headings, ${result.tables.size} tables " +
                        "(${result.tables.count { it.usedModel }} TATR ONNX), " +
                        "${result.figures.size} figures in $elapsedMs ms"
                )
                println("Headings: " + result.headings.joinToString(" | ") { "p${it.pageNumber}:H${it.level}:${it.title}" })
                println("Tables: " + result.tables.joinToString(" | ") { "p${it.pageNumber}:${it.grid.rowCount}x${it.grid.colCount}(spans=${it.grid.hasSpans},model=${it.usedModel})" })
                println("Figures: " + result.figures.joinToString(" | ") { "p${it.pageNumber}:${it.relativePath}" })

                // 1. All 15 page markers present
                assertEquals(15, result.pageCount)
                for (p in 1..15) {
                    assertTrue("Missing page marker $p", result.markdown.contains("<!-- page: $p -->"))
                }

                // 2. Exact headings & hierarchy
                assertTrue("Missing H1 title", result.markdown.contains("# Attention Is All You Need"))
                assertTrue("Missing Abstract heading", result.headings.any { it.title.equals("Abstract", ignoreCase = true) })
                assertTrue("Missing Introduction heading", result.headings.any { it.title.contains("Introduction") })
                assertTrue("Missing Model Architecture heading", result.headings.any { it.title.contains("Model Architecture") })
                assertTrue("Missing Results heading", result.headings.any { it.title.contains("Results") })
                assertTrue("Missing Conclusion heading", result.headings.any { it.title.contains("Conclusion") })

                // 3. Figures detected & linked inline
                assertTrue("Expected >= 2 figures, got ${result.figures.size}", result.figures.size >= 2)
                for (fig in result.figures) {
                    assertTrue("Figure link missing in MD", result.markdown.contains("(${fig.relativePath})"))
                }

                // 4. All 4 tables extracted with real TATR ONNX and verbatim PDF numbers
                assertEquals("Expected 4 tables in 1706.03762", 4, result.tables.size)
                assertTrue("Expected all 4 tables to use TATR ONNX", result.tables.all { it.usedModel })
                assertTrue("Missing 28.4 BLEU in table", result.markdown.contains("28.4"))
                assertTrue("Missing 41.8 BLEU in table", result.markdown.contains("41.8"))
                assertTrue("Missing 25.8 dev BLEU in Table 3", result.markdown.contains("25.8"))
                assertTrue("Missing 92.7 WSJ F1 in Table 4", result.markdown.contains("92.7"))
            }
        }
    }

    // --- Pure JVM (zero java.awt) PDFBox & PNG/ONNX helpers ---

    private fun extractDesktopDocument(document: PDDocument): PdfDocumentData {
        val pages = mutableListOf<PdfPageData>()
        val outlines = extractDesktopOutlines(document)
        for (pIdx in 0 until document.numberOfPages) {
            val pdPage = document.getPage(pIdx)
            val box = pdPage.cropBox ?: pdPage.mediaBox
            val w = box.width
            val h = box.height

            val chars = mutableListOf<PdfChar>()
            val stripper = object : PDFTextStripper() {
                override fun processTextPosition(text: TextPosition) {
                    if (abs(text.dir) > 1f) return
                    val u = text.unicode ?: return
                    if (u.isEmpty()) return
                    val x0 = text.xDirAdj
                    val cw = max(text.widthDirAdj, 0.5f)
                    val fs = max(text.fontSizeInPt, text.heightDir)
                    val ch = max(text.heightDir, fs * 0.7f)
                    val y0 = (h - text.yDirAdj).coerceIn(0f, h)
                    val y1 = (y0 + ch).coerceIn(y0, h)
                    val fn = text.font?.name.orEmpty()
                    val up = fn.uppercase()
                    chars += PdfChar(
                        text = u,
                        rect = PdfRect(x0, y0, x0 + cw, y1),
                        fontSize = fs,
                        fontName = fn,
                        isBold = up.contains("BOLD") || up.contains("CMBX") || up.contains("BX") ||
                            up.contains("MEDI") || up.contains("DEMI"),
                        isItalic = up.contains("ITALIC") || up.contains("CMTI") || up.contains("OBLIQUE"),
                    )
                }
            }
            stripper.startPage = pIdx + 1
            stripper.endPage = pIdx + 1
            stripper.writeText(document, object : Writer() {
                override fun write(cbuf: CharArray, off: Int, len: Int) = Unit
                override fun flush() = Unit
                override fun close() = Unit
            })

            val (rules, graphics) = StreamGraphicsCollector(pdPage, w, h).collect()
            pages += PdfPageData(pIdx, pIdx + 1, w, h, chars, rules, graphics)
        }
        return PdfDocumentData(pages, outlines, document.documentInformation?.title)
    }

    private fun extractDesktopOutlines(document: PDDocument): List<OutlineNode> {
        val root = document.documentCatalog?.documentOutline ?: return emptyList()
        val out = mutableListOf<OutlineNode>()
        fun walk(item: PDOutlineItem?, level: Int) {
            var cur = item
            while (cur != null) {
                val title = cur.title?.trim().orEmpty()
                if (title.isNotEmpty()) {
                    val p = try { cur.findDestinationPage(document) } catch (_: Exception) { null }
                    val idx = if (p != null) document.pages.indexOf(p) else -1
                    if (idx >= 0) out += OutlineNode(title, level, idx)
                }
                walk(cur.firstChild, level + 1)
                cur = cur.nextSibling
            }
        }
        walk(root.firstChild, 1)
        return out
    }

    /**
     * Pure-Kotlin PDF stream parser (zero java.awt) tracking CTM stack, stroked/filled
     * paths, rules, and raster image XObjects for JVM unit tests.
     */
    private class StreamGraphicsCollector(
        private val pdPage: PDPage,
        private val pageWidth: Float,
        private val pageHeight: Float,
    ) : PDFStreamEngine() {
        private val rules = mutableListOf<VectorRule>()
        private val rasters = mutableListOf<GraphicBox>()
        private val vectors = mutableListOf<PdfRect>()
        // Affine 2D matrix [a, b, c, d, e, f]
        private val stack = ArrayDeque<FloatArray>().apply { addLast(floatArrayOf(1f, 0f, 0f, 1f, 0f, 0f)) }
        private var minX = Float.POSITIVE_INFINITY
        private var minY = Float.POSITIVE_INFINITY
        private var maxX = Float.NEGATIVE_INFINITY
        private var maxY = Float.NEGATIVE_INFINITY
        private var hasPts = false

        fun collect(): Pair<List<VectorRule>, List<GraphicBox>> {
            try { processPage(pdPage) } catch (_: Exception) {}
            val clusters = mutableListOf<PdfRect>()
            for (p in vectors) {
                var box = p
                var merged = true
                while (merged) {
                    merged = false
                    val it = clusters.iterator()
                    while (it.hasNext()) {
                        val ex = it.next()
                        if (ex.expand(16f).intersects(box)) {
                            box = ex.union(box)
                            it.remove()
                            merged = true
                        }
                    }
                }
                clusters += box
            }
            val vecBoxes = clusters.filter { it.width >= 45f && it.height >= 35f && abs(it.area) >= 1600f }
                .map { GraphicBox(it, GraphicKind.VECTOR_CLUSTER) }
            return rules to (rasters + vecBoxes)
        }

        private fun ctm(): FloatArray = stack.last()

        private fun tx(x: Float, y: Float): Pair<Float, Float> {
            val m = ctm()
            return (m[0] * x + m[2] * y + m[4]) to (m[1] * x + m[3] * y + m[5])
        }

        private fun mul(m1: FloatArray, m2: FloatArray): FloatArray = floatArrayOf(
            m1[0] * m2[0] + m1[1] * m2[2],
            m1[0] * m2[1] + m1[1] * m2[3],
            m1[2] * m2[0] + m1[3] * m2[2],
            m1[2] * m2[1] + m1[3] * m2[3],
            m1[4] * m2[0] + m1[5] * m2[2] + m2[4],
            m1[4] * m2[1] + m1[5] * m2[3] + m2[5],
        )

        private fun rec(x: Float, y: Float) {
            val (px, py) = tx(x, y)
            minX = min(minX, px); minY = min(minY, py)
            maxX = max(maxX, px); maxY = max(maxY, py)
            hasPts = true
        }

        private fun flush() {
            if (!hasPts) return
            val rect = PdfRect(
                minX.coerceIn(0f, pageWidth), minY.coerceIn(0f, pageHeight),
                maxX.coerceIn(0f, pageWidth), maxY.coerceIn(0f, pageHeight),
            )
            reset()
            if (rect.width >= pageWidth * 0.94f && rect.height >= pageHeight * 0.94f) return
            if (rect.height <= 4.5f && rect.width >= 18f) rules += VectorRule(rect, true, false)
            else if (rect.width <= 4.5f && rect.height >= 18f) rules += VectorRule(rect, false, true)
            else if (rect.width >= 4f && rect.height >= 4f) vectors += rect
        }

        private fun reset() {
            minX = Float.POSITIVE_INFINITY; minY = Float.POSITIVE_INFINITY
            maxX = Float.NEGATIVE_INFINITY; maxY = Float.NEGATIVE_INFINITY
            hasPts = false
        }

        private fun num(args: List<COSBase>, idx: Int): Float =
            (args.getOrNull(idx) as? COSNumber)?.floatValue() ?: 0f

        override fun processOperator(operator: Operator, operands: List<COSBase>) {
            when (operator.name) {
                "q" -> stack.addLast(ctm().copyOf())
                "Q" -> if (stack.size > 1) stack.removeLast()
                "cm" -> if (operands.size >= 6) {
                    val m = floatArrayOf(
                        num(operands, 0), num(operands, 1), num(operands, 2),
                        num(operands, 3), num(operands, 4), num(operands, 5),
                    )
                    stack[stack.lastIndex] = mul(m, ctm())
                }
                "m", "l" -> if (operands.size >= 2) rec(num(operands, 0), num(operands, 1))
                "c" -> if (operands.size >= 6) {
                    rec(num(operands, 0), num(operands, 1))
                    rec(num(operands, 2), num(operands, 3))
                    rec(num(operands, 4), num(operands, 5))
                }
                "re" -> if (operands.size >= 4) {
                    val x = num(operands, 0); val y = num(operands, 1)
                    val w = num(operands, 2); val h = num(operands, 3)
                    rec(x, y); rec(x + w, y); rec(x, y + h); rec(x + w, y + h)
                }
                "S", "s", "f", "F", "f*", "B", "B*", "b", "b*" -> flush()
                "n" -> reset()
                "Do" -> {
                    val name = operands.firstOrNull() as? COSName ?: return
                    val xObj = try { pdPage.resources?.getXObject(name) } catch (_: Exception) { null }
                    if (xObj is PDImageXObject) {
                        val pts = listOf(tx(0f, 0f), tx(1f, 0f), tx(0f, 1f), tx(1f, 1f))
                        val rect = PdfRect(
                            pts.minOf { it.first }.coerceIn(0f, pageWidth),
                            pts.minOf { it.second }.coerceIn(0f, pageHeight),
                            pts.maxOf { it.first }.coerceIn(0f, pageWidth),
                            pts.maxOf { it.second }.coerceIn(0f, pageHeight),
                        )
                        if (rect.width >= 20f && rect.height >= 20f) {
                            rasters += GraphicBox(rect, GraphicKind.RASTER_IMAGE)
                        }
                    }
                }
            }
        }
    }

    private data class RgbImage(val width: Int, val height: Int, val rgb: ByteArray)

    /** Minimal pure-Kotlin 8-bit RGB PNG decoder (supports filter types 0..4, no java.awt). */
    private fun decodeRgbPng(file: File): RgbImage {
        val dis = DataInputStream(ByteArrayInputStream(file.readBytes()))
        val sig = ByteArray(8)
        dis.readFully(sig)
        var width = 0
        var height = 0
        var channels = 3
        val idat = ByteArrayOutputStream()
        while (dis.available() >= 8) {
            val len = dis.readInt()
            val type = ByteArray(4)
            dis.readFully(type)
            val data = ByteArray(len)
            dis.readFully(data)
            dis.readInt() // crc
            when (String(type, Charsets.US_ASCII)) {
                "IHDR" -> {
                    val ihdr = DataInputStream(ByteArrayInputStream(data))
                    width = ihdr.readInt()
                    height = ihdr.readInt()
                    ihdr.readUnsignedByte() // bitDepth
                    val colorType = ihdr.readUnsignedByte()
                    channels = if (colorType == 6) 4 else 3
                }
                "IDAT" -> idat.write(data)
                "IEND" -> break
            }
        }
        val raw = InflaterInputStream(ByteArrayInputStream(idat.toByteArray())).readBytes()
        val stride = width * channels
        val out = ByteArray(width * height * 3)
        val prev = ByteArray(stride)
        val cur = ByteArray(stride)
        var pos = 0
        for (y in 0 until height) {
            val filter = raw[pos++].toInt() and 0xFF
            for (i in 0 until stride) {
                val x = raw[pos++].toInt() and 0xFF
                val a = if (i >= channels) cur[i - channels].toInt() and 0xFF else 0
                val b = prev[i].toInt() and 0xFF
                val c = if (i >= channels) prev[i - channels].toInt() and 0xFF else 0
                val v = when (filter) {
                    0 -> x
                    1 -> (x + a) and 0xFF
                    2 -> (x + b) and 0xFF
                    3 -> (x + ((a + b) ushr 1)) and 0xFF
                    4 -> {
                        val p = a + b - c
                        val pa = abs(p - a); val pb = abs(p - b); val pc = abs(p - c)
                        val pr = if (pa <= pb && pa <= pc) a else if (pb <= pc) b else c
                        (x + pr) and 0xFF
                    }
                    else -> x
                }
                cur[i] = v.toByte()
            }
            for (x in 0 until width) {
                val src = x * channels
                val dst = (y * width + x) * 3
                out[dst] = cur[src]
                out[dst + 1] = cur[src + 1]
                out[dst + 2] = cur[src + 2]
            }
            cur.copyInto(prev)
        }
        return RgbImage(width, height, out)
    }

    private fun runJvmTatr(env: OrtEnvironment, session: OrtSession, img: RgbImage): List<TatrDetection> {
        val pad = 40
        val pw = img.width + 2 * pad
        val ph = img.height + 2 * pad
        val scale = 1000f / max(pw, ph).toFloat()
        val rw = max(1, (pw * scale).roundToInt())
        val rh = max(1, (ph * scale).roundToInt())

        val plane = rw * rh
        val data = FloatArray(3 * plane)
        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)

        fun samplePadded(px: Float, py: Float, ch: Int): Float {
            val ox = px - pad
            val oy = py - pad
            if (ox < 0f || oy < 0f || ox >= img.width || oy >= img.height) return 1f
            val ix = ox.toInt().coerceIn(0, img.width - 1)
            val iy = oy.toInt().coerceIn(0, img.height - 1)
            return (img.rgb[(iy * img.width + ix) * 3 + ch].toInt() and 0xFF) / 255f
        }

        for (y in 0 until rh) {
            val srcY = (y + 0.5f) / scale
            for (x in 0 until rw) {
                val srcX = (x + 0.5f) / scale
                val idx = y * rw + x
                for (c in 0 until 3) {
                    data[c * plane + idx] = (samplePadded(srcX, srcY, c) - mean[c]) / std[c]
                }
            }
        }
        val shape = longArrayOf(1L, 3L, rh.toLong(), rw.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { tensor ->
            session.run(mapOf("pixel_values" to tensor)).use { res ->
                @Suppress("UNCHECKED_CAST")
                val logits = (res[0].value as Array<Array<FloatArray>>)[0]
                @Suppress("UNCHECKED_CAST")
                val boxes = (res[1].value as Array<Array<FloatArray>>)[0]
                return TatrPostProcessor.decodeDetections(logits, boxes, img.width, img.height, pad, threshold = 0.5f)
            }
        }
    }
}
