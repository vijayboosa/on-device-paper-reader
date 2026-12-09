package com.bits.paper.pdf2md

import android.net.Uri
import android.os.Build
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Pixel10PdfMarkdownInstrumentedTest {

    @Test
    fun benchmarkFullTransformerPaperOnDevice() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val extDir = checkNotNull(context.getExternalFilesDir(null))
        val inputDir = listOf(File(context.filesDir, "pixel10_in"), File(extDir, "pixel10_in"))
            .firstOrNull { File(it, "paper.pdf").isFile }
            ?: File(context.filesDir, "pixel10_in")
        val inputPdf = File(inputDir, "paper.pdf")
        assumeTrue("Push paper.pdf to ${inputPdf.absolutePath} first", inputPdf.isFile)

        // If model was pre-pushed to inputDir/tatr_v1.1_int8.onnx, stage it into TatrModelStore
        val stagedModel = File(inputDir, TatrModelStore.MODEL_FILE_NAME)
        val storeModel = TatrModelStore.modelFile(context)
        if (!TatrModelStore.isReady(context) && stagedModel.isFile) {
            stagedModel.copyTo(storeModel, overwrite = true)
        }

        val uri = Uri.fromFile(inputPdf)
        val outDir = File(context.filesDir, "pixel10_out").apply {
            deleteRecursively()
            mkdirs()
        }
        val assetsDir = File(outDir, "assets").apply { mkdirs() }

        val tTotalStart = SystemClock.elapsedRealtime()

        // Stage 1: Model readiness (download if absent)
        val tModelDlStart = SystemClock.elapsedRealtime()
        val modelFile = TatrModelStore.ensureDownloaded(context)
        val modelDlMs = SystemClock.elapsedRealtime() - tModelDlStart
        assertTrue("TATR ONNX model not available", modelFile != null && modelFile.isFile)

        // Stage 2: PDF DOM geometry extraction (PdfBox-Android)
        val tExtractStart = SystemClock.elapsedRealtime()
        val docData = AndroidPdfGeometryExtractor.extract(context, uri)
        val extractMs = SystemClock.elapsedRealtime() - tExtractStart

        // Stage 3: Load ONNX Runtime session (4-thread XNNPACK CPU)
        val tLoadStart = SystemClock.elapsedRealtime()
        val runner = OnnxTableStructureRunner(modelFile!!, threads = 4)
        val loadMs = SystemClock.elapsedRealtime() - tLoadStart

        val tableRenderTimes = mutableListOf<Long>()
        val tableInferTimes = mutableListOf<Long>()
        val figureRenderTimes = mutableListOf<Long>()

        val resultDoc = try {
            AndroidRegionRenderer.open(context, uri).use { renderer ->
                val predictor = TableStructurePredictor { pageIdx, cropRect, _, pageHeight ->
                    val tR = SystemClock.elapsedRealtime()
                    val bmp = renderer.renderCrop(pageIdx, cropRect, pageHeight, maxLongSidePx = 1024)
                    tableRenderTimes += (SystemClock.elapsedRealtime() - tR)
                    try {
                        val tI = SystemClock.elapsedRealtime()
                        val dets = runner.predict(bmp)
                        tableInferTimes += (SystemClock.elapsedRealtime() - tI)
                        dets
                    } finally {
                        bmp.recycle()
                    }
                }
                val figWriter = FigureCropWriter { pageIdx, pageNum, figIdx, cropRect ->
                    val pageHeight = docData.pages[pageIdx].height
                    val fileName = "p${pageNum}_fig${figIdx}.png"
                    val tF = SystemClock.elapsedRealtime()
                    renderer.renderCropToPngFile(
                        pageIndex = pageIdx,
                        cropRect = cropRect,
                        pageHeightPt = pageHeight,
                        outputFile = File(assetsDir, fileName),
                    )
                    figureRenderTimes += (SystemClock.elapsedRealtime() - tF)
                    "assets/$fileName"
                }

                PdfToMarkdownConverter(
                    tablePredictor = predictor,
                    figureWriter = figWriter,
                ).convert(docData)
            }
        } finally {
            runner.close()
        }

        val totalMs = SystemClock.elapsedRealtime() - tTotalStart
        val memInfo = Debug.MemoryInfo()
        Debug.getMemoryInfo(memInfo)

        val mdFile = File(outDir, "document.md")
        mdFile.writeText(resultDoc.markdown, Charsets.UTF_8)

        val report = buildString {
            appendLine("=== Pixel 10 On-Device PDF->MD Benchmark ===")
            appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}), API ${Build.VERSION.SDK_INT}, ABI ${Build.SUPPORTED_ABIS.joinToString()}")
            appendLine("Pages: ${resultDoc.pageCount}")
            appendLine("Headings: ${resultDoc.headings.size}")
            appendLine("Tables: ${resultDoc.tables.size} (TATR ONNX: ${resultDoc.tables.count { it.usedModel }})")
            appendLine("Figures: ${resultDoc.figures.size}")
            appendLine("Model ensure/download ms: $modelDlMs")
            appendLine("PDF geometry extract ms: $extractMs")
            appendLine("ONNX session load ms: $loadMs")
            appendLine("Table PdfRenderer crop ms: $tableRenderTimes (sum=${tableRenderTimes.sum()})")
            appendLine("Table TATR ONNX infer ms: $tableInferTimes (sum=${tableInferTimes.sum()}, avg=${if (tableInferTimes.isNotEmpty()) tableInferTimes.average().toLong() else 0})")
            appendLine("Figure PdfRenderer PNG ms: $figureRenderTimes (sum=${figureRenderTimes.sum()})")
            appendLine("TOTAL end-to-end ms: $totalMs")
            appendLine("Memory totalPss KB: ${memInfo.totalPss} (~${memInfo.totalPss / 1024} MB)")
            appendLine("Memory nativePss KB: ${memInfo.nativePss} (~${memInfo.nativePss / 1024} MB)")
            appendLine("Memory dalvikPss KB: ${memInfo.dalvikPss} (~${memInfo.dalvikPss / 1024} MB)")
            appendLine("Tables summary:")
            resultDoc.tables.forEach { t ->
                appendLine("  p${t.pageNumber} table ${t.indexOnPage}: ${t.grid.rowCount}x${t.grid.colCount}, spans=${t.grid.hasSpans}, model=${t.usedModel}")
            }
            appendLine("Figures summary:")
            resultDoc.figures.forEach { f ->
                val sz = File(outDir, f.relativePath).length()
                appendLine("  p${f.pageNumber} fig ${f.indexOnPage}: ${f.relativePath} ($sz bytes) - ${f.caption}")
            }
        }
        File(outDir, "pixel10_metrics.txt").writeText(report, Charsets.UTF_8)
        Log.i("Pixel10Bench", report)

        // Assertions
        assertEquals(15, resultDoc.pageCount)
        for (p in 1..15) {
            assertTrue("Missing page marker $p", resultDoc.markdown.contains("<!-- page: $p -->"))
        }
        assertTrue(resultDoc.markdown.contains("# Attention Is All You Need"))
        assertEquals(4, resultDoc.tables.size)
        assertTrue("Expected all 4 tables via TATR ONNX", resultDoc.tables.all { it.usedModel })
        assertTrue(resultDoc.markdown.contains("28.4"))
        assertTrue(resultDoc.markdown.contains("41.8"))
        assertTrue(resultDoc.markdown.contains("25.8"))
        assertTrue(resultDoc.markdown.contains("92.7"))
        assertTrue("Expected >= 2 figures", resultDoc.figures.size >= 2)
        for (fig in resultDoc.figures) {
            val f = File(outDir, fig.relativePath)
            assertTrue("Missing figure PNG: ${f.path}", f.isFile && f.length() > 5_000L)
        }
    }
}
