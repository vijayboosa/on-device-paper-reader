package com.bits.paper.pdf2md

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

data class PdfConversionResult(
    val document: MarkdownDocument,
    val outputDir: File,
    val markdownFile: File,
    val usedTatrOnnx: Boolean,
    val elapsedMs: Long,
)

/**
 * Runtime downloader & store for the ~28.7 MB MIT-licensed TATR v1.1 INT8 ONNX model.
 * Kept outside the APK in app-private storage (`filesDir/models/`).
 */
object TatrModelStore {

    const val MODEL_FILE_NAME = "tatr_v1.1_int8.onnx"
    private const val PART_FILE_NAME = "$MODEL_FILE_NAME.part"
    private const val MODEL_URL =
        "https://huggingface.co/Xenova/table-transformer-structure-recognition-v1.1-all/resolve/main/onnx/model_quantized.onnx"
    private const val MIN_VALID_BYTES = 20_000_000L

    fun modelFile(context: Context): File {
        val dir = File(context.filesDir, "models").apply { mkdirs() }
        return File(dir, MODEL_FILE_NAME)
    }

    fun isReady(context: Context): Boolean {
        val file = modelFile(context)
        return file.isFile && file.length() >= MIN_VALID_BYTES
    }

    /**
     * Downloads the TATR ONNX model if not already present (with HTTP Range resume).
     * Returns the model file on success, or null if offline / download fails so conversion
     * can gracefully fall back to deterministic geometry.
     */
    fun ensureDownloaded(
        context: Context,
        onStatus: (String) -> Unit = {},
    ): File? {
        val target = modelFile(context)
        if (target.isFile && target.length() >= MIN_VALID_BYTES) return target

        val part = File(target.parentFile, PART_FILE_NAME)
        val existing = if (part.isFile) part.length() else 0L
        onStatus("Downloading table structure model (~29 MB)...")

        var conn: HttpURLConnection? = null
        return try {
            conn = (URL(MODEL_URL).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = true
                connectTimeout = 15_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "bits-paper-reader/1.0")
                if (existing > 0L) setRequestProperty("Range", "bytes=$existing-")
            }
            val code = conn.responseCode
            val append = code == HttpURLConnection.HTTP_PARTIAL && existing > 0L
            if (code != HttpURLConnection.HTTP_OK && !append) {
                throw IOException("HTTP $code downloading TATR model")
            }
            conn.inputStream.use { input ->
                FileOutputStream(part, append).use { output ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                    }
                }
            }
            if (part.length() < MIN_VALID_BYTES) {
                throw IOException("Incomplete TATR download (${part.length()} bytes)")
            }
            if (!part.renameTo(target)) {
                part.copyTo(target, overwrite = true)
                part.delete()
            }
            target
        } catch (_: Exception) {
            null
        } finally {
            conn?.disconnect()
        }
    }
}

/**
 * End-to-end flagship Android PDF -> Markdown conversion pipeline:
 *  1. Extracts PDF DOM geometry (text, font styles, outlines, rules, images, vector clusters)
 *  2. Crops figures at 200 DPI via platform PDFium [AndroidRegionRenderer]
 *  3. Predicts table structures with TATR v1.1 INT8 ONNX (falling back to geometry if offline)
 *  4. Writes `document.md` + `assets/p<N>_fig<K>.png` to `filesDir/converted/<timestamp>/`
 */
object PdfMarkdownPipeline {

    fun convert(
        context: Context,
        uri: Uri,
        tryDownloadTatrModel: Boolean = true,
        onStatus: (String) -> Unit = {},
    ): PdfConversionResult {
        val t0 = SystemClock.elapsedRealtime()
        val appContext = context.applicationContext

        val tatrFile = if (tryDownloadTatrModel) {
            TatrModelStore.ensureDownloaded(appContext, onStatus)
        } else {
            TatrModelStore.modelFile(appContext).takeIf { TatrModelStore.isReady(appContext) }
        }

        onStatus("Extracting PDF geometry...")
        val docData = AndroidPdfGeometryExtractor.extract(appContext, uri)

        val outDir = File(appContext.filesDir, "converted/doc_${System.currentTimeMillis()}").apply {
            mkdirs()
        }
        val assetsDir = File(outDir, "assets").apply { mkdirs() }

        var usedTatrOnnx = false
        val tatrRunner = tatrFile?.let { file ->
            try {
                onStatus("Loading TATR INT8 table model...")
                OnnxTableStructureRunner(file)
            } catch (_: Exception) {
                null
            }
        }

        val resultDoc = try {
            AndroidRegionRenderer.open(appContext, uri).use { renderer ->
                onStatus("Converting ${docData.pages.size} pages to Markdown...")
                val predictor = TableStructurePredictor { pageIdx, cropRect, _, pageHeight ->
                    val runner = tatrRunner ?: return@TableStructurePredictor emptyList()
                    val bmp = renderer.renderCrop(pageIdx, cropRect, pageHeight, maxLongSidePx = 1024)
                    try {
                        val dets = runner.predict(bmp)
                        if (dets.isNotEmpty()) usedTatrOnnx = true
                        dets
                    } finally {
                        bmp.recycle()
                    }
                }
                val figureWriter = FigureCropWriter { pageIdx, pageNum, figIdx, cropRect ->
                    val pageHeight = docData.pages[pageIdx].height
                    val fileName = "p${pageNum}_fig${figIdx}.png"
                    renderer.renderCropToPngFile(
                        pageIndex = pageIdx,
                        cropRect = cropRect,
                        pageHeightPt = pageHeight,
                        outputFile = File(assetsDir, fileName),
                    )
                    "assets/$fileName"
                }

                val converter = PdfToMarkdownConverter(
                    tablePredictor = predictor,
                    figureWriter = figureWriter,
                )
                converter.convert(docData)
            }
        } finally {
            tatrRunner?.close()
        }

        val mdFile = File(outDir, "document.md")
        mdFile.writeText(resultDoc.markdown, Charsets.UTF_8)

        val elapsed = SystemClock.elapsedRealtime() - t0
        return PdfConversionResult(
            document = resultDoc,
            outputDir = outDir,
            markdownFile = mdFile,
            usedTatrOnnx = usedTatrOnnx,
            elapsedMs = elapsed,
        )
    }
}
