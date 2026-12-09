package com.bits.paper.pdf2md

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Hardware-fast region tile renderer backed by Android's platform PDFium [PdfRenderer].
 * Renders any PDF-point [PdfRect] (bottom-left origin) to a crisp white-backed [Bitmap]
 * at the requested target long-side resolution (or DPI), handling the Y-axis flip automatically.
 */
class AndroidRegionRenderer private constructor(
    private val pfd: ParcelFileDescriptor,
    private val renderer: PdfRenderer,
    private val tempFile: File?,
) : AutoCloseable {

    companion object {
        fun open(context: Context, uri: Uri): AndroidRegionRenderer {
            // Copy to a seekable cache file so PdfRenderer works uniformly across all DocumentProviders
            val temp = File.createTempFile("pdf2md_render_", ".pdf", context.cacheDir)
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(temp).use { out -> input.copyTo(out) }
            } ?: run {
                temp.delete()
                throw IOException("Could not open PDF for rendering.")
            }
            val pfd = ParcelFileDescriptor.open(temp, ParcelFileDescriptor.MODE_READ_ONLY)
            val renderer = PdfRenderer(pfd)
            return AndroidRegionRenderer(pfd, renderer, temp)
        }
    }

    /**
     * Renders [cropRect] (PDF points, bottom-left origin) on [pageIndex] to a [Bitmap]
     * scaled so its longer side is at most [maxLongSidePx] (and at least ~200 DPI when smaller).
     */
    @Synchronized
    fun renderCrop(
        pageIndex: Int,
        cropRect: PdfRect,
        pageHeightPt: Float,
        maxLongSidePx: Int = 1024,
        defaultDpi: Float = 200f,
    ): Bitmap {
        renderer.openPage(pageIndex).use { page ->
            val scaleFromDpi = defaultDpi / 72f
            val longestPt = max(1f, max(cropRect.width, cropRect.height))
            val scale = minOf(scaleFromDpi, maxLongSidePx.toFloat() / longestPt)
                .coerceAtLeast(1f)

            val bmpW = (cropRect.width * scale).roundToInt().coerceIn(1, maxLongSidePx)
            val bmpH = (cropRect.height * scale).roundToInt().coerceIn(1, maxLongSidePx)

            val bitmap = Bitmap.createBitmap(bmpW, bmpH, Bitmap.Config.ARGB_8888)
            bitmap.eraseColor(Color.WHITE)

            // Flip Y from PDFBox bottom-left origin to PdfRenderer top-left page coordinates
            val topInRendererPt = (pageHeightPt - cropRect.y1).coerceAtLeast(0f)
            val matrix = Matrix().apply {
                setScale(scale, scale)
                postTranslate(-cropRect.x0 * scale, -topInRendererPt * scale)
            }
            page.render(bitmap, null, matrix, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
            return bitmap
        }
    }

    fun renderCropToPngFile(
        pageIndex: Int,
        cropRect: PdfRect,
        pageHeightPt: Float,
        outputFile: File,
        maxLongSidePx: Int = 1024,
    ) {
        outputFile.parentFile?.mkdirs()
        val bmp = renderCrop(pageIndex, cropRect, pageHeightPt, maxLongSidePx)
        try {
            FileOutputStream(outputFile).use { out ->
                if (!bmp.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                    throw IOException("Failed to encode PNG crop: ${outputFile.name}")
                }
            }
        } finally {
            bmp.recycle()
        }
    }

    override fun close() {
        try {
            renderer.close()
        } finally {
            try {
                pfd.close()
            } finally {
                tempFile?.delete()
            }
        }
    }
}
