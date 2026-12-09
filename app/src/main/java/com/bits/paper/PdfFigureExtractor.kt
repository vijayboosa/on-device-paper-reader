package com.bits.paper

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.pdmodel.graphics.image.PDImageXObject
import java.io.ByteArrayOutputStream
import java.io.IOException
import kotlin.math.roundToInt

class PdfNoFigureException : IOException("This PDF has no figure.")

object PdfFigureExtractor {

    private const val MIN_IMAGE_DIMENSION = 80
    private const val MAX_LONG_SIDE = 1024

    fun extractPng(context: Context, uri: Uri): ByteArray {
        PdfExtractor.initOnce(context)

        return context.contentResolver.openInputStream(uri)?.use { stream ->
            PDDocument.load(stream).use { document ->
                decodeLargestImage(document).limitLongSide().toPng()
            }
        } ?: throw IOException("Could not open the PDF.")
    }

    private fun decodeLargestImage(document: PDDocument): Bitmap {
        val pageCount = minOf(document.numberOfPages, PdfExtractor.MAX_PAGES)
        val candidates = mutableListOf<PDImageXObject>()

        for (pageIndex in 0 until pageCount) {
            val resources = document.getPage(pageIndex).resources ?: continue
            for (name in resources.xObjectNames) {
                val xObject = try {
                    resources.getXObject(name)
                } catch (e: Exception) {
                    null
                }
                if (xObject is PDImageXObject &&
                    xObject.width >= MIN_IMAGE_DIMENSION &&
                    xObject.height >= MIN_IMAGE_DIMENSION
                ) {
                    candidates += xObject
                }
            }
        }
        candidates.sortByDescending { it.width.toLong() * it.height.toLong() }

        for (candidate in candidates) {
            val bitmap = try {
                candidate.image
            } catch (e: Exception) {
                null
            }
            if (bitmap != null) return bitmap
        }
        throw PdfNoFigureException()
    }

    private fun Bitmap.limitLongSide(): Bitmap {
        val longest = maxOf(width, height)
        if (longest <= MAX_LONG_SIDE) return this

        val scale = MAX_LONG_SIDE.toFloat() / longest
        val targetWidth = (width * scale).roundToInt().coerceAtLeast(1)
        val targetHeight = (height * scale).roundToInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(this, targetWidth, targetHeight, true)
    }

    private fun Bitmap.toPng(): ByteArray =
        ByteArrayOutputStream().use { output ->
            if (!compress(Bitmap.CompressFormat.PNG, 100, output)) {
                throw IOException("Could not encode the figure.")
            }
            output.toByteArray()
        }
}
