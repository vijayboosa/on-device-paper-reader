package com.bits.paper

import android.content.Context
import android.net.Uri
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper
import java.io.IOException

data class PdfText(
    val text: String,
    val pageCount: Int,
    val pagesRead: Int,
)

class PdfNoTextException : IOException("This PDF has no text layer.")

object PdfExtractor {

    const val MAX_PAGES = 40

    @Volatile
    private var initialized = false

    fun extract(context: Context, uri: Uri): PdfText {
        initOnce(context)

        return context.contentResolver.openInputStream(uri)?.use { input ->
            PDDocument.load(input).use { document ->
                val pageCount = document.numberOfPages
                if (pageCount <= 0) throw PdfNoTextException()

                val pagesRead = minOf(pageCount, MAX_PAGES)
                val stripper = PDFTextStripper().apply {
                    startPage = 1
                    endPage = pagesRead
                }
                val text = stripper.getText(document)
                if (text.isBlank()) throw PdfNoTextException()

                PdfText(text = text, pageCount = pageCount, pagesRead = pagesRead)
            }
        } ?: throw IOException("Could not open the PDF.")
    }

    internal fun initOnce(context: Context) {
        if (initialized) return
        synchronized(this) {
            if (initialized) return
            PDFBoxResourceLoader.init(context.applicationContext)
            initialized = true
        }
    }
}
