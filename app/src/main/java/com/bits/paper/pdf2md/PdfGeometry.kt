package com.bits.paper.pdf2md

import kotlin.math.max
import kotlin.math.min

/**
 * Bounding rectangle in PDF points (1/72 inch), bottom-left origin:
 * x0 < x1 (left to right), y0 < y1 (bottom to top).
 */
data class PdfRect(
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float,
) {
    val width: Float get() = max(0f, x1 - x0)
    val height: Float get() = max(0f, y1 - y0)
    val cx: Float get() = (x0 + x1) / 2f
    val cy: Float get() = (y0 + y1) / 2f
    val area: Float get() = width * height

    fun union(other: PdfRect): PdfRect = PdfRect(
        x0 = min(x0, other.x0),
        y0 = min(y0, other.y0),
        x1 = max(x1, other.x1),
        y1 = max(y1, other.y1),
    )

    fun expand(margin: Float): PdfRect = PdfRect(
        x0 = x0 - margin,
        y0 = y0 - margin,
        x1 = x1 + margin,
        y1 = y1 + margin,
    )

    fun intersectionArea(other: PdfRect): Float {
        val ix = max(0f, min(x1, other.x1) - max(x0, other.x0))
        val iy = max(0f, min(y1, other.y1) - max(y0, other.y0))
        return ix * iy
    }

    fun overlapFractionOfSelf(other: PdfRect): Float {
        val a = area
        return if (a <= 1e-6f) 0f else intersectionArea(other) / a
    }

    fun containsCenterOf(other: PdfRect, slack: Float = 0f): Boolean =
        other.cx in (x0 - slack)..(x1 + slack) && other.cy in (y0 - slack)..(y1 + slack)

    fun intersects(other: PdfRect, slack: Float = 0f): Boolean =
        x0 - slack <= other.x1 && x1 + slack >= other.x0 &&
            y0 - slack <= other.y1 && y1 + slack >= other.y0
}

data class PdfChar(
    val text: String,
    val rect: PdfRect,
    val fontSize: Float,
    val fontName: String = "",
    val isBold: Boolean = false,
    val isItalic: Boolean = false,
) {
    val isSpace: Boolean get() = text.isBlank()
}

data class PdfWord(
    val text: String,
    val rect: PdfRect,
    val fontSize: Float,
    val fontName: String = "",
    val isBold: Boolean = false,
    val isItalic: Boolean = false,
)

data class PdfLine(
    val text: String,
    val words: List<PdfWord>,
    val rect: PdfRect,
    val fontSize: Float,
    val isBold: Boolean,
    val isItalic: Boolean,
)

data class VectorRule(
    val rect: PdfRect,
    val isHorizontal: Boolean,
    val isVertical: Boolean,
)

enum class GraphicKind {
    RASTER_IMAGE,
    VECTOR_CLUSTER,
}

data class GraphicBox(
    val rect: PdfRect,
    val kind: GraphicKind,
)

data class OutlineNode(
    val title: String,
    val level: Int,
    val pageIndex: Int,
    val yTop: Float? = null,
)

data class PdfPageData(
    val pageIndex: Int,
    val pageNumber: Int,
    val width: Float,
    val height: Float,
    val chars: List<PdfChar>,
    val rules: List<VectorRule> = emptyList(),
    val graphics: List<GraphicBox> = emptyList(),
    val pageLabel: String? = null,
)

data class PdfDocumentData(
    val pages: List<PdfPageData>,
    val outlines: List<OutlineNode> = emptyList(),
    val title: String? = null,
)

data class ConvertedFigure(
    val pageNumber: Int,
    val indexOnPage: Int,
    val caption: String,
    val cropRect: PdfRect,
    val relativePath: String,
)

data class ConvertedTable(
    val pageNumber: Int,
    val indexOnPage: Int,
    val caption: String,
    val cropRect: PdfRect,
    val grid: TableGrid,
    val usedModel: Boolean,
)

data class ConvertedHeading(
    val pageNumber: Int,
    val level: Int,
    val title: String,
)

data class MarkdownDocument(
    val markdown: String,
    val pageCount: Int,
    val headings: List<ConvertedHeading>,
    val tables: List<ConvertedTable>,
    val figures: List<ConvertedFigure>,
)
