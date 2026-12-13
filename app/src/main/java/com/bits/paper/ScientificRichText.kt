package com.bits.paper

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.IntrinsicMeasurable
import androidx.compose.ui.layout.IntrinsicMeasureScope
import androidx.compose.ui.layout.Layout
import androidx.compose.ui.layout.Measurable
import androidx.compose.ui.layout.MeasurePolicy
import androidx.compose.ui.layout.MeasureResult
import androidx.compose.ui.layout.MeasureScope
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.BaselineShift
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.Constraints
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import com.bits.paper.rag.InlineSpan
import com.bits.paper.rag.MathNode
import com.bits.paper.rag.MatrixBracket
import com.bits.paper.rag.RichBlock
import com.bits.paper.rag.ScientificMathParser
import com.bits.paper.rag.ScriptLevel

/**
 * Renders scientific LLM output (Markdown headings, bold/italic/code, bullet lists, inline math,
 * 2D stacked fractions, radicals with vinculum overbars, and aligned 2D matrices) natively in
 * Jetpack Compose with zero WebViews and smooth 60 FPS token streaming.
 */
@Composable
fun ScientificRichText(
    text: String,
    modifier: Modifier = Modifier,
    style: TextStyle = MaterialTheme.typography.bodyMedium,
    color: Color = Color.Unspecified,
) {
    val resolvedColor = if (color != Color.Unspecified) color else MaterialTheme.colorScheme.onSurface
    val codeBg = MaterialTheme.colorScheme.surface.copy(alpha = 0.65f)
    val eqCardBg = MaterialTheme.colorScheme.surface.copy(alpha = 0.55f)
    val blocks = remember(text) { ScientificMathParser.parseBlocks(text) }

    if (blocks.isEmpty()) {
        Text(text = text, style = style, color = resolvedColor, modifier = modifier)
        return
    }

    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        for (block in blocks) {
            when (block) {
                is RichBlock.Heading -> {
                    val headingStyle = when (block.level) {
                        1 -> MaterialTheme.typography.titleMedium
                        2 -> MaterialTheme.typography.titleSmall
                        else -> style.copy(fontWeight = FontWeight.Bold)
                    }
                    RichInlineContent(
                        spans = block.spans,
                        style = headingStyle.copy(fontWeight = FontWeight.Bold),
                        color = resolvedColor,
                        codeBg = codeBg,
                    )
                }

                is RichBlock.Paragraph -> {
                    RichInlineContent(
                        spans = block.spans,
                        style = style,
                        color = resolvedColor,
                        codeBg = codeBg,
                    )
                }

                is RichBlock.BulletItem -> {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = (block.indentLevel * 12).dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Text(
                            text = block.marker,
                            style = style.copy(fontWeight = FontWeight.SemiBold),
                            color = resolvedColor,
                        )
                        Box(modifier = Modifier.weight(1f)) {
                            RichInlineContent(
                                spans = block.spans,
                                style = style,
                                color = resolvedColor,
                                codeBg = codeBg,
                            )
                        }
                    }
                }

                is RichBlock.DisplayEquation -> {
                    DisplayEquationCard(
                        node = block.node,
                        equationTag = block.equationTag,
                        baseFontSize = if (style.fontSize != TextUnit.Unspecified) style.fontSize else 14.sp,
                        color = resolvedColor,
                        backgroundColor = eqCardBg,
                    )
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun RichInlineContent(
    spans: List<InlineSpan>,
    style: TextStyle,
    color: Color,
    codeBg: Color,
) {
    val has2D = spans.any { it is InlineSpan.Inline2DMath }
    if (!has2D) {
        val annotated = remember(spans, codeBg) {
            buildAnnotatedFromTextSpans(spans.filterIsInstance<InlineSpan.Text>(), codeBg)
        }
        Text(
            text = annotated,
            style = style,
            color = color,
        )
        return
    }

    // Mixed prose + inline 2D fractions or compact matrices on the same flowing line
    val baseSize = if (style.fontSize != TextUnit.Unspecified) style.fontSize else 14.sp
    val segments = remember(spans) { groupMixedInlineSegments(spans) }
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(3.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
        itemVerticalAlignment = Alignment.CenterVertically,
    ) {
        for (seg in segments) {
            when (seg) {
                is MixedSegment.TextGroup -> {
                    val annotated = remember(seg.items, codeBg) {
                        buildAnnotatedFromTextSpans(seg.items, codeBg)
                    }
                    Text(
                        text = annotated,
                        style = style,
                        color = color,
                    )
                }
                is MixedSegment.Math2D -> {
                    MathNodeView(
                        node = seg.node,
                        fontSize = baseSize,
                        color = color,
                    )
                }
            }
        }
    }
}

private sealed interface MixedSegment {
    data class TextGroup(val items: List<InlineSpan.Text>) : MixedSegment
    data class Math2D(val node: MathNode) : MixedSegment
}

private fun groupMixedInlineSegments(spans: List<InlineSpan>): List<MixedSegment> {
    val out = mutableListOf<MixedSegment>()
    val textBuf = mutableListOf<InlineSpan.Text>()
    fun flushText() {
        if (textBuf.isEmpty()) return
        // Split text chunks on spaces around 2D widgets so long prose still wraps naturally in FlowRow
        val words = splitTextSpansIntoFlowWords(textBuf)
        out.addAll(words)
        textBuf.clear()
    }
    for (sp in spans) {
        when (sp) {
            is InlineSpan.Text -> textBuf += sp
            is InlineSpan.Inline2DMath -> {
                flushText()
                out += MixedSegment.Math2D(sp.node)
            }
        }
    }
    flushText()
    return out
}

private fun splitTextSpansIntoFlowWords(items: List<InlineSpan.Text>): List<MixedSegment.TextGroup> {
    val groups = mutableListOf<MixedSegment.TextGroup>()
    var current = mutableListOf<InlineSpan.Text>()
    for (item in items) {
        if (item.script != ScriptLevel.NORMAL || item.monospace || !item.text.contains(' ')) {
            current += item
            continue
        }
        val parts = item.text.split(' ')
        parts.forEachIndexed { idx, part ->
            if (part.isNotEmpty()) {
                current += item.copy(text = part)
            }
            if (idx < parts.lastIndex && current.isNotEmpty()) {
                groups += MixedSegment.TextGroup(current)
                current = mutableListOf()
            }
        }
    }
    if (current.isNotEmpty()) {
        groups += MixedSegment.TextGroup(current)
    }
    return groups
}

private fun buildAnnotatedFromTextSpans(
    spans: List<InlineSpan.Text>,
    codeBg: Color,
): AnnotatedString = buildAnnotatedString {
    for (sp in spans) {
        val spanStyle = SpanStyle(
            fontWeight = if (sp.bold) FontWeight.Bold else null,
            fontStyle = if (sp.italic) FontStyle.Italic else null,
            fontFamily = when {
                sp.monospace -> FontFamily.Monospace
                sp.italic -> FontFamily.Serif
                else -> null
            },
            background = if (sp.monospace) codeBg else Color.Unspecified,
            fontSize = when (sp.script) {
                ScriptLevel.NORMAL -> if (sp.monospace) 0.92.em else TextUnit.Unspecified
                ScriptLevel.SUPERSCRIPT, ScriptLevel.SUBSCRIPT -> 0.75.em
            },
            baselineShift = when (sp.script) {
                ScriptLevel.NORMAL -> null
                ScriptLevel.SUPERSCRIPT -> BaselineShift(0.28f)
                ScriptLevel.SUBSCRIPT -> BaselineShift(-0.20f)
            },
        )
        withStyle(spanStyle) {
            append(sp.text)
        }
    }
}

// =============================================================================
// Native Jetpack Compose 2D Math Typesetting Engine
// =============================================================================

@Composable
private fun DisplayEquationCard(
    node: MathNode,
    equationTag: String?,
    baseFontSize: TextUnit,
    color: Color,
    backgroundColor: Color,
) {
    Surface(
        shape = MaterialTheme.shapes.small,
        color = backgroundColor,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState())
                .padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            MathNodeView(
                node = node,
                fontSize = baseFontSize * 1.05f,
                color = color,
            )
            if (!equationTag.isNullOrBlank()) {
                Text(
                    text = equationTag,
                    fontSize = baseFontSize * 0.92f,
                    color = color.copy(alpha = 0.75f),
                    modifier = Modifier.padding(start = 12.dp),
                )
            }
        }
    }
}

@Composable
fun MathNodeView(
    node: MathNode,
    fontSize: TextUnit,
    color: Color,
) {
    when (node) {
        is MathNode.TextRun -> {
            Text(
                text = node.text,
                fontSize = fontSize,
                color = color,
                fontStyle = if (node.italic) FontStyle.Italic else FontStyle.Normal,
                fontWeight = if (node.bold) FontWeight.Bold else FontWeight.Normal,
                fontFamily = if (node.italic) FontFamily.Serif else FontFamily.Default,
                maxLines = 1,
            )
        }

        is MathNode.Row -> {
            Row(verticalAlignment = Alignment.CenterVertically) {
                for (child in node.children) {
                    MathNodeView(node = child, fontSize = fontSize, color = color)
                }
            }
        }

        is MathNode.Fraction -> {
            val childFontSize = (fontSize.value * 0.86f).coerceAtLeast(10f).sp
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .padding(horizontal = 3.dp)
                    .width(IntrinsicSize.Max),
            ) {
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier.padding(horizontal = 2.dp),
                ) {
                    MathNodeView(node = node.numerator, fontSize = childFontSize, color = color)
                }
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 1.5.dp)
                        .height(1.15.dp)
                        .background(color.copy(alpha = 0.88f)),
                )
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier.padding(horizontal = 2.dp),
                ) {
                    MathNodeView(node = node.denominator, fontSize = childFontSize, color = color)
                }
            }
        }

        is MathNode.Sqrt -> {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (node.index != null) {
                    Box(modifier = Modifier.padding(bottom = 6.dp)) {
                        MathNodeView(
                            node = node.index,
                            fontSize = (fontSize.value * 0.65f).coerceAtLeast(8.5f).sp,
                            color = color,
                        )
                    }
                }
                Box(
                    modifier = Modifier
                        .padding(horizontal = 1.dp)
                        .drawBehind {
                            val strokePx = 1.25.dp.toPx()
                            val hookW = 8.5.dp.toPx()
                            val topY = 1.5.dp.toPx()
                            val botY = size.height - 1.dp.toPx()
                            val midY = topY + (botY - topY) * 0.58f
                            val path = Path().apply {
                                moveTo(0f, midY)
                                lineTo(hookW * 0.25f, midY - 1.5.dp.toPx())
                                lineTo(hookW * 0.55f, botY)
                                lineTo(hookW, topY)
                                lineTo(size.width, topY)
                            }
                            drawPath(
                                path = path,
                                color = color.copy(alpha = 0.9f),
                                style = Stroke(
                                    width = strokePx,
                                    cap = StrokeCap.Round,
                                    join = StrokeJoin.Round,
                                ),
                            )
                        }
                        .padding(start = 9.5.dp, top = 3.dp, end = 2.dp, bottom = 1.dp),
                ) {
                    MathNodeView(node = node.radicand, fontSize = fontSize, color = color)
                }
            }
        }

        is MathNode.SubSup -> {
            val isBigOp = node.base is MathNode.TextRun && node.base.text.trim() in setOf("∑", "∏", "∫")
            val scriptSize = (fontSize.value * 0.72f).coerceAtLeast(9f).sp
            if (isBigOp && (node.sub != null || node.sup != null)) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier.padding(horizontal = 2.dp),
                ) {
                    node.sup?.let { MathNodeView(it, scriptSize, color) }
                    MathNodeView(node.base, (fontSize.value * 1.25f).sp, color)
                    node.sub?.let { MathNodeView(it, scriptSize, color) }
                }
            } else {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    MathNodeView(node = node.base, fontSize = fontSize, color = color)
                    when {
                        node.sup != null && node.sub != null -> {
                            Column(
                                horizontalAlignment = Alignment.Start,
                                verticalArrangement = Arrangement.spacedBy(0.dp),
                                modifier = Modifier.padding(start = 1.dp),
                            ) {
                                MathNodeView(node = node.sup, fontSize = scriptSize, color = color)
                                MathNodeView(node = node.sub, fontSize = scriptSize, color = color)
                            }
                        }
                        node.sup != null -> {
                            Box(modifier = Modifier.padding(start = 0.5.dp, bottom = (fontSize.value * 0.42f).dp)) {
                                MathNodeView(node = node.sup, fontSize = scriptSize, color = color)
                            }
                        }
                        node.sub != null -> {
                            Box(modifier = Modifier.padding(start = 0.5.dp, top = (fontSize.value * 0.42f).dp)) {
                                MathNodeView(node = node.sub, fontSize = scriptSize, color = color)
                            }
                        }
                    }
                }
            }
        }

        is MathNode.Delimited -> {
            if (!ScientificMathParser.requires2DLayout(node.body)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (node.left.isNotEmpty()) {
                        Text(node.left, fontSize = fontSize, color = color)
                    }
                    MathNodeView(node.body, fontSize, color)
                    if (node.right.isNotEmpty()) {
                        Text(node.right, fontSize = fontSize, color = color)
                    }
                }
            } else {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.height(IntrinsicSize.Min),
                ) {
                    if (node.left.isNotEmpty()) {
                        StretchyDelimiterCanvas(symbol = node.left, isLeft = true, color = color)
                    }
                    Box(modifier = Modifier.padding(horizontal = 1.dp, vertical = 1.dp)) {
                        MathNodeView(node = node.body, fontSize = fontSize, color = color)
                    }
                    if (node.right.isNotEmpty()) {
                        StretchyDelimiterCanvas(symbol = node.right, isLeft = false, color = color)
                    }
                }
            }
        }

        is MathNode.Matrix -> {
            val cellSize = (fontSize.value * 0.90f).coerceAtLeast(10f).sp
            val (leftSym, rightSym) = when (node.bracket) {
                MatrixBracket.PAREN -> "(" to ")"
                MatrixBracket.SQUARE -> "[" to "]"
                MatrixBracket.CURLY -> "{" to "}"
                MatrixBracket.PIPE -> "|" to "|"
                MatrixBracket.DOUBLE_PIPE -> "∥" to "∥"
                MatrixBracket.NONE -> "" to ""
            }
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .padding(horizontal = 2.dp)
                    .height(IntrinsicSize.Min),
            ) {
                if (leftSym.isNotEmpty()) {
                    StretchyDelimiterCanvas(symbol = leftSym, isLeft = true, color = color)
                }
                AlignedMatrixGrid(
                    rowCount = node.rows.size,
                    colCount = node.rows.firstOrNull()?.size ?: 1,
                    hGap = 8.dp,
                    vGap = 2.dp,
                    modifier = Modifier.padding(horizontal = 3.dp, vertical = 2.dp),
                ) {
                    for (row in node.rows) {
                        for (cell in row) {
                            Box(contentAlignment = Alignment.Center) {
                                MathNodeView(node = cell, fontSize = cellSize, color = color)
                            }
                        }
                    }
                }
                if (rightSym.isNotEmpty()) {
                    StretchyDelimiterCanvas(symbol = rightSym, isLeft = false, color = color)
                }
            }
        }
    }
}

@Composable
private fun StretchyDelimiterCanvas(
    symbol: String,
    isLeft: Boolean,
    color: Color,
) {
    val widthDp = if (symbol == "∥") 7.dp else 6.dp
    Canvas(
        modifier = Modifier
            .width(widthDp)
            .fillMaxHeight()
            .padding(vertical = 1.dp),
    ) {
        val stroke = 1.25.dp.toPx()
        val w = size.width
        val h = size.height
        val drawColor = color.copy(alpha = 0.88f)
        when (symbol) {
            "(", ")" -> {
                val openLeft = symbol == "("
                val edgeX = if (openLeft) w * 0.85f else w * 0.15f
                val ctrlX = if (openLeft) -w * 0.15f else w * 1.15f
                val path = Path().apply {
                    moveTo(edgeX, 0f)
                    cubicTo(ctrlX, h * 0.22f, ctrlX, h * 0.78f, edgeX, h)
                }
                drawPath(path, drawColor, style = Stroke(width = stroke, cap = StrokeCap.Round))
            }
            "[", "]" -> {
                val openLeft = symbol == "["
                val spineX = if (openLeft) w * 0.22f else w * 0.78f
                val tipX = if (openLeft) w * 0.88f else w * 0.12f
                val path = Path().apply {
                    moveTo(tipX, stroke * 0.5f)
                    lineTo(spineX, stroke * 0.5f)
                    lineTo(spineX, h - stroke * 0.5f)
                    lineTo(tipX, h - stroke * 0.5f)
                }
                drawPath(path, drawColor, style = Stroke(width = stroke, cap = StrokeCap.Square))
            }
            "{", "}" -> {
                val openLeft = symbol == "{"
                val tipX = if (openLeft) w * 0.85f else w * 0.15f
                val spineX = w * 0.5f
                val midTipX = if (openLeft) w * 0.12f else w * 0.88f
                val path = Path().apply {
                    moveTo(tipX, 0f)
                    lineTo(spineX, h * 0.08f)
                    lineTo(spineX, h * 0.44f)
                    lineTo(midTipX, h * 0.5f)
                    lineTo(spineX, h * 0.56f)
                    lineTo(spineX, h * 0.92f)
                    lineTo(tipX, h)
                }
                drawPath(path, drawColor, style = Stroke(width = stroke, cap = StrokeCap.Round, join = StrokeJoin.Round))
            }
            "∥" -> {
                val x1 = w * 0.30f
                val x2 = w * 0.70f
                drawLine(drawColor, Offset(x1, 0f), Offset(x1, h), strokeWidth = stroke)
                drawLine(drawColor, Offset(x2, 0f), Offset(x2, h), strokeWidth = stroke)
            }
            else -> {
                val x = if (isLeft) w * 0.55f else w * 0.45f
                drawLine(drawColor, Offset(x, 0f), Offset(x, h), strokeWidth = stroke)
            }
        }
    }
}

/**
 * Column-aligned 2D matrix grid with full intrinsic measurement support so surrounding
 * [StretchyDelimiterCanvas] parentheses/brackets size to the exact pixel height of the matrix.
 */
@Composable
private fun AlignedMatrixGrid(
    rowCount: Int,
    colCount: Int,
    hGap: Dp,
    vGap: Dp,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit,
) {
    val safeRows = rowCount.coerceAtLeast(1)
    val safeCols = colCount.coerceAtLeast(1)
    val policy = remember(safeRows, safeCols, hGap, vGap) {
        object : MeasurePolicy {
            override fun MeasureScope.measure(
                measurables: List<Measurable>,
                constraints: Constraints,
            ): MeasureResult {
                val hGapPx = hGap.roundToPx()
                val vGapPx = vGap.roundToPx()
                val loose = Constraints()
                val placeables = measurables.map { it.measure(loose) }

                val colWidths = IntArray(safeCols)
                val rowHeights = IntArray(safeRows)
                for (r in 0 until safeRows) {
                    for (c in 0 until safeCols) {
                        val idx = r * safeCols + c
                        if (idx < placeables.size) {
                            val p = placeables[idx]
                            if (p.width > colWidths[c]) colWidths[c] = p.width
                            if (p.height > rowHeights[r]) rowHeights[r] = p.height
                        }
                    }
                }
                val totalW = colWidths.sum() + hGapPx * (safeCols - 1)
                val totalH = rowHeights.sum() + vGapPx * (safeRows - 1)

                return layout(totalW.coerceAtLeast(1), totalH.coerceAtLeast(1)) {
                    var y = 0
                    for (r in 0 until safeRows) {
                        var x = 0
                        for (c in 0 until safeCols) {
                            val idx = r * safeCols + c
                            if (idx < placeables.size) {
                                val p = placeables[idx]
                                val cellX = x + (colWidths[c] - p.width) / 2
                                val cellY = y + (rowHeights[r] - p.height) / 2
                                p.placeRelative(cellX, cellY)
                            }
                            x += colWidths[c] + hGapPx
                        }
                        y += rowHeights[r] + vGapPx
                    }
                }
            }

            override fun IntrinsicMeasureScope.minIntrinsicHeight(
                measurables: List<IntrinsicMeasurable>,
                width: Int,
            ): Int = computeIntrinsicHeight(measurables, width)

            override fun IntrinsicMeasureScope.maxIntrinsicHeight(
                measurables: List<IntrinsicMeasurable>,
                width: Int,
            ): Int = computeIntrinsicHeight(measurables, width)

            private fun IntrinsicMeasureScope.computeIntrinsicHeight(
                measurables: List<IntrinsicMeasurable>,
                width: Int,
            ): Int {
                val vGapPx = vGap.roundToPx()
                val rowHeights = IntArray(safeRows)
                for (r in 0 until safeRows) {
                    for (c in 0 until safeCols) {
                        val idx = r * safeCols + c
                        if (idx < measurables.size) {
                            val h = measurables[idx].maxIntrinsicHeight(width)
                            if (h > rowHeights[r]) rowHeights[r] = h
                        }
                    }
                }
                return rowHeights.sum() + vGapPx * (safeRows - 1)
            }

            override fun IntrinsicMeasureScope.minIntrinsicWidth(
                measurables: List<IntrinsicMeasurable>,
                height: Int,
            ): Int = computeIntrinsicWidth(measurables, height)

            override fun IntrinsicMeasureScope.maxIntrinsicWidth(
                measurables: List<IntrinsicMeasurable>,
                height: Int,
            ): Int = computeIntrinsicWidth(measurables, height)

            private fun IntrinsicMeasureScope.computeIntrinsicWidth(
                measurables: List<IntrinsicMeasurable>,
                height: Int,
            ): Int {
                val hGapPx = hGap.roundToPx()
                val colWidths = IntArray(safeCols)
                for (r in 0 until safeRows) {
                    for (c in 0 until safeCols) {
                        val idx = r * safeCols + c
                        if (idx < measurables.size) {
                            val w = measurables[idx].maxIntrinsicWidth(height)
                            if (w > colWidths[c]) colWidths[c] = w
                        }
                    }
                }
                return colWidths.sum() + hGapPx * (safeCols - 1)
            }
        }
    }

    Layout(
        content = content,
        modifier = modifier,
        measurePolicy = policy,
    )
}
