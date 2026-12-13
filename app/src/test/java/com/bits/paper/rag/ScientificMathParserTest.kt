package com.bits.paper.rag

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScientificMathParserTest {

    @Test
    fun attentionEquationPromotesToDisplayEquationWithTagAndNoRawLatex() {
        val raw = $$$"""
            Scaled Dot-Product Attention computes the output as $\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$ (1), where $Q$, $K$, and $V$ are matrices of dimension $d_k$ and $d_v$.
        """.trimIndent()

        val blocks = ScientificMathParser.parseBlocks(raw)
        assertEquals(3, blocks.size)
        assertTrue(blocks[0] is RichBlock.Paragraph)
        assertTrue(blocks[1] is RichBlock.DisplayEquation)
        assertTrue(blocks[2] is RichBlock.Paragraph)

        val eq = blocks[1] as RichBlock.DisplayEquation
        assertEquals("(1)", eq.equationTag)

        val plain = ScientificMathParser.toPlainReadableText(raw)
        assertFalse("No raw backslash commands should remain: $plain", plain.contains("\\"))
        assertFalse("No raw dollar delimiters should remain: $plain", plain.contains("$"))
        assertTrue(plain.contains("Attention(Q, K, V)"))
        assertTrue(plain.contains("softmax"))
        assertTrue(plain.contains("√"))
    }

    @Test
    fun inlineMathFlattensTo1DSubscriptsSuperscriptsGreekAndOperators() {
        val raw = $$$"""
            Suppose $Q = [1, 2]$, $B \in \mathbb{R}^{d \times r}$, $\hat{m}_t$, and $\beta_2^t = 0.999$. Then $(1 \times 3) + (2 \times 4) = 11$, and $\tex{Attention}(Q, K, V)$ works cleanly.
        """.trimIndent()

        val blocks = ScientificMathParser.parseBlocks(raw)
        assertEquals(1, blocks.size)
        val para = blocks[0] as RichBlock.Paragraph
        assertFalse("Simple inline math must render as native 1D AnnotatedString without 2D FlowRow", para.has2DMath)

        val textSpans = para.spans.filterIsInstance<InlineSpan.Text>()
        assertTrue(textSpans.any { it.script == ScriptLevel.SUBSCRIPT && it.text.contains("2") })
        assertTrue(textSpans.any { it.script == ScriptLevel.SUPERSCRIPT && it.text.contains("×") })
        assertTrue(textSpans.any { it.text.contains("ℝ") })
        assertTrue(textSpans.any { it.text.contains("β") })
        assertTrue(textSpans.any { it.text.contains("Attention") })

        val plain = ScientificMathParser.toPlainReadableText(raw)
        assertFalse(plain.contains("\\"))
        assertFalse(plain.contains("$"))
        assertTrue(plain.contains("(1 × 3) + (2 × 4) = 11"))
    }

    @Test
    fun multilineMatricesAndFractionsParseIntoAligned2DAstNodes() {
        val raw = $$$"""
            Let $K = \begin{pmatrix}
            3 & 4 \\
            5 & 6
            \end{pmatrix}$ and $V = \begin{bmatrix} 10 \\ 20 \end{bmatrix}$.
        """.trimIndent()

        val blocks = ScientificMathParser.parseBlocks(raw)
        assertEquals(1, blocks.size)
        val para = blocks[0] as RichBlock.Paragraph
        assertTrue(para.has2DMath)

        val math2d = para.spans.filterIsInstance<InlineSpan.Inline2DMath>()
        assertEquals(2, math2d.size)

        val firstRow = math2d[0].node as MathNode.Row
        val kMatrix = firstRow.children.filterIsInstance<MathNode.Matrix>().single()
        assertEquals(MatrixBracket.PAREN, kMatrix.bracket)
        assertEquals(2, kMatrix.rows.size)
        assertEquals(2, kMatrix.rows[0].size)

        val secondRow = math2d[1].node as MathNode.Row
        val vMatrix = secondRow.children.filterIsInstance<MathNode.Matrix>().single()
        assertEquals(MatrixBracket.SQUARE, vMatrix.bracket)
        assertEquals(2, vMatrix.rows.size)
        assertEquals(1, vMatrix.rows[0].size)
    }

    @Test
    fun partialMidStreamLatexNeverThrowsOrLeaksBackslashes() {
        val partials = listOf(
            $$$"""Computing $\text{Attention}(Q, K""",
            $$$"""Formula: $\frac{Q K^T}{\sqrt{d_""",
            $$$"""Matrix: $K = \begin{pmatrix} 1 & 2 \\ 3""",
            $$$"""Display: $$E[v_t] = E[g_t^2] \cdot (1 - \beta_""",
        )
        for (partial in partials) {
            val blocks = ScientificMathParser.parseBlocks(partial)
            assertNotNull(blocks)
            assertTrue("Expected non-empty blocks for '$partial'", blocks.isNotEmpty())
            val plain = ScientificMathParser.toPlainReadableText(partial)
            assertFalse("Leaked raw backslash in '$plain'", plain.contains("\\"))
            assertFalse("Leaked raw dollar in '$plain'", plain.contains("$"))
        }
    }
}
