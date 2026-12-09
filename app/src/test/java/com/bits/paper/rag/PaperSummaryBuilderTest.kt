package com.bits.paper.rag

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PaperSummaryBuilderTest {

    private val chunker = MarkdownDocumentChunker(includeReferences = true)

    @Test
    fun filtersBoilerplateAndMergesSubsectionsIntoTopLevel() {
        val md = """
            <!-- page: 1 -->

            Provided proper attribution is provided, Google hereby grants permission.

            # Attention Is All You Need

            Ashish Vaswani, Noam Shazeer, Niki Parmar, Google Brain

            ## Abstract

            The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. We propose the Transformer, based solely on attention mechanisms.

            <!-- page: 3 -->

            ## 3 Model Architecture

            Most competitive neural sequence transduction models have an encoder-decoder structure.

            ### 3.1 Encoder and Decoder Stacks

            The encoder is composed of a stack of N = 6 identical layers, each having two sub-layers with residual connections.

            #### 3.2.1 Scaled Dot-Product Attention

            We compute the dot products of the query with all keys, divide each by square root of dk, and apply a softmax function to obtain weights on the values.

            <!-- page: 8 -->

            ## 6 Results

            We evaluate our model on WMT 2014 English-to-German and English-to-French translation benchmarks.

            ### 6.1 Machine Translation

            <table><tr><th>Model</th><th>EN-DE BLEU</th></tr><tr><td>Transformer (big)</td><td>28.4</td></tr></table>

            <!-- page: 10 -->

            ## 7 Conclusion

            In this work, we presented the Transformer, the first sequence transduction model based entirely on attention, achieving new state-of-the-art translation quality.

            ## 8 Acknowledgments

            We are grateful to Nal Kalchbrenner and Stephan Gouws for helpful discussions and feedback.

            ## References

            [1] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation.
        """.trimIndent()

        val tree = chunker.chunk(md, docId = "1706")
        val sections = PaperSummaryBuilder.prepareTopLevelSections(tree)

        val titles = sections.map { it.title }
        assertEquals(
            listOf("Abstract", "3 Model Architecture", "6 Results", "7 Conclusion"),
            titles,
        )

        // Page spans cover merged subsections
        val modelSec = sections.first { it.title == "3 Model Architecture" }
        assertEquals(3, modelSec.pageStart)
        assertTrue(modelSec.body.contains("### 3.1 Encoder and Decoder Stacks"))
        assertTrue(modelSec.body.contains("### 3.2.1 Scaled Dot-Product Attention"))

        // HTML table tags compacted while preserving numeric values
        val resultsSec = sections.first { it.title == "6 Results" }
        assertEquals(8, resultsSec.pageStart)
        assertFalse(resultsSec.body.contains("<table>"))
        assertFalse(resultsSec.body.contains("<td>"))
        assertTrue(resultsSec.body.contains("28.4"))

        // Boilerplate sections excluded
        assertFalse(titles.any { it.contains("Document", ignoreCase = true) })
        assertFalse(titles.any { it.contains("Attention Is All You Need", ignoreCase = true) })
        assertFalse(titles.any { it.contains("Acknowledgments", ignoreCase = true) })
        assertFalse(titles.any { it.contains("References", ignoreCase = true) })
    }

    @Test
    fun quickSummaryContextPrioritizesHighSignalSectionsAndHonorsBudget() {
        val longIntro = "Intro detail sentence. ".repeat(150)
        val md = """
            <!-- page: 1 -->
            # Novel Compiler Optimization Study
            ## Abstract
            We introduce a zero-overhead pass that lowers memory footprint by 42% across mobile benchmarks.
            ## 1 Introduction
            $longIntro
            <!-- page: 4 -->
            ## 2 Design
            Our IR rewriter tracks tensor liveness statically before code generation on ARM64 targets.
            <!-- page: 7 -->
            ## 3 Experimental Results
            Across 12 flagship workloads, peak RAM drops from 512 MB to 296 MB with 1.8x faster warmup.
            <!-- page: 9 -->
            ## 4 Conclusion
            Static liveness folding achieves significant memory savings without sacrificing inference latency.
        """.trimIndent()

        val tree = chunker.chunk(md, docId = "compiler")
        val ctx = PaperSummaryBuilder.buildQuickSummaryContext(tree, maxChars = 2200)

        assertTrue(ctx.length <= 2200)
        assertTrue(ctx.contains("Paper Title: Novel Compiler Optimization Study"))
        assertTrue(ctx.contains("Abstract"))
        assertTrue(ctx.contains("42%"))
        assertTrue(ctx.contains("Experimental Results"))
        assertTrue(ctx.contains("296 MB"))
        assertTrue(ctx.contains("Conclusion"))
    }

    @Test
    fun quickSummaryFallsBackOnNonStandardSectionHeadings() {
        val md = """
            <!-- page: 1 -->
            # Field Observations on Glacier Melt
            ## Alpine Measurement Sites
            Sensors deployed at 4,200 m recorded daily albedo drops of 0.14 during peak summer radiation across all valleys.
            <!-- page: 2 -->
            ## Satellite Calibration Notes
            Sentinel-2 reflectance tiles were co-registered within 1.2 meters against ground GNSS control points in the basin.
            <!-- page: 3 -->
            ## Regional Water Budget Forecast
            Catchment runoff projections indicate an earlier spring peak by 19 days under RCP 4.5 warming trajectories.
        """.trimIndent()

        val tree = chunker.chunk(md, docId = "glacier")
        val ctx = PaperSummaryBuilder.buildQuickSummaryContext(tree, maxChars = 1500)

        assertTrue(ctx.contains("Alpine Measurement Sites"))
        assertTrue(ctx.contains("Regional Water Budget Forecast"))
        assertTrue(ctx.contains("19 days"))
    }

    @Test
    fun codecRoundTripsAndSupportsLegacyPlainText() {
        val structured = StructuredPaperSummary(
            executiveSummary = "TL;DR\nAttention replaces recurrence.\n\nMain Results\n28.4 BLEU on En-De.",
            sectionNotes = listOf(
                SectionNote("Abstract", 1, 1, "- Replaces RNNs with self-attention.\n- Higher parallelism."),
                SectionNote("6 Results", 8, 9, "- 28.4 BLEU WMT14 En-De.\n- 41.8 BLEU WMT14 En-Fr."),
            ),
        )
        val encoded = PaperSummaryCodec.encode(structured)
        val decoded = PaperSummaryCodec.decode(encoded)

        assertEquals(structured.executiveSummary, decoded.executiveSummary)
        assertEquals(2, decoded.sectionNotes.size)
        assertEquals("6 Results", decoded.sectionNotes[1].title)
        assertEquals(8, decoded.sectionNotes[1].pageStart)
        assertEquals(9, decoded.sectionNotes[1].pageEnd)
        assertTrue(decoded.toPlainText().contains("Section Notes"))

        // Legacy plain-text fallback
        val legacy = PaperSummaryCodec.decode("Problem\nRecurrent models are slow.\n\nMethod\nUse attention.")
        assertEquals("Problem\nRecurrent models are slow.\n\nMethod\nUse attention.", legacy.executiveSummary)
        assertTrue(legacy.sectionNotes.isEmpty())

        // Executive summary only
        val execOnly = StructuredPaperSummary(executiveSummary = "TL;DR\nCrisp takeaway.")
        val roundTripped = PaperSummaryCodec.decode(PaperSummaryCodec.encode(execOnly))
        assertEquals("TL;DR\nCrisp takeaway.", roundTripped.executiveSummary)
        assertTrue(roundTripped.sectionNotes.isEmpty())
    }
}
