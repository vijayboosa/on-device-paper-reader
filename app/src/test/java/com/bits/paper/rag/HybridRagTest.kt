package com.bits.paper.rag

import java.io.File
import kotlin.math.abs
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class HybridRagTest {

    @Test
    fun preservesAtomicTablesFiguresBreadcrumbsAndPageNumbers() {
        val md = """
            <!-- page: 1 -->

            # Sample Paper Title

            ## Abstract

            We introduce FastNet for mobile inference.

            <!-- page: 2 -->

            ## 2 Method

            ### 2.1 Architecture

            ![Figure 1: FastNet encoder-decoder diagram.](assets/p2_fig1.png)
            *Figure 1: FastNet encoder-decoder diagram.*

            FastNet uses depthwise separable blocks. ${"Sentence explaining architecture details. ".repeat(40)}

            <!-- page: 3 -->

            ## 3 Results

            **Table 1: Accuracy comparison across devices.**

            <table>
              <tr><th rowspan="2">Model</th><th colspan="2">Score</th></tr>
              <tr><th>Dev</th><th>Test</th></tr>
              <tr><td>FastNet</td><td>91.4</td><td>92.8</td></tr>
            </table>

            FastNet beats all baselines by 3.2 points.

            ## References

            [1] Old Paper (2019).
        """.trimIndent()

        val tree = MarkdownDocumentChunker(targetChildChars = 400, overlapChars = 80).chunk(md, docId = "sample")

        // References dropped by default
        assertTrue(tree.sections.none { it.title.equals("References", ignoreCase = true) })

        // Atomic figure chunk retains assetPath, page, and breadcrumb
        val figChunks = tree.chunks.filter { it.kind == ChunkKind.FIGURE }
        assertEquals(1, figChunks.size)
        assertEquals("assets/p2_fig1.png", figChunks.first().assetPath)
        assertEquals(2, figChunks.first().pageStart)
        assertTrue(figChunks.first().contextualText.contains("[Paper: Sample Paper Title | Section: 2 Method > 2.1 Architecture | Page 2 | Type: Figure]"))

        // Atomic HTML table chunk is NEVER split and retains full <table>...</table>
        val tableChunks = tree.chunks.filter { it.kind == ChunkKind.TABLE }
        assertEquals(1, tableChunks.size)
        assertTrue(tableChunks.first().rawText.contains("<th rowspan=\"2\">Model</th>"))
        assertTrue(tableChunks.first().rawText.contains("<td>92.8</td>"))
        assertEquals(3, tableChunks.first().pageStart)

        // Sibling prev/next links form a valid chain
        assertEquals(null, tree.chunks.first().prevChunkId)
        assertEquals(null, tree.chunks.last().nextChunkId)
        for (i in 1 until tree.chunks.size) {
            assertEquals(tree.chunks[i - 1].id, tree.chunks[i].prevChunkId)
            assertEquals(tree.chunks[i].id, tree.chunks[i - 1].nextChunkId)
        }
    }

    @Test
    fun matryoshkaTruncatesAndNormalizesToUnitLength() {
        val raw768 = FloatArray(768) { i -> ((i % 13) - 6) * 0.25f }
        val vec256 = Matryoshka.truncateAndNormalize(raw768, 256)
        assertEquals(256, vec256.size)
        val norm = sqrt(vec256.sumOf { it.toDouble() * it.toDouble() }).toFloat()
        assertTrue("Expected unit norm, got $norm", abs(norm - 1f) < 1e-4f)
    }

    @Test
    fun hybridRrfCombinesExactBm25AndDenseAndSurfacesFigureAsset() {
        val md = """
            <!-- page: 1 -->

            # Demo Paper

            ## 1 Architecture

            ![Figure 1: Overall system block diagram.](assets/p1_fig1.png)
            *Figure 1: Overall system block diagram.*

            The encoder uses d_model = 512 and 8 attention heads.

            <!-- page: 2 -->

            ## 2 Results

            **Table 1: Benchmark scores.**

            | Model | BLEU | Latency |
            | --- | --- | --- |
            | ConvS2S | 40.46 | 120 ms |
            | Transformer | 41.8 | 45 ms |
        """.trimIndent()

        val tree = MarkdownDocumentChunker().chunk(md, docId = "demo")
        // Deliberately give flat/uninformative dense embeddings to verify BM25 rescues exact scientific tokens
        val dummyEmbeddings = tree.chunks.map { FloatArray(256) { if (it == 0) 1f else 0f } }
        val index = HybridDocumentIndex(tree, dummyEmbeddings)

        val tableHit = index.retrieve(
            query = "What BLEU score did ConvS2S get in Table 1?",
            queryEmbedding = FloatArray(256) { if (it == 0) 1f else 0f },
        )
        assertTrue("Expected Table 1 / 40.46 in expanded context:\n${tableHit.expandedContextText}",
            tableHit.expandedContextText.contains("40.46"))

        val figHit = index.retrieve(
            query = "Explain Figure 1 block diagram",
            queryEmbedding = FloatArray(256) { if (it == 0) 1f else 0f },
        )
        assertEquals("assets/p1_fig1.png", figHit.figureAssetPath)
    }

    @Test
    fun evaluatesTenRealScientificQueriesOnPixel10ConvertedTransformerMarkdown() {
        val repoRoot = File(System.getProperty("user.dir")).let { cwd ->
            if (File(cwd, "bench/data/1706.03762/pixel10_out/document.md").exists()) cwd else cwd.parentFile
        }
        val mdFile = File(repoRoot, "bench/data/1706.03762/pixel10_out/document.md")
        assumeTrue("Pixel 10 document.md not present", mdFile.isFile)

        val t0 = System.nanoTime()
        val tree = MarkdownDocumentChunker().chunk(mdFile.readText(), docId = "1706.03762")
        val index = HybridDocumentIndex(tree)
        val buildMs = (System.nanoTime() - t0) / 1_000_000.0

        val queries = listOf(
            "What BLEU score did Transformer big achieve on English to French?" to "41.8",
            "What BLEU score on WMT 2014 English to German?" to "28.4",
            "What is the embedding dimension dmodel?" to "512",
            "What optimizer and warmup_steps were used for training?" to "4000",
            "What does Figure 1 show about the Transformer architecture?" to "assets/p3_fig1.png",
            "What is the WSJ 23 F1 score in Table 4 for constituency parsing?" to "92.7",
            "What label smoothing value was used during training?" to "0.1",
            "What is the complexity per layer of Self-Attention in Table 1?" to "O(n2",
            "What did Table 3 show about model variations and newstest2013?" to "25.8",
            "How many P100 GPUs were used for training?" to "8 NVIDIA P100 GPUs",
        )

        var passed = 0
        val tQ0 = System.nanoTime()
        for ((q, expected) in queries) {
            val ctx = index.retrieve(q, topK = 3)
            val ok = ctx.expandedContextText.contains(expected, ignoreCase = true) ||
                (ctx.figureAssetPath != null && ctx.figureAssetPath.contains(expected))
            if (ok) passed++
            assertTrue(
                "Query failed: '$q'\nExpected '$expected' in:\n[${ctx.citationLabel}] (fig=${ctx.figureAssetPath})\n${ctx.expandedContextText.take(600)}",
                ok,
            )
        }
        val avgQueryMs = ((System.nanoTime() - tQ0) / 1_000_000.0) / queries.size

        val tables = tree.chunks.count { it.kind == ChunkKind.TABLE }
        val figs = tree.chunks.count { it.kind == ChunkKind.FIGURE }
        println(
            "HybridRAG JVM (1706.03762): ${tree.sections.size} sections, ${tree.chunks.size} chunks " +
                "($tables tables, $figs figures), build=${"%.2f".format(buildMs)} ms, " +
                "avgQuery=${"%.2f".format(avgQueryMs)} ms, accuracy=$passed/${queries.size}"
        )
        assertNotNull(tree.chunks.firstOrNull { it.kind == ChunkKind.TABLE })
        assertEquals(queries.size, passed)
    }
}
