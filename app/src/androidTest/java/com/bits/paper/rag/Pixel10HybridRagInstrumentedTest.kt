package com.bits.paper.rag

import android.os.Build
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.bits.paper.ModelDownloader
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import java.io.File
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Pixel10HybridRagInstrumentedTest {

    @Test
    fun benchmarkParentChildChunkingSqliteAndHybridRetrievalOnPixel10() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val mdFile = File(context.filesDir, "pixel10_out/document.md")
        assumeTrue("Run Pixel10PdfMarkdownInstrumentedTest first to produce ${mdFile.absolutePath}", mdFile.isFile)

        val markdown = mdFile.readText(Charsets.UTF_8)

        // 1. Structure-Aware Parent-Child Markdown Chunking
        val tChunkStart = SystemClock.elapsedRealtime()
        val tree = MarkdownDocumentChunker().chunk(markdown, docId = "1706.03762")
        val chunkMs = SystemClock.elapsedRealtime() - tChunkStart

        val proseCount = tree.chunks.count { it.kind == ChunkKind.PROSE }
        val tableCount = tree.chunks.count { it.kind == ChunkKind.TABLE }
        val figCount = tree.chunks.count { it.kind == ChunkKind.FIGURE }

        // 2. Embed chunks with EmbeddingGemma 2 (Matryoshka 256-dim); download if absent
        val extDir = context.getExternalFilesDir(null)
        val embedderTarget = extDir?.let { File(it, ModelDownloader.EMBEDDER_FILE_NAME) }
            ?: File(context.filesDir, "models/${ModelDownloader.EMBEDDER_FILE_NAME}").apply { parentFile?.mkdirs() }
        if (embedderTarget.length() != ModelDownloader.EMBEDDER_EXACT_BYTES) {
            try {
                runBlocking {
                    ModelDownloader.download(
                        url = ModelDownloader.EMBEDDER_URL,
                        partial = File(embedderTarget.parentFile, embedderTarget.name + ".part"),
                        destination = embedderTarget,
                        minimumBytes = ModelDownloader.EMBEDDER_MIN_BYTES,
                    ) { _, _ -> }
                }
            } catch (e: Exception) {
                Log.w("Pixel10RagBench", "Embedder download skipped/failed: ${e.message}")
            }
        }
        val embedderFile = embedderTarget.takeIf { it.isFile && it.length() >= ModelDownloader.EMBEDDER_MIN_BYTES }

        var embedLoadMs = -1L
        var embedTotalMs = -1L
        var vectors: List<FloatArray>? = null
        var embedEngine: EmbeddingEngine? = null

        if (embedderFile != null) {
            val tLoad = SystemClock.elapsedRealtime()
            val cfg = EmbeddingEngineConfig(
                modelPath = embedderFile.absolutePath,
                backend = Backend.GPU(),
                cacheDir = context.cacheDir.path,
            )
            embedEngine = EmbeddingEngine(cfg).also { it.initialize() }
            embedLoadMs = SystemClock.elapsedRealtime() - tLoad

            val tEmb = SystemClock.elapsedRealtime()
            val vecs = ArrayList<FloatArray>(tree.chunks.size)
            for (ch in tree.chunks) {
                val raw = embedEngine.computeEmbedding(
                    listOf(InputData.Text("task: search result | text: " + ch.textForEmbedding(maxChars = 1800))),
                    EmbeddingOptions(normalize = true),
                ).embedding
                vecs += Matryoshka.truncateAndNormalize(raw, Matryoshka.DEFAULT_DIM)
            }
            embedTotalMs = SystemClock.elapsedRealtime() - tEmb
            vectors = vecs
        }

        try {
            // 3. Build Hybrid Index & test SQLite round-trip persistence
            val tIdxStart = SystemClock.elapsedRealtime()
            val builtIndex = HybridDocumentIndex(tree, vectors)
            val idxBuildMs = SystemClock.elapsedRealtime() - tIdxStart

            val tSaveStart = SystemClock.elapsedRealtime()
            SqliteHybridStore(context, "pixel10_bench_rag.db").use { store ->
                store.save(builtIndex, mdFile.parentFile!!.absolutePath)
            }
            val sqlSaveMs = SystemClock.elapsedRealtime() - tSaveStart

            val tReloadStart = SystemClock.elapsedRealtime()
            val reloaded = SqliteHybridStore(context, "pixel10_bench_rag.db").use { store ->
                store.load("1706.03762")
            }!!
            val sqlLoadMs = SystemClock.elapsedRealtime() - tReloadStart
            val index = reloaded.first
            assertEquals(tree.chunks.size, index.tree.chunks.size)
            assertEquals(vectors != null, index.hasDenseEmbeddings)

            // 4. Evaluate 10 real scientific queries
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

            val queryEmbedTimes = mutableListOf<Long>()
            val querySearchTimes = mutableListOf<Long>()
            var hits = 0
            val perQueryLog = StringBuilder()

            for ((q, expected) in queries) {
                val qVec = if (embedEngine != null) {
                    val tQE = SystemClock.elapsedRealtime()
                    val v = embedEngine.computeEmbedding(
                        listOf(InputData.Text("task: search query | text: $q")),
                        EmbeddingOptions(normalize = true),
                    ).embedding
                    queryEmbedTimes += (SystemClock.elapsedRealtime() - tQE)
                    v
                } else {
                    null
                }
                val tQS = SystemClock.elapsedRealtime()
                val ctx = index.retrieve(q, qVec, topK = 4)
                querySearchTimes += (SystemClock.elapsedRealtime() - tQS)

                val ok = ctx.expandedContextText.contains(expected, ignoreCase = true) ||
                    (ctx.figureAssetPath != null && ctx.figureAssetPath.contains(expected))
                if (ok) hits++
                perQueryLog.appendLine(
                    "  [${if (ok) "PASS" else "FAIL"}] '$q' -> ${ctx.citationLabel} " +
                        "(top=${ctx.hits.first().chunk.kind}, bm25#${ctx.hits.first().bm25Rank}, " +
                        "dense#${ctx.hits.first().denseRank}, fig=${ctx.figureAssetPath})"
                )
            }

            val memInfo = Debug.MemoryInfo()
            Debug.getMemoryInfo(memInfo)
            val vecBytes = (vectors?.size ?: 0) * Matryoshka.DEFAULT_DIM * 4

            val report = buildString {
                appendLine("=== Pixel 10 On-Device Hybrid RAG Benchmark ===")
                appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}), API ${Build.VERSION.SDK_INT}")
                appendLine("Document: 1706.03762 (${tree.pageCount} pages)")
                appendLine("Parent sections: ${tree.sections.size}")
                appendLine("Child chunks: ${tree.chunks.size} (prose=$proseCount, table=$tableCount, figure=$figCount)")
                appendLine("Chunking ms: $chunkMs")
                appendLine("BM25 build ms: $idxBuildMs")
                appendLine("Dense embedder present: ${embedderFile != null} (${embedderFile?.name ?: "BM25-only"})")
                if (embedderFile != null) {
                    appendLine("EmbeddingGemma 2 load ms: $embedLoadMs")
                    appendLine("EmbeddingGemma 2 embed ${tree.chunks.size} chunks ms: $embedTotalMs (avg=${embedTotalMs / tree.chunks.size} ms/chunk)")
                    appendLine("Matryoshka 256d vector footprint: ${vecBytes / 1024} KB ($vecBytes bytes)")
                    appendLine("Query embed avg ms: ${queryEmbedTimes.average().toLong()} ($queryEmbedTimes)")
                }
                appendLine("SQLite save ms: $sqlSaveMs | reload ms: $sqlLoadMs")
                appendLine("Hybrid search (BM25+256d+RRF+expand) avg ms: ${"%.2f".format(querySearchTimes.average())} ($querySearchTimes)")
                appendLine("Accuracy: $hits/${queries.size}")
                appendLine("Memory totalPss: ~${memInfo.totalPss / 1024} MB (native ~${memInfo.nativePss / 1024} MB)")
                appendLine("Per-query results:")
                append(perQueryLog)
            }
            File(context.filesDir, "pixel10_rag_metrics.txt").writeText(report, Charsets.UTF_8)
            Log.i("Pixel10RagBench", report)

            assertTrue("Expected >= 9/10 retrieval accuracy (got $hits/${queries.size}):\n$report", hits >= 9)
        } finally {
            embedEngine?.close()
        }
    }

    @Test
    fun sqliteLibraryCrudAndSummaryPersistenceOnPixel10() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dbName = "pixel10_library_test.db"
        context.deleteDatabase(dbName)

        val md = """
            <!-- page: 1 -->

            # Library Test Paper

            ## Abstract

            Testing persistent SQLite storage for offline papers.

            <!-- page: 2 -->

            ## 1 Results

            | Model | Score |
            | --- | --- |
            | Alpha | 95.2 |
        """.trimIndent()
        val tree = MarkdownDocumentChunker().chunk(md, docId = "lib_doc_1")
        val vecs = tree.chunks.map { FloatArray(Matryoshka.DEFAULT_DIM) { 1f } }
        val index = HybridDocumentIndex(tree, vecs)

        SqliteHybridStore(context, dbName).use { store ->
            store.save(index, "/tmp/lib_doc_1")
            val listed = store.listPapers()
            assertEquals(1, listed.size)
            assertEquals("Library Test Paper", listed.first().title)
            assertEquals(2, listed.first().pageCount)
            assertEquals(1, listed.first().tableCount)
            assertTrue(listed.first().hasDenseVectors)
            assertEquals(null, listed.first().summary)

            store.updateSummary("lib_doc_1", "Paper summary\nProblem: Test.\nResult: 95.2.")
            val reloaded = store.loadPaper("lib_doc_1")!!
            assertTrue(reloaded.second.summary?.contains("95.2") == true)
            assertEquals(tree.chunks.size, reloaded.first.tree.chunks.size)

            val deletedDir = store.deletePaper("lib_doc_1")
            assertEquals("/tmp/lib_doc_1", deletedDir)
            assertTrue(store.listPapers().isEmpty())
        }
        context.deleteDatabase(dbName)
    }
}
