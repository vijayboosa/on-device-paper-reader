package com.bits.paper.eval

import android.net.Uri
import android.os.Build
import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.bits.paper.ModelDownloader
import com.bits.paper.SectionSplitter
import com.bits.paper.pdf2md.AndroidPdfGeometryExtractor
import com.bits.paper.pdf2md.AndroidRegionRenderer
import com.bits.paper.pdf2md.FigureCropWriter
import com.bits.paper.pdf2md.OnnxTableStructureRunner
import com.bits.paper.pdf2md.PdfToMarkdownConverter
import com.bits.paper.pdf2md.TableStructurePredictor
import com.bits.paper.pdf2md.TatrModelStore
import com.bits.paper.rag.Bm25Index
import com.bits.paper.rag.ChunkKind
import com.bits.paper.rag.DocumentChunk
import com.bits.paper.rag.DocumentTree
import com.bits.paper.rag.HybridDocumentIndex
import com.bits.paper.rag.MarkdownDocumentChunker
import com.bits.paper.rag.Matryoshka
import com.bits.paper.rag.PaperSummaryBuilder
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class Pixel10MultiPaperEvalTest {

    /**
     * Experiment 1: Runs the on-device PDF -> Markdown pipeline across the full staged
     * multi-paper corpus (`files/eval_corpus/<paper_id>/paper.pdf`) on Pixel 10, saving
     * converted `document.md`, cropped figure PNGs in `assets/`, `detected_tables.jsonl`,
     * and `pdf2md_summary.{csv,json}`.
     */
    @Test
    fun eval01_convertCorpusPdfToMarkdown() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val corpusRoot = File(context.filesDir, "eval_corpus")
        val paperDirs = corpusRoot.listFiles { f -> f.isDirectory && File(f, "paper.pdf").isFile }
            ?.sortedBy { it.name }
            .orEmpty()
        assumeTrue("Stage corpus PDFs under ${corpusRoot.absolutePath} first", paperDirs.isNotEmpty())

        val modelFile = TatrModelStore.ensureDownloaded(context)
        assertTrue("TATR ONNX model unavailable", modelFile != null && modelFile.isFile)

        val outRoot = File(context.filesDir, "eval_out").apply { mkdirs() }
        val csv = StringBuilder(
            "paper_id,pages,headings,tables_total,tables_tatr,figures," +
                "extract_ms,onnx_load_ms,table_crop_ms,table_infer_ms,table_infer_avg_ms," +
                "fig_crop_ms,total_ms,ms_per_page,total_pss_mb,native_pss_mb\n"
        )
        val jsonArr = JSONArray()

        for (paperDir in paperDirs) {
            val paperId = paperDir.name
            val pdfFile = File(paperDir, "paper.pdf")
            val uri = Uri.fromFile(pdfFile)

            val paperOut = File(outRoot, paperId).apply {
                deleteRecursively()
                mkdirs()
            }
            val assetsDir = File(paperOut, "assets").apply { mkdirs() }

            val tTotalStart = SystemClock.elapsedRealtime()
            val tExtractStart = SystemClock.elapsedRealtime()
            val docData = AndroidPdfGeometryExtractor.extract(context, uri)
            val extractMs = SystemClock.elapsedRealtime() - tExtractStart

            val tLoadStart = SystemClock.elapsedRealtime()
            val runner = OnnxTableStructureRunner(modelFile!!, threads = 4)
            val loadMs = SystemClock.elapsedRealtime() - tLoadStart

            val tableRenderTimes = mutableListOf<Long>()
            val tableInferTimes = mutableListOf<Long>()
            val figRenderTimes = mutableListOf<Long>()

            val converted = try {
                AndroidRegionRenderer.open(context, uri).use { renderer ->
                    val predictor = TableStructurePredictor { pageIdx, cropRect, _, pageHeight ->
                        val tR = SystemClock.elapsedRealtime()
                        val bmp = renderer.renderCrop(pageIdx, cropRect, pageHeight, maxLongSidePx = 1024)
                        tableRenderTimes += (SystemClock.elapsedRealtime() - tR)
                        try {
                            val tI = SystemClock.elapsedRealtime()
                            val dets = runner.predict(bmp)
                            tableInferTimes += (SystemClock.elapsedRealtime() - tI)
                            dets
                        } finally {
                            bmp.recycle()
                        }
                    }
                    val figWriter = FigureCropWriter { pageIdx, pageNum, figIdx, cropRect ->
                        val pageHeight = docData.pages[pageIdx].height
                        val fileName = "p${pageNum}_fig${figIdx}.png"
                        val tF = SystemClock.elapsedRealtime()
                        renderer.renderCropToPngFile(
                            pageIndex = pageIdx,
                            cropRect = cropRect,
                            pageHeightPt = pageHeight,
                            outputFile = File(assetsDir, fileName),
                        )
                        figRenderTimes += (SystemClock.elapsedRealtime() - tF)
                        "assets/$fileName"
                    }
                    PdfToMarkdownConverter(
                        tablePredictor = predictor,
                        figureWriter = figWriter,
                    ).convert(docData)
                }
            } finally {
                runner.close()
            }

            val totalMs = SystemClock.elapsedRealtime() - tTotalStart
            val memInfo = Debug.MemoryInfo()
            Debug.getMemoryInfo(memInfo)

            File(paperOut, "document.md").writeText(converted.markdown, Charsets.UTF_8)

            // Save detected table bounding boxes for ground-truth table ablation matching
            val detectedJsonl = buildString {
                converted.tables.forEachIndexed { idx, t ->
                    val obj = JSONObject()
                        .put("paper", paperId)
                        .put("detected_idx", idx + 1)
                        .put("page", t.pageNumber)
                        .put("index_on_page", t.indexOnPage)
                        .put("caption", t.caption)
                        .put("rows", t.grid.rowCount)
                        .put("cols", t.grid.colCount)
                        .put("has_spans", t.grid.hasSpans)
                        .put("used_model", t.usedModel)
                        .put(
                            "bbox",
                            JSONArray(listOf(t.cropRect.x0, t.cropRect.y0, t.cropRect.x1, t.cropRect.y1)),
                        )
                    appendLine(obj.toString())
                }
            }
            File(paperOut, "detected_tables.jsonl").writeText(detectedJsonl, Charsets.UTF_8)

            val tatrCount = converted.tables.count { it.usedModel }
            val tCropSum = tableRenderTimes.sum()
            val tInferSum = tableInferTimes.sum()
            val tInferAvg = if (tableInferTimes.isNotEmpty()) tableInferTimes.average().toLong() else 0L
            val fCropSum = figRenderTimes.sum()
            val msPerPage = if (converted.pageCount > 0) totalMs.toDouble() / converted.pageCount else 0.0
            val totalPssMb = memInfo.totalPss / 1024
            val nativePssMb = memInfo.nativePss / 1024

            csv.appendLine(
                String.format(
                    Locale.US,
                    "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.1f,%d,%d",
                    paperId,
                    converted.pageCount,
                    converted.headings.size,
                    converted.tables.size,
                    tatrCount,
                    converted.figures.size,
                    extractMs,
                    loadMs,
                    tCropSum,
                    tInferSum,
                    tInferAvg,
                    fCropSum,
                    totalMs,
                    msPerPage,
                    totalPssMb,
                    nativePssMb,
                )
            )

            jsonArr.put(
                JSONObject()
                    .put("paper_id", paperId)
                    .put("device", "${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE}) API ${Build.VERSION.SDK_INT}")
                    .put("pages", converted.pageCount)
                    .put("headings", converted.headings.size)
                    .put("tables_total", converted.tables.size)
                    .put("tables_tatr", tatrCount)
                    .put("figures", converted.figures.size)
                    .put("extract_ms", extractMs)
                    .put("onnx_load_ms", loadMs)
                    .put("table_crop_ms", tCropSum)
                    .put("table_infer_ms", tInferSum)
                    .put("table_infer_avg_ms", tInferAvg)
                    .put("fig_crop_ms", fCropSum)
                    .put("total_ms", totalMs)
                    .put("ms_per_page", Math.round(msPerPage * 10.0) / 10.0)
                    .put("total_pss_mb", totalPssMb)
                    .put("native_pss_mb", nativePssMb)
            )

            Log.i(
                "Pixel10Eval01",
                "Converted $paperId: ${converted.pageCount} pp, ${converted.headings.size} hdgs, " +
                    "${converted.tables.size} tbls ($tatrCount TATR), ${converted.figures.size} figs in ${totalMs} ms ($totalPssMb MB PSS)"
            )
            assertTrue("Markdown blank for $paperId", converted.markdown.length > 500)
        }

        File(outRoot, "pdf2md_summary.csv").writeText(csv.toString(), Charsets.UTF_8)
        File(outRoot, "pdf2md_summary.json").writeText(jsonArr.toString(2), Charsets.UTF_8)
    }

    /**
     * Experiment 2/3 (Retrieval & Chunking Ablation on Pixel 10):
     * Evaluates 7 arms across 6 papers and 30 verified queries (`prose`, `table`, `figure`):
     *   1. `flat_section_dense768` (baseline SectionSplitter + EmbeddingGemma 2 768d)
     *   2. `recursive_bm25`         (naive recursive char splitting + Okapi BM25)
     *   3. `recursive_dense256`     (naive recursive char splitting + Matryoshka 256d)
     *   4. `ast_bm25`               (Parent-Child Markdown AST + Okapi BM25 only)
     *   5. `ast_dense768`           (Parent-Child Markdown AST + 768-dim Dense Cosine)
     *   6. `ast_dense256`           (Parent-Child Markdown AST + Matryoshka 256-dim Dense Cosine)
     *   7. `ast_hybrid_256`         (Production: Parent-Child AST + Matryoshka 256d + BM25 + RRF k=60 + O(1) expansion)
     */
    @Test
    fun eval02_retrievalAndChunkingAblation() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val corpusRoot = File(context.filesDir, "eval_corpus")
        val outRoot = File(context.filesDir, "eval_out")
        val queriesFile = File(corpusRoot, "eval_queries.json")
        assumeTrue("Stage eval_queries.json first", queriesFile.isFile)

        val payload = JSONObject(queriesFile.readText(Charsets.UTF_8))
        val factualArr = payload.getJSONArray("factual_queries")
        val unanswerableArr = payload.getJSONArray("unanswerable_controls")

        val queriesByPaper = LinkedHashMap<String, MutableList<EvalQuery>>()
        for (i in 0 until factualArr.length()) {
            val q = factualArr.getJSONObject(i)
            val item = EvalQuery(
                id = q.getString("id"),
                paperId = q.getString("paper_id"),
                category = q.getString("category"),
                question = q.getString("question"),
                expected = q.getString("expected"),
            )
            queriesByPaper.getOrPut(item.paperId) { mutableListOf() }.add(item)
        }
        val paperIds = queriesByPaper.keys.toList()
        for (pid in paperIds) {
            val mdFile = File(outRoot, "$pid/document.md")
            assumeTrue("Missing converted Markdown for $pid — run eval01 first", mdFile.isFile)
        }

        val embedderFile = locateEmbedderFile(context)
        assertTrue("EmbeddingGemma 2 file missing: ${embedderFile.absolutePath}", embedderFile.isFile)

        val tLoadStart = SystemClock.elapsedRealtime()
        val embedEngine = initEmbeddingEngineWithFallback(embedderFile, context.cacheDir.path)
        val embedLoadMs = SystemClock.elapsedRealtime() - tLoadStart

        val armNames = listOf(
            "flat_section_dense768",
            "recursive_bm25",
            "recursive_dense256",
            "ast_bm25",
            "ast_dense768",
            "ast_dense256",
            "ast_hybrid_256",
        )
        val statsByArm = armNames.associateWith { mutableListOf<QueryEvalOutcome>() }
        val paperSummaries = JSONArray()
        val e2eContexts = JSONArray()

        try {
            // Embed all unique factual + unanswerable queries once (both 768d and 256d derived)
            val queryVec768 = HashMap<String, FloatArray>()
            val queryEmbedTimesMs = mutableListOf<Long>()
            fun embedQuery(qText: String): FloatArray = queryVec768.getOrPut(qText) {
                val t0 = SystemClock.elapsedRealtime()
                val raw = embedWithBackoff(embedEngine, "task: search query | text: $qText")
                val normalized = Matryoshka.truncateAndNormalize(raw, raw.size)
                queryEmbedTimesMs += (SystemClock.elapsedRealtime() - t0)
                normalized
            }

            val hybridByPaper = HashMap<String, HybridDocumentIndex>()

            for (paperId in paperIds) {
                val md = File(outRoot, "$paperId/document.md").readText(Charsets.UTF_8)

                // A. Production AST chunker
                val tChunk = SystemClock.elapsedRealtime()
                val tree = MarkdownDocumentChunker().chunk(md, docId = paperId)
                val astChunkMs = SystemClock.elapsedRealtime() - tChunk

                val tAstEmb = SystemClock.elapsedRealtime()
                val astVec768 = tree.chunks.map { ch ->
                    val raw = embedWithBackoff(embedEngine, "task: search result | text: " + ch.textForEmbedding(1800))
                    Matryoshka.truncateAndNormalize(raw, raw.size)
                }
                val astEmbMs = SystemClock.elapsedRealtime() - tAstEmb
                val astVec256 = astVec768.map { Matryoshka.truncateAndNormalize(it, Matryoshka.DEFAULT_DIM) }

                val hybridBm25Only = HybridDocumentIndex(tree, null)
                val hybridFull = HybridDocumentIndex(tree, astVec256)
                hybridByPaper[paperId] = hybridFull

                // B. Flat SectionSplitter baseline (plain text strip of Markdown anchors)
                val plainText = stripMarkdownForFlatSplitter(md)
                val flatSections = SectionSplitter.split(plainText)
                val flatVec768 = flatSections.map { sec ->
                    val raw = embedWithBackoff(embedEngine, "task: search result | text: " + (sec.title + "\n" + sec.body).take(1800))
                    Matryoshka.truncateAndNormalize(raw, raw.size)
                }

                // C. Naive Recursive Character Splitter baseline (blind 1200 chars, 180 overlap)
                val recChunks = recursiveCharacterSplit(md, chunkSize = 1200, overlap = 180)
                val recBm25 = Bm25Index(recChunks)
                val recVec256 = recChunks.map { ch ->
                    val raw = embedWithBackoff(embedEngine, "task: search result | text: " + ch.take(1800))
                    Matryoshka.truncateAndNormalize(raw, Matryoshka.DEFAULT_DIM)
                }

                val paperQueries = queriesByPaper[paperId].orEmpty()
                for (q in paperQueries) {
                    val q768 = embedQuery(q.question)
                    val q256 = Matryoshka.truncateAndNormalize(q768, Matryoshka.DEFAULT_DIM)

                    // Arm 1: flat_section_dense768
                    run {
                        val t0 = System.nanoTime()
                        val ranked = flatSections.indices.map { i ->
                            i to Matryoshka.dotProduct(q768, flatVec768[i])
                        }.sortedByDescending { it.second }
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        val topIdx = ranked.firstOrNull()?.first
                        val topText = if (topIdx != null) {
                            flatSections[topIdx].title + "\n" + flatSections[topIdx].body
                        } else {
                            ""
                        }
                        val firstRank = ranked.indexOfFirst { (idx, _) ->
                            (flatSections[idx].title + "\n" + flatSections[idx].body).contains(q.expected, ignoreCase = true)
                        }
                        statsByArm["flat_section_dense768"]!! += QueryEvalOutcome(
                            query = q,
                            top1Hit = topText.contains(q.expected, ignoreCase = true),
                            contextHit = topText.take(6500).contains(q.expected, ignoreCase = true),
                            mrr = if (firstRank >= 0) 1.0 / (firstRank + 1) else 0.0,
                            searchMs = ms,
                            vectorKb = (flatVec768.size * (flatVec768.firstOrNull()?.size ?: 768) * 4) / 1024.0,
                        )
                    }

                    // Arm 2: recursive_bm25
                    run {
                        val t0 = System.nanoTime()
                        val ranked = recBm25.scoreAll(q.question)
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        val topIdx = ranked.firstOrNull()?.first ?: 0
                        val ctx = ranked.take(4).joinToString("\n\n") { recChunks[it.first] }.take(6500)
                        val firstRank = ranked.indexOfFirst { (idx, _) ->
                            recChunks[idx].contains(q.expected, ignoreCase = true)
                        }
                        statsByArm["recursive_bm25"]!! += QueryEvalOutcome(
                            query = q,
                            top1Hit = recChunks.getOrNull(topIdx)?.contains(q.expected, ignoreCase = true) == true,
                            contextHit = ctx.contains(q.expected, ignoreCase = true),
                            mrr = if (firstRank >= 0) 1.0 / (firstRank + 1) else 0.0,
                            searchMs = ms,
                            vectorKb = 0.0,
                        )
                    }

                    // Arm 3: recursive_dense256
                    run {
                        val t0 = System.nanoTime()
                        val ranked = recChunks.indices.map { i ->
                            i to Matryoshka.dotProduct(q256, recVec256[i])
                        }.sortedByDescending { it.second }
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        val topIdx = ranked.first().first
                        val ctx = ranked.take(4).joinToString("\n\n") { recChunks[it.first] }.take(6500)
                        val firstRank = ranked.indexOfFirst { (idx, _) ->
                            recChunks[idx].contains(q.expected, ignoreCase = true)
                        }
                        statsByArm["recursive_dense256"]!! += QueryEvalOutcome(
                            query = q,
                            top1Hit = recChunks[topIdx].contains(q.expected, ignoreCase = true),
                            contextHit = ctx.contains(q.expected, ignoreCase = true),
                            mrr = if (firstRank >= 0) 1.0 / (firstRank + 1) else 0.0,
                            searchMs = ms,
                            vectorKb = (recVec256.size * Matryoshka.DEFAULT_DIM * 4) / 1024.0,
                        )
                    }

                    // Arm 4: ast_bm25
                    run {
                        val bm25Only = Bm25Index(tree.chunks.map { it.contextualText })
                        val t0 = System.nanoTime()
                        val retrieved = hybridBm25Only.retrieve(q.question, queryEmbedding = null, topK = 4, maxContextChars = 6500)
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        val ranked = bm25Only.scoreAll(q.question)
                        val firstRank = ranked.indexOfFirst { (idx, _) -> chunkMatches(tree.chunks[idx], q.expected) }
                        val topChunk = retrieved.hits.first().chunk
                        statsByArm["ast_bm25"]!! += QueryEvalOutcome(
                            query = q,
                            top1Hit = chunkMatches(topChunk, q.expected),
                            contextHit = retrieved.expandedContextText.contains(q.expected, ignoreCase = true) ||
                                (retrieved.figureAssetPath?.contains(q.expected, ignoreCase = true) == true),
                            mrr = if (firstRank >= 0) 1.0 / (firstRank + 1) else 0.0,
                            searchMs = ms,
                            vectorKb = 0.0,
                        )
                    }

                    // Arm 5: ast_dense768
                    run {
                        val t0 = System.nanoTime()
                        val outcome = evaluateAstDenseOnly(
                            tree = tree,
                            vectors = astVec768,
                            queryVec = q768,
                            query = q,
                        )
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        statsByArm["ast_dense768"]!! += outcome.copy(searchMs = ms)
                    }

                    // Arm 6: ast_dense256
                    run {
                        val t0 = System.nanoTime()
                        val outcome = evaluateAstDenseOnly(
                            tree = tree,
                            vectors = astVec256,
                            queryVec = q256,
                            query = q,
                        )
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        statsByArm["ast_dense256"]!! += outcome.copy(searchMs = ms)
                    }

                    // Arm 7: ast_hybrid_256 (Production)
                    run {
                        val t0 = System.nanoTime()
                        val retrieved = hybridFull.retrieve(q.question, queryEmbedding = q256, topK = 4, maxContextChars = 6500)
                        val ms = (System.nanoTime() - t0) / 1_000_000.0
                        val fullRanked = hybridFull.retrieve(q.question, queryEmbedding = q256, topK = tree.chunks.size, maxContextChars = 6500)
                        val topChunk = retrieved.hits.first().chunk
                        val fullRankIdx = fullRanked.hits.indexOfFirst { chunkMatches(it.chunk, q.expected) }
                        statsByArm["ast_hybrid_256"]!! += QueryEvalOutcome(
                            query = q,
                            top1Hit = chunkMatches(topChunk, q.expected),
                            contextHit = retrieved.expandedContextText.contains(q.expected, ignoreCase = true) ||
                                (retrieved.figureAssetPath?.contains(q.expected, ignoreCase = true) == true),
                            mrr = if (fullRankIdx >= 0) 1.0 / (fullRankIdx + 1) else 0.0,
                            searchMs = ms,
                            vectorKb = (astVec256.size * Matryoshka.DEFAULT_DIM * 4) / 1024.0,
                        )
                    }
                }

                // Export up to 3 factual non-figure (prose/table) queries per paper for E2E Gemma evaluation
                val nonFigQueries = paperQueries.filter { it.category != "figure" }.take(3)
                for (q in nonFigQueries) {
                    val q256 = Matryoshka.truncateAndNormalize(embedQuery(q.question), Matryoshka.DEFAULT_DIM)
                    val retrieved = hybridFull.retrieve(q.question, queryEmbedding = q256, topK = 4, maxContextChars = 6500)
                    val hitOk = retrieved.expandedContextText.contains(q.expected, ignoreCase = true)
                    e2eContexts.put(
                        JSONObject()
                            .put("id", q.id)
                            .put("paper_id", q.paperId)
                            .put("category", q.category)
                            .put("question", q.question)
                            .put("expected", q.expected)
                            .put("is_control", false)
                            .put("retrieved_hit", hitOk)
                            .put("citation", retrieved.citationLabel)
                            .put("context", retrieved.expandedContextText)
                    )
                }

                paperSummaries.put(
                    JSONObject()
                        .put("paper_id", paperId)
                        .put("ast_sections", tree.sections.size)
                        .put("ast_chunks", tree.chunks.size)
                        .put("prose_chunks", tree.chunks.count { it.kind == ChunkKind.PROSE })
                        .put("table_chunks", tree.chunks.count { it.kind == ChunkKind.TABLE })
                        .put("figure_chunks", tree.chunks.count { it.kind == ChunkKind.FIGURE })
                        .put("flat_sections", flatSections.size)
                        .put("recursive_chunks", recChunks.size)
                        .put("ast_chunk_ms", astChunkMs)
                        .put("ast_embed_ms", astEmbMs)
                        .put("vec_256d_kb", Math.round(((astVec256.size * 256 * 4) / 1024.0) * 10.0) / 10.0)
                        .put("vec_768d_kb", Math.round(((astVec768.size * 768 * 4) / 1024.0) * 10.0) / 10.0)
                )
            }

            // Add unanswerable control contexts using production ast_hybrid_256
            for (i in 0 until unanswerableArr.length()) {
                val u = unanswerableArr.getJSONObject(i)
                val pid = u.getString("paper_id")
                val qText = u.getString("question")
                val idx = hybridByPaper[pid] ?: continue
                val q256 = Matryoshka.truncateAndNormalize(embedQuery(qText), Matryoshka.DEFAULT_DIM)
                val retrieved = idx.retrieve(qText, queryEmbedding = q256, topK = 4, maxContextChars = 6500)
                e2eContexts.put(
                    JSONObject()
                        .put("id", u.getString("id"))
                        .put("paper_id", pid)
                        .put("category", "unanswerable")
                        .put("question", qText)
                        .put("expected", "")
                        .put("is_control", true)
                        .put("retrieved_hit", false)
                        .put("citation", retrieved.citationLabel)
                        .put("context", retrieved.expandedContextText)
                )
            }
        } finally {
            embedEngine.close()
        }

        val armsJson = JSONObject()
        for (arm in armNames) {
            val outcomes = statsByArm[arm].orEmpty()
            fun summarize(sub: List<QueryEvalOutcome>): JSONObject {
                val n = sub.size.coerceAtLeast(1)
                return JSONObject()
                    .put("queries", sub.size)
                    .put("top1_recall", Math.round((sub.count { it.top1Hit }.toDouble() / n) * 1000.0) / 1000.0)
                    .put("context_recall", Math.round((sub.count { it.contextHit }.toDouble() / n) * 1000.0) / 1000.0)
                    .put("mrr", Math.round((sub.sumOf { it.mrr } / n) * 1000.0) / 1000.0)
                    .put("mean_search_ms", Math.round((sub.sumOf { it.searchMs } / n) * 100.0) / 100.0)
                    .put("mean_vector_kb", Math.round((sub.sumOf { it.vectorKb } / n) * 10.0) / 10.0)
            }
            val misses = JSONArray()
            outcomes.filterNot { it.contextHit }.forEach { o ->
                misses.put(
                    JSONObject()
                        .put("id", o.query.id)
                        .put("paper_id", o.query.paperId)
                        .put("category", o.query.category)
                        .put("question", o.query.question)
                        .put("expected", o.query.expected)
                )
            }
            armsJson.put(
                arm,
                JSONObject()
                    .put("overall", summarize(outcomes))
                    .put("prose", summarize(outcomes.filter { it.query.category == "prose" }))
                    .put("table", summarize(outcomes.filter { it.query.category == "table" }))
                    .put("figure", summarize(outcomes.filter { it.query.category == "figure" }))
                    .put("misses", misses)
            )
        }

        val outReport = JSONObject()
            .put("embedder_load_ms", embedLoadMs)
            .put("papers", paperSummaries)
            .put("arms", armsJson)

        File(outRoot, "retrieval_ablation.json").writeText(outReport.toString(2), Charsets.UTF_8)
        File(outRoot, "e2e_contexts.json").writeText(e2eContexts.toString(2), Charsets.UTF_8)
        Log.i("Pixel10Eval02", outReport.toString(2))

        val prodRecall = armsJson.getJSONObject("ast_hybrid_256").getJSONObject("overall").getDouble("context_recall")
        assertTrue("Expected production context_recall >= 0.70, got $prodRecall", prodRecall >= 0.70)
    }

    /**
     * Experiment 4 (End-to-End Gemma 4 E2B Grounded Q&A, Refusal Check & Quick Summary on Pixel 10):
     * Reads `e2e_contexts.json` produced by `eval02` and `document.md` files from `eval01`,
     * running live Gemma 4 E2B GPU inference alone in memory.
     */
    @Test
    fun eval03_endToEndGemmaGroundedQaAndQuickSummary() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val outRoot = File(context.filesDir, "eval_out")
        val contextsFile = File(outRoot, "e2e_contexts.json")
        assumeTrue("Run eval02 first to generate ${contextsFile.absolutePath}", contextsFile.isFile)

        val modelFile = locateGemmaModelFile(context)
        assertTrue("Gemma 4 E2B model missing: ${modelFile.absolutePath}", modelFile.isFile)

        val e2eItems = JSONArray(contextsFile.readText(Charsets.UTF_8))
        val paperIds = linkedSetOf<String>()
        for (i in 0 until e2eItems.length()) {
            paperIds += e2eItems.getJSONObject(i).getString("paper_id")
        }

        val tLoad = SystemClock.elapsedRealtime()
        val (engine, backendUsed) = initLlmEngineWithFallback(modelFile, context.cacheDir.path)
        val llmLoadMs = SystemClock.elapsedRealtime() - tLoad

        val qaResults = JSONArray()
        val quickSummaries = JSONArray()

        val qaSystemInstruction =
            "Answer in ordinary sentences using only the provided paper context. " +
                "Cite exact numbers and facts from the context. If the context does not contain the answer, " +
                "state clearly that the paper context does not contain the answer."

        val quickSummaryInstruction =
            "Summarize this scientific paper using only the provided sections. Write plain text headings " +
                "without markdown bolding or preamble: TL;DR, Key Contributions, Main Results, and optionally Limitations. " +
                "Never write \"Not stated.\" and never invent numbers."

        try {
            // 1. Run 18 factual QA + 3 unanswerable grounding checks
            for (i in 0 until e2eItems.length()) {
                val item = e2eItems.getJSONObject(i)
                val isControl = item.getBoolean("is_control")
                val question = item.getString("question")
                val ctxText = item.getString("context")
                val expected = item.getString("expected")

                val prompt = "$ctxText\n\nQuestion: $question"
                val cfg = ConversationConfig(
                    systemInstruction = Contents.of(listOf(Content.Text(qaSystemInstruction))),
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )

                val answerBuf = StringBuilder()
                var ttftMs = -1L
                val tStart = SystemClock.elapsedRealtime()
                engine.createConversation(cfg).use { conv ->
                    runBlocking {
                        conv.sendMessageAsync(prompt).collect { msg ->
                            if (ttftMs < 0L) ttftMs = SystemClock.elapsedRealtime() - tStart
                            answerBuf.append(msg.toString())
                        }
                    }
                }
                val totalMs = SystemClock.elapsedRealtime() - tStart
                val answer = answerBuf.toString().trim()
                val approxTokens = max(1.0, answer.length / 4.0)
                val tokPerSec = if (totalMs > 0) (approxTokens * 1000.0 / totalMs) else 0.0

                val passed = if (isControl) {
                    Regex(
                        """\b(?:does not|doesn't|not contain|not mentioned|not provided|not state|no mention|cannot be determined|not specify|does not specify|unclear)\b""",
                        RegexOption.IGNORE_CASE,
                    ).containsMatchIn(answer)
                } else {
                    matchesAnswer(answer, expected)
                }

                qaResults.put(
                    JSONObject()
                        .put("id", item.getString("id"))
                        .put("paper_id", item.getString("paper_id"))
                        .put("category", item.getString("category"))
                        .put("is_control", isControl)
                        .put("question", question)
                        .put("expected", expected)
                        .put("retrieved_hit", item.getBoolean("retrieved_hit"))
                        .put("answer_passed", passed)
                        .put("ttft_ms", max(0L, ttftMs))
                        .put("total_ms", totalMs)
                        .put("approx_tok_per_s", Math.round(tokPerSec * 10.0) / 10.0)
                        .put("answer", answer)
                )
                Log.i("Pixel10Eval03", "[${item.getString("id")}] pass=$passed (${totalMs}ms): ${answer.take(120)}")
            }

            // 2. Run Build 04 AST Quick Summary across all 6 papers
            val chunker = MarkdownDocumentChunker()
            for (pid in paperIds) {
                val md = File(outRoot, "$pid/document.md").readText(Charsets.UTF_8)
                val tree = chunker.chunk(md, docId = pid)
                val quickPrompt = PaperSummaryBuilder.buildQuickSummaryContext(tree)
                val cfg = ConversationConfig(
                    systemInstruction = Contents.of(listOf(Content.Text(quickSummaryInstruction))),
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )
                val sumBuf = StringBuilder()
                val tStart = SystemClock.elapsedRealtime()
                engine.createConversation(cfg).use { conv ->
                    runBlocking {
                        conv.sendMessageAsync(quickPrompt).collect { msg ->
                            sumBuf.append(msg.toString())
                        }
                    }
                }
                val elapsedMs = SystemClock.elapsedRealtime() - tStart
                val sumText = sumBuf.toString().trim()
                val notStatedHits = Regex("""Not stated\.""", RegexOption.IGNORE_CASE).findAll(sumText).count()

                quickSummaries.put(
                    JSONObject()
                        .put("paper_id", pid)
                        .put("input_chars", quickPrompt.length)
                        .put("output_chars", sumText.length)
                        .put("summary_ms", elapsedMs)
                        .put("not_stated_count", notStatedHits)
                        .put("summary_preview", sumText.take(600))
                )
                Log.i("Pixel10Eval03", "QuickSummary $pid: ${elapsedMs}ms, out=${sumText.length} chars, notStated=$notStatedHits")
            }
        } finally {
            engine.close()
        }

        val factualList = (0 until qaResults.length()).map { qaResults.getJSONObject(it) }.filter { !it.getBoolean("is_control") }
        val controlList = (0 until qaResults.length()).map { qaResults.getJSONObject(it) }.filter { it.getBoolean("is_control") }

        val summaryObj = JSONObject()
            .put("backend", backendUsed)
            .put("llm_load_ms", llmLoadMs)
            .put("factual_total", factualList.size)
            .put("factual_passed", factualList.count { it.getBoolean("answer_passed") })
            .put("control_total", controlList.size)
            .put("control_passed", controlList.count { it.getBoolean("answer_passed") })
            .put("mean_qa_ms", if (factualList.isNotEmpty()) factualList.sumOf { it.getLong("total_ms") } / factualList.size else 0L)
            .put("qa_results", qaResults)
            .put("quick_summaries", quickSummaries)

        File(outRoot, "gemma_e2e_eval.json").writeText(summaryObj.toString(2), Charsets.UTF_8)
        Log.i("Pixel10Eval03", "Saved gemma_e2e_eval.json cleanly")
    }

    private data class EvalQuery(
        val id: String,
        val paperId: String,
        val category: String,
        val question: String,
        val expected: String,
    )

    private data class QueryEvalOutcome(
        val query: EvalQuery,
        val top1Hit: Boolean,
        val contextHit: Boolean,
        val mrr: Double,
        val searchMs: Double,
        val vectorKb: Double,
    )

    private fun evaluateAstDenseOnly(
        tree: DocumentTree,
        vectors: List<FloatArray>,
        queryVec: FloatArray,
        query: EvalQuery,
        topK: Int = 4,
        maxContextChars: Int = 6500,
    ): QueryEvalOutcome {
        val ranked = vectors.indices.map { i -> i to Matryoshka.dotProduct(queryVec, vectors[i]) }
            .sortedByDescending { it.second }
        val firstRank = ranked.indexOfFirst { (idx, _) -> chunkMatches(tree.chunks[idx], query.expected) }
        val topIndices = ranked.take(max(1, topK)).map { it.first }
        val bestChunk = tree.chunks[topIndices.first()]
        val primarySection = tree.sectionById[bestChunk.parentSectionId] ?: tree.sections.first()

        val includedSections = linkedSetOf(primarySection.id)
        val contextBuilder = StringBuilder(primarySection.breadcrumb)
            .append("\n").append(primarySection.body)
        for (idx in topIndices.drop(1)) {
            if (contextBuilder.length >= maxContextChars) break
            val ch = tree.chunks[idx]
            if (ch.parentSectionId in includedSections) continue
            val remaining = maxContextChars - contextBuilder.length - 4
            if (remaining < 200) break
            contextBuilder.append("\n\n---\n").append(ch.contextualText.take(remaining))
        }
        val wantsFigure = bestChunk.kind == ChunkKind.FIGURE ||
            Regex("""\b(?:fig(?:ure)?|diagram|chart|plot|architecture|visual)\b""", RegexOption.IGNORE_CASE)
                .containsMatchIn(query.question)
        val figAsset = if (wantsFigure) {
            topIndices.firstNotNullOfOrNull { tree.chunks[it].assetPath }
                ?: primarySection.figureChunkIds.firstNotNullOfOrNull { tree.chunkById[it]?.assetPath }
        } else {
            null
        }
        val dim = vectors.firstOrNull()?.size ?: 256
        return QueryEvalOutcome(
            query = query,
            top1Hit = chunkMatches(bestChunk, query.expected),
            contextHit = contextBuilder.toString().take(maxContextChars).contains(query.expected, ignoreCase = true) ||
                (figAsset?.contains(query.expected, ignoreCase = true) == true),
            mrr = if (firstRank >= 0) 1.0 / (firstRank + 1) else 0.0,
            searchMs = 0.0,
            vectorKb = (vectors.size * dim * 4) / 1024.0,
        )
    }

    private fun chunkMatches(chunk: DocumentChunk, expected: String): Boolean =
        chunk.rawText.contains(expected, ignoreCase = true) ||
            chunk.contextualText.contains(expected, ignoreCase = true) ||
            (chunk.assetPath?.contains(expected, ignoreCase = true) == true)

    private fun matchesAnswer(answer: String, expected: String): Boolean {
        if (answer.contains(expected, ignoreCase = true)) return true
        // Tolerate subtle LaTeX/formatting differences like "r = 8" vs "r=8" or "10,000" vs "10000"
        val normA = answer.lowercase().replace(",", "").replace(" ", "")
        val normE = expected.lowercase().replace(",", "").replace(" ", "")
        return normA.contains(normE)
    }

    private fun recursiveCharacterSplit(text: String, chunkSize: Int, overlap: Int): List<String> {
        val clean = text.trim()
        if (clean.length <= chunkSize) return listOf(clean)
        val chunks = mutableListOf<String>()
        var start = 0
        while (start < clean.length) {
            var end = min(clean.length, start + chunkSize)
            if (end < clean.length) {
                val nl = clean.lastIndexOf("\n\n", end)
                val sp = clean.lastIndexOf(' ', end)
                end = when {
                    nl > start + chunkSize / 2 -> nl
                    sp > start + chunkSize / 2 -> sp
                    else -> end
                }
            }
            chunks += clean.substring(start, end).trim()
            if (end >= clean.length) break
            start = max(start + 1, end - overlap)
        }
        return chunks.filter { it.isNotBlank() }
    }

    private fun stripMarkdownForFlatSplitter(md: String): String =
        md.lines()
            .filterNot { it.trim().startsWith("<!-- page:") }
            .joinToString("\n") { line ->
                line.trimStart('#', ' ')
            }

    private fun locateEmbedderFile(context: android.content.Context): File {
        val ext = context.getExternalFilesDir(null)?.let { File(it, ModelDownloader.EMBEDDER_FILE_NAME) }
        return if (ext != null && ext.isFile) ext else File(context.filesDir, "models/${ModelDownloader.EMBEDDER_FILE_NAME}")
    }

    private fun locateGemmaModelFile(context: android.content.Context): File {
        val ext = context.getExternalFilesDir(null)?.let { File(it, ModelDownloader.MODEL_FILE_NAME) }
        return if (ext != null && ext.isFile) ext else File(context.filesDir, "models/${ModelDownloader.MODEL_FILE_NAME}")
    }

    private fun initEmbeddingEngineWithFallback(file: File, cachePath: String): EmbeddingEngine =
        try {
            EmbeddingEngine(
                EmbeddingEngineConfig(
                    modelPath = file.absolutePath,
                    backend = Backend.GPU(),
                    cacheDir = cachePath,
                )
            ).also { it.initialize() }
        } catch (_: Exception) {
            EmbeddingEngine(
                EmbeddingEngineConfig(
                    modelPath = file.absolutePath,
                    backend = Backend.CPU(),
                    cacheDir = cachePath,
                )
            ).also { it.initialize() }
        }

    private fun initLlmEngineWithFallback(file: File, cachePath: String): Pair<Engine, String> =
        try {
            val eng = Engine(
                EngineConfig(
                    modelPath = file.absolutePath,
                    backend = Backend.GPU(),
                    visionBackend = Backend.GPU(),
                    maxNumImages = 1,
                    cacheDir = cachePath,
                )
            ).also { it.initialize() }
            eng to "GPU"
        } catch (_: Exception) {
            val eng = Engine(
                EngineConfig(
                    modelPath = file.absolutePath,
                    backend = Backend.CPU(),
                    visionBackend = Backend.CPU(),
                    maxNumImages = 1,
                    cacheDir = cachePath,
                )
            ).also { it.initialize() }
            eng to "CPU"
        }

    private fun embedWithBackoff(engine: EmbeddingEngine, text: String): FloatArray {
        var candidate = text
        repeat(3) {
            try {
                return engine.computeEmbedding(
                    listOf(InputData.Text(candidate)),
                    EmbeddingOptions(normalize = true),
                ).embedding
            } catch (e: Exception) {
                val msg = e.message.orEmpty()
                if (msg.contains("exceeds maximum supported signature length", ignoreCase = true) &&
                    candidate.length > 256
                ) {
                    candidate = candidate.take((candidate.length * 2) / 3)
                } else {
                    throw e
                }
            }
        }
        return engine.computeEmbedding(
            listOf(InputData.Text(candidate.take(256))),
            EmbeddingOptions(normalize = true),
        ).embedding
    }
}
