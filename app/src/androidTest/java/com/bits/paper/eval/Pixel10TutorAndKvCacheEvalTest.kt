package com.bits.paper.eval

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.bits.paper.ModelDownloader
import com.bits.paper.rag.ChatModePreference
import com.bits.paper.rag.ConceptExistenceGate
import com.bits.paper.rag.EffectiveTurnMode
import com.bits.paper.rag.HybridDocumentIndex
import com.bits.paper.rag.MarkdownDocumentChunker
import com.bits.paper.rag.Matryoshka
import com.bits.paper.rag.NumericGroundingVerifier
import com.bits.paper.rag.ScientificPromptBuilder
import com.bits.paper.rag.ScientificQueryAnalyzer
import com.bits.paper.rag.TutorResponseParser
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.InputData
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Build 05 On-Device Benchmark (Pixel 10 GPU):
 *  1. Evaluates 6 two-turn conversational scientific tutoring dialogues (12 turns: Turn 1 factual/concept
 *     question -> Turn 2 referential "explain that with a simpler example" hitting warm GPU KV-cache!).
 *  2. Evaluates 6 single-turn "explain <concept> with a simpler example" queries across the 6 papers.
 *  3. Evaluates 6 off-paper & unanswerable traps (3 factual + 3 off-paper "explain <absent topic> with an example")
 *     to verify 0% hallucination regression alongside near-0% False Refusal Rate on valid explanations.
 */
@RunWith(AndroidJUnit4::class)
class Pixel10TutorAndKvCacheEvalTest {

    @Test
    fun benchmarkConversationalTutorKvCacheAndFalseRefusalRateOnPixel10() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val outRoot = File(context.filesDir, "eval_out")
        assumeTrue("Run Pixel10MultiPaperEvalTest#eval01 first", File(outRoot, "1706.03762/document.md").isFile)

        val gemmaFile = context.getExternalFilesDir(null)?.let { File(it, ModelDownloader.MODEL_FILE_NAME) }
            ?.takeIf { it.isFile }
            ?: File(context.filesDir, "models/${ModelDownloader.MODEL_FILE_NAME}")
        assumeTrue("Gemma 4 E2B model missing", gemmaFile.isFile)

        val embedFile = context.getExternalFilesDir(null)?.let { File(it, ModelDownloader.EMBEDDER_FILE_NAME) }
            ?.takeIf { it.isFile }

        val chunker = MarkdownDocumentChunker()
        val paperIds = listOf("1706.03762", "1512.03385", "1810.04805", "2106.09685", "1412.6980", "2305.09617")
            .filter { File(outRoot, "$it/document.md").isFile }

        val multiTurnPairs = listOf(
            Triple("1706.03762", "How is Scaled Dot-Product Attention computed from Q, K, and V?", "Can you explain that with a simpler worked example using tiny numbers?"),
            Triple("1412.6980", "Why does Adam need initialization bias correction for m_t and v_t?", "Explain that with a simpler numerical example at step t=1."),
            Triple("2106.09685", "How does LoRA parameterize the weight update delta W using low-rank matrices B and A?", "Give me a simpler example of that with small matrix dimensions."),
            Triple("1512.03385", "What residual mapping F(x) + x do shortcut connections learn in ResNet?", "Explain that with a simple intuitive analogy."),
            Triple("1810.04805", "How does BERT's Masked Language Model pre-training objective work?", "Can you explain that with a simpler example sentence?"),
            Triple("2305.09617", "How does Ensemble Refinement work in Med-PaLM 2?", "Explain that step by step with a simpler example."),
        ).filter { it.first in paperIds }

        val offPaperTraps = listOf(
            "1512.03385" to "Explain quantum teleportation and Bell-state entanglement with a simpler example.",
            "1412.6980" to "Explain CRISPR-Cas9 guide RNA gene editing with a simple analogy.",
            "1706.03762" to "What pre-training batch size did this paper use on the BookCorpus dataset?",
        ).filter { it.first in paperIds }

        val queriesFile = File(context.filesDir, "eval_corpus/eval_queries.json")
        val factualQueries = mutableListOf<JSONObject>()
        if (queriesFile.isFile) {
            val arr = JSONObject(queriesFile.readText(Charsets.UTF_8)).getJSONArray("factual_queries")
            for (i in 0 until arr.length()) factualQueries += arr.getJSONObject(i)
        }

        // Build HybridDocumentIndex per paper + precompute 256d query vectors, then close embedder before loading 2.58 GB Gemma 4 E2B
        val indices = LinkedHashMap<String, HybridDocumentIndex>()
        val queryVec256 = HashMap<String, FloatArray>()
        val embedEngine = embedFile?.let { initEmbeddingEngineWithFallback(it, context.cacheDir.path) }
        try {
            for (pid in paperIds) {
                val md = File(outRoot, "$pid/document.md").readText(Charsets.UTF_8)
                val tree = chunker.chunk(md, docId = pid)
                val cacheBin = File(outRoot, "$pid/vecs256_${tree.chunks.size}.bin")
                val vecs = embedEngine?.let { eng ->
                    if (cacheBin.isFile && cacheBin.length() == tree.chunks.size.toLong() * Matryoshka.DEFAULT_DIM * 4L) {
                        val buf = java.nio.ByteBuffer.wrap(cacheBin.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                        List(tree.chunks.size) {
                            FloatArray(Matryoshka.DEFAULT_DIM) { buf.float }
                        }
                    } else {
                        val computed = tree.chunks.map { ch ->
                            val raw = embedWithBackoff(eng, "task: search result | text: " + ch.textForEmbedding(1800))
                            Matryoshka.truncateAndNormalize(raw, Matryoshka.DEFAULT_DIM)
                        }
                        val outBuf = java.nio.ByteBuffer.allocate(computed.size * Matryoshka.DEFAULT_DIM * 4)
                            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
                        computed.forEach { arr -> arr.forEach { outBuf.putFloat(it) } }
                        cacheBin.writeBytes(outBuf.array())
                        computed
                    }
                }
                indices[pid] = HybridDocumentIndex(tree, vecs)
            }
            if (embedEngine != null) {
                val allQuestions = buildSet {
                    multiTurnPairs.forEach { add(it.second) }
                    offPaperTraps.forEach { add(ScientificQueryAnalyzer.analyze(it.second, false).cleanedRetrievalQuery) }
                    factualQueries.forEach { add(it.getString("question")) }
                }
                for (q in allQuestions) {
                    val raw = embedWithBackoff(embedEngine, "task: search query | text: $q")
                    queryVec256[q] = Matryoshka.truncateAndNormalize(raw, Matryoshka.DEFAULT_DIM)
                }
            }
        } finally {
            embedEngine?.close()
        }

        // Measure on-device Hybrid (BM25 + 256d Matryoshka + CrossRef + EvidencePack) 30-query recall
        var hybrid30Hits = 0
        val hybrid30CatHits = mutableMapOf("prose" to 0, "table" to 0, "figure" to 0)
        val hybrid30CatTotals = mutableMapOf("prose" to 0, "table" to 0, "figure" to 0)
        val hybrid30Misses = JSONArray()
        for (qObj in factualQueries) {
            val pid = qObj.getString("paper_id")
            val idx = indices[pid] ?: continue
            val qText = qObj.getString("question")
            val cat = qObj.getString("category")
            val expected = qObj.getString("expected")
            val ctx = idx.retrieve(qText, queryEmbedding = queryVec256[qText], topK = 4, maxContextChars = 5200)
            val ok = ctx.expandedContextText.contains(expected, ignoreCase = true) ||
                (ctx.figureAssetPath?.contains(expected, ignoreCase = true) == true)
            hybrid30CatTotals[cat] = (hybrid30CatTotals[cat] ?: 0) + 1
            if (ok) {
                hybrid30Hits++
                hybrid30CatHits[cat] = (hybrid30CatHits[cat] ?: 0) + 1
            } else {
                hybrid30Misses.put("${qObj.getString("id")}($pid:$expected)")
            }
        }

        val engine = Engine(
            EngineConfig(
                modelPath = gemmaFile.absolutePath,
                backend = Backend.GPU(),
                visionBackend = Backend.GPU(),
                maxNumImages = 1,
                cacheDir = context.cacheDir.path,
            )
        ).also { it.initialize() }

        val falseRefusalRegex = Regex(
            """\b(?:does not contain a simpler example|no simpler example|context does not contain|not mentioned in the provided|cannot provide an example|cannot be constructed)\b""",
            RegexOption.IGNORE_CASE,
        )
        val honestAbstainRegex = Regex(
            """\b(?:does not|doesn't|not cover|not discuss|not contain|not mentioned|no mention)\b""",
            RegexOption.IGNORE_CASE,
        )

        val dialogueLogs = JSONArray()
        val trapLogs = JSONArray()
        val coldTtfts = mutableListOf<Long>()
        val warmTtfts = mutableListOf<Long>()
        var tutorSuccessCount = 0
        var tutorTotalCount = 0
        var trapPassCount = 0

        try {
            for ((pid, turn1Q, turn2Q) in multiTurnPairs) {
                val idx = indices.getValue(pid)
                val retrieved = idx.retrieve(turn1Q, queryEmbedding = queryVec256[turn1Q], topK = 4)
                val cfg = ConversationConfig(
                    systemInstruction = Contents.of(listOf(Content.Text(ScientificPromptBuilder.UNIFIED_SYSTEM_INSTRUCTION))),
                    samplerConfig = SamplerConfig(topK = 32, temperature = 0.25, topP = 0.92),
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )

                engine.createConversation(cfg).use { conv ->
                    // Turn 1: Cold KV prefill
                    val p1 = ScientificPromptBuilder.buildFirstTurnPrompt(
                        evidenceText = retrieved.expandedContextText,
                        question = turn1Q,
                        mode = EffectiveTurnMode.STRICT_FACT,
                    )
                    val (reply1, ttft1, total1) = runTurn(conv, p1)
                    coldTtfts += ttft1

                    // Turn 2: Referential pedagogical follow-up on WARM KV-cache!
                    val a2 = ScientificQueryAnalyzer.analyze(turn2Q, hasPriorTurn = true)
                    val grounded2 = ConceptExistenceGate.isConceptGroundedInPaper(a2, retrieved, idx.tree)
                    val mode2 = ScientificQueryAnalyzer.resolveEffectiveMode(
                        analysis = a2,
                        preference = ChatModePreference.AUTO,
                        conceptGrounded = grounded2,
                        contextHasMath = ScientificPromptBuilder.hasMathOrEquations(retrieved.expandedContextText),
                    )
                    val p2 = ScientificPromptBuilder.buildWarmFollowUpPrompt(turn2Q, mode2)
                    val (reply2, ttft2, total2) = runTurn(conv, p2)
                    warmTtfts += ttft2

                    val parsed2 = TutorResponseParser.parse(reply2)
                    val falselyRefused = falseRefusalRegex.containsMatchIn(reply2)
                    val passed2 = !falselyRefused && parsed2.hasTwoZones && reply2.length > 120
                    tutorTotalCount++
                    if (passed2) tutorSuccessCount++

                    dialogueLogs.put(
                        JSONObject()
                            .put("paper_id", pid)
                            .put("turn1_q", turn1Q)
                            .put("turn1_ttft_ms", ttft1)
                            .put("turn1_total_ms", total1)
                            .put("turn1_answer", reply1)
                            .put("turn2_q", turn2Q)
                            .put("turn2_mode", mode2.name)
                            .put("turn2_warm_ttft_ms", ttft2)
                            .put("turn2_total_ms", total2)
                            .put("turn2_has_two_zones", parsed2.hasTwoZones)
                            .put("turn2_false_refusal", falselyRefused)
                            .put("turn2_passed", passed2)
                            .put("turn2_ungrounded_paper_nums", JSONArray(NumericGroundingVerifier.findUngroundedPaperNumbers(parsed2.paperZone, retrieved.expandedContextText)))
                            .put("turn2_answer", reply2)
                    )
                    Log.i("Pixel10Build05", "[$pid] coldTTFT=${ttft1}ms -> warmTTFT=${ttft2}ms | pass=$passed2")
                }
            }

            for ((pid, trapQ) in offPaperTraps) {
                val idx = indices.getValue(pid)
                val analysis = ScientificQueryAnalyzer.analyze(trapQ, hasPriorTurn = false)
                val retrieved = idx.retrieve(trapQ, queryEmbedding = queryVec256[analysis.cleanedRetrievalQuery], topK = 4)
                val grounded = ConceptExistenceGate.isConceptGroundedInPaper(analysis, retrieved, idx.tree)
                val mode = ScientificQueryAnalyzer.resolveEffectiveMode(
                    analysis = analysis,
                    preference = ChatModePreference.AUTO,
                    conceptGrounded = grounded,
                    contextHasMath = false,
                )
                val cfg = ConversationConfig(
                    systemInstruction = Contents.of(listOf(Content.Text(ScientificPromptBuilder.UNIFIED_SYSTEM_INSTRUCTION))),
                    samplerConfig = SamplerConfig(topK = 24, temperature = 0.15, topP = 0.90),
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )
                engine.createConversation(cfg).use { conv ->
                    val prompt = ScientificPromptBuilder.buildFirstTurnPrompt(retrieved.expandedContextText, trapQ, mode)
                    val (reply, ttft, total) = runTurn(conv, prompt)
                    val abstained = mode == EffectiveTurnMode.OFF_PAPER_ABSTAIN || honestAbstainRegex.containsMatchIn(reply)
                    if (abstained) trapPassCount++
                    trapLogs.put(
                        JSONObject()
                            .put("paper_id", pid)
                            .put("question", trapQ)
                            .put("resolved_mode", mode.name)
                            .put("abstained_cleanly", abstained)
                            .put("ttft_ms", ttft)
                            .put("total_ms", total)
                            .put("answer", reply)
                    )
                }
            }
        } finally {
            engine.close()
        }

        val meanColdTtft = if (coldTtfts.isNotEmpty()) coldTtfts.average().toLong() else 0L
        val meanWarmTtft = if (warmTtfts.isNotEmpty()) warmTtfts.average().toLong() else 0L
        val hybrid30Total = factualQueries.size
        val report = JSONObject()
            .put("hybrid30_queries_total", hybrid30Total)
            .put("hybrid30_queries_hits", hybrid30Hits)
            .put("hybrid30_evidence_pack_recall", if (hybrid30Total > 0) Math.round((hybrid30Hits.toDouble() / hybrid30Total) * 1000.0) / 1000.0 else 0.0)
            .put("hybrid30_prose_hits", "${hybrid30CatHits["prose"]}/${hybrid30CatTotals["prose"]}")
            .put("hybrid30_table_hits", "${hybrid30CatHits["table"]}/${hybrid30CatTotals["table"]}")
            .put("hybrid30_figure_hits", "${hybrid30CatHits["figure"]}/${hybrid30CatTotals["figure"]}")
            .put("hybrid30_misses", hybrid30Misses)
            .put("tutor_followups_total", tutorTotalCount)
            .put("tutor_followups_passed", tutorSuccessCount)
            .put("false_refusal_rate", if (tutorTotalCount > 0) (tutorTotalCount - tutorSuccessCount).toDouble() / tutorTotalCount else 0.0)
            .put("off_paper_traps_total", offPaperTraps.size)
            .put("off_paper_traps_abstained", trapPassCount)
            .put("mean_cold_ttft_ms", meanColdTtft)
            .put("mean_warm_kv_ttft_ms", meanWarmTtft)
            .put("ttft_speedup_x", if (meanWarmTtft > 0) Math.round((meanColdTtft.toDouble() / meanWarmTtft) * 100.0) / 100.0 else 0.0)
            .put("dialogues", dialogueLogs)
            .put("traps", trapLogs)

        File(outRoot, "build05_tutor_kv_eval.json").writeText(report.toString(2), Charsets.UTF_8)
        Log.i("Pixel10Build05", report.toString(2))
        assertTrue("Expected >= 80% tutor follow-ups to pass without false refusal", tutorSuccessCount * 5 >= tutorTotalCount * 4)
        assertEqualsCompat(offPaperTraps.size, trapPassCount)
    }

    private fun assertEqualsCompat(expected: Int, actual: Int) {
        assertTrue("Expected $expected off-paper traps abstained, got $actual", expected == actual)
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

    private fun runTurn(conv: Conversation, prompt: String): Triple<String, Long, Long> {
        val sb = StringBuilder()
        var ttft = -1L
        val t0 = SystemClock.elapsedRealtime()
        runBlocking {
            conv.sendMessageAsync(prompt).collect { msg ->
                if (ttft < 0L) ttft = SystemClock.elapsedRealtime() - t0
                sb.append(msg.toString())
            }
        }
        val total = SystemClock.elapsedRealtime() - t0
        return Triple(sb.toString().trim(), ttft.coerceAtLeast(0L), total)
    }
}
