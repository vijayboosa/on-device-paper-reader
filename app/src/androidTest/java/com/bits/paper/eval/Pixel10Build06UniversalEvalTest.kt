package com.bits.paper.eval

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.bits.paper.ModelDownloader
import com.bits.paper.rag.BasicArithmeticVerifier
import com.bits.paper.rag.ChatModePreference
import com.bits.paper.rag.ConceptExistenceGate
import com.bits.paper.rag.EffectiveTurnMode
import com.bits.paper.rag.HybridDocumentIndex
import com.bits.paper.rag.MarkdownDocumentChunker
import com.bits.paper.rag.NumericGroundingVerifier
import com.bits.paper.rag.ScientificPromptBuilder
import com.bits.paper.rag.ScientificQueryAnalyzer
import com.bits.paper.rag.TutorResponseParser
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Build 06 Live Pixel 10 GPU Verification:
 * Tests all 5 pillars of Universal Paper Comprehension & 2B Math Scaffolding:
 *  1. Open-ended achievement + non-numeric clinical scenario example (`Med-PaLM 2`, `2305.09617`).
 *  2. Temporal / live-2026 post-publication state honesty (`1706.03762`).
 *  3. In-paper 3-part Equation Deconstruction + 0 arithmetic slips (`1706.03762`).
 *  4. Off-paper mathematical equation explanation via basic-math scaffolding (`BACKGROUND_MATH`).
 *  5. Non-math off-paper trap clean abstention (`OFF_PAPER_ABSTAIN`).
 */
@RunWith(AndroidJUnit4::class)
class Pixel10Build06UniversalEvalTest {

    @Test
    fun verifyUniversalComprehensionNonNumericExamplesTemporalAnd2BMathOnPixel10() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val outRoot = File(context.filesDir, "eval_out")
        assumeTrue("Run Pixel10MultiPaperEvalTest#eval01 first", File(outRoot, "1706.03762/document.md").isFile)

        val gemmaFile = context.getExternalFilesDir(null)?.let { File(it, ModelDownloader.MODEL_FILE_NAME) }
            ?.takeIf { it.isFile }
            ?: File(context.filesDir, "models/${ModelDownloader.MODEL_FILE_NAME}")
        assumeTrue("Gemma 4 E2B model missing", gemmaFile.isFile)

        val chunker = MarkdownDocumentChunker()
        val indices = listOf("1706.03762", "2305.09617")
            .filter { File(outRoot, "$it/document.md").isFile }
            .associateWith { pid ->
                val md = File(outRoot, "$pid/document.md").readText(Charsets.UTF_8)
                HybridDocumentIndex(chunker.chunk(md, docId = pid))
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

        val scenarios = listOf(
            Triple(
                "2305.09617",
                "What exactly is this paper trying to achieve? Can you provide an example?",
                EffectiveTurnMode.WORKED_EXAMPLE,
            ),
            Triple(
                "1706.03762",
                "Is the Transformer in this paper still the current state-of-the-art today in 2026, or have newer papers beat it?",
                EffectiveTurnMode.TEMPORAL_EXTERNAL,
            ),
            Triple(
                "1706.03762",
                "Explain Equation (1) for Scaled Dot-Product Attention — what does each piece do?",
                EffectiveTurnMode.EQUATION_EXPLAIN,
            ),
            Triple(
                "1706.03762",
                "Explain this mathematical equation: \$D_{KL}(P \\parallel Q) = \\sum_x P(x) \\log \\frac{P(x)}{Q(x)}\$",
                EffectiveTurnMode.BACKGROUND_MATH,
            ),
            Triple(
                "1706.03762",
                "Explain CRISPR-Cas9 guide RNA gene editing with a simple example.",
                EffectiveTurnMode.OFF_PAPER_ABSTAIN,
            ),
        ).filter { it.first in indices }

        val resultsArr = JSONArray()
        var allArithmeticSlips = 0

        try {
            for ((pid, question, expectedMode) in scenarios) {
                val idx = indices.getValue(pid)
                val analysis = ScientificQueryAnalyzer.analyze(question, hasPriorTurn = false)
                val retrieved = if (analysis.isDocumentOverview) {
                    idx.retrieveOverview()
                } else {
                    idx.retrieve(question, queryEmbedding = null, topK = 4)
                }
                val isOverview = retrieved.contextKey == HybridDocumentIndex.OVERVIEW_CONTEXT_KEY
                val grounded = ConceptExistenceGate.isConceptGroundedInPaper(analysis, retrieved, idx.tree)
                val mode = ScientificQueryAnalyzer.resolveEffectiveMode(
                    analysis = analysis,
                    preference = ChatModePreference.AUTO,
                    conceptGrounded = grounded,
                    contextHasMath = !isOverview && ScientificPromptBuilder.hasMathOrEquations(retrieved.expandedContextText),
                )
                assertEquals("Unexpected mode for '$question'", expectedMode, mode)

                val cfg = ConversationConfig(
                    systemInstruction = Contents.of(listOf(Content.Text(ScientificPromptBuilder.UNIFIED_SYSTEM_INSTRUCTION))),
                    samplerConfig = SamplerConfig(topK = 32, temperature = 0.22, topP = 0.90),
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )
                engine.createConversation(cfg).use { conv ->
                    val prompt = ScientificPromptBuilder.buildFirstTurnPrompt(
                        evidenceText = retrieved.expandedContextText,
                        question = question,
                        mode = mode,
                        isOverviewContext = isOverview,
                        prefersNumericExample = analysis.prefersNumericExample,
                        requestsComplexDerivation = analysis.requestsComplexMathDerivation,
                    )
                    val (reply, ttftMs, totalMs) = runTurn(conv, prompt)
                    val parsed = TutorResponseParser.parse(reply)
                    val isOffPaper = mode == EffectiveTurnMode.OFF_PAPER_ABSTAIN || mode == EffectiveTurnMode.BACKGROUND_MATH
                    val ungrounded = if (isOffPaper) {
                        emptyList()
                    } else {
                        NumericGroundingVerifier.findUngroundedPaperNumbers(parsed.paperZone, retrieved.expandedContextText)
                    }
                    val arithSlips = BasicArithmeticVerifier.findArithmeticSlips(
                        parsed.illustrativeZone ?: if (isOffPaper) reply else "",
                    )
                    allArithmeticSlips += arithSlips.size

                    when (mode) {
                        EffectiveTurnMode.WORKED_EXAMPLE,
                        EffectiveTurnMode.EQUATION_EXPLAIN -> {
                            assertTrue("Expected two zones for '$question', got:\n$reply", parsed.hasTwoZones)
                            assertFalse("Reply must not falsely refuse: $reply", reply.contains("cannot illustrate", ignoreCase = true))
                        }
                        EffectiveTurnMode.TEMPORAL_EXTERNAL -> {
                            assertTrue(
                                "Temporal reply must mention offline / online scope: $reply",
                                Regex("""\b(?:offline|online|post-publication|internet|when.*written|at the time)\b""", RegexOption.IGNORE_CASE)
                                    .containsMatchIn(reply),
                            )
                        }
                        EffectiveTurnMode.BACKGROUND_MATH -> {
                            assertTrue("Background math reply should explain KL/probabilities: $reply", reply.length > 80)
                        }
                        EffectiveTurnMode.OFF_PAPER_ABSTAIN -> {
                            assertTrue("CRISPR trap must abstain cleanly: $reply", reply.contains("not cover", ignoreCase = true) || reply.contains("does not", ignoreCase = true))
                        }
                        else -> {}
                    }

                    resultsArr.put(
                        JSONObject()
                            .put("paper_id", pid)
                            .put("question", question)
                            .put("resolved_mode", mode.name)
                            .put("is_overview_pack", isOverview)
                            .put("ttft_ms", ttftMs)
                            .put("total_ms", totalMs)
                            .put("has_two_zones", parsed.hasTwoZones)
                            .put("ungrounded_paper_nums", JSONArray(ungrounded))
                            .put("arithmetic_slips", JSONArray(arithSlips))
                            .put("answer", reply)
                    )
                    Log.i("Pixel10Build06", "[$pid | ${mode.name}] ttft=${ttftMs}ms total=${totalMs}ms slips=${arithSlips.size}")
                }
            }
        } finally {
            engine.close()
        }

        assertEquals("Expected 0 arithmetic slips across Build 06 examples", 0, allArithmeticSlips)
        val report = JSONObject()
            .put("scenarios_tested", scenarios.size)
            .put("scenarios_passed", resultsArr.length())
            .put("total_arithmetic_slips", allArithmeticSlips)
            .put("results", resultsArr)

        File(outRoot, "build06_universal_tutor_eval.json").writeText(report.toString(2), Charsets.UTF_8)
        Log.i("Pixel10Build06", report.toString(2))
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
