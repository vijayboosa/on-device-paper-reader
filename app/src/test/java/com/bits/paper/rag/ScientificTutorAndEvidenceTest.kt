package com.bits.paper.rag

import com.bits.paper.pdf2md.PdfChar
import com.bits.paper.pdf2md.PdfRect
import com.bits.paper.pdf2md.PdfToMarkdownConverter
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ScientificTutorAndEvidenceTest {

    @Test
    fun doubleLetterKerningPreservedWhileTrueFakeBoldOverlaysDeduplicated() {
        val converter = PdfToMarkdownConverter()
        // Simulate 10pt font where narrow letters ('t', 'r', 'l', 's') are only 2.8pt wide
        val wordText = "attention better error"
        val chars = mutableListOf<PdfChar>()
        var cursorX = 50f
        for (c in wordText) {
            val w = when (c) {
                ' ' -> 3.2f
                't', 'r', 'i', 'l' -> 2.7f
                else -> 4.6f
            }
            val ch = PdfChar(
                text = c.toString(),
                rect = PdfRect(cursorX, 500f, cursorX + w, 510f),
                fontSize = 10f,
            )
            chars += ch
            // Add a 0.35pt-shifted fake-bold publisher duplicate on 'a' and 'b'
            if (c == 'a' || c == 'b') {
                chars += ch.copy(rect = PdfRect(cursorX + 0.35f, 500.1f, cursorX + w + 0.35f, 510.1f))
            }
            cursorX += w
        }

        val deduped = converter.deduplicateOverlappingChars(chars)
        val words = converter.buildWords(deduped).map { it.text }
        assertEquals(listOf("attention", "better", "error"), words)
    }

    @Test
    fun postReferencesAppendixFiguresAndTablesAreRecovered() {
        val md = """
            <!-- page: 1 -->
            # BERT: Pre-training of Deep Bidirectional Transformers
            ## 1 Introduction
            We pre-train deep bidirectional representations from unlabeled text.
            <!-- page: 11 -->
            ## References
            [1] Ashish Vaswani et al. Attention is all you need. 2017.
            [2] Matthew Peters et al. Deep contextualized word representations. 2018.
            <!-- page: 13 -->
            ![Figure 3: Differences in pre-training model architectures between BERT, OpenAI GPT, and ELMo.](assets/p13_fig1.png)
            *Figure 3: Differences in pre-training model architectures between BERT, OpenAI GPT, and ELMo.*
            <!-- page: 14 -->
            ### A.1 Additional Ablation Results
            <table><tr><th>Steps</th><th>MNLI</th></tr><tr><td>100k</td><td>79.4</td></tr><tr><td>1M</td><td>84.6</td></tr></table>
        """.trimIndent()

        val tree = MarkdownDocumentChunker(includeReferences = false).chunk(md, docId = "bert")

        // Bibliography prose citations dropped
        assertFalse(tree.chunks.any { it.rawText.contains("Deep contextualized word representations") })

        // Post-References Figure 3 and Appendix A.1 Table recovered!
        val index = HybridDocumentIndex(tree)
        val figCtx = index.retrieve("Which figure illustrates differences in pre-training model architectures between BERT, OpenAI GPT, and ELMo?")
        assertEquals("assets/p13_fig1.png", figCtx.figureAssetPath)

        val appCtx = index.retrieve("What MNLI score did 1M steps achieve in the ablation?")
        assertTrue(appCtx.expandedContextText.contains("84.6"))
    }

    @Test
    fun symbolGlossaryBridgesSubscriptsAndGreekNamesAcrossSections() {
        val md = """
            <!-- page: 1 -->
            # Attention Is All You Need
            ## 3 Model Architecture
            ### 3.1 Encoder and Decoder Stacks
            The encoder is composed of a stack of N = 6 identical layers. All sub-layers produce outputs of dimension dmodel = 512.
            <!-- page: 5 -->
            ### 3.4 Embeddings and Softmax
            In our embedding layers, we multiply those weights by sqrt(dmodel). We also test Low-Rank Adaptation (LoRA) with β1 = 0.9 and β2 = 0.999.
        """.trimIndent()

        val tree = MarkdownDocumentChunker().chunk(md, docId = "1706")
        val index = HybridDocumentIndex(tree)

        // Querying d_model even when §3.4 hits should surface `dmodel = 512` via the glossary!
        val ctx = index.retrieve("Why do the embedding layers multiply weights by sqrt(d_model), and what is d_model?")
        assertTrue(ctx.expandedContextText.contains("512"))

        // Querying ASCII "beta2" resolves Unicode "β2 = 0.999"
        val defs = index.knowledgeIndex.lookupRelevantDefinitions("What is beta2?", "")
        assertTrue(defs.any { it.symbol.contains("0.999") })
    }

    @Test
    fun queryAnalyzerRoutesModesStripsMetaNoiseAndGatesOffPaperTopics() {
        // 1. Single-turn pedagogical request with domain concept
        val q1 = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Can you explain Scaled Dot-Product Attention with a simpler example?",
            hasPriorTurn = false,
        )
        assertEquals(ScientificQueryMode.WORKED_EXAMPLE, q1.detectedMode)
        assertFalse(q1.isReferentialFollowUp)
        assertTrue(q1.cleanedRetrievalQuery.contains("Scaled Dot-Product Attention"))
        assertFalse(q1.cleanedRetrievalQuery.contains("simpler example", ignoreCase = true))

        // 2. Multi-turn referential follow-up ("that")
        val q2 = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Can you explain that with a simpler example?",
            hasPriorTurn = true,
        )
        assertEquals(ScientificQueryMode.WORKED_EXAMPLE, q2.detectedMode)
        assertTrue(q2.isReferentialFollowUp)

        // 3. Analogy follow-up chip
        val q3 = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Give me an intuitive everyday analogy for that.",
            hasPriorTurn = true,
        )
        assertEquals(ScientificQueryMode.INTUITION_ANALOGY, q3.detectedMode)
        assertTrue(q3.isReferentialFollowUp)

        // 4. Off-paper trap blocked by ConceptExistenceGate
        val resnetMd = """
            <!-- page: 1 -->
            # Deep Residual Learning for Image Recognition
            ## 3 Deep Residual Learning
            Instead of hoping each few stacked layers directly fit a desired underlying mapping, we explicitly let these layers fit a residual mapping F(x) := H(x) - x.
        """.trimIndent()
        val tree = MarkdownDocumentChunker().chunk(resnetMd, docId = "1512")
        val index = HybridDocumentIndex(tree)

        val offPaper = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Explain quantum teleportation entanglement with a simpler example",
            hasPriorTurn = false,
        )
        val retrievedOff = index.retrieve(offPaper.rawQuestion)
        val groundedOff = ConceptExistenceGate.isConceptGroundedInPaper(offPaper, retrievedOff, tree)
        assertFalse("Off-paper topic must fail ConceptExistenceGate", groundedOff)
        assertEquals(
            EffectiveTurnMode.OFF_PAPER_ABSTAIN,
            ScientificQueryAnalyzer.resolveEffectiveMode(offPaper, ChatModePreference.AUTO, groundedOff, contextHasMath = false),
        )

        // In-paper concept passes ConceptExistenceGate
        val inPaper = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Explain residual mapping F(x) with a simpler example",
            hasPriorTurn = false,
        )
        val retrievedIn = index.retrieve(inPaper.rawQuestion)
        val groundedIn = ConceptExistenceGate.isConceptGroundedInPaper(inPaper, retrievedIn, tree)
        assertTrue("In-paper topic must pass ConceptExistenceGate", groundedIn)
        assertEquals(
            EffectiveTurnMode.WORKED_EXAMPLE,
            ScientificQueryAnalyzer.resolveEffectiveMode(inPaper, ChatModePreference.AUTO, groundedIn, contextHasMath = true),
        )
    }

    @Test
    fun tutorParserAndNumericVerifierSeparatePaperFactsFromToyNumbers() {
        val evidence = """
            [Paper Notation & Definitions]
            - dmodel = 512: outputs of dimension dmodel = 512 (p. 3)
            Attention Is All You Need > 6.1 Machine Translation (Page 8)
            The big model achieves 28.4 BLEU on WMT 2014 English-to-German and 41.8 BLEU on English-to-French.
        """.trimIndent()

        val validReply = """
            From the Paper
            The Transformer (big) model uses dimension 512 in its base formulation and reaches 28.4 BLEU on WMT 2014 English-to-German.

            Illustrative Example (Not from Paper)
            Suppose we shrink embeddings to a tiny 2x2 toy vector [0.25, 0.75] with 16 toy parameters instead of 65,000,000. Multiplying by 2 gives [0.50, 1.50].
        """.trimIndent()

        val parsed = TutorResponseParser.parse(validReply)
        assertTrue(parsed.hasTwoZones)
        assertNotNull(parsed.illustrativeZone)
        assertEquals(
            emptyList<String>(),
            NumericGroundingVerifier.findUngroundedPaperNumbers(parsed.paperZone, evidence),
        )

        val hallucinatedPaperZone = "GPT-2 LoRA achieved a BLEU score of 911.3 on WMT 2014."
        assertEquals(
            listOf("911.3"),
            NumericGroundingVerifier.findUngroundedPaperNumbers(hallucinatedPaperZone, evidence),
        )

        // Broken self-refusing Illustrative Example zone is suppressed so empty refusal boxes never render
        val brokenRefusalReply = """
            From the Paper
            The paper introduces the Transformer architecture based solely on attention mechanisms.

            Illustrative Example (Not from Paper)
            Since the provided evidence does not contain a procedure example, I cannot illustrate a method step by step.
        """.trimIndent()
        val parsedRefusal = TutorResponseParser.parse(brokenRefusalReply)
        assertFalse("Self-refusing example box must be suppressed", parsedRefusal.hasTwoZones)
    }

    @Test
    fun documentOverviewQueriesDoNotMisfireAnaphoraAndBuildOverviewEvidencePack() {
        val md = """
            <!-- page: 1 -->
            # Attention Is All You Need
            ## Abstract
            We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.
            <!-- page: 3 -->
            ## 3 Model Architecture
            The Transformer follows an encoder-decoder structure using stacked self-attention and point-wise, fully connected layers (dmodel = 512).
            <!-- page: 8 -->
            ## 6 Results
            On WMT 2014 English-to-German translation, Transformer (big) achieves 28.4 BLEU.
        """.trimIndent()
        val tree = MarkdownDocumentChunker().chunk(md, docId = "1706")
        val index = HybridDocumentIndex(tree)

        // Even after a prior section turn (`hasPriorTurn = true`), "what is this doc about?" must NOT misfire anaphora!
        val qOverview = ScientificQueryAnalyzer.analyze(
            rawQuestion = "what is this doc about?",
            hasPriorTurn = true,
        )
        assertTrue(qOverview.isDocumentOverview)
        assertFalse("Whole-doc noun 'this doc' must not be treated as section anaphora", qOverview.isReferentialFollowUp)
        assertEquals(ScientificQueryMode.EXTRACTIVE_FACT, qOverview.detectedMode)

        val overviewCtx = index.retrieveOverview()
        assertEquals(HybridDocumentIndex.OVERVIEW_CONTEXT_KEY, overviewCtx.contextKey)
        assertTrue(overviewCtx.expandedContextText.contains("Transformer"))
        assertTrue(overviewCtx.expandedContextText.contains("28.4 BLEU"))

        // Follow-up chip or Explain + Example mode on whole-doc overview resolves cleanly to grounded WORKED_EXAMPLE
        val qOverviewEx = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Explain what this paper's core method does with a concrete, simple example.",
            hasPriorTurn = true,
        )
        assertTrue(qOverviewEx.isDocumentOverview)
        assertEquals(ScientificQueryMode.WORKED_EXAMPLE, qOverviewEx.detectedMode)
        assertTrue(ConceptExistenceGate.isConceptGroundedInPaper(qOverviewEx, overviewCtx, tree))
        assertEquals(
            EffectiveTurnMode.WORKED_EXAMPLE,
            ScientificQueryAnalyzer.resolveEffectiveMode(
                analysis = qOverviewEx,
                preference = ChatModePreference.AUTO,
                conceptGrounded = true,
                contextHasMath = false,
            ),
        )

        // Open-ended achievement question ("What exactly is this paper trying to achieve?") also routes to overview
        val qAchieve = ScientificQueryAnalyzer.analyze(
            rawQuestion = "What exactly is this paper trying to achieve?",
            hasPriorTurn = true,
        )
        assertTrue(qAchieve.isDocumentOverview)
        assertFalse(qAchieve.isReferentialFollowUp)

        // Every regular section retrieval ALSO carries the Always-On [Paper Thesis] card!
        val secCtx = index.retrieve("What BLEU score did Transformer big achieve on English-to-German?")
        assertTrue("Every retrieval pack should include [Paper Thesis]", secCtx.expandedContextText.contains("[Paper Thesis]"))
        assertTrue(secCtx.expandedContextText.contains("dispensing with recurrence"))
    }

    @Test
    fun build06TemporalScopeOffPaperBackgroundMathEquationExplainAndArithmeticVerifier() {
        val md = $$$"""
            <!-- page: 1 -->
            # Attention Is All You Need
            ## Abstract
            We propose the Transformer, based solely on attention mechanisms.
            <!-- page: 4 -->
            ## 3.2 Attention
            Scaled Dot-Product Attention is $\text{Attention}(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$ (1).
        """.trimIndent()
        val tree = MarkdownDocumentChunker().chunk(md, docId = "1706")
        val index = HybridDocumentIndex(tree)

        // 1. Temporal / live 2026 web-state query -> TEMPORAL_EXTERNAL
        val qTemporal = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Is this model still state-of-the-art today in 2026, or have newer papers beat it?",
            hasPriorTurn = false,
        )
        assertEquals(ScientificQueryMode.TEMPORAL_EXTERNAL, qTemporal.detectedMode)
        assertEquals(
            EffectiveTurnMode.TEMPORAL_EXTERNAL,
            ScientificQueryAnalyzer.resolveEffectiveMode(qTemporal, ChatModePreference.AUTO, conceptGrounded = true, contextHasMath = false),
        )

        // 2. Non-numeric vs numeric example preference
        val qQualExample = ScientificQueryAnalyzer.analyze("Can you provide any example of how this works?", hasPriorTurn = true)
        assertEquals(ScientificQueryMode.WORKED_EXAMPLE, qQualExample.detectedMode)
        assertFalse("Should default to qualitative/scenario example when numbers aren't requested", qQualExample.prefersNumericExample)

        val qNumExample = ScientificQueryAnalyzer.analyze("Give me an example plugging in tiny numbers.", hasPriorTurn = true)
        assertEquals(ScientificQueryMode.WORKED_EXAMPLE, qNumExample.detectedMode)
        assertTrue(qNumExample.prefersNumericExample)

        // 3. In-paper Equation Explanation -> EQUATION_EXPLAIN + [Equation Operator Guide]
        val qInEq = ScientificQueryAnalyzer.analyze("Explain the softmax equation in Section 3.2.", hasPriorTurn = false)
        val eqCtx = index.retrieve(qInEq.rawQuestion)
        assertTrue(eqCtx.expandedContextText.contains("[Equation Operator Guide]"))
        assertEquals(ScientificQueryMode.EQUATION_EXPLAIN, qInEq.detectedMode)
        assertEquals(
            EffectiveTurnMode.EQUATION_EXPLAIN,
            ScientificQueryAnalyzer.resolveEffectiveMode(qInEq, ChatModePreference.AUTO, conceptGrounded = true, contextHasMath = true),
        )

        // 4. Off-paper mathematical equation / concept -> BACKGROUND_MATH (instead of dead-end refusal!)
        val qOffMath = ScientificQueryAnalyzer.analyze(
            rawQuestion = $$$"""Explain this complex mathematical equation: $D_{KL}(P \parallel Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}$""",
            hasPriorTurn = false,
        )
        val offMathCtx = index.retrieve(qOffMath.rawQuestion)
        val offMathGrounded = ConceptExistenceGate.isConceptGroundedInPaper(qOffMath, offMathCtx, tree)
        assertFalse(offMathGrounded)
        assertTrue(qOffMath.isMathOrEquationQuery)
        assertEquals(
            EffectiveTurnMode.BACKGROUND_MATH,
            ScientificQueryAnalyzer.resolveEffectiveMode(qOffMath, ChatModePreference.AUTO, offMathGrounded, contextHasMath = true),
        )

        // 5. Non-math unrelated off-paper trap ("CRISPR-Cas9") STILL abstains cleanly -> OFF_PAPER_ABSTAIN
        val qCrispr = ScientificQueryAnalyzer.analyze(
            rawQuestion = "Explain CRISPR-Cas9 guide RNA gene editing with a simple analogy.",
            hasPriorTurn = false,
        )
        val crisprGrounded = ConceptExistenceGate.isConceptGroundedInPaper(qCrispr, index.retrieve(qCrispr.rawQuestion), tree)
        assertFalse(crisprGrounded)
        assertFalse(qCrispr.isMathOrEquationQuery)
        assertEquals(
            EffectiveTurnMode.OFF_PAPER_ABSTAIN,
            ScientificQueryAnalyzer.resolveEffectiveMode(qCrispr, ChatModePreference.AUTO, crisprGrounded, contextHasMath = false),
        )

        // 6. BasicArithmeticVerifier catches our exact Run-1 2B mental-math slip (4 + 15 + 18 = 211) while passing valid math!
        assertEquals(
            emptyList<String>(),
            BasicArithmeticVerifier.findArithmeticSlips("1 * 3 + 2 * 4 = 11 and 3 + 8 = 11"),
        )
        val slips = BasicArithmeticVerifier.findArithmeticSlips("Row 1 is 1 + 4 + 9 = 14, Row 2 is 4 + 15 + 18 = 211.")
        assertEquals(1, slips.size)
        assertTrue(slips.single().contains("expected 37"))
    }

    @Test
    fun real6PaperCorpusEvidencePackLiftsRecallAboveStep4Baseline() {
        val evalOutRoot = File("../bench/eval/results/eval_out").takeIf { it.isDirectory }
            ?: File("bench/eval/results/eval_out").takeIf { it.isDirectory }
            ?: return
        val resultsDir = evalOutRoot.parentFile ?: return
        val evalDir = resultsDir.parentFile ?: return
        val queriesFile = File(evalDir, "eval_queries.json").takeIf { it.isFile }
            ?: return

        // Simple regex parser for eval_queries.json so JVM unit test needs no org.json dependency
        val rawJson = queriesFile.readText(Charsets.UTF_8)
        val entryRegex = Regex(
            """\{\s*"id":\s*"([^"]+)",\s*"paper_id":\s*"([^"]+)",\s*"category":\s*"([^"]+)",\s*"question":\s*"([^"]+)",\s*"expected":\s*"([^"]+)"\s*}"""
        )
        val queries = entryRegex.findAll(rawJson).map { m ->
            listOf(m.groupValues[1], m.groupValues[2], m.groupValues[3], m.groupValues[4], m.groupValues[5])
        }.toList()
        assertEquals(30, queries.size)

        val chunker = MarkdownDocumentChunker()
        val indexByPaper = queries.map { it[1] }.distinct().associateWith { pid ->
            val md = File(evalOutRoot, "$pid/document.md").readText(Charsets.UTF_8)
            HybridDocumentIndex(chunker.chunk(md, docId = pid))
        }

        var hits = 0
        var totalPromptChars = 0
        val catHits = mutableMapOf("prose" to 0, "table" to 0, "figure" to 0)
        val catTotals = mutableMapOf("prose" to 0, "table" to 0, "figure" to 0)
        val misses = mutableListOf<String>()
        val queryJsonRows = mutableListOf<String>()

        for ((qid, pid, category, question, expected) in queries) {
            val idx = indexByPaper.getValue(pid)
            val ctx = idx.retrieve(question, queryEmbedding = null, topK = 4, maxContextChars = 5200)
            val promptChars = ctx.expandedContextText.length
            totalPromptChars += promptChars
            val ok = ctx.expandedContextText.contains(expected, ignoreCase = true) ||
                (ctx.figureAssetPath?.contains(expected, ignoreCase = true) == true)
            catTotals[category] = (catTotals[category] ?: 0) + 1
            if (ok) {
                hits++
                catHits[category] = (catHits[category] ?: 0) + 1
            } else {
                misses += "$qid($pid:$expected)"
            }
            val safeHeading = ctx.primarySection.headingPath.joinToString(" > ").replace("\"", "\\\"")
            queryJsonRows += """    {"id": "$qid", "paper_id": "$pid", "category": "$category", "hit": $ok, "prompt_chars": $promptChars, "primary_section": "$safeHeading"}"""
        }

        val recall = hits.toDouble() / queries.size
        val avgPromptChars = totalPromptChars / queries.size
        val proseRecall = (catHits["prose"] ?: 0).toDouble() / (catTotals["prose"] ?: 1)
        val tableRecall = (catHits["table"] ?: 0).toDouble() / (catTotals["table"] ?: 1)
        val figureRecall = (catHits["figure"] ?: 0).toDouble() / (catTotals["figure"] ?: 1)

        val summaryJson = buildString {
            appendLine("{")
            appendLine("""  "build": "Build 05 — Hit-Centered Evidence Pack + CrossRef Pinning + Post-References Appendix Recovery",""")
            appendLine("""  "corpus_papers": 6,""")
            appendLine("""  "total_queries": ${queries.size},""")
            appendLine("""  "max_context_chars_budget": 5200,""")
            appendLine("""  "avg_prompt_chars": $avgPromptChars,""")
            appendLine("""  "step4_baseline_recall_at_6500_chars": {"overall": 0.767, "hits": 23, "prose": 0.857, "table": 0.500, "figure": 0.833},""")
            appendLine("""  "build05_recall_at_5200_chars": {""")
            appendLine("""    "overall": ${String.format("%.3f", recall)},""")
            appendLine("""    "hits": $hits,""")
            appendLine("""    "prose": ${String.format("%.3f", proseRecall)},""")
            appendLine("""    "prose_hits": "${catHits["prose"]}/${catTotals["prose"]}",""")
            appendLine("""    "table": ${String.format("%.3f", tableRecall)},""")
            appendLine("""    "table_hits": "${catHits["table"]}/${catTotals["table"]}",""")
            appendLine("""    "figure": ${String.format("%.3f", figureRecall)},""")
            appendLine("""    "figure_hits": "${catHits["figure"]}/${catTotals["figure"]}"""")
            appendLine("  },")
            appendLine("""  "knowledge_index_stats": {""")
            val indexEntries = indexByPaper.entries.toList()
            indexEntries.forEachIndexed { i, (pid, idx) ->
                val ki = idx.knowledgeIndex
                val comma = if (i + 1 < indexEntries.size) "," else ""
                appendLine("""    "$pid": {"definitions": ${ki.definitions.size}, "tables_indexed": ${ki.indexedTableCount}, "figures_indexed": ${ki.indexedFigureCount}, "sections_indexed": ${ki.indexedSectionCount}}$comma""")
            }
            appendLine("  },")
            appendLine("""  "remaining_misses": [${misses.joinToString(", ") { "\"$it\"" }}],""")
            appendLine("""  "queries": [""")
            appendLine(queryJsonRows.joinToString(",\n"))
            appendLine("  ]")
            appendLine("}")
        }
        File(resultsDir, "build05_evidence_pack_eval.json").writeText(summaryJson, Charsets.UTF_8)

        println(
            "Build 05 6-Paper Evidence Pack Recall: $hits/${queries.size} (${String.format("%.3f", recall)}), " +
                "prose=${catHits["prose"]}/${catTotals["prose"]}, table=${catHits["table"]}/${catTotals["table"]}, " +
                "figure=${catHits["figure"]}/${catTotals["figure"]}, avgPromptChars=$avgPromptChars, misses=$misses"
        )
        // Step 4 ast_bm25 baseline was 23/30 (0.767). Build 05 Evidence Pack + CrossRef + Appendix recovery must exceed 0.90!
        assertTrue("Expected Build 05 recall >= 0.90, got $recall (misses=$misses)", recall >= 0.90)
    }
}
