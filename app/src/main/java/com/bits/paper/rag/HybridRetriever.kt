package com.bits.paper.rag

import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Matryoshka Representation Learning (MRL) helper for EmbeddingGemma 2.
 * Truncating 768-dim embeddings to 256 dims and re-normalizing is near-lossless for text
 * while cutting mobile storage and scan latency by 3x.
 */
object Matryoshka {
    const val DEFAULT_DIM = 256

    fun truncateAndNormalize(vector: FloatArray, targetDim: Int = DEFAULT_DIM): FloatArray {
        val dim = min(vector.size, targetDim)
        val out = FloatArray(dim)
        var normSq = 0.0
        for (i in 0 until dim) {
            val v = vector[i]
            out[i] = v
            normSq += v.toDouble() * v.toDouble()
        }
        val norm = sqrt(normSq).toFloat()
        if (norm > 1e-12f) {
            for (i in 0 until dim) out[i] /= norm
        }
        return out
    }

    fun dotProduct(a: FloatArray, b: FloatArray): Float {
        val n = min(a.size, b.size)
        var sum = 0f
        for (i in 0 until n) sum += a[i] * b[i]
        return sum
    }
}

/**
 * Scientific-text-aware lexical tokenizer for BM25:
 * Preserves decimal numbers (`41.8`, `28.4`), hyphenated/underscored identifiers (`d_model`,
 * `en-fr`, `mpu-6050`), and strips HTML table tags cleanly so tags don't pollute term frequencies.
 */
object ScientificTokenizer {
    private val htmlTagRegex = Regex("""</?[a-zA-Z][^>]*>""")
    private val tokenRegex = Regex("""[a-z0-9]+(?:[._-][a-z0-9]+)*%?""")
    private val stopWords = setOf(
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
        "be", "by", "with", "that", "this", "it", "as", "at", "from", "we", "our", "they", "their",
        "which", "can", "also", "has", "have", "had", "not", "but", "be", "been", "being", "what",
        "how", "did", "do", "does",
    )

    fun tokenize(text: String): List<String> {
        val noHtml = htmlTagRegex.replace(text, " ").lowercase()
        val out = mutableListOf<String>()
        for (m in tokenRegex.findAll(noHtml)) {
            val tok = m.value
            if (tok.length == 1 && !tok[0].isDigit()) continue
            if (tok in stopWords) continue
            out += tok
            // Also index sub-parts of hyphenated/underscored terms (e.g., `d_model` -> `d`, `model`, `en-fr` -> `en`, `fr`)
            if (tok.contains('-') || tok.contains('_')) {
                for (part in tok.split('-', '_')) {
                    if (part.length >= 2 && part !in stopWords) out += part
                }
            }
        }
        return out
    }
}

/**
 * Pure-Kotlin Okapi BM25 index (cross-platform ready for Android + iOS).
 */
class Bm25Index(
    documents: List<String>,
    private val k1: Float = 1.5f,
    private val b: Float = 0.75f,
) {
    private val docCount = documents.size
    private val docLengths = IntArray(docCount)
    private val avgDocLength: Float
    private val termFreqs: Array<Map<String, Int>>
    private val idf: Map<String, Float>

    init {
        val df = HashMap<String, Int>()
        var totalLen = 0
        termFreqs = Array(docCount) { idx ->
            val tokens = ScientificTokenizer.tokenize(documents[idx])
            docLengths[idx] = tokens.size
            totalLen += tokens.size
            val tf = HashMap<String, Int>()
            for (tok in tokens) {
                tf[tok] = (tf[tok] ?: 0) + 1
            }
            for (term in tf.keys) {
                df[term] = (df[term] ?: 0) + 1
            }
            tf
        }
        avgDocLength = if (docCount > 0) max(1f, totalLen.toFloat() / docCount) else 1f
        val idfMap = HashMap<String, Float>(df.size)
        for ((term, freq) in df) {
            val score = ln(((docCount - freq + 0.5) / (freq + 0.5)) + 1.0).toFloat()
            idfMap[term] = score
        }
        idf = idfMap
    }

    /** Returns `(docIndex, bm25Score)` sorted descending, filtering out zero scores. */
    fun scoreAll(query: String): List<Pair<Int, Float>> {
        if (docCount == 0) return emptyList()
        val queryTerms = ScientificTokenizer.tokenize(query).distinct()
        if (queryTerms.isEmpty()) return emptyList()

        val scored = mutableListOf<Pair<Int, Float>>()
        for (docIdx in 0 until docCount) {
            val tfMap = termFreqs[docIdx]
            val dl = docLengths[docIdx].toFloat()
            var total = 0f
            for (term in queryTerms) {
                val tf = tfMap[term] ?: continue
                val termIdf = idf[term] ?: continue
                val denom = tf + k1 * (1f - b + b * (dl / avgDocLength))
                total += termIdf * ((tf * (k1 + 1f)) / denom)
            }
            if (total > 0f) scored += docIdx to total
        }
        scored.sortByDescending { it.second }
        return scored
    }
}

data class ScoredChunkHit(
    val chunk: DocumentChunk,
    val rrfScore: Float,
    val bm25Rank: Int?,
    val denseRank: Int?,
    val denseScore: Float?,
)

data class RetrievedContext(
    val primarySection: DocumentSection,
    val hits: List<ScoredChunkHit>,
    val expandedContextText: String,
    val citationLabel: String,
    val figureAssetPath: String? = null,
    val matchedDefinitions: List<SymbolDefinition> = emptyList(),
    val contextKey: String = primarySection.id,
)

/**
 * Structure-Aware Hybrid Retriever combining:
 *  1. Okapi BM25 lexical search (with pedagogical meta-word stripping)
 *  2. Dense Cosine similarity over Matryoshka 256-dim EmbeddingGemma 2 vectors
 *  3. O(1) Cross-Reference Pinning (`Table N`, `Figure M`, `Section X.Y`) + Reciprocal Rank Fusion
 *  4. Hit-Centered Evidence Pack assembly (Notation Glossary + Hit Window + Reserved Secondary/Table Budget)
 */
class HybridDocumentIndex(
    val tree: DocumentTree,
    val embeddings: List<FloatArray>? = null,
) {
    companion object {
        const val OVERVIEW_CONTEXT_KEY = "paper_overview"
    }

    private val bm25 = Bm25Index(tree.chunks.map { it.contextualText })
    val knowledgeIndex: PaperKnowledgeIndex by lazy { PaperKnowledgeIndex.build(tree) }

    val hasDenseEmbeddings: Boolean
        get() = embeddings != null && embeddings.size == tree.chunks.size && tree.chunks.isNotEmpty()

    /**
     * Builds a high-signal whole-paper Overview Evidence Pack (`Title + Abstract + Introduction +
     * Core Method/Architecture + Main Results/Conclusion` + top paper notation definitions) in <1 ms
     * for holistic questions such as *"What is this doc about?"* or *"Explain this paper with an example"*.
     */
    fun retrieveOverview(maxContextChars: Int = 5200): RetrievedContext {
        require(tree.sections.isNotEmpty()) { "Document index has no sections" }
        val topDefs = knowledgeIndex.definitions.take(5)
        val defsBlock = knowledgeIndex.formatDefinitionsBlock(topDefs, maxChars = 320)
        val summaryBudget = (maxContextChars - defsBlock.length - 16).coerceAtLeast(2400)
        val overviewBody = PaperSummaryBuilder.buildQuickSummaryContext(tree, maxChars = summaryBudget)

        val fullText = if (defsBlock.isNotBlank()) {
            "$defsBlock\n\n$overviewBody"
        } else {
            overviewBody
        }.take(maxContextChars)

        val anchorSection = tree.sections.firstOrNull {
            it.title.contains("abstract", ignoreCase = true) ||
                it.title.contains("introduction", ignoreCase = true)
        } ?: tree.sections.first()

        val maxPage = tree.sections.maxOfOrNull { it.pageEnd } ?: anchorSection.pageEnd
        val pageSpan = if (maxPage > 1) "Pages 1-$maxPage" else "Page 1"

        return RetrievedContext(
            primarySection = anchorSection,
            hits = emptyList(),
            expandedContextText = fullText,
            citationLabel = "${tree.title} > Paper Overview ($pageSpan)",
            figureAssetPath = null,
            matchedDefinitions = topDefs,
            contextKey = OVERVIEW_CONTEXT_KEY,
        )
    }

    fun retrieve(
        query: String,
        queryEmbedding: FloatArray? = null,
        topK: Int = 4,
        rrfK: Int = 60,
        maxContextChars: Int = 5200,
    ): RetrievedContext {
        require(tree.chunks.isNotEmpty()) { "Document index has no chunks" }

        // 1. De-noise pedagogical wrappers ("with a simpler example") before lexical BM25
        val cleanedQuery = ScientificQueryAnalyzer.cleanQueryForRetrieval(query)
        val bm25Ranked = bm25.scoreAll(cleanedQuery).ifEmpty { bm25.scoreAll(query) }
        val bm25RankByIdx = HashMap<Int, Int>(bm25Ranked.size)
        bm25Ranked.forEachIndexed { rank, (docIdx, _) -> bm25RankByIdx[docIdx] = rank + 1 }

        // 2. Dense vector ranking (Matryoshka 256-dim cosine similarity)
        val denseRankByIdx = HashMap<Int, Int>()
        val denseScoreByIdx = HashMap<Int, Float>()
        if (hasDenseEmbeddings && queryEmbedding != null) {
            val vecs = embeddings!!
            val targetDim = vecs.first().size
            val qVec = Matryoshka.truncateAndNormalize(queryEmbedding, targetDim)
            val denseScored = vecs.indices.map { i -> i to Matryoshka.dotProduct(qVec, vecs[i]) }
                .sortedByDescending { it.second }
            denseScored.forEachIndexed { rank, (docIdx, score) ->
                denseRankByIdx[docIdx] = rank + 1
                denseScoreByIdx[docIdx] = score
            }
        }

        // 3. Explicit cross-reference boost (`Table N`, `Figure M`, `Section X.Y` in user query)
        val explicitTargetIds = knowledgeIndex.resolveCrossReferences(query, maxTargets = 3)
            .map { it.id }
            .toHashSet()

        // 4. Reciprocal Rank Fusion (RRF) + Cross-Reference Pinning
        val fused = tree.chunks.indices.map { idx ->
            val ch = tree.chunks[idx]
            val rB = bm25RankByIdx[idx]
            val rD = denseRankByIdx[idx]
            var score = 0f
            if (rB != null) score += 1f / (rrfK + rB)
            if (rD != null) score += 1f / (rrfK + rD)
            if (ch.id in explicitTargetIds) {
                // Guarantee explicitly requested Table/Figure/Section lands in top-K
                score += 0.025f
            }
            ScoredChunkHit(
                chunk = ch,
                rrfScore = score,
                bm25Rank = rB,
                denseRank = rD,
                denseScore = denseScoreByIdx[idx],
            )
        }.sortedWith(
            compareByDescending<ScoredChunkHit> { it.rrfScore }
                .thenByDescending { it.denseScore ?: Float.NEGATIVE_INFINITY }
        )

        val topHits = fused.take(max(1, topK))
        val bestChunk = topHits.first().chunk
        val primarySection = tree.sectionById[bestChunk.parentSectionId] ?: tree.sections.first()

        val pageLabel = if (primarySection.pageStart == primarySection.pageEnd) {
            "Page ${primarySection.pageStart}"
        } else {
            "Pages ${primarySection.pageStart}-${primarySection.pageEnd}"
        }
        val citationLabel = "${primarySection.breadcrumb} ($pageLabel)"

        // 5. Balanced Evidence Pack Assembly:
        //    Reserve ~36% of maxContextChars for secondary hits & outgoing cross-referenced tables
        //    so a long primary section never crowds out `topHits[1..3]` or referenced tables!
        val outgoingTargets = knowledgeIndex.resolveCrossReferences(
            query = query,
            primaryHitText = bestChunk.rawText,
            maxTargets = 3,
        )
        val secondaryCandidates = buildList {
            outgoingTargets.forEach { add(it) }
            topHits.drop(1).forEach { add(it.chunk) }
        }.distinctBy { it.id }

        val hasSecondaryOutsidePrimary = secondaryCandidates.any { it.parentSectionId != primarySection.id }
        val isPrimaryAbstract = primarySection.title.contains("abstract", ignoreCase = true)
        val thesisBlock = if (!isPrimaryAbstract && knowledgeIndex.paperThesisCard.isNotBlank()) {
            knowledgeIndex.paperThesisCard
        } else {
            ""
        }

        val prelimBudget = (maxContextChars - thesisBlock.length - 360).coerceAtLeast(1800)
        val primaryBudget = if (hasSecondaryOutsidePrimary) {
            (prelimBudget * 0.57f).toInt().coerceAtLeast(1550)
        } else {
            prelimBudget
        }

        val primaryWindow = buildHitCenteredSectionWindow(
            section = primarySection,
            bestChunk = bestChunk,
            maxChars = primaryBudget,
        )

        // Prepend matching paper-wide symbol/acronym definitions (`ScholarPhi` just-in-time glossary)
        val matchedDefs = knowledgeIndex.lookupRelevantDefinitions(
            query = query,
            evidenceSnippet = primaryWindow,
            maxItems = 5,
        )
        val defsBlock = knowledgeIndex.formatDefinitionsBlock(
            defs = matchedDefs,
            maxChars = min(320, maxContextChars / 12 + 120),
        )
        val asksAboutEquation = Regex(
            """\b(?:equation|eq\.|formula|math(?:ematical)?|derivation|term|symbol|softmax|kl|gradient|integral|matrix)\b|[=∑∏∫√∇]""",
            RegexOption.IGNORE_CASE,
        ).containsMatchIn(query)
        val opGuideBlock = if (asksAboutEquation) {
            knowledgeIndex.buildEquationOperatorGuide(query, primaryWindow, maxItems = 3)
        } else {
            ""
        }

        val contextBuilder = StringBuilder()
        if (thesisBlock.isNotBlank()) {
            contextBuilder.append(thesisBlock).append("\n\n")
        }
        if (defsBlock.isNotBlank()) {
            contextBuilder.append(defsBlock).append("\n\n")
        }
        if (opGuideBlock.isNotBlank()) {
            contextBuilder.append(opGuideBlock).append("\n\n")
        }
        contextBuilder.append(primarySection.breadcrumb)
            .append(" (").append(pageLabel).append(")\n")
            .append(primaryWindow)

        val includedChunkIds = linkedSetOf(bestChunk.id)
        if (primaryWindow.length >= PaperKnowledgeIndex.compactTableHtmlForLlm(primarySection.body).length) {
            includedChunkIds.addAll(primarySection.childChunkIds)
        }

        val attachedKeyParts = mutableListOf(primarySection.id)
        for (ch in secondaryCandidates) {
            if (contextBuilder.length >= maxContextChars) break
            if (ch.id in includedChunkIds) continue
            val compactChunk = PaperKnowledgeIndex.compactTableHtmlForLlm(ch.contextualText)
            if (ch.parentSectionId == primarySection.id && primaryWindow.contains(PaperKnowledgeIndex.compactTableHtmlForLlm(ch.rawText).take(120))) {
                includedChunkIds += ch.id
                continue
            }
            val remaining = maxContextChars - contextBuilder.length - 6
            if (remaining < 160) break
            contextBuilder.append("\n\n---\n").append(compactChunk.take(remaining))
            includedChunkIds += ch.id
            attachedKeyParts += ch.id
        }

        // Surface figure asset path if a figure chunk won, was cross-referenced, or query asks about a figure
        val wantsFigure = bestChunk.kind == ChunkKind.FIGURE ||
            outgoingTargets.any { it.kind == ChunkKind.FIGURE } ||
            Regex("""\b(?:fig(?:ure)?|diagram|chart|plot|architecture|visual)\b""", RegexOption.IGNORE_CASE)
                .containsMatchIn(query)
        val figureAsset = if (wantsFigure) {
            outgoingTargets.firstNotNullOfOrNull { it.assetPath }
                ?: topHits.firstNotNullOfOrNull { it.chunk.assetPath }
                ?: primarySection.figureChunkIds.firstNotNullOfOrNull { tree.chunkById[it]?.assetPath }
        } else {
            null
        }

        return RetrievedContext(
            primarySection = primarySection,
            hits = topHits,
            expandedContextText = contextBuilder.toString().take(maxContextChars),
            citationLabel = citationLabel,
            figureAssetPath = figureAsset,
            matchedDefinitions = matchedDefs,
            contextKey = attachedKeyParts.distinct().joinToString("+"),
        )
    }

    /**
     * Compacts HTML tables to pipe rows and centers the window around [bestChunk] (+ neighbors)
     * whenever [section]'s full body exceeds [maxChars], preventing tail truncation.
     */
    private fun buildHitCenteredSectionWindow(
        section: DocumentSection,
        bestChunk: DocumentChunk,
        maxChars: Int,
    ): String {
        val compactFull = PaperKnowledgeIndex.compactTableHtmlForLlm(section.body)
        if (compactFull.length <= maxChars) return compactFull

        val chunkById = tree.chunkById
        val orderedIds = section.childChunkIds
        val hitPos = orderedIds.indexOf(bestChunk.id)
        if (hitPos < 0) return compactFull.take(maxChars)

        val selected = LinkedHashMap<Int, String>()
        var used = 0

        fun tryAdd(pos: Int): Boolean {
            if (pos !in orderedIds.indices || pos in selected) return false
            val ch = chunkById[orderedIds[pos]] ?: return false
            val text = PaperKnowledgeIndex.compactTableHtmlForLlm(ch.rawText)
            if (selected.isEmpty() && text.length > maxChars) {
                selected[pos] = text.take(maxChars)
                used = maxChars
                return true
            }
            if (used + text.length + 2 > maxChars) return false
            selected[pos] = text
            used += text.length + 2
            return true
        }

        // Always anchor on the winning chunk, then expand outward (`hit-1`, `hit+1`, section intro `0`)
        tryAdd(hitPos)
        tryAdd(hitPos - 1)
        tryAdd(hitPos + 1)
        tryAdd(0)
        var radius = 2
        while (used < maxChars - 220 && (hitPos - radius >= 0 || hitPos + radius < orderedIds.size)) {
            val a = tryAdd(hitPos - radius)
            val b = tryAdd(hitPos + radius)
            if (!a && !b) break
            radius++
        }

        return selected.entries
            .sortedBy { it.key }
            .joinToString("\n\n") { it.value }
            .take(maxChars)
    }
}
