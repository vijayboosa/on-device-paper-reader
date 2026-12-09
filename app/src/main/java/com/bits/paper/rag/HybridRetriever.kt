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
)

/**
 * Structure-Aware Hybrid Retriever combining:
 *  1. Okapi BM25 lexical search (exact scientific numbers, identifiers, table/figure labels)
 *  2. Dense Cosine similarity over Matryoshka 256-dim EmbeddingGemma 2 vectors
 *  3. Reciprocal Rank Fusion (RRF, k = 60)
 *  4. O(1) Parent-Child structural expansion (child hit -> full parent section + referenced tables/figures)
 */
class HybridDocumentIndex(
    val tree: DocumentTree,
    val embeddings: List<FloatArray>? = null,
) {
    private val bm25 = Bm25Index(tree.chunks.map { it.contextualText })

    val hasDenseEmbeddings: Boolean
        get() = embeddings != null && embeddings.size == tree.chunks.size && tree.chunks.isNotEmpty()

    fun retrieve(
        query: String,
        queryEmbedding: FloatArray? = null,
        topK: Int = 4,
        rrfK: Int = 60,
        maxContextChars: Int = 6500,
    ): RetrievedContext {
        require(tree.chunks.isNotEmpty()) { "Document index has no chunks" }

        // 1. Lexical BM25 ranking
        val bm25Ranked = bm25.scoreAll(query)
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

        // 3. Reciprocal Rank Fusion (RRF)
        val fused = tree.chunks.indices.map { idx ->
            val rB = bm25RankByIdx[idx]
            val rD = denseRankByIdx[idx]
            var score = 0f
            if (rB != null) score += 1f / (rrfK + rB)
            if (rD != null) score += 1f / (rrfK + rD)
            ScoredChunkHit(
                chunk = tree.chunks[idx],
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

        // 4. O(1) Parent-Child structural expansion:
        //    Start with the primary parent section, then append any high-ranking table/sibling
        //    from another section (e.g. Table 2 sits on page 8 while prose is in Section 6.1)
        //    without duplicating content.
        val includedSections = linkedSetOf(primarySection.id)
        val includedChunks = linkedSetOf<String>()
        val contextBuilder = StringBuilder()

        val pageLabel = if (primarySection.pageStart == primarySection.pageEnd) {
            "Page ${primarySection.pageStart}"
        } else {
            "Pages ${primarySection.pageStart}-${primarySection.pageEnd}"
        }
        val citationLabel = "${primarySection.breadcrumb} ($pageLabel)"

        contextBuilder.append(primarySection.breadcrumb)
            .append(" (").append(pageLabel).append(")\n")
            .append(primarySection.body)

        // Attach any top-K hit from a different section (e.g., an atomic Table or secondary chunk)
        for (hit in topHits.drop(1)) {
            if (contextBuilder.length >= maxContextChars) break
            val ch = hit.chunk
            if (ch.parentSectionId in includedSections) continue
            if (ch.id in includedChunks) continue
            val remaining = maxContextChars - contextBuilder.length - 4
            if (remaining < 200) break
            contextBuilder.append("\n\n---\n").append(ch.contextualText.take(remaining))
            includedChunks += ch.id
        }

        // Surface figure asset path if a figure chunk won or query explicitly asks about a figure
        val wantsFigure = bestChunk.kind == ChunkKind.FIGURE ||
            Regex("""\b(?:fig(?:ure)?|diagram|chart|plot|architecture|visual)\b""", RegexOption.IGNORE_CASE)
                .containsMatchIn(query)
        val figureAsset = if (wantsFigure) {
            topHits.firstNotNullOfOrNull { it.chunk.assetPath }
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
        )
    }
}
