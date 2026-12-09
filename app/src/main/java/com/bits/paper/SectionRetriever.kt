package com.bits.paper

data class IndexedSection(
    val title: String,
    val body: String,
    val embedding: FloatArray,
)

object SectionRetriever {

    fun bestSection(query: FloatArray, sections: List<IndexedSection>): IndexedSection {
        require(sections.isNotEmpty()) { "No indexed sections" }

        var best = sections.first()
        var bestScore = dotProduct(query, best.embedding)
        for (index in 1 until sections.size) {
            val candidate = sections[index]
            val score = dotProduct(query, candidate.embedding)
            if (score > bestScore) {
                best = candidate
                bestScore = score
            }
        }
        return best
    }

    private fun dotProduct(a: FloatArray, b: FloatArray): Float {
        var sum = 0f
        for (index in a.indices) {
            sum += a[index] * b[index]
        }
        return sum
    }
}
