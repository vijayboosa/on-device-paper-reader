package com.bits.paper

import org.junit.Assert.assertEquals
import org.junit.Test

class SectionRetrieverTest {

    @Test
    fun queryMatchesSecondVector() {
        val sections = listOf(
            IndexedSection("First", "first body", floatArrayOf(1f, 0f, 0f)),
            IndexedSection("Second", "second body", floatArrayOf(0f, 1f, 0f)),
            IndexedSection("Third", "third body", floatArrayOf(0f, 0f, 1f)),
        )
        val query = floatArrayOf(0.1f, 1f, 0.1f)

        assertEquals("Second", SectionRetriever.bestSection(query, sections).title)
    }

    @Test
    fun tieKeepsTheEarlierSection() {
        val sections = listOf(
            IndexedSection("First", "first body", floatArrayOf(1f, 0f)),
            IndexedSection("Second", "second body", floatArrayOf(1f, 0f)),
        )

        assertEquals("First", SectionRetriever.bestSection(floatArrayOf(1f, 0f), sections).title)
    }
}
