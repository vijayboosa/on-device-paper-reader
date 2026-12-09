package com.bits.paper

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SectionSplitterTest {

    @Test
    fun splitterMatchesEveryFixture() {
        val fixtureDir = fixtureDirectory()
        val papers = fixtureDir.listFiles { file -> file.isFile && file.extension == "txt" }
            ?.sortedBy { it.name }
            .orEmpty()
        assertTrue("No .txt fixtures in ${fixtureDir.absolutePath}", papers.isNotEmpty())

        papers.forEach { textFile ->
            val headingsFile = File(fixtureDir, textFile.nameWithoutExtension + ".headings")
            assertTrue("Missing fixture ${headingsFile.name}", headingsFile.isFile)

            val expected = headingsFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
            val actual = SectionSplitter.split(textFile.readText(Charsets.UTF_8)).map { it.title }

            assertEquals("Headings changed for ${textFile.name}", expected, actual)
        }
    }

    private fun fixtureDirectory(): File {
        val candidates = listOf(
            File("src/test/resources/headings"),
            File("app/src/test/resources/headings"),
        )
        return candidates.firstOrNull { it.isDirectory }
            ?: error("Fixture directory not found in $candidates")
    }
}
