package com.bits.paper

data class Section(
    val title: String,
    val body: String,
)

object SectionSplitter {

    private const val MAX_HEADING_LENGTH = 80
    private const val MAX_SECTION_CHARS = 8000
    private const val FALLBACK_PART_CHARS = 4000
    private const val MAX_PARTS = 8

    private val KNOWN_TITLES = listOf(
        "Abstract",
        "Introduction",
        "Related Work",
        "Background",
        "Method",
        "Methods",
        "Methodology",
        "Approach",
        "Model",
        "Experiments",
        "Results",
        "Discussion",
        "Conclusion",
        "Conclusions",
        "References",
        "Bibliography",
        "Acknowledgements",
        "Appendix",
    )

    private val LEADING_NUMBER = Regex("""^\d+(?:\.\d+)*\.?\s*""")
    private val NUMBERED_HEADING = Regex("""^\d+(?:\.\d+)*\.?\s+\S""")
    private val WHITESPACE = Regex("""\s+""")
    private val SHORT_CODE = Regex("""^[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*$""")
    private const val BANNED_CHARACTERS = "@#&|×%·"

    fun split(text: String): List<Section> {
        val lines = text.lines()
        val headings = mutableListOf<Pair<Int, String>>()
        lines.forEachIndexed { index, raw ->
            val line = raw.trim()
            if (line.isEmpty() || line.length > MAX_HEADING_LENGTH) return@forEachIndexed
            val title = headingTitle(line) ?: return@forEachIndexed
            headings += index to title
        }

        val sections = headings.mapIndexed { index, (lineIndex, title) ->
            val end = headings.getOrNull(index + 1)?.first ?: lines.size
            Section(
                title = title,
                body = lines.subList(lineIndex + 1, end).joinToString("\n").trim(),
            )
        }.filterNot { isDropped(it.title) || it.body.isBlank() }

        // A count cap merged the tail into one block and then cut it, so Results
        // never reached the model. Each heading is summarized on its own.
        val planned = if (sections.size < 2) fallbackParts(text) else sections

        return planned.map { it.copy(body = cut(it.body)) }
    }

    private fun headingTitle(line: String): String? {
        val rest = LEADING_NUMBER.replace(line, "")
        val isCandidate = matchesKnownTitle(line) ||
            (NUMBERED_HEADING.containsMatchIn(line) &&
                !line.endsWith('.') &&
                rest.any { it.isLetter() })
        if (!isCandidate) return null

        val title = cleanTitle(line)
        return title.takeIf { isGoodTitle(it) }
    }

    private fun isGoodTitle(title: String): Boolean {
        if (title.isEmpty() || !title.first().isUpperCase()) return false
        if (hasRejectedPunctuation(title)) return false
        if (title.contains(':') && title.any { it.isLowerCase() }) return false
        if (title.any { it in BANNED_CHARACTERS }) return false

        val suffix = listedSuffix(title)
        if (suffix != null) {
            val words = suffix.split(WHITESPACE).filter { it.isNotEmpty() }
            if (words.any { !it.first().isUpperCase() }) return false
        }

        if (title.any { it.isLowerCase() } &&
            title.split(WHITESPACE).count { isShortCode(it) } >= 4
        ) {
            return false
        }

        return true
    }

    // LEAD: task 007 says a title contains no '.', but also that a version-like title
    // with a decimal stays. A period is accepted only between two digits here; every
    // other period is rejected. Remove this exception if the literal rule is wanted.
    private fun hasRejectedPunctuation(title: String): Boolean {
        if (title.endsWith('-')) return true
        if (title.contains(',') || title.contains(';')) return true

        title.forEachIndexed { index, character ->
            if (character == '.' &&
                !(index > 0 &&
                    title[index - 1].isDigit() &&
                    index < title.lastIndex &&
                    title[index + 1].isDigit())
            ) {
                return true
            }
        }
        return false
    }

    private fun listedSuffix(title: String): String? =
        KNOWN_TITLES.firstNotNullOfOrNull { known ->
            if (title.startsWith(known, ignoreCase = true) &&
                (title.length == known.length || !title[known.length].isLetterOrDigit())
            ) {
                title.substring(known.length).trim()
            } else {
                null
            }
        }

    private fun isShortCode(token: String): Boolean {
        if (token.length !in 2..6) return false
        if (!SHORT_CODE.matches(token)) return false
        val letters = token.filter { it.isLetter() }
        val allCapitals = letters.isNotEmpty() && letters.all { it.isUpperCase() }
        return token.any { it.isDigit() } || allCapitals
    }

    private fun matchesKnownTitle(line: String): Boolean {
        val rest = LEADING_NUMBER.replace(line, "").replace(WHITESPACE, " ")
        return KNOWN_TITLES.any { title ->
            rest.startsWith(title, ignoreCase = true) &&
                (rest.length == title.length || !rest[title.length].isLetterOrDigit())
        }
    }

    private fun cleanTitle(line: String): String =
        LEADING_NUMBER.replace(line, "").replace(WHITESPACE, " ").trim()

    private fun isDropped(title: String): Boolean =
        title.startsWith("References", ignoreCase = true) ||
            title.startsWith("Bibliography", ignoreCase = true)

    private fun fallbackParts(text: String): List<Section> =
        text.chunked(FALLBACK_PART_CHARS)
            .take(MAX_PARTS)
            .mapIndexed { index, part -> Section("Part ${index + 1}", part.trim()) }

    private fun cut(body: String): String =
        if (body.length > MAX_SECTION_CHARS) {
            body.take(MAX_SECTION_CHARS) + "\n[truncated]"
        } else {
            body
        }
}
