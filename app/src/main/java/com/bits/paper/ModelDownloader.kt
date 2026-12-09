package com.bits.paper

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

object ModelDownloader {

    const val MODEL_URL =
        "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm"
    const val MODEL_FILE_NAME = "gemma-4-E2B-it.litertlm"
    const val PART_FILE_NAME = MODEL_FILE_NAME + ".part"

    const val EMBEDDER_URL =
        "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/main/embeddinggemma-2-text-270m.litertlm"
    const val EMBEDDER_FILE_NAME = "embeddinggemma-2-text-270m.litertlm"
    const val EMBEDDER_MIN_BYTES = 100L * 1024 * 1024
    const val EMBEDDER_EXACT_BYTES = 164_626_432L

    const val MIN_MODEL_BYTES = 2L * 1024 * 1024 * 1024

    data class Result(
        val downloadedBytes: Long,
        val totalBytes: Long?,
    )

    suspend fun download(
        url: String,
        partial: File,
        destination: File,
        minimumBytes: Long,
        onProgress: (downloadedBytes: Long, totalBytes: Long?) -> Unit,
    ): Result = withContext(Dispatchers.IO) {
        var totalBytes: Long? = null
        var useRange = partial.exists() && partial.length() > 0

        while (true) {
            val existingBytes = if (useRange) partial.length() else 0L
            val connection = openFollowingRedirects(url, if (useRange) existingBytes else null)
            try {
                val status = connection.responseCode
                when (status) {
                    HTTP_PARTIAL_CONTENT -> {
                        val range = parseContentRange(connection.getHeaderField("Content-Range"))
                            ?: throw IOException("HTTP 206 without a usable Content-Range header")
                        if (range.start != existingBytes) {
                            throw IOException(
                                "Server resumed at byte ${range.start}, expected $existingBytes"
                            )
                        }
                        totalBytes = range.total ?: totalBytes
                        copyBody(connection, partial, append = true, totalBytes, onProgress)
                    }

                    HTTP_OK -> {
                        totalBytes = connection.contentLengthLong.takeIf { it > 0 } ?: totalBytes
                        copyBody(connection, partial, append = false, totalBytes, onProgress)
                    }

                    HTTP_RANGE_NOT_SATISFIABLE -> {
                        if (!useRange) {
                            throw IOException("HTTP 416 for a request that sent no Range")
                        }
                        val remoteTotal =
                            parseUnsatisfiedTotal(connection.getHeaderField("Content-Range"))
                        if (remoteTotal != null) totalBytes = remoteTotal
                        if (existingBytes > minimumBytes &&
                            (totalBytes == null || existingBytes == totalBytes)
                        ) {
                            renameIntoPlace(partial, destination)
                            return@withContext Result(existingBytes, totalBytes)
                        }
                        truncate(partial)
                        useRange = false
                        continue
                    }

                    else -> throw IOException("Download failed: HTTP $status")
                }
            } finally {
                connection.disconnect()
            }
            break
        }

        val downloadedBytes = partial.length()
        if (downloadedBytes <= minimumBytes) {
            throw IOException(
                "Downloaded file is $downloadedBytes bytes, expected more than $minimumBytes"
            )
        }
        if (totalBytes != null && downloadedBytes != totalBytes) {
            throw IOException("Downloaded file is $downloadedBytes bytes, expected $totalBytes")
        }
        renameIntoPlace(partial, destination)
        Result(downloadedBytes, totalBytes)
    }

    private fun openFollowingRedirects(url: String, rangeStart: Long?): HttpURLConnection {
        var current = URL(url)
        var redirects = 0
        while (true) {
            if (!current.protocol.equals("https", ignoreCase = true)) {
                throw IOException("Refusing to download over ${current.protocol}: $current")
            }
            val connection = current.openConnection() as HttpURLConnection
            connection.instanceFollowRedirects = false
            connection.connectTimeout = CONNECT_TIMEOUT_MS
            connection.readTimeout = READ_TIMEOUT_MS
            connection.setRequestProperty("User-Agent", USER_AGENT)
            connection.setRequestProperty("Accept-Encoding", "identity")
            if (rangeStart != null) {
                connection.setRequestProperty("Range", "bytes=$rangeStart-")
            }

            val status = try {
                connection.responseCode
            } catch (e: Exception) {
                connection.disconnect()
                throw e
            }

            if (status in REDIRECT_STATUSES) {
                val location = connection.getHeaderField("Location")
                connection.disconnect()
                if (location.isNullOrBlank()) {
                    throw IOException("HTTP $status redirect without a Location header")
                }
                if (redirects >= MAX_REDIRECTS) {
                    throw IOException("More than $MAX_REDIRECTS redirects")
                }
                redirects++
                current = URL(current, location)
                continue
            }

            return connection
        }
    }

    private suspend fun copyBody(
        connection: HttpURLConnection,
        partial: File,
        append: Boolean,
        totalBytes: Long?,
        onProgress: (downloadedBytes: Long, totalBytes: Long?) -> Unit,
    ) {
        var downloadedBytes = if (append) partial.length() else 0L
        var lastReportNanos = 0L
        val buffer = ByteArray(BUFFER_SIZE)

        FileOutputStream(partial, append).use { fileOutput ->
            val output = BufferedOutputStream(fileOutput)
            connection.inputStream.use { input ->
                while (true) {
                    coroutineContext.ensureActive()
                    val read = input.read(buffer)
                    if (read < 0) break
                    output.write(buffer, 0, read)
                    downloadedBytes += read
                    val now = System.nanoTime()
                    if (now - lastReportNanos >= PROGRESS_INTERVAL_NANOS) {
                        lastReportNanos = now
                        onProgress(downloadedBytes, totalBytes)
                    }
                }
            }
            output.flush()
            fileOutput.fd.sync()
        }
        onProgress(downloadedBytes, totalBytes)
    }

    private fun renameIntoPlace(partial: File, destination: File) {
        if (destination.exists() && !destination.delete()) {
            throw IOException("Could not replace the existing model file")
        }
        if (!partial.renameTo(destination)) {
            throw IOException("Could not move the downloaded model into place")
        }
    }

    private fun truncate(file: File) {
        FileOutputStream(file, false).use { }
    }

    private fun parseContentRange(header: String?): ContentRange? {
        val match = CONTENT_RANGE.matchEntire(header?.trim() ?: return null) ?: return null
        val total = match.groupValues[3]
        return ContentRange(
            start = match.groupValues[1].toLong(),
            total = total.takeIf { it != "*" }?.toLong(),
        )
    }

    private fun parseUnsatisfiedTotal(header: String?): Long? {
        val match = UNSATISFIED_RANGE.matchEntire(header?.trim() ?: return null) ?: return null
        val total = match.groupValues[1]
        return total.takeIf { it != "*" }?.toLong()
    }

    private data class ContentRange(
        val start: Long,
        val total: Long?,
    )

    private const val HTTP_OK = 200
    private const val HTTP_PARTIAL_CONTENT = 206
    private const val HTTP_RANGE_NOT_SATISFIABLE = 416
    private const val MAX_REDIRECTS = 5
    private const val CONNECT_TIMEOUT_MS = 30_000
    private const val READ_TIMEOUT_MS = 30_000
    private const val BUFFER_SIZE = 64 * 1024
    private const val PROGRESS_INTERVAL_NANOS = 200_000_000L
    private const val USER_AGENT = "bits-paper/1.0"

    private val REDIRECT_STATUSES = setOf(301, 302, 303, 307, 308)
    private val CONTENT_RANGE = Regex("""bytes\s+(\d+)-(\d+)/(\d+|\*)""")
    private val UNSATISFIED_RANGE = Regex("""bytes\s+\*/(\d+|\*)""")
}
