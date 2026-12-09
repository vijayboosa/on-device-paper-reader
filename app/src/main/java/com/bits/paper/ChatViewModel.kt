package com.bits.paper

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.bits.paper.pdf2md.PdfMarkdownPipeline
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
import com.google.ai.edge.litertlm.ThinkingConfig
import java.io.File
import java.io.IOException
import java.util.concurrent.Executors
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

enum class ModelPhase {
    MISSING,
    DOWNLOADING,
    LOADING,
    READY,
    ERROR,
}

private const val DEFAULT_INPUT_HINT = "Paste an abstract"
private const val PAPER_INPUT_HINT = "Ask about this paper"

data class ChatUiState(
    val phase: ModelPhase = ModelPhase.MISSING,
    val downloadedBytes: Long = 0L,
    val totalBytes: Long? = null,
    val reply: String = "",
    val busy: Boolean = false,
    val status: String? = null,
    val inputHint: String = DEFAULT_INPUT_HINT,
    val error: String? = null,
)

private val ABSTRACT_INSTRUCTION = """
    You summarize one scientific abstract. Use only the abstract. Write exactly these headings, each at most two sentences:
    Problem
    Method
    Result
    Limitation
    If the abstract does not say, write "Not stated." under that heading. Do not add citations, math, or a preamble.
""".trimIndent()

private val SECTION_INSTRUCTION = """
    You summarize one section of a scientific paper. Use only that section. Write exactly these headings, each at most two sentences:
    Problem
    Method
    Result
    Limitation
    If the section does not say, write "Not stated." under that heading. Do not add citations, math, or a preamble.
""".trimIndent()

private val PAPER_INSTRUCTION = """
    You are given summaries of sections of one paper. Write one summary of the paper. Use only those summaries. Write exactly these headings, each at most two sentences:
    Problem
    Method
    Result
    Limitation
    If the summaries do not say, write "Not stated." under that heading. Do not add citations, math, or a preamble.
""".trimIndent()

private val SECTION_ANSWER_INSTRUCTION = """
    Answer in ordinary sentences using only the section. If the section does not contain the answer, say that the section does not contain the answer.
""".trimIndent()

private const val PAPER_GROUP_CHARS = 8000
private const val SUMMARY_SEPARATOR = "\n\n"
private const val SEARCH_DOCUMENT_PREFIX = "task: search result | text: "
private const val SEARCH_QUERY_PREFIX = "task: search query | text: "
private const val MAX_EMBED_CHARS = 6000

class ChatViewModel(application: Application) : AndroidViewModel(application) {

    private val executor = Executors.newSingleThreadExecutor()
    private val engineScope = CoroutineScope(SupervisorJob() + executor.asCoroutineDispatcher())
    private val mutex = Mutex()

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var embeddingEngine: EmbeddingEngine? = null
    private var indexedSections: List<IndexedSection> = emptyList()

    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    init {
        viewModelScope.launch {
            ModelDownloadStore.state.collect { progress ->
                when (progress.phase) {
                    DownloadPhase.IDLE -> Unit

                    DownloadPhase.STARTING, DownloadPhase.RUNNING -> _state.update {
                        it.copy(
                            phase = ModelPhase.DOWNLOADING,
                            downloadedBytes = progress.downloadedBytes,
                            totalBytes = progress.totalBytes,
                            error = null,
                        )
                    }

                    DownloadPhase.COMPLETED -> {
                        val file = modelFile()
                        if (file != null &&
                            file.exists() &&
                            file.length() > ModelDownloader.MIN_MODEL_BYTES
                        ) {
                            load(file)
                        }
                    }

                    DownloadPhase.FAILED -> _state.update {
                        it.copy(
                            phase = ModelPhase.ERROR,
                            error = progress.error ?: "Download failed",
                        )
                    }
                }
            }
        }
        start()
    }

    fun start() {
        val phase = _state.value.phase
        if (phase == ModelPhase.DOWNLOADING || phase == ModelPhase.LOADING || phase == ModelPhase.READY) {
            return
        }
        val file = modelFile()
        if (file == null) {
            _state.update {
                it.copy(phase = ModelPhase.ERROR, error = "External app storage is not available")
            }
            return
        }
        if (file.exists() && file.length() > ModelDownloader.MIN_MODEL_BYTES) {
            load(file)
        } else {
            requestDownload()
        }
    }

    fun send(text: String) {
        val question = text.trim()
        if (question.isEmpty()) return
        engineScope.launch {
            val current = _state.value
            if (current.phase != ModelPhase.READY || current.busy) return@launch
            _state.update {
                it.copy(busy = true, reply = "", status = null, error = null)
            }
            try {
                if (indexedSections.isEmpty()) {
                    newConversation(ABSTRACT_INSTRUCTION)
                    streamReply(checkNotNull(conversation), question)
                } else {
                    val section = retrieveSection(question)
                    _state.update { it.copy(reply = section.title + "\n") }
                    newConversation(SECTION_ANSWER_INSTRUCTION)
                    val prompt = section.title + "\n" + section.body + "\n\n" + question
                    streamReply(checkNotNull(conversation), prompt)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(error = e.message ?: e::class.java.simpleName) }
            } finally {
                _state.update { it.copy(busy = false, status = null) }
            }
        }
    }

    fun summarizePdf(uri: Uri) {
        engineScope.launch {
            val stillRunning = "Paper summary is still running."
            val paperHeading = "Paper summary\n"
            var markerAppended = false

            val current = _state.value
            if (current.phase != ModelPhase.READY || current.busy) return@launch
            _state.update {
                it.copy(busy = true, reply = "", status = null, error = null)
            }
            try {
                val pdf = withContext(Dispatchers.IO) {
                    PdfExtractor.extract(getApplication<Application>(), uri)
                }
                val header = if (pdf.pageCount > pdf.pagesRead) {
                    "Only the first ${pdf.pagesRead} pages were read.\n\n"
                } else {
                    ""
                }
                _state.update { it.copy(reply = header) }

                val sections = SectionSplitter.split(pdf.text)
                if (sections.isEmpty()) throw PdfNoTextException()

                val summaries = mutableListOf<String>()
                sections.forEachIndexed { index, section ->
                    _state.update {
                        it.copy(
                            status = "Summarizing ${index + 1} of ${sections.size}: ${section.title}"
                        )
                    }
                    newConversation(SECTION_INSTRUCTION)
                    _state.update { it.copy(reply = it.reply + section.title + "\n") }
                    val summary = streamReply(
                        checkNotNull(conversation),
                        section.title + "\n" + section.body,
                    )
                    summaries += summary
                    _state.update { it.copy(reply = it.reply + "\n\n") }
                }

                _state.update { it.copy(reply = it.reply + stillRunning) }
                markerAppended = true

                var level: List<String> = summaries
                while (joinedLength(level) > PAPER_GROUP_CHARS) {
                    val groups = groupSummaries(level, PAPER_GROUP_CHARS)
                    val next = mutableListOf<String>()
                    groups.forEachIndexed { index, group ->
                        _state.update {
                            it.copy(
                                status = "Summarizing the paper: group ${index + 1} of ${groups.size}"
                            )
                        }
                        newConversation(PAPER_INSTRUCTION)
                        next += collectSummary(
                            checkNotNull(conversation),
                            group.joinToString(SUMMARY_SEPARATOR),
                        )
                    }

                    val before = joinedLength(level)
                    val after = joinedLength(next)
                    if (next.isEmpty() || after >= before) {
                        throw IOException(
                            "The paper summary did not get smaller; cannot fit it under " +
                                "$PAPER_GROUP_CHARS characters."
                        )
                    }
                    level = next
                }

                _state.update { it.copy(status = "Writing the paper summary") }
                val reply = _state.value.reply
                if (!reply.endsWith(stillRunning)) {
                    throw IllegalStateException(
                        "Reply does not end with the paper-summary marker"
                    )
                }
                _state.update {
                    it.copy(reply = reply.removeSuffix(stillRunning) + paperHeading)
                }
                markerAppended = false

                newConversation(PAPER_INSTRUCTION)
                streamReply(
                    checkNotNull(conversation),
                    level.joinToString(SUMMARY_SEPARATOR),
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update {
                    it.copy(
                        reply = if (markerAppended) {
                            it.reply.removeSuffix(stillRunning)
                        } else {
                            it.reply
                        },
                        error = e.message ?: e::class.java.simpleName,
                    )
                }
            } finally {
                _state.update { it.copy(busy = false, status = null) }
            }
        }
    }

    fun convertPdfToMarkdown(uri: Uri) {
        viewModelScope.launch {
            if (_state.value.busy) return@launch
            _state.update {
                it.copy(
                    busy = true,
                    reply = "",
                    status = "Starting PDF to Markdown conversion...",
                    error = null,
                )
            }
            try {
                val result = withContext(Dispatchers.IO) {
                    PdfMarkdownPipeline.convert(
                        context = getApplication<Application>(),
                        uri = uri,
                        tryDownloadTatrModel = true,
                        onStatus = { msg -> _state.update { it.copy(status = msg) } },
                    )
                }
                val doc = result.document
                val tableEngine = if (result.usedTatrOnnx) "TATR ONNX" else "geometry"
                val sec = String.format(java.util.Locale.US, "%.2f s", result.elapsedMs / 1000.0)
                val summaryStatus =
                    "Converted ${doc.pageCount} pages · ${doc.headings.size} headings · " +
                        "${doc.tables.size} tables ($tableEngine) · ${doc.figures.size} figures in $sec\n" +
                        "Saved: ${result.markdownFile.absolutePath}"
                _state.update {
                    it.copy(
                        reply = doc.markdown,
                        status = summaryStatus,
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update {
                    it.copy(
                        status = null,
                        error = e.message ?: e::class.java.simpleName,
                    )
                }
            } finally {
                _state.update { it.copy(busy = false) }
            }
        }
    }

    fun describeFigure(uri: Uri) {
        engineScope.launch {
            val current = _state.value
            if (current.phase != ModelPhase.READY || current.busy) return@launch
            _state.update {
                it.copy(busy = true, reply = "", status = "Reading a figure", error = null)
            }
            try {
                val png = PdfFigureExtractor.extractPng(getApplication<Application>(), uri)
                newConversation(null)
                val figure = Contents.of(
                    Content.ImageBytes(png),
                    Content.Text("Describe this figure in two sentences. Use only what is visible."),
                )
                streamReply(checkNotNull(conversation), figure)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(error = e.message ?: e::class.java.simpleName) }
            } finally {
                _state.update { it.copy(busy = false, status = null) }
            }
        }
    }

    fun indexPdf(uri: Uri) {
        engineScope.launch {
            val current = _state.value
            if (current.phase != ModelPhase.READY || current.busy) return@launch

            var succeeded = false
            _state.update {
                it.copy(busy = true, status = null, error = null)
            }
            try {
                val embedder = embedderFile()
                    ?: throw IOException("External app storage is not available")
                if (embedder.length() != ModelDownloader.EMBEDDER_EXACT_BYTES) {
                    _state.update { it.copy(status = "Downloading the embedder") }
                    ModelDownloader.download(
                        url = ModelDownloader.EMBEDDER_URL,
                        partial = File(embedder.parentFile, embedder.name + ".part"),
                        destination = embedder,
                        minimumBytes = ModelDownloader.EMBEDDER_MIN_BYTES,
                    ) { _, _ -> }
                }

                val pdf = withContext(Dispatchers.IO) {
                    PdfExtractor.extract(getApplication<Application>(), uri)
                }
                val sections = SectionSplitter.split(pdf.text)
                if (sections.isEmpty()) throw PdfNoTextException()

                val embedderEngine = ensureEmbeddingEngine(embedder)
                val indexed = mutableListOf<IndexedSection>()
                sections.forEachIndexed { index, section ->
                    _state.update {
                        it.copy(
                            status = "Indexing ${index + 1} of ${sections.size}: ${section.title}"
                        )
                    }
                    val text = (section.title + "\n" + section.body)
                        .trim()
                        .take(MAX_EMBED_CHARS)
                    val vector = embed(embedderEngine, SEARCH_DOCUMENT_PREFIX + text)
                    indexed += IndexedSection(section.title, section.body, vector)
                }

                indexedSections = indexed
                _state.update { it.copy(inputHint = PAPER_INPUT_HINT) }
                succeeded = true
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(error = e.message ?: e::class.java.simpleName) }
            } finally {
                _state.update {
                    it.copy(
                        busy = false,
                        status = if (succeeded) "Ask a question about this paper." else null,
                    )
                }
            }
        }
    }

    private fun ensureEmbeddingEngine(embedder: File): EmbeddingEngine {
        embeddingEngine?.let { return it }

        val config = EmbeddingEngineConfig(
            modelPath = embedder.absolutePath,
            backend = Backend.GPU(),
            cacheDir = getApplication<Application>().cacheDir.path,
        )
        val engine = EmbeddingEngine(config)
        engine.initialize()
        embeddingEngine = engine
        return engine
    }

    private fun embed(engine: EmbeddingEngine, text: String): FloatArray =
        engine.computeEmbedding(
            listOf(InputData.Text(text)),
            EmbeddingOptions(normalize = true),
        ).embedding

    private fun retrieveSection(question: String): IndexedSection {
        val engine = checkNotNull(embeddingEngine) { "The embedder is not ready" }
        val query = embed(engine, SEARCH_QUERY_PREFIX + question)
        return SectionRetriever.bestSection(query, indexedSections)
    }

    private fun embedderFile(): File? {
        val dir = getApplication<Application>().getExternalFilesDir(null) ?: return null
        return File(dir, ModelDownloader.EMBEDDER_FILE_NAME)
    }

    private suspend fun streamReply(conversation: Conversation, prompt: String): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(prompt).collect { message ->
            val chunk = message.toString()
            full.append(chunk)
            _state.update { it.copy(reply = it.reply + chunk) }
        }
        return full.toString()
    }

    private suspend fun streamReply(conversation: Conversation, contents: Contents): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(contents).collect { message ->
            val chunk = message.toString()
            full.append(chunk)
            _state.update { it.copy(reply = it.reply + chunk) }
        }
        return full.toString()
    }

    private suspend fun collectSummary(conversation: Conversation, prompt: String): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(prompt).collect { message ->
            full.append(message.toString())
        }
        return full.toString()
    }

    private fun joinedLength(items: List<String>): Int =
        if (items.isEmpty()) {
            0
        } else {
            items.sumOf { it.length } + SUMMARY_SEPARATOR.length * (items.size - 1)
        }

    private fun groupSummaries(items: List<String>, limit: Int): List<List<String>> {
        val groups = mutableListOf<List<String>>()
        val current = mutableListOf<String>()
        var currentLength = 0

        fun flush() {
            if (current.isNotEmpty()) {
                groups += current.toList()
                current.clear()
                currentLength = 0
            }
        }

        items.forEach { item ->
            if (item.length > limit) {
                flush()
                groups += listOf(item)
                return@forEach
            }
            if (current.isNotEmpty() &&
                currentLength + SUMMARY_SEPARATOR.length + item.length > limit
            ) {
                flush()
            }
            currentLength +=
                if (current.isEmpty()) {
                    item.length
                } else {
                    SUMMARY_SEPARATOR.length + item.length
                }
            current += item
        }
        flush()
        return groups
    }

    private fun newConversation(instruction: String?) {
        val previous = conversation
        conversation = null
        previous?.close()

        val activeEngine = checkNotNull(engine) { "Engine is not ready" }
        val config = ConversationConfig(
            // Contents.of is the 0.19.0 call; the Contents constructor is private.
            systemInstruction = instruction?.let { Contents.of(listOf(Content.Text(it))) },
            thinkingConfig = ThinkingConfig(enableThinking = false),
        )
        conversation = activeEngine.createConversation(config)
    }

    private fun requestDownload() {
        ModelDownloadStore.requestStarted()
        _state.update {
            it.copy(
                phase = ModelPhase.DOWNLOADING,
                downloadedBytes = partialBytes(),
                totalBytes = null,
                error = null,
            )
        }

        val context = getApplication<Application>()
        val intent = Intent(context, ModelDownloadService::class.java)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        } catch (e: Exception) {
            val message =
                "Could not start the download service: ${e.javaClass.simpleName}: ${e.message}"
            if (ModelDownloadStore.state.value.phase != DownloadPhase.RUNNING) {
                ModelDownloadStore.fail(message)
                _state.update { it.copy(phase = ModelPhase.ERROR, error = message) }
            }
        }
    }

    private fun modelFile(): File? {
        val dir = getApplication<Application>().getExternalFilesDir(null) ?: return null
        return File(dir, ModelDownloader.MODEL_FILE_NAME)
    }

    private fun partialBytes(): Long {
        val dir = getApplication<Application>().getExternalFilesDir(null) ?: return 0L
        val partial = File(dir, ModelDownloader.PART_FILE_NAME)
        return if (partial.exists()) partial.length() else 0L
    }

    private fun load(file: File) {
        engineScope.launch {
            mutex.withLock {
                if (engine?.engineConfig?.modelPath == file.absolutePath) return@launch
                release()
                _state.update { it.copy(phase = ModelPhase.LOADING, error = null) }
                try {
                    val config = EngineConfig(
                        modelPath = file.absolutePath,
                        backend = Backend.GPU(),
                        visionBackend = Backend.GPU(),
                        maxNumImages = 1,
                        cacheDir = getApplication<Application>().cacheDir.path,
                    )
                    engine = Engine(config).also { it.initialize() }
                    _state.update { it.copy(phase = ModelPhase.READY) }
                } catch (e: Exception) {
                    release()
                    _state.update {
                        it.copy(phase = ModelPhase.ERROR, error = e.message ?: e::class.java.simpleName)
                    }
                }
            }
        }
    }

    private suspend fun release() {
        _state.update {
            it.copy(phase = ModelPhase.MISSING, inputHint = DEFAULT_INPUT_HINT)
        }
        while (_state.value.busy) {
            conversation?.cancelProcess()
            delay(100)
        }
        conversation?.let {
            it.close()
            conversation = null
        }
        embeddingEngine?.let {
            it.close()
            embeddingEngine = null
        }
        indexedSections = emptyList()
        engine?.let {
            it.close()
            engine = null
        }
    }

    override fun onCleared() {
        engineScope.launch {
            mutex.withLock { release() }
        }.invokeOnCompletion {
            engineScope.cancel()
            executor.shutdown()
        }
    }
}
