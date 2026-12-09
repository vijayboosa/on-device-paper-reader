package com.bits.paper

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.os.Build
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.bits.paper.pdf2md.PdfMarkdownPipeline
import com.bits.paper.rag.ChunkKind
import com.bits.paper.rag.HybridDocumentIndex
import com.bits.paper.rag.MarkdownDocumentChunker
import com.bits.paper.rag.Matryoshka
import com.bits.paper.rag.RetrievedContext
import com.bits.paper.rag.SavedPaperMeta
import com.bits.paper.rag.SqliteHybridStore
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
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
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

enum class AppTab(val label: String) {
    LIBRARY("Library"),
    CHAT("Chat"),
    SUMMARY("Summary"),
    DOCUMENT("Document"),
}

data class FigurePreview(
    val caption: String,
    val pageNumber: Int,
    val filePath: String,
)

data class ChatMessage(
    val id: Long,
    val isUser: Boolean,
    val text: String,
    val citation: String? = null,
    val figureFilePath: String? = null,
)

private const val DEFAULT_INPUT_HINT = "Paste an abstract to summarize"
private const val PAPER_INPUT_HINT = "Ask a question about this paper"

data class ChatUiState(
    val phase: ModelPhase = ModelPhase.MISSING,
    val backendLabel: String = "GPU",
    val downloadedBytes: Long = 0L,
    val totalBytes: Long? = null,
    val reply: String = "",
    val busy: Boolean = false,
    val status: String? = null,
    val inputHint: String = DEFAULT_INPUT_HINT,
    val error: String? = null,
    val activeTab: AppTab = AppTab.LIBRARY,
    val papers: List<SavedPaperMeta> = emptyList(),
    val activePaper: SavedPaperMeta? = null,
    val activeMarkdown: String = "",
    val activeFigures: List<FigurePreview> = emptyList(),
    val summaryText: String = "",
    val messages: List<ChatMessage> = emptyList(),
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
    Answer in ordinary sentences using only the provided paper context (and image if attached). Cite exact numbers and facts from the context. If the context does not contain the answer, say that the paper context does not contain the answer.
""".trimIndent()

private const val PAPER_GROUP_CHARS = 8000
private const val MAX_SECTION_BODY_CHARS = 8000
private const val SUMMARY_SEPARATOR = "\n\n"
private const val SEARCH_DOCUMENT_PREFIX = "task: search result | text: "
private const val SEARCH_QUERY_PREFIX = "task: search query | text: "

class ChatViewModel(application: Application) : AndroidViewModel(application) {

    private val executor = Executors.newSingleThreadExecutor()
    private val engineScope = CoroutineScope(SupervisorJob() + executor.asCoroutineDispatcher())
    private val mutex = Mutex()
    private val nextMessageId = AtomicLong(1L)

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var embeddingEngine: EmbeddingEngine? = null
    private var indexedSections: List<IndexedSection> = emptyList()
    private var hybridIndex: HybridDocumentIndex? = null
    private var hybridOutputDir: File? = null

    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    init {
        viewModelScope.launch {
            refreshLibrary()
        }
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

    fun selectTab(tab: AppTab) {
        _state.update { it.copy(activeTab = tab) }
    }

    fun start() {
        val phase = _state.value.phase
        if (phase == ModelPhase.DOWNLOADING ||
            phase == ModelPhase.LOADING ||
            phase == ModelPhase.READY
        ) {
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

    /**
     * Unified one-click PDF import:
     *  1. Converts PDF -> clean Markdown + TATR INT8 tables + cropped PNG figures
     *  2. Chunks Markdown AST into Parent-Child hierarchy
     *  3. Embeds child chunks with Matryoshka 256-dim EmbeddingGemma 2 (or BM25-only if offline)
     *  4. Persists paper & index in SQLite library for <200 ms reload across restarts
     */
    fun importPaper(uri: Uri) {
        viewModelScope.launch {
            if (_state.value.busy) return@launch
            _state.update {
                it.copy(
                    busy = true,
                    status = "Converting PDF to structured Markdown...",
                    error = null,
                )
            }
            try {
                val app = getApplication<Application>()
                val converted = withContext(Dispatchers.IO) {
                    PdfMarkdownPipeline.convert(
                        context = app,
                        uri = uri,
                        tryDownloadTatrModel = true,
                        onStatus = { msg -> _state.update { it.copy(status = msg) } },
                    )
                }

                val tree = MarkdownDocumentChunker().chunk(
                    markdown = converted.document.markdown,
                    docId = converted.outputDir.name,
                )
                if (tree.chunks.isEmpty()) throw PdfNoTextException()

                // Optional dense embeddings (gracefully falls back to BM25-only if offline/unavailable)
                var vectors: List<FloatArray>? = null
                val embedder = embedderFile()
                if (embedder != null) {
                    val readyEmbedder = try {
                        if (embedder.length() != ModelDownloader.EMBEDDER_EXACT_BYTES) {
                            _state.update { it.copy(status = "Downloading EmbeddingGemma 2...") }
                            withContext(Dispatchers.IO) {
                                ModelDownloader.download(
                                    url = ModelDownloader.EMBEDDER_URL,
                                    partial = File(embedder.parentFile, embedder.name + ".part"),
                                    destination = embedder,
                                    minimumBytes = ModelDownloader.EMBEDDER_MIN_BYTES,
                                ) { _, _ -> }
                            }
                        }
                        embedder.takeIf { it.isFile && it.length() >= ModelDownloader.EMBEDDER_MIN_BYTES }
                    } catch (_: Exception) {
                        null
                    }

                    if (readyEmbedder != null) {
                        vectors = withContext(engineScope.coroutineContext) {
                            mutex.withLock {
                                val embedEngine = ensureEmbeddingEngine(readyEmbedder)
                                val out = ArrayList<FloatArray>(tree.chunks.size)
                                tree.chunks.forEachIndexed { idx, chunk ->
                                    _state.update {
                                        it.copy(
                                            status = "Embedding chunk ${idx + 1} of ${tree.chunks.size} " +
                                                "(${chunk.kind.name.lowercase()} · p.${chunk.pageStart})"
                                        )
                                    }
                                    val fullVec = embed(embedEngine, SEARCH_DOCUMENT_PREFIX + chunk.textForEmbedding(1800))
                                    out += Matryoshka.truncateAndNormalize(fullVec, Matryoshka.DEFAULT_DIM)
                                }
                                out
                            }
                        }
                    }
                }

                val builtIndex = HybridDocumentIndex(tree = tree, embeddings = vectors)
                withContext(Dispatchers.IO) {
                    SqliteHybridStore(app).use { store ->
                        store.save(builtIndex, converted.outputDir.absolutePath)
                    }
                }

                val papers = loadPaperList()
                val savedMeta = papers.firstOrNull { it.docId == tree.docId }
                val figures = extractFigurePreviews(builtIndex, converted.outputDir)

                hybridIndex = builtIndex
                hybridOutputDir = converted.outputDir
                indexedSections = emptyList()

                val modeLabel = if (vectors != null) "BM25 + 256d EmbeddingGemma 2" else "BM25 lexical"
                val secStr = String.format(Locale.US, "%.2f s", converted.elapsedMs / 1000.0)
                val readyMsg =
                    "Imported ${tree.pageCount} pages · ${tree.sections.size} sections · " +
                        "${converted.document.tables.size} tables · ${figures.size} figures ($modeLabel, $secStr)"

                _state.update {
                    it.copy(
                        papers = papers,
                        activePaper = savedMeta,
                        activeMarkdown = converted.document.markdown,
                        activeFigures = figures,
                        summaryText = "",
                        messages = emptyList(),
                        inputHint = PAPER_INPUT_HINT,
                        activeTab = AppTab.CHAT,
                        status = readyMsg,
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

    fun openSavedPaper(docId: String) {
        viewModelScope.launch {
            if (_state.value.busy) return@launch
            _state.update { it.copy(busy = true, status = "Loading paper from library...", error = null) }
            try {
                val app = getApplication<Application>()
                val loaded = withContext(Dispatchers.IO) {
                    SqliteHybridStore(app).use { it.loadPaper(docId) }
                } ?: throw IOException("Paper not found in library.")

                val (index, meta) = loaded
                val outDir = File(meta.outputDir)
                val mdFile = File(outDir, "document.md")
                val markdown = withContext(Dispatchers.IO) {
                    if (mdFile.isFile) {
                        mdFile.readText(Charsets.UTF_8)
                    } else {
                        index.tree.sections.joinToString("\n\n") { sec ->
                            "${"#".repeat(sec.level)} ${sec.title}\n\n${sec.body}"
                        }
                    }
                }
                val figures = extractFigurePreviews(index, outDir)

                hybridIndex = index
                hybridOutputDir = outDir
                indexedSections = emptyList()

                _state.update {
                    it.copy(
                        activePaper = meta,
                        activeMarkdown = markdown,
                        activeFigures = figures,
                        summaryText = meta.summary.orEmpty(),
                        messages = emptyList(),
                        inputHint = PAPER_INPUT_HINT,
                        activeTab = AppTab.CHAT,
                        status = "Loaded \"${meta.title}\" (${meta.pageCount} pages · ${meta.chunkCount} chunks)",
                    )
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _state.update { it.copy(status = null, error = e.message ?: e::class.java.simpleName) }
            } finally {
                _state.update { it.copy(busy = false) }
            }
        }
    }

    fun deleteSavedPaper(docId: String) {
        viewModelScope.launch {
            if (_state.value.busy) return@launch
            val app = getApplication<Application>()
            withContext(Dispatchers.IO) {
                val outDir = SqliteHybridStore(app).use { it.deletePaper(docId) }
                if (outDir != null) {
                    File(outDir).deleteRecursively()
                }
            }
            val papers = loadPaperList()
            val wasActive = _state.value.activePaper?.docId == docId
            if (wasActive) {
                hybridIndex = null
                hybridOutputDir = null
            }
            _state.update { st ->
                st.copy(
                    papers = papers,
                    activePaper = if (wasActive) null else st.activePaper,
                    activeMarkdown = if (wasActive) "" else st.activeMarkdown,
                    activeFigures = if (wasActive) emptyList() else st.activeFigures,
                    summaryText = if (wasActive) "" else st.summaryText,
                    messages = if (wasActive) emptyList() else st.messages,
                    inputHint = if (wasActive) DEFAULT_INPUT_HINT else st.inputHint,
                )
            }
        }
    }

    fun send(text: String) {
        val question = text.trim()
        if (question.isEmpty()) return
        engineScope.launch {
            mutex.withLock {
                val current = _state.value
                if (current.phase != ModelPhase.READY || current.busy) return@withLock

                val userMsg = ChatMessage(
                    id = nextMessageId.getAndIncrement(),
                    isUser = true,
                    text = question,
                )
                val assistantId = nextMessageId.getAndIncrement()
                _state.update {
                    it.copy(
                        busy = true,
                        reply = "",
                        status = null,
                        error = null,
                        messages = it.messages + userMsg + ChatMessage(id = assistantId, isUser = false, text = ""),
                    )
                }

                try {
                    val activeHybrid = hybridIndex
                    if (activeHybrid != null) {
                        val retrieved = retrieveHybrid(activeHybrid, question)
                        val figFile = retrieved.figureAssetPath?.let { rel ->
                            hybridOutputDir?.let { dir -> File(dir, rel) }
                        }?.takeIf { it.isFile }

                        updateAssistantMessage(assistantId) {
                            it.copy(
                                citation = retrieved.citationLabel,
                                figureFilePath = figFile?.absolutePath,
                            )
                        }

                        newConversation(SECTION_ANSWER_INSTRUCTION)
                        val prompt = retrieved.expandedContextText + "\n\nQuestion: " + question
                        if (figFile != null) {
                            val contents = Contents.of(
                                Content.ImageBytes(figFile.readBytes()),
                                Content.Text(prompt),
                            )
                            streamReplyToMessage(checkNotNull(conversation), contents, assistantId)
                        } else {
                            streamReplyToMessage(checkNotNull(conversation), prompt, assistantId)
                        }
                    } else if (indexedSections.isNotEmpty()) {
                        val section = retrieveSection(question)
                        updateAssistantMessage(assistantId) { it.copy(citation = section.title) }
                        newConversation(SECTION_ANSWER_INSTRUCTION)
                        val prompt = section.title + "\n" + section.body + "\n\n" + question
                        streamReplyToMessage(checkNotNull(conversation), prompt, assistantId)
                    } else {
                        newConversation(ABSTRACT_INSTRUCTION)
                        streamReplyToMessage(checkNotNull(conversation), question, assistantId)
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
    }

    /**
     * Summarizes the active paper directly from the clean Markdown AST sections
     * (`hybridIndex.tree.sections`), persisting the resulting summary in SQLite.
     */
    fun summarizeActivePaper() {
        engineScope.launch {
            mutex.withLock {
                val current = _state.value
                val index = hybridIndex ?: return@withLock
                val meta = current.activePaper ?: return@withLock
                if (current.phase != ModelPhase.READY || current.busy) return@withLock

                val sections = index.tree.sections
                    .filter { it.body.isNotBlank() }
                    .map { it.title to it.body.take(MAX_SECTION_BODY_CHARS) }
                if (sections.isEmpty()) return@withLock

                val stillRunning = "Paper summary is still running."
                val paperHeading = "Paper summary\n"
                var markerAppended = false

                _state.update {
                    it.copy(
                        busy = true,
                        summaryText = "",
                        status = "Summarizing ${sections.size} sections...",
                        error = null,
                        activeTab = AppTab.SUMMARY,
                    )
                }

                try {
                    val summaries = mutableListOf<String>()
                    sections.forEachIndexed { idx, (title, body) ->
                        _state.update {
                            it.copy(status = "Summarizing ${idx + 1} of ${sections.size}: $title")
                        }
                        newConversation(SECTION_INSTRUCTION)
                        _state.update { it.copy(summaryText = it.summaryText + title + "\n") }
                        val summary = streamSummary(
                            checkNotNull(conversation),
                            title + "\n" + body,
                        )
                        summaries += summary
                        _state.update { it.copy(summaryText = it.summaryText + "\n\n") }
                    }

                    _state.update { it.copy(summaryText = it.summaryText + stillRunning) }
                    markerAppended = true

                    var level: List<String> = summaries
                    while (joinedLength(level) > PAPER_GROUP_CHARS) {
                        val groups = groupSummaries(level, PAPER_GROUP_CHARS)
                        val next = mutableListOf<String>()
                        groups.forEachIndexed { idx, group ->
                            _state.update {
                                it.copy(status = "Summarizing the paper: group ${idx + 1} of ${groups.size}")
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
                            throw IOException("Paper summary did not shrink under $PAPER_GROUP_CHARS chars.")
                        }
                        level = next
                    }

                    _state.update { it.copy(status = "Writing the paper summary") }
                    val curSummary = _state.value.summaryText
                    if (curSummary.endsWith(stillRunning)) {
                        _state.update {
                            it.copy(summaryText = curSummary.removeSuffix(stillRunning) + paperHeading)
                        }
                        markerAppended = false
                    }

                    newConversation(PAPER_INSTRUCTION)
                    streamSummary(
                        checkNotNull(conversation),
                        level.joinToString(SUMMARY_SEPARATOR),
                    )

                    val finalSummary = _state.value.summaryText.trim()
                    withContext(Dispatchers.IO) {
                        SqliteHybridStore(getApplication<Application>()).use { store ->
                            store.updateSummary(meta.docId, finalSummary)
                        }
                    }
                    val updatedPapers = loadPaperList()
                    val updatedMeta = updatedPapers.firstOrNull { it.docId == meta.docId } ?: meta.copy(summary = finalSummary)
                    _state.update {
                        it.copy(
                            papers = updatedPapers,
                            activePaper = updatedMeta,
                            status = "Summary saved to library.",
                        )
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update {
                        it.copy(
                            summaryText = if (markerAppended) {
                                it.summaryText.removeSuffix(stillRunning)
                            } else {
                                it.summaryText
                            },
                            error = e.message ?: e::class.java.simpleName,
                        )
                    }
                } finally {
                    _state.update { it.copy(busy = false) }
                }
            }
        }
    }

    /**
     * Explains one cropped figure PNG from the Document tab using Gemma 4 E2B multimodal vision.
     */
    fun explainFigure(figure: FigurePreview) {
        engineScope.launch {
            mutex.withLock {
                val current = _state.value
                if (current.phase != ModelPhase.READY || current.busy) return@withLock

                val pngFile = File(figure.filePath)
                if (!pngFile.isFile) {
                    _state.update { it.copy(error = "Figure image missing: ${pngFile.name}") }
                    return@withLock
                }

                val userMsg = ChatMessage(
                    id = nextMessageId.getAndIncrement(),
                    isUser = true,
                    text = "Explain figure (Page ${figure.pageNumber}): ${figure.caption}",
                    figureFilePath = figure.filePath,
                )
                val assistantId = nextMessageId.getAndIncrement()
                _state.update {
                    it.copy(
                        busy = true,
                        activeTab = AppTab.CHAT,
                        status = "Analyzing figure on page ${figure.pageNumber}...",
                        error = null,
                        messages = it.messages + userMsg + ChatMessage(
                            id = assistantId,
                            isUser = false,
                            text = "",
                            citation = "Page ${figure.pageNumber}",
                            figureFilePath = figure.filePath,
                        ),
                    )
                }

                try {
                    val png = withContext(Dispatchers.IO) { pngFile.readBytes() }
                    newConversation(null)
                    val contents = Contents.of(
                        Content.ImageBytes(png),
                        Content.Text(
                            "Explain this scientific figure clearly in 2-4 sentences using only what is visible " +
                                "and its caption: ${figure.caption}"
                        ),
                    )
                    streamReplyToMessage(checkNotNull(conversation), contents, assistantId)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update { it.copy(error = e.message ?: e::class.java.simpleName) }
                } finally {
                    _state.update { it.copy(busy = false, status = null) }
                }
            }
        }
    }

    private fun extractFigurePreviews(index: HybridDocumentIndex, outputDir: File): List<FigurePreview> =
        index.tree.chunks
            .filter { it.kind == ChunkKind.FIGURE && it.assetPath != null }
            .mapNotNull { ch ->
                val f = File(outputDir, ch.assetPath!!)
                if (!f.isFile) return@mapNotNull null
                val caption = ch.rawText.lines().lastOrNull { it.isNotBlank() }
                    ?.removePrefix("*")?.removeSuffix("*")?.trim()
                    ?.ifBlank { "Figure (Page ${ch.pageStart})" }
                    ?: "Figure (Page ${ch.pageStart})"
                FigurePreview(
                    caption = caption,
                    pageNumber = ch.pageStart,
                    filePath = f.absolutePath,
                )
            }

    private suspend fun refreshLibrary() {
        val papers = loadPaperList()
        _state.update { it.copy(papers = papers) }
    }

    private suspend fun loadPaperList(): List<SavedPaperMeta> = withContext(Dispatchers.IO) {
        SqliteHybridStore(getApplication<Application>()).use { it.listPapers() }
    }

    private fun ensureEmbeddingEngine(embedder: File): EmbeddingEngine {
        embeddingEngine?.let { return it }

        val cachePath = getApplication<Application>().cacheDir.path
        val gpuConfig = EmbeddingEngineConfig(
            modelPath = embedder.absolutePath,
            backend = Backend.GPU(),
            cacheDir = cachePath,
        )
        return try {
            EmbeddingEngine(gpuConfig).also { it.initialize() }.also { embeddingEngine = it }
        } catch (_: Exception) {
            // Cross-flagship fallback: do not call close() after failed initialize().
            val cpuConfig = EmbeddingEngineConfig(
                modelPath = embedder.absolutePath,
                backend = Backend.CPU(),
                cacheDir = cachePath,
            )
            EmbeddingEngine(cpuConfig).also { it.initialize() }.also { embeddingEngine = it }
        }
    }

    private fun embed(engine: EmbeddingEngine, text: String): FloatArray {
        var candidate = text
        repeat(3) {
            try {
                return engine.computeEmbedding(
                    listOf(InputData.Text(candidate)),
                    EmbeddingOptions(normalize = true),
                ).embedding
            } catch (e: Exception) {
                val msg = e.message.orEmpty()
                if (msg.contains("exceeds maximum supported signature length", ignoreCase = true) &&
                    candidate.length > 256
                ) {
                    candidate = candidate.take((candidate.length * 2) / 3)
                } else {
                    throw e
                }
            }
        }
        return engine.computeEmbedding(
            listOf(InputData.Text(candidate.take(256))),
            EmbeddingOptions(normalize = true),
        ).embedding
    }

    private fun retrieveHybrid(index: HybridDocumentIndex, question: String): RetrievedContext {
        val queryVec = embeddingEngine?.let { engine ->
            embed(engine, SEARCH_QUERY_PREFIX + question)
        }
        return index.retrieve(query = question, queryEmbedding = queryVec, topK = 4)
    }

    private fun retrieveSection(question: String): IndexedSection {
        val engine = checkNotNull(embeddingEngine) { "The embedder is not ready" }
        val query = embed(engine, SEARCH_QUERY_PREFIX + question)
        return SectionRetriever.bestSection(query, indexedSections)
    }

    private fun embedderFile(): File? {
        val dir = getApplication<Application>().getExternalFilesDir(null) ?: return null
        return File(dir, ModelDownloader.EMBEDDER_FILE_NAME)
    }

    private fun updateAssistantMessage(id: Long, transform: (ChatMessage) -> ChatMessage) {
        _state.update { st ->
            st.copy(
                messages = st.messages.map { m -> if (m.id == id) transform(m) else m }
            )
        }
    }

    private suspend fun streamReplyToMessage(
        conversation: Conversation,
        prompt: String,
        assistantId: Long,
    ): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(prompt).collect { message ->
            val chunk = message.toString()
            full.append(chunk)
            _state.update { st ->
                st.copy(
                    reply = st.reply + chunk,
                    messages = st.messages.map { m ->
                        if (m.id == assistantId) m.copy(text = m.text + chunk) else m
                    },
                )
            }
        }
        return full.toString()
    }

    private suspend fun streamReplyToMessage(
        conversation: Conversation,
        contents: Contents,
        assistantId: Long,
    ): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(contents).collect { message ->
            val chunk = message.toString()
            full.append(chunk)
            _state.update { st ->
                st.copy(
                    reply = st.reply + chunk,
                    messages = st.messages.map { m ->
                        if (m.id == assistantId) m.copy(text = m.text + chunk) else m
                    },
                )
            }
        }
        return full.toString()
    }

    private suspend fun streamSummary(conversation: Conversation, prompt: String): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(prompt).collect { message ->
            val chunk = message.toString()
            full.append(chunk)
            _state.update { it.copy(summaryText = it.summaryText + chunk) }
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
                val cachePath = getApplication<Application>().cacheDir.path
                try {
                    val gpuConfig = EngineConfig(
                        modelPath = file.absolutePath,
                        backend = Backend.GPU(),
                        visionBackend = Backend.GPU(),
                        maxNumImages = 1,
                        cacheDir = cachePath,
                    )
                    engine = Engine(gpuConfig).also { it.initialize() }
                    _state.update { it.copy(phase = ModelPhase.READY, backendLabel = "GPU") }
                } catch (_: Exception) {
                    // Do not close an uninitialized Engine; fall back to CPU for broader flagship compatibility.
                    try {
                        val cpuConfig = EngineConfig(
                            modelPath = file.absolutePath,
                            backend = Backend.CPU(),
                            visionBackend = Backend.CPU(),
                            maxNumImages = 1,
                            cacheDir = cachePath,
                        )
                        engine = Engine(cpuConfig).also { it.initialize() }
                        _state.update { it.copy(phase = ModelPhase.READY, backendLabel = "CPU fallback") }
                    } catch (e: Exception) {
                        release()
                        _state.update {
                            it.copy(phase = ModelPhase.ERROR, error = e.message ?: e::class.java.simpleName)
                        }
                    }
                }
            }
        }
    }

    private suspend fun release() {
        _state.update {
            it.copy(phase = ModelPhase.MISSING)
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
