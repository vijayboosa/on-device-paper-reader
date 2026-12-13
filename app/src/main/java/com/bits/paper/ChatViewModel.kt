package com.bits.paper

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.bits.paper.pdf2md.PdfMarkdownPipeline
import com.bits.paper.rag.BasicArithmeticVerifier
import com.bits.paper.rag.ChatModePreference
import com.bits.paper.rag.ChunkKind
import com.bits.paper.rag.ConceptExistenceGate
import com.bits.paper.rag.EffectiveTurnMode
import com.bits.paper.rag.FollowUpChip
import com.bits.paper.rag.FollowUpChipSuggester
import com.bits.paper.rag.HybridDocumentIndex
import com.bits.paper.rag.MarkdownDocumentChunker
import com.bits.paper.rag.Matryoshka
import com.bits.paper.rag.NumericGroundingVerifier
import com.bits.paper.rag.PaperSummaryBuilder
import com.bits.paper.rag.PaperSummaryCodec
import com.bits.paper.rag.RetrievedContext
import com.bits.paper.rag.SavedPaperMeta
import com.bits.paper.rag.ScientificPromptBuilder
import com.bits.paper.rag.ScientificQueryAnalyzer
import com.bits.paper.rag.SectionNote
import com.bits.paper.rag.SqliteHybridStore
import com.bits.paper.rag.StructuredPaperSummary
import com.bits.paper.rag.TutorResponseParser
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
import com.google.ai.edge.litertlm.SamplerConfig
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
    val modeLabel: String? = null,
    val warmKvCacheHit: Boolean = false,
    val ttftMs: Long? = null,
    val ungroundedNumbers: List<String> = emptyList(),
    val arithmeticCorrections: List<String> = emptyList(),
)

private const val DEFAULT_INPUT_HINT = "Paste an abstract to summarize"
private const val PAPER_INPUT_HINT = "Ask anything about this paper, an equation, or an example"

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
    val chatMode: ChatModePreference = ChatModePreference.AUTO,
    val followUpChips: List<FollowUpChip> = emptyList(),
    val papers: List<SavedPaperMeta> = emptyList(),
    val activePaper: SavedPaperMeta? = null,
    val activeMarkdown: String = "",
    val activeFigures: List<FigurePreview> = emptyList(),
    val summary: StructuredPaperSummary = StructuredPaperSummary(),
    val activeSummarySectionIdx: Int? = null,
    val summaryText: String = "",
    val messages: List<ChatMessage> = emptyList(),
)

private val ABSTRACT_INSTRUCTION = """
    You summarize one scientific abstract. Use only the abstract. Write plain text headings:
    TL;DR
    Key Contributions
    Main Results
    Do not invent facts, add citations, or include a preamble.
""".trimIndent()

private val QUICK_SUMMARY_INSTRUCTION = """
    Summarize this scientific paper using only the provided sections. Write plain text headings without markdown bolding or preamble using this exact layout:

    TL;DR
    2-3 concise sentences explaining the core problem and proposed solution.

    Key Contributions
    - 2 to 4 brief bullets explaining the main methods or ideas.

    Main Results
    - 2 to 3 brief bullets citing exact numbers, metrics, and datasets from the text.

    Limitations
    1 concise sentence if limitations or tradeoffs are explicitly stated; otherwise omit the Limitations heading completely.

    Never write "Not stated." or "Not mentioned." and never invent numbers.
""".trimIndent()

private val SECTION_NOTES_INSTRUCTION = """
    Summarize this paper section into 2 to 3 concise bullet points starting with "- ". Capture the main technical idea and exact numbers using only the provided text. Never write "Not stated.", do not use Problem/Method/Result/Limitation headings, and omit any preamble.
""".trimIndent()

private val SECTION_ANSWER_INSTRUCTION = """
    Answer in ordinary sentences using only the provided paper context (and image if attached). Cite exact numbers and facts from the context. If the context does not contain the answer, say that the paper context does not contain the answer.
""".trimIndent()

private const val SEARCH_DOCUMENT_PREFIX = "task: search result | text: "
private const val SEARCH_QUERY_PREFIX = "task: search query | text: "

class ChatViewModel(application: Application) : AndroidViewModel(application) {

    private val executor = Executors.newSingleThreadExecutor()
    private val engineScope = CoroutineScope(SupervisorJob() + executor.asCoroutineDispatcher())
    private val mutex = Mutex()
    private val nextMessageId = AtomicLong(1L)

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var activeConversationKey: String? = null
    private var activeConversationTurns: Int = 0
    private var activeConversationChars: Int = 0
    private var lastRetrievedContext: RetrievedContext? = null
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
                activeConversationKey = null
                lastRetrievedContext = null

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
                        summary = StructuredPaperSummary(),
                        activeSummarySectionIdx = null,
                        summaryText = "",
                        messages = emptyList(),
                        followUpChips = emptyList(),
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
                val decodedSummary = PaperSummaryCodec.decode(meta.summary)

                hybridIndex = index
                hybridOutputDir = outDir
                indexedSections = emptyList()
                activeConversationKey = null
                lastRetrievedContext = null

                _state.update {
                    it.copy(
                        activePaper = meta,
                        activeMarkdown = markdown,
                        activeFigures = figures,
                        summary = decodedSummary,
                        activeSummarySectionIdx = null,
                        summaryText = decodedSummary.toPlainText(),
                        messages = emptyList(),
                        followUpChips = emptyList(),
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
                activeConversationKey = null
                lastRetrievedContext = null
            }
            _state.update { st ->
                st.copy(
                    papers = papers,
                    activePaper = if (wasActive) null else st.activePaper,
                    activeMarkdown = if (wasActive) "" else st.activeMarkdown,
                    activeFigures = if (wasActive) emptyList() else st.activeFigures,
                    summary = if (wasActive) StructuredPaperSummary() else st.summary,
                    activeSummarySectionIdx = if (wasActive) null else st.activeSummarySectionIdx,
                    summaryText = if (wasActive) "" else st.summaryText,
                    messages = if (wasActive) emptyList() else st.messages,
                    followUpChips = if (wasActive) emptyList() else st.followUpChips,
                    inputHint = if (wasActive) DEFAULT_INPUT_HINT else st.inputHint,
                )
            }
        }
    }

    fun setChatMode(mode: ChatModePreference) {
        _state.update { it.copy(chatMode = mode) }
    }

    fun clearChat() {
        engineScope.launch {
            mutex.withLock {
                if (_state.value.busy) return@withLock
                activeConversationKey = null
                lastRetrievedContext = null
                _state.update {
                    it.copy(
                        messages = emptyList(),
                        followUpChips = emptyList(),
                        reply = "",
                        error = null,
                    )
                }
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
                        followUpChips = emptyList(),
                        messages = it.messages + userMsg + ChatMessage(id = assistantId, isUser = false, text = ""),
                    )
                }

                try {
                    val activeHybrid = hybridIndex
                    if (activeHybrid != null) {
                        val priorCtx = lastRetrievedContext
                        val analysis = ScientificQueryAnalyzer.analyze(
                            rawQuestion = question,
                            hasPriorTurn = priorCtx != null,
                        )
                        val retrieved = when {
                            analysis.isDocumentOverview -> activeHybrid.retrieveOverview()
                            analysis.isReferentialFollowUp && priorCtx != null -> priorCtx
                            else -> retrieveHybrid(
                                index = activeHybrid,
                                rawQuestion = question,
                                cleanedSearchQuery = analysis.cleanedRetrievalQuery,
                            )
                        }
                        val isOverviewContext = retrieved.contextKey == HybridDocumentIndex.OVERVIEW_CONTEXT_KEY

                        val conceptGrounded = ConceptExistenceGate.isConceptGroundedInPaper(
                            analysis = analysis,
                            retrieved = retrieved,
                            tree = activeHybrid.tree,
                        )
                        val hasMath = !isOverviewContext &&
                            ScientificPromptBuilder.hasMathOrEquations(retrieved.expandedContextText)
                        val effectiveMode = ScientificQueryAnalyzer.resolveEffectiveMode(
                            analysis = analysis,
                            preference = current.chatMode,
                            conceptGrounded = conceptGrounded,
                            contextHasMath = hasMath,
                        )

                        val isOffPaperTurn = effectiveMode == EffectiveTurnMode.OFF_PAPER_ABSTAIN ||
                            effectiveMode == EffectiveTurnMode.BACKGROUND_MATH

                        val figFile = if (isOffPaperTurn) {
                            null
                        } else {
                            retrieved.figureAssetPath?.let { rel ->
                                hybridOutputDir?.let { dir -> File(dir, rel) }
                            }?.takeIf { it.isFile }
                        }

                        val targetKey = "${activeHybrid.tree.docId}:${retrieved.contextKey}"
                        val existingConv = conversation
                        val canReuseKvCache = !isOffPaperTurn &&
                            existingConv != null &&
                            existingConv.isAlive &&
                            activeConversationKey == targetKey &&
                            figFile == null &&
                            activeConversationTurns < 5 &&
                            activeConversationChars < 10_500

                        val modeBadge = when (effectiveMode) {
                            EffectiveTurnMode.WORKED_EXAMPLE ->
                                if (analysis.prefersNumericExample) "Worked Example" else "Illustrative Example"
                            EffectiveTurnMode.INTUITION_ANALOGY -> "Intuitive Analogy"
                            EffectiveTurnMode.EQUATION_EXPLAIN -> "Equation Breakdown"
                            EffectiveTurnMode.COMPARE -> "Comparison"
                            EffectiveTurnMode.TEMPORAL_EXTERNAL -> "Offline Scope · Pre-Live Web"
                            EffectiveTurnMode.BACKGROUND_MATH -> "Background Math · Not from Paper"
                            EffectiveTurnMode.OFF_PAPER_ABSTAIN -> "Off-Paper Check"
                            EffectiveTurnMode.STRICT_FACT -> null
                        }

                        updateAssistantMessage(assistantId) {
                            it.copy(
                                citation = when (effectiveMode) {
                                    EffectiveTurnMode.OFF_PAPER_ABSTAIN ->
                                        "Not in ${activeHybrid.tree.title}"
                                    EffectiveTurnMode.BACKGROUND_MATH ->
                                        "General Math Intuition · Not in ${activeHybrid.tree.title}"
                                    else -> retrieved.citationLabel
                                },
                                figureFilePath = figFile?.absolutePath,
                                modeLabel = modeBadge,
                                warmKvCacheHit = canReuseKvCache,
                            )
                        }

                        val tTurnStart = SystemClock.elapsedRealtime()
                        var firstTokenMs: Long? = null
                        val onFirstToken = {
                            if (firstTokenMs == null) {
                                firstTokenMs = SystemClock.elapsedRealtime() - tTurnStart
                            }
                        }

                        val finalReply = if (canReuseKvCache) {
                            val extraDefs = buildString {
                                val defs = activeHybrid.knowledgeIndex.formatDefinitionsBlock(
                                    defs = activeHybrid.knowledgeIndex.lookupRelevantDefinitions(
                                        query = question,
                                        evidenceSnippet = "",
                                        maxItems = 3,
                                    ),
                                    maxChars = 220,
                                )
                                if (defs.isNotBlank()) appendLine(defs)
                                if (effectiveMode == EffectiveTurnMode.EQUATION_EXPLAIN) {
                                    val guide = activeHybrid.knowledgeIndex.buildEquationOperatorGuide(
                                        query = question,
                                        evidenceSnippet = retrieved.expandedContextText,
                                        maxItems = 3,
                                    )
                                    if (guide.isNotBlank()) append(guide)
                                }
                            }.trim()
                            val warmPrompt = ScientificPromptBuilder.buildWarmFollowUpPrompt(
                                question = question,
                                mode = effectiveMode,
                                extraDefinitions = extraDefs,
                                isOverviewContext = isOverviewContext,
                                prefersNumericExample = analysis.prefersNumericExample,
                                requestsComplexDerivation = analysis.requestsComplexMathDerivation,
                            )
                            val reply = streamReplyToMessage(existingConv, warmPrompt, assistantId, onFirstToken)
                            activeConversationTurns += 1
                            activeConversationChars += warmPrompt.length + reply.length
                            reply
                        } else {
                            val sampler = when (effectiveMode) {
                                EffectiveTurnMode.STRICT_FACT,
                                EffectiveTurnMode.COMPARE,
                                EffectiveTurnMode.TEMPORAL_EXTERNAL,
                                EffectiveTurnMode.OFF_PAPER_ABSTAIN ->
                                    SamplerConfig(topK = 24, temperature = 0.15, topP = 0.90)
                                EffectiveTurnMode.EQUATION_EXPLAIN,
                                EffectiveTurnMode.BACKGROUND_MATH ->
                                    SamplerConfig(topK = 32, temperature = 0.20, topP = 0.90)
                                EffectiveTurnMode.WORKED_EXAMPLE,
                                EffectiveTurnMode.INTUITION_ANALOGY ->
                                    SamplerConfig(topK = 40, temperature = 0.32, topP = 0.92)
                            }
                            newConversation(ScientificPromptBuilder.UNIFIED_SYSTEM_INSTRUCTION, sampler)
                            val firstPrompt = ScientificPromptBuilder.buildFirstTurnPrompt(
                                evidenceText = retrieved.expandedContextText,
                                question = question,
                                mode = effectiveMode,
                                isOverviewContext = isOverviewContext,
                                prefersNumericExample = analysis.prefersNumericExample,
                                requestsComplexDerivation = analysis.requestsComplexMathDerivation,
                            )
                            if (figFile != null || isOffPaperTurn) {
                                val reply = if (figFile != null) {
                                    val contents = Contents.of(
                                        Content.ImageBytes(figFile.readBytes()),
                                        Content.Text(firstPrompt),
                                    )
                                    streamReplyToMessage(checkNotNull(conversation), contents, assistantId, onFirstToken)
                                } else {
                                    streamReplyToMessage(checkNotNull(conversation), firstPrompt, assistantId, onFirstToken)
                                }
                                activeConversationKey = null
                                reply
                            } else {
                                activeConversationKey = targetKey
                                val reply = streamReplyToMessage(checkNotNull(conversation), firstPrompt, assistantId, onFirstToken)
                                activeConversationTurns = 1
                                activeConversationChars = firstPrompt.length + reply.length
                                reply
                            }
                        }

                        val parsed = TutorResponseParser.parse(finalReply)
                        val ungrounded = if (isOffPaperTurn) {
                            emptyList()
                        } else {
                            NumericGroundingVerifier.findUngroundedPaperNumbers(
                                paperZone = parsed.paperZone,
                                evidenceText = retrieved.expandedContextText,
                            )
                        }
                        val arithSlips = BasicArithmeticVerifier.findArithmeticSlips(
                            exampleText = parsed.illustrativeZone ?: if (isOffPaperTurn) finalReply else "",
                        )

                        updateAssistantMessage(assistantId) {
                            it.copy(
                                ttftMs = firstTokenMs,
                                ungroundedNumbers = ungrounded,
                                arithmeticCorrections = arithSlips,
                            )
                        }

                        if (!isOffPaperTurn) {
                            lastRetrievedContext = retrieved
                            val chips = FollowUpChipSuggester.suggest(
                                lastMode = effectiveMode,
                                evidenceText = retrieved.expandedContextText,
                                isOverviewContext = isOverviewContext,
                            )
                            _state.update { it.copy(followUpChips = chips) }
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
     * Generates a crisp executive summary (~10-15 s) in a single GPU pass using high-signal
     * sections from the clean Markdown AST, preserving any existing section notes in SQLite.
     */
    fun summarizeQuick() {
        engineScope.launch {
            mutex.withLock {
                val current = _state.value
                val index = hybridIndex ?: return@withLock
                val meta = current.activePaper ?: return@withLock
                if (current.phase != ModelPhase.READY || current.busy) return@withLock

                val quickPrompt = PaperSummaryBuilder.buildQuickSummaryContext(index.tree)
                if (quickPrompt.isBlank()) return@withLock

                val startMs = SystemClock.elapsedRealtime()
                val preservedNotes = current.summary.sectionNotes
                _state.update {
                    val cleared = StructuredPaperSummary(executiveSummary = "", sectionNotes = preservedNotes)
                    it.copy(
                        busy = true,
                        summary = cleared,
                        activeSummarySectionIdx = null,
                        summaryText = cleared.toPlainText(),
                        status = "Generating quick summary...",
                        error = null,
                        activeTab = AppTab.SUMMARY,
                    )
                }

                try {
                    newConversation(QUICK_SUMMARY_INSTRUCTION)
                    val streamed = StringBuilder()
                    checkNotNull(conversation).sendMessageAsync(quickPrompt).collect { chunk ->
                        streamed.append(chunk.toString())
                        val updated = StructuredPaperSummary(
                            executiveSummary = streamed.toString(),
                            sectionNotes = preservedNotes,
                        )
                        _state.update {
                            it.copy(summary = updated, summaryText = updated.toPlainText())
                        }
                    }

                    val finalStructured = StructuredPaperSummary(
                        executiveSummary = streamed.toString().trim(),
                        sectionNotes = preservedNotes,
                    )
                    persistSummary(meta, finalStructured)
                    val sec = String.format(Locale.US, "%.1f s", (SystemClock.elapsedRealtime() - startMs) / 1000.0)
                    _state.update {
                        it.copy(
                            summary = finalStructured,
                            summaryText = finalStructured.toPlainText(),
                            status = "Quick summary saved ($sec).",
                        )
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update { it.copy(error = e.message ?: e::class.java.simpleName) }
                } finally {
                    _state.update { it.copy(busy = false) }
                }
            }
        }
    }

    /**
     * Generates concise 2-3 bullet notes for each merged top-level section (~6-8 calls)
     * skipping boilerplate preambles, References, and tiny subsections.
     */
    fun generateSectionNotes() {
        engineScope.launch {
            mutex.withLock {
                val current = _state.value
                val index = hybridIndex ?: return@withLock
                val meta = current.activePaper ?: return@withLock
                if (current.phase != ModelPhase.READY || current.busy) return@withLock

                val topSections = PaperSummaryBuilder.prepareTopLevelSections(index.tree)
                if (topSections.isEmpty()) return@withLock

                val startMs = SystemClock.elapsedRealtime()
                val preservedExec = current.summary.executiveSummary
                val collectedNotes = mutableListOf<SectionNote>()

                _state.update {
                    val resetNotes = StructuredPaperSummary(executiveSummary = preservedExec, sectionNotes = emptyList())
                    it.copy(
                        busy = true,
                        summary = resetNotes,
                        activeSummarySectionIdx = 0,
                        summaryText = resetNotes.toPlainText(),
                        status = "Generating notes for ${topSections.size} sections...",
                        error = null,
                        activeTab = AppTab.SUMMARY,
                    )
                }

                try {
                    topSections.forEachIndexed { idx, sec ->
                        val noteStub = SectionNote(sec.title, sec.pageStart, sec.pageEnd, "")
                        collectedNotes += noteStub
                        val buf = StringBuilder()

                        _state.update {
                            val snapshot = StructuredPaperSummary(preservedExec, collectedNotes.toList())
                            it.copy(
                                activeSummarySectionIdx = idx,
                                summary = snapshot,
                                summaryText = snapshot.toPlainText(),
                                status = "Section ${idx + 1} of ${topSections.size}: ${sec.title}",
                            )
                        }

                        newConversation(SECTION_NOTES_INSTRUCTION)
                        val prompt = "${sec.title} (pp. ${sec.pageStart}-${sec.pageEnd})\n\n${sec.body}"
                        checkNotNull(conversation).sendMessageAsync(prompt).collect { chunk ->
                            buf.append(chunk.toString())
                            collectedNotes[idx] = noteStub.copy(bullets = buf.toString())
                            val snapshot = StructuredPaperSummary(preservedExec, collectedNotes.toList())
                            _state.update {
                                it.copy(summary = snapshot, summaryText = snapshot.toPlainText())
                            }
                        }
                        collectedNotes[idx] = noteStub.copy(bullets = buf.toString().trim())
                    }

                    val finalStructured = StructuredPaperSummary(
                        executiveSummary = preservedExec,
                        sectionNotes = collectedNotes.toList(),
                    )
                    persistSummary(meta, finalStructured)
                    val secStr = String.format(Locale.US, "%.1f s", (SystemClock.elapsedRealtime() - startMs) / 1000.0)
                    _state.update {
                        it.copy(
                            summary = finalStructured,
                            activeSummarySectionIdx = null,
                            summaryText = finalStructured.toPlainText(),
                            status = "${topSections.size} section notes saved ($secStr).",
                        )
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    _state.update {
                        it.copy(
                            activeSummarySectionIdx = null,
                            error = e.message ?: e::class.java.simpleName,
                        )
                    }
                } finally {
                    _state.update { it.copy(busy = false) }
                }
            }
        }
    }

    fun summarizeActivePaper() = summarizeQuick()

    private suspend fun persistSummary(meta: SavedPaperMeta, summary: StructuredPaperSummary) {
        val encoded = PaperSummaryCodec.encode(summary)
        val app = getApplication<Application>()
        withContext(Dispatchers.IO) {
            SqliteHybridStore(app).use { store ->
                store.updateSummary(meta.docId, encoded)
            }
        }
        val updatedPapers = loadPaperList()
        val updatedMeta = updatedPapers.firstOrNull { it.docId == meta.docId } ?: meta.copy(summary = encoded)
        _state.update {
            it.copy(
                papers = updatedPapers,
                activePaper = updatedMeta,
            )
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
                    // Seed follow-up context for the figure's section so "explain that more simply" works right after
                    hybridIndex?.let { idx ->
                        val figRel = "assets/${pngFile.name}"
                        val figChunk = idx.tree.chunks.firstOrNull { it.assetPath == figRel }
                        if (figChunk != null) {
                            lastRetrievedContext = idx.retrieve(figure.caption, queryEmbedding = null, topK = 3)
                            _state.update {
                                it.copy(
                                    followUpChips = FollowUpChipSuggester.suggest(
                                        EffectiveTurnMode.STRICT_FACT,
                                        lastRetrievedContext?.expandedContextText.orEmpty(),
                                    )
                                )
                            }
                        }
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

    private fun retrieveHybrid(
        index: HybridDocumentIndex,
        rawQuestion: String,
        cleanedSearchQuery: String = rawQuestion,
    ): RetrievedContext {
        val activeEmbedder = embeddingEngine ?: run {
            if (index.hasDenseEmbeddings) {
                embedderFile()
                    ?.takeIf { it.isFile && it.length() >= ModelDownloader.EMBEDDER_MIN_BYTES }
                    ?.let { runCatching { ensureEmbeddingEngine(it) }.getOrNull() }
            } else {
                null
            }
        }
        val queryVec = activeEmbedder?.let { eng ->
            embed(eng, SEARCH_QUERY_PREFIX + cleanedSearchQuery)
        }
        return index.retrieve(query = rawQuestion, queryEmbedding = queryVec, topK = 4)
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
        onFirstToken: (() -> Unit)? = null,
    ): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(prompt).collect { message ->
            onFirstToken?.invoke()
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
        onFirstToken: (() -> Unit)? = null,
    ): String {
        val full = StringBuilder()
        conversation.sendMessageAsync(contents).collect { message ->
            onFirstToken?.invoke()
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

    private fun newConversation(
        instruction: String?,
        samplerConfig: SamplerConfig? = null,
    ) {
        activeConversationKey = null
        activeConversationTurns = 0
        activeConversationChars = 0
        val previous = conversation
        conversation = null
        previous?.close()

        val activeEngine = checkNotNull(engine) { "Engine is not ready" }
        val config = ConversationConfig(
            // Contents.of is the 0.19.0 call; the Contents constructor is private.
            systemInstruction = instruction?.let { Contents.of(listOf(Content.Text(it))) },
            samplerConfig = samplerConfig,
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
        activeConversationKey = null
        lastRetrievedContext = null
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
