package com.bits.paper

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import com.bits.paper.rag.ChatModePreference
import com.bits.paper.rag.SavedPaperMeta
import com.bits.paper.rag.ScientificMathParser
import com.bits.paper.rag.SectionNote
import com.bits.paper.rag.TutorResponseParser
import java.io.File
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

@Composable
fun ChatScreen(viewModel: ChatViewModel = viewModel()) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val importPdfLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) viewModel.importPaper(uri)
    }

    Scaffold { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            // Top bar: Title, Gemma status, and Import PDF
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Paper Reader",
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = modelStatus(state),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (state.phase == ModelPhase.ERROR) {
                            OutlinedButton(onClick = viewModel::start) {
                                Text("Retry")
                            }
                        }
                        Button(
                            onClick = { importPdfLauncher.launch(arrayOf("application/pdf")) },
                            enabled = !state.busy,
                        ) {
                            Text("Import PDF")
                        }
                    }
                }

                state.activePaper?.let { active ->
                    Text(
                        text = active.title,
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.primary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }

                if (state.phase == ModelPhase.DOWNLOADING) {
                    val total = state.totalBytes
                    if (total != null && total > 0) {
                        LinearProgressIndicator(
                            progress = { state.downloadedBytes.toFloat() / total.toFloat() },
                            modifier = Modifier.fillMaxWidth(),
                        )
                    } else {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                    }
                }

                state.status?.let { status ->
                    Text(
                        text = status,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.secondary,
                    )
                }

                state.error?.let { message ->
                    Text(
                        text = message,
                        color = MaterialTheme.colorScheme.error,
                        style = MaterialTheme.typography.bodySmall,
                    )
                }
            }

            PrimaryTabRow(selectedTabIndex = state.activeTab.ordinal) {
                AppTab.entries.forEach { tab ->
                    Tab(
                        selected = state.activeTab == tab,
                        onClick = { viewModel.selectTab(tab) },
                        text = {
                            Text(
                                text = tab.label,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        },
                    )
                }
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
            ) {
                when (state.activeTab) {
                    AppTab.LIBRARY -> LibraryTab(
                        papers = state.papers,
                        activePaperId = state.activePaper?.docId,
                        busy = state.busy,
                        onImport = { importPdfLauncher.launch(arrayOf("application/pdf")) },
                        onOpen = viewModel::openSavedPaper,
                        onDelete = viewModel::deleteSavedPaper,
                    )

                    AppTab.CHAT -> ChatTab(
                        state = state,
                        onSend = viewModel::send,
                        onSetMode = viewModel::setChatMode,
                        onClearChat = viewModel::clearChat,
                        onCopy = { text -> copyToClipboard(context, "Reply", text) },
                    )

                    AppTab.SUMMARY -> SummaryTab(
                        state = state,
                        onQuickSummarize = viewModel::summarizeQuick,
                        onGenerateSectionNotes = viewModel::generateSectionNotes,
                        onCopy = {
                            copyToClipboard(
                                context,
                                "Paper Summary",
                                ScientificMathParser.toPlainReadableText(state.summaryText),
                            )
                        },
                    )

                    AppTab.DOCUMENT -> DocumentTab(
                        state = state,
                        onExplainFigure = viewModel::explainFigure,
                        onCopyMarkdown = { copyToClipboard(context, "Document Markdown", state.activeMarkdown) },
                    )
                }
            }
        }
    }
}

@Composable
private fun LibraryTab(
    papers: List<SavedPaperMeta>,
    activePaperId: String?,
    busy: Boolean,
    onImport: () -> Unit,
    onOpen: (String) -> Unit,
    onDelete: (String) -> Unit,
) {
    LazyColumn(
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item {
            OutlinedButton(
                onClick = onImport,
                enabled = !busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("+ Import PDF to Offline Library")
            }
        }

        if (papers.isEmpty()) {
            item {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surfaceVariant,
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = "No saved papers yet",
                            style = MaterialTheme.typography.titleMedium,
                        )
                        Text(
                            text = "Import a scientific PDF once to convert it to structured Markdown, " +
                                "extract tables & cropped figures, and index it in SQLite for instant offline Q&A.",
                            style = MaterialTheme.typography.bodyMedium,
                        )
                    }
                }
            }
        } else {
            items(papers, key = { it.docId }) { paper ->
                val isActive = paper.docId == activePaperId
                Card(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = !busy) { onOpen(paper.docId) },
                    colors = CardDefaults.cardColors(
                        containerColor = if (isActive) {
                            MaterialTheme.colorScheme.primaryContainer
                        } else {
                            MaterialTheme.colorScheme.surfaceVariant
                        },
                    ),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = paper.title,
                            style = MaterialTheme.typography.titleMedium,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = "${paper.pageCount} pages · ${paper.sectionCount} sections · " +
                                "${paper.tableCount} tables · ${paper.figureCount} figures",
                            style = MaterialTheme.typography.bodySmall,
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                BadgeChip(if (paper.hasDenseVectors) "Hybrid BM25+256d" else "BM25")
                                if (!paper.summary.isNullOrBlank()) {
                                    BadgeChip("Summarized")
                                }
                            }
                            Row {
                                TextButton(
                                    onClick = { onOpen(paper.docId) },
                                    enabled = !busy,
                                ) {
                                    Text(if (isActive) "Active" else "Open")
                                }
                                TextButton(
                                    onClick = { onDelete(paper.docId) },
                                    enabled = !busy,
                                ) {
                                    Text("Delete", color = MaterialTheme.colorScheme.error)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ChatTab(
    state: ChatUiState,
    onSend: (String) -> Unit,
    onSetMode: (ChatModePreference) -> Unit,
    onClearChat: () -> Unit,
    onCopy: (String) -> Unit,
) {
    var input by rememberSaveable { mutableStateOf("") }
    val listState = rememberLazyListState()

    LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.text?.length) {
        if (state.messages.isNotEmpty()) {
            listState.scrollToItem(state.messages.lastIndex)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        if (state.activePaper != null) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                LazyRow(
                    modifier = Modifier.weight(1f),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    items(ChatModePreference.entries, key = { it.name }) { mode ->
                        FilterChip(
                            selected = state.chatMode == mode,
                            onClick = { onSetMode(mode) },
                            label = {
                                Text(
                                    text = mode.label,
                                    style = MaterialTheme.typography.labelSmall,
                                )
                            },
                        )
                    }
                }
                if (state.messages.isNotEmpty()) {
                    TextButton(
                        onClick = onClearChat,
                        enabled = !state.busy,
                    ) {
                        Text("Clear", style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
        }

        SelectionContainer(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
        ) {
            if (state.messages.isEmpty()) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (state.activePaper != null) {
                            "Ask exact questions about \"${state.activePaper.title}\", or ask to explain any equation, figure, or section with a simpler example."
                        } else {
                            "Import or open a paper from Library, or paste a scientific abstract below."
                        },
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(16.dp),
                    )
                }
            } else {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    items(state.messages, key = { it.id }) { msg ->
                        ChatBubble(
                            msg = msg,
                            onCopy = { onCopy(ScientificMathParser.toPlainReadableText(msg.text)) },
                        )
                    }
                }
            }
        }

        if (state.followUpChips.isNotEmpty() && !state.busy && state.phase == ModelPhase.READY) {
            LazyRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(state.followUpChips, key = { it.label }) { chip ->
                    SuggestionChip(
                        onClick = { onSend(chip.prompt) },
                        label = {
                            Text(
                                text = chip.label,
                                style = MaterialTheme.typography.labelSmall,
                            )
                        },
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.Bottom,
        ) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                modifier = Modifier.weight(1f),
                placeholder = { Text(state.inputHint) },
                minLines = 1,
                maxLines = 4,
            )
            Button(
                onClick = {
                    onSend(input)
                    input = ""
                },
                enabled = state.phase == ModelPhase.READY && !state.busy && input.isNotBlank(),
            ) {
                Text(if (state.busy) "..." else "Send")
            }
        }
    }
}

@Composable
private fun ChatBubble(
    msg: ChatMessage,
    onCopy: () -> Unit,
) {
    val containerColor = if (msg.isUser) {
        MaterialTheme.colorScheme.primaryContainer
    } else {
        MaterialTheme.colorScheme.surfaceVariant
    }
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = containerColor),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = if (msg.isUser) "You" else "Gemma 4 E2B",
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    msg.modeLabel?.let { mode ->
                        BadgeChip(mode)
                    }
                    if (!msg.isUser && msg.warmKvCacheHit) {
                        val speedSuffix = msg.ttftMs?.let {
                            String.format(Locale.US, " · %.1fs", it / 1000.0)
                        }.orEmpty()
                        BadgeChip("Warm KV$speedSuffix")
                    }
                }
                if (!msg.isUser && msg.text.isNotBlank()) {
                    Text(
                        text = "Copy",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.clickable { onCopy() },
                    )
                }
            }

            msg.citation?.let { cite ->
                BadgeChip(cite)
            }

            msg.figureFilePath?.let { path ->
                FigureThumbnail(
                    filePath = path,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(160.dp),
                )
            }

            if (msg.isUser || msg.text.isBlank()) {
                Text(
                    text = msg.text.ifBlank { if (msg.isUser) "" else "Thinking..." },
                    style = MaterialTheme.typography.bodyMedium,
                )
            } else {
                val parsed = TutorResponseParser.parse(msg.text)
                if (parsed.hasTwoZones) {
                    if (parsed.paperZone.isNotBlank()) {
                        Text(
                            text = "From the Paper",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        ScientificRichText(
                            text = parsed.paperZone,
                            style = MaterialTheme.typography.bodyMedium,
                        )
                    }
                    Surface(
                        shape = MaterialTheme.shapes.small,
                        color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.6f),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 4.dp),
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            Text(
                                text = "Illustrative Example · Not from Paper",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.Bold,
                                color = MaterialTheme.colorScheme.onTertiaryContainer,
                            )
                            ScientificRichText(
                                text = parsed.illustrativeZone.orEmpty(),
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onTertiaryContainer,
                            )
                        }
                    }
                } else {
                    ScientificRichText(
                        text = msg.text,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }

            if (!msg.isUser && msg.ungroundedNumbers.isNotEmpty()) {
                Text(
                    text = "Verify number(s) against cited section: ${msg.ungroundedNumbers.joinToString(", ")}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (!msg.isUser && msg.arithmeticCorrections.isNotEmpty()) {
                Text(
                    text = "Arithmetic check: ${msg.arithmeticCorrections.joinToString("; ")}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
        }
    }
}

@Composable
private fun SummaryTab(
    state: ChatUiState,
    onQuickSummarize: () -> Unit,
    onGenerateSectionNotes: () -> Unit,
    onCopy: () -> Unit,
) {
    val summary = state.summary
    val notes = summary.sectionNotes
    var expandedKeys by rememberSaveable(state.activePaper?.docId) {
        mutableStateOf(setOf<Int>())
    }
    val hasActive = state.activePaper != null
    val readyAndIdle = hasActive && state.phase == ModelPhase.READY && !state.busy

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Button(
                onClick = onQuickSummarize,
                enabled = readyAndIdle,
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
            ) {
                Text(
                    text = if (summary.executiveSummary.isBlank()) "Quick Summary" else "Refresh Summary",
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            OutlinedButton(
                onClick = onGenerateSectionNotes,
                enabled = readyAndIdle,
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
            ) {
                Text(
                    text = if (notes.isEmpty()) "Section Notes" else "Refresh Notes",
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            TextButton(
                onClick = onCopy,
                enabled = !summary.isBlank,
            ) {
                Text("Copy")
            }
        }

        HorizontalDivider()

        SelectionContainer(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
        ) {
            if (summary.isBlank) {
                Box(
                    modifier = Modifier.fillMaxSize(),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        text = if (!hasActive) {
                            "Import or open a paper from the Library tab first."
                        } else {
                            "Tap Quick Summary for a concise ~10–15 s overview (TL;DR, contributions, and key results), or Section Notes for collapsible per-section takeaways."
                        },
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(12.dp),
                    )
                }
            } else {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    contentPadding = PaddingValues(bottom = 12.dp),
                ) {
                    if (summary.executiveSummary.isNotBlank()) {
                        item(key = "exec_summary") {
                            ExecutiveSummaryCard(text = summary.executiveSummary)
                        }
                    }

                    if (notes.isNotEmpty()) {
                        item(key = "notes_header") {
                            val allExpanded = notes.indices.all { it in expandedKeys }
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(top = 4.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = "Section Notes (${notes.size})",
                                    style = MaterialTheme.typography.titleSmall,
                                    fontWeight = FontWeight.SemiBold,
                                )
                                TextButton(
                                    onClick = {
                                        expandedKeys = if (allExpanded) {
                                            emptySet()
                                        } else {
                                            notes.indices.toSet()
                                        }
                                    },
                                ) {
                                    Text(if (allExpanded) "Collapse all" else "Expand all")
                                }
                            }
                        }

                        items(notes.size, key = { idx -> "sec_note_$idx" }) { idx ->
                            val note = notes[idx]
                            val isExpanded = idx in expandedKeys || idx == state.activeSummarySectionIdx
                            SectionNoteCard(
                                note = note,
                                expanded = isExpanded,
                                onToggle = {
                                    expandedKeys = if (idx in expandedKeys) {
                                        expandedKeys - idx
                                    } else {
                                        expandedKeys + idx
                                    }
                                },
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ExecutiveSummaryCard(text: String) {
    val headingNames = setOf("tl;dr", "tldr", "key contributions", "main results", "limitations")
    val parts = androidx.compose.runtime.remember(text) {
        val list = mutableListOf<Pair<Boolean, String>>()
        val bodyBuf = StringBuilder()
        fun flushBody() {
            val chunk = bodyBuf.toString().trim()
            bodyBuf.setLength(0)
            if (chunk.isNotEmpty()) list += (false to chunk)
        }
        for (rawLine in text.lines()) {
            val trimmed = rawLine.trim()
            val cleanHeading = trimmed
                .removePrefix("###").removePrefix("##").removePrefix("#")
                .replace("**", "")
                .trimEnd(':')
                .trim()
            if (trimmed.isNotEmpty() && cleanHeading.lowercase() in headingNames) {
                flushBody()
                val title = if (cleanHeading.equals("tldr", ignoreCase = true)) "TL;DR" else cleanHeading
                list += (true to title)
            } else {
                bodyBuf.appendLine(rawLine)
            }
        }
        flushBody()
        list.toList()
    }
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant,
        ),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            for ((isHeading, content) in parts) {
                if (isHeading) {
                    Text(
                        text = content,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.padding(top = 2.dp),
                    )
                } else {
                    ScientificRichText(
                        text = content,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
        }
    }
}

@Composable
private fun SectionNoteCard(
    note: SectionNote,
    expanded: Boolean,
    onToggle: () -> Unit,
) {
    val pageLabel = if (note.pageStart == note.pageEnd) {
        "p. ${note.pageStart}"
    } else {
        "pp. ${note.pageStart}-${note.pageEnd}"
    }
    Card(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onToggle() },
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f),
        ),
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = note.title,
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = pageLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Text(
                    text = if (expanded) "▾" else "▸",
                    style = MaterialTheme.typography.titleMedium,
                    color = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.padding(start = 8.dp),
                )
            }
            if (expanded) {
                HorizontalDivider()
                if (note.bullets.isBlank()) {
                    Text(
                        text = "Summarizing...",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                } else {
                    ScientificRichText(
                        text = note.bullets,
                        style = MaterialTheme.typography.bodyMedium,
                    )
                }
            }
        }
    }
}

@Composable
private fun DocumentTab(
    state: ChatUiState,
    onExplainFigure: (FigurePreview) -> Unit,
    onCopyMarkdown: () -> Unit,
) {
    val scrollState = rememberScrollState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        if (state.activeFigures.isNotEmpty()) {
            Text(
                text = "Extracted Figures (${state.activeFigures.size})",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                items(state.activeFigures, key = { it.filePath }) { fig ->
                    Card(
                        modifier = Modifier.width(220.dp),
                        colors = CardDefaults.cardColors(
                            containerColor = MaterialTheme.colorScheme.surfaceVariant,
                        ),
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            FigureThumbnail(
                                filePath = fig.filePath,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(110.dp),
                            )
                            Text(
                                text = "Page ${fig.pageNumber} · ${fig.caption}",
                                style = MaterialTheme.typography.bodySmall,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis,
                            )
                            OutlinedButton(
                                onClick = { onExplainFigure(fig) },
                                enabled = state.phase == ModelPhase.READY && !state.busy,
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text("Explain with Gemma")
                            }
                        }
                    }
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Converted Markdown",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
            OutlinedButton(
                onClick = onCopyMarkdown,
                enabled = state.activeMarkdown.isNotBlank(),
            ) {
                Text("Copy Markdown")
            }
        }

        HorizontalDivider()

        SelectionContainer(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(scrollState),
        ) {
            Text(
                text = state.activeMarkdown.ifBlank {
                    "Import or open a paper from the Library tab to inspect its Markdown, tables, and page markers."
                },
                style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
            )
        }
    }
}

@Composable
private fun FigureThumbnail(
    filePath: String,
    modifier: Modifier = Modifier,
) {
    val imageBitmap by produceState<ImageBitmap?>(initialValue = null, key1 = filePath) {
        value = withContext(Dispatchers.IO) {
            val file = File(filePath)
            if (!file.isFile) return@withContext null
            BitmapFactory.decodeFile(file.absolutePath)?.asImageBitmap()
        }
    }
    Surface(
        modifier = modifier,
        shape = MaterialTheme.shapes.small,
        color = MaterialTheme.colorScheme.surface,
    ) {
        val bmp = imageBitmap
        if (bmp != null) {
            Image(
                bitmap = bmp,
                contentDescription = "Extracted figure",
                contentScale = ContentScale.Fit,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(4.dp),
            )
        } else {
            Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                Text("Loading figure...", style = MaterialTheme.typography.bodySmall)
            }
        }
    }
}

@Composable
private fun BadgeChip(text: String) {
    Surface(
        shape = MaterialTheme.shapes.small,
        color = MaterialTheme.colorScheme.secondaryContainer,
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSecondaryContainer,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}

private fun copyToClipboard(context: Context, label: String, text: String) {
    val clipboard = context.getSystemService(ClipboardManager::class.java) ?: return
    clipboard.setPrimaryClip(ClipData.newPlainText(label, text))
}

private fun modelStatus(state: ChatUiState): String = when (state.phase) {
    ModelPhase.MISSING -> "Gemma 4 E2B: missing"
    ModelPhase.DOWNLOADING -> buildString {
        append("Gemma 4 E2B: downloading ")
        append(formatBytes(state.downloadedBytes))
        state.totalBytes?.let { append(" of ").append(formatBytes(it)) }
    }
    ModelPhase.LOADING -> "Gemma 4 E2B: loading..."
    ModelPhase.READY -> "Gemma 4 E2B · ${state.backendLabel} ready"
    ModelPhase.ERROR -> "Gemma 4 E2B: error"
}

private fun formatBytes(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> String.format(Locale.US, "%.2f GB", bytes / 1_000_000_000.0)
    bytes >= 1_000_000L -> String.format(Locale.US, "%.1f MB", bytes / 1_000_000.0)
    bytes >= 1_000L -> String.format(Locale.US, "%.1f kB", bytes / 1_000.0)
    else -> "$bytes B"
}
