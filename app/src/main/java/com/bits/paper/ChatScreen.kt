package com.bits.paper

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import java.util.Locale

@Composable
fun ChatScreen(viewModel: ChatViewModel = viewModel()) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    var input by rememberSaveable { mutableStateOf("") }
    val scrollState = rememberScrollState()
    val clipboard = LocalClipboardManager.current
    val openPdf = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.summarizePdf(uri)
    }
    val openFigurePdf = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.describeFigure(uri)
    }
    val openIndexPdf = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.indexPdf(uri)
    }
    val openConvertMdPdf = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.convertPdfToMarkdown(uri)
    }

    LaunchedEffect(state.reply) {
        scrollState.scrollTo(scrollState.maxValue)
    }

    Scaffold { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                text = modelStatus(state),
                style = MaterialTheme.typography.titleMedium,
            )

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
                Text(
                    text = buildString {
                        append(String.format(Locale.US, "%,d bytes downloaded", state.downloadedBytes))
                        if (total != null) {
                            append(String.format(Locale.US, " of %,d", total))
                        }
                    },
                    style = MaterialTheme.typography.bodySmall,
                )
            }

            state.status?.let { status ->
                Text(
                    text = status,
                    style = MaterialTheme.typography.bodyMedium,
                )
            }

            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .verticalScroll(scrollState),
            ) {
                Text(
                    text = state.reply,
                    style = MaterialTheme.typography.bodyLarge,
                )
            }

            state.error?.let { message ->
                Text(
                    text = message,
                    color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodyMedium,
                )
            }

            OutlinedTextField(
                value = input,
                onValueChange = { input = it },
                modifier = Modifier.fillMaxWidth(),
                placeholder = { Text(state.inputHint) },
                minLines = 3,
                maxLines = 6,
            )

            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (state.phase == ModelPhase.ERROR) {
                    OutlinedButton(onClick = viewModel::start) {
                        Text("Retry")
                    }
                }
                OutlinedButton(
                    onClick = { clipboard.setText(AnnotatedString(state.reply)) },
                    enabled = state.reply.isNotBlank(),
                ) {
                    Text("Copy")
                }
                OutlinedButton(
                    onClick = { openPdf.launch(arrayOf("application/pdf")) },
                    enabled = state.phase == ModelPhase.READY && !state.busy,
                ) {
                    Text("Open PDF")
                }
            }
            OutlinedButton(
                onClick = { openConvertMdPdf.launch(arrayOf("application/pdf")) },
                enabled = !state.busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Convert PDF to Markdown")
            }
            OutlinedButton(
                onClick = { openFigurePdf.launch(arrayOf("application/pdf")) },
                enabled = state.phase == ModelPhase.READY && !state.busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Describe figure")
            }
            OutlinedButton(
                onClick = { openIndexPdf.launch(arrayOf("application/pdf")) },
                enabled = state.phase == ModelPhase.READY && !state.busy,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Index PDF")
            }
            Button(
                onClick = {
                    viewModel.send(input)
                    input = ""
                },
                enabled = state.phase == ModelPhase.READY && !state.busy && input.isNotBlank(),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(if (state.busy) "Streaming..." else "Send")
            }
        }
    }
}

private fun modelStatus(state: ChatUiState): String = when (state.phase) {
    ModelPhase.MISSING -> "Model: missing"
    ModelPhase.DOWNLOADING -> buildString {
        append("Model: downloading ")
        append(formatBytes(state.downloadedBytes))
        state.totalBytes?.let { append(" of ").append(formatBytes(it)) }
    }
    ModelPhase.LOADING -> "Model: loading"
    ModelPhase.READY -> "Model: ready"
    ModelPhase.ERROR -> "Model: error"
}

private fun formatBytes(bytes: Long): String = when {
    bytes >= 1_000_000_000L -> String.format(Locale.US, "%.2f GB", bytes / 1_000_000_000.0)
    bytes >= 1_000_000L -> String.format(Locale.US, "%.1f MB", bytes / 1_000_000.0)
    bytes >= 1_000L -> String.format(Locale.US, "%.1f kB", bytes / 1_000.0)
    else -> "$bytes B"
}
