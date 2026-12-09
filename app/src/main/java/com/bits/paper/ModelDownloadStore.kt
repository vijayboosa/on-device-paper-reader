package com.bits.paper

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class DownloadPhase {
    IDLE,
    STARTING,
    RUNNING,
    COMPLETED,
    FAILED,
}

data class DownloadProgress(
    val phase: DownloadPhase = DownloadPhase.IDLE,
    val downloadedBytes: Long = 0L,
    val totalBytes: Long? = null,
    val error: String? = null,
)

object ModelDownloadStore {

    private val _state = MutableStateFlow(DownloadProgress())
    val state: StateFlow<DownloadProgress> = _state.asStateFlow()

    @Synchronized
    fun requestStarted() {
        if (_state.value.phase != DownloadPhase.RUNNING) {
            _state.value = DownloadProgress(phase = DownloadPhase.STARTING)
        }
    }

    @Synchronized
    fun report(downloadedBytes: Long, totalBytes: Long?) {
        _state.value = _state.value.copy(
            phase = DownloadPhase.RUNNING,
            downloadedBytes = downloadedBytes,
            totalBytes = totalBytes,
            error = null,
        )
    }

    @Synchronized
    fun complete(downloadedBytes: Long, totalBytes: Long?) {
        _state.value = _state.value.copy(
            phase = DownloadPhase.COMPLETED,
            downloadedBytes = downloadedBytes,
            totalBytes = totalBytes,
            error = null,
        )
    }

    @Synchronized
    fun fail(message: String) {
        _state.value = _state.value.copy(
            phase = DownloadPhase.FAILED,
            error = message,
        )
    }
}
