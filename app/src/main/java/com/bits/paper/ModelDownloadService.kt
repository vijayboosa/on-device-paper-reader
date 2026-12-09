package com.bits.paper

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import java.io.File
import java.util.Locale
import kotlin.coroutines.cancellation.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch

class ModelDownloadService : Service() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var job: Job? = null

    @Volatile
    private var finished = false

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val current = ModelDownloadStore.state.value
        try {
            startForegroundWithType(buildNotification(current.downloadedBytes, current.totalBytes))
        } catch (e: Exception) {
            finished = true
            ModelDownloadStore.fail(
                "Foreground service start failed: ${e.javaClass.simpleName}: ${e.message}"
            )
            stopSelf(startId)
            return START_NOT_STICKY
        }

        if (job?.isActive == true) {
            return START_NOT_STICKY
        }

        finished = false
        job = scope.launch { runDownload() }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onTimeout(startId: Int, fgsType: Int) {
        finished = true
        ModelDownloadStore.fail("Foreground service time limit reached before the file was complete")
        scope.cancel()
        stopSelf()
    }

    override fun onDestroy() {
        if (!finished && job?.isActive == true) {
            ModelDownloadStore.fail("Download service stopped before the file was complete")
        }
        scope.cancel()
        super.onDestroy()
    }

    private suspend fun runDownload() {
        val directory = getExternalFilesDir(null)
        if (directory == null) {
            finish()
            ModelDownloadStore.fail("External app storage is not available")
            return
        }

        val destination = File(directory, ModelDownloader.MODEL_FILE_NAME)
        val partial = File(directory, ModelDownloader.PART_FILE_NAME)

        if (destination.exists() && destination.length() > ModelDownloader.MIN_MODEL_BYTES) {
            finish()
            ModelDownloadStore.complete(destination.length(), destination.length())
            return
        }

        ModelDownloadStore.report(
            downloadedBytes = if (partial.exists()) partial.length() else 0L,
            totalBytes = null,
        )

        try {
            val result = ModelDownloader.download(
                url = ModelDownloader.MODEL_URL,
                partial = partial,
                destination = destination,
                minimumBytes = ModelDownloader.MIN_MODEL_BYTES,
            ) { downloaded, total ->
                ModelDownloadStore.report(downloaded, total)
                postProgress(downloaded, total)
            }
            finished = true
            ModelDownloadStore.complete(result.downloadedBytes, result.totalBytes)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            finished = true
            ModelDownloadStore.fail(e.message ?: e.javaClass.simpleName)
        } finally {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
    }

    private fun finish() {
        finished = true
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startForegroundWithType(notification: Notification) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
        val manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(
            NotificationChannel(
                CHANNEL_ID,
                getString(R.string.download_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            )
        )
    }

    private fun postProgress(downloadedBytes: Long, totalBytes: Long?) {
        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(NOTIFICATION_ID, buildNotification(downloadedBytes, totalBytes))
    }

    @Suppress("DEPRECATION")
    private fun buildNotification(downloadedBytes: Long, totalBytes: Long?): Notification {
        val text = if (totalBytes != null) {
            String.format(Locale.US, "%,d of %,d bytes", downloadedBytes, totalBytes)
        } else {
            String.format(Locale.US, "%,d bytes", downloadedBytes)
        }
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            Notification.Builder(this)
        }
        return builder
            .setSmallIcon(R.drawable.ic_stat_download)
            .setContentTitle(getString(R.string.download_notification_title))
            .setContentText(text)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .build()
    }

    private companion object {
        const val CHANNEL_ID = "model_download"
        const val NOTIFICATION_ID = 1
    }
}
