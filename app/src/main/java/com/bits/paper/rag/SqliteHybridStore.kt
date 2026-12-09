package com.bits.paper.rag

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class SavedPaperMeta(
    val docId: String,
    val title: String,
    val pageCount: Int,
    val sectionCount: Int,
    val chunkCount: Int,
    val tableCount: Int,
    val figureCount: Int,
    val hasDenseVectors: Boolean,
    val outputDir: String,
    val updatedAt: Long,
    val summary: String?,
)

/**
 * Local SQLite persistence for the Structure-Aware Parent-Child Markdown tree,
 * Matryoshka 256-dim embeddings, and cached paper summaries (standard SQLite tables,
 * portable across Android API 24-37+ and iOS).
 */
class SqliteHybridStore(context: Context, dbName: String = "paper_rag_index.db") :
    SQLiteOpenHelper(context.applicationContext, dbName, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE documents (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                output_dir TEXT NOT NULL,
                updated_at INTEGER NOT NULL,
                summary TEXT
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE parent_sections (
                doc_id TEXT NOT NULL,
                section_id TEXT NOT NULL,
                ord INTEGER NOT NULL,
                title TEXT NOT NULL,
                level INTEGER NOT NULL,
                heading_path TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                parent_section_id TEXT,
                body TEXT NOT NULL,
                PRIMARY KEY (doc_id, section_id)
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE child_chunks (
                doc_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                ord INTEGER NOT NULL,
                parent_section_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                heading_path TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                prev_chunk_id TEXT,
                next_chunk_id TEXT,
                raw_text TEXT NOT NULL,
                contextual_text TEXT NOT NULL,
                asset_path TEXT,
                embedding BLOB,
                PRIMARY KEY (doc_id, chunk_id)
            )
            """.trimIndent()
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            db.execSQL("ALTER TABLE documents ADD COLUMN summary TEXT")
        } else {
            db.execSQL("DROP TABLE IF EXISTS child_chunks")
            db.execSQL("DROP TABLE IF EXISTS parent_sections")
            db.execSQL("DROP TABLE IF EXISTS documents")
            onCreate(db)
        }
    }

    fun save(index: HybridDocumentIndex, outputDir: String, summary: String? = null) {
        val db = writableDatabase
        val tree = index.tree
        val embeddings = index.embeddings
        db.beginTransaction()
        try {
            val resolvedSummary = summary ?: db.rawQuery(
                "SELECT summary FROM documents WHERE doc_id = ?",
                arrayOf(tree.docId),
            ).use { c -> if (c.moveToFirst()) c.getString(0) else null }

            db.delete("child_chunks", "doc_id = ?", arrayOf(tree.docId))
            db.delete("parent_sections", "doc_id = ?", arrayOf(tree.docId))
            db.delete("documents", "doc_id = ?", arrayOf(tree.docId))

            db.insert("documents", null, ContentValues().apply {
                put("doc_id", tree.docId)
                put("title", tree.title)
                put("page_count", tree.pageCount)
                put("output_dir", outputDir)
                put("updated_at", System.currentTimeMillis())
                if (resolvedSummary != null) put("summary", resolvedSummary) else putNull("summary")
            })

            tree.sections.forEachIndexed { ord, sec ->
                db.insert("parent_sections", null, ContentValues().apply {
                    put("doc_id", tree.docId)
                    put("section_id", sec.id)
                    put("ord", ord)
                    put("title", sec.title)
                    put("level", sec.level)
                    put("heading_path", sec.headingPath.joinToString(PATH_SEP))
                    put("page_start", sec.pageStart)
                    put("page_end", sec.pageEnd)
                    put("parent_section_id", sec.parentSectionId)
                    put("body", sec.body)
                })
            }

            tree.chunks.forEachIndexed { ord, ch ->
                val vecBytes = embeddings?.getOrNull(ord)?.let(::floatArrayToBytes)
                db.insert("child_chunks", null, ContentValues().apply {
                    put("doc_id", tree.docId)
                    put("chunk_id", ch.id)
                    put("ord", ord)
                    put("parent_section_id", ch.parentSectionId)
                    put("kind", ch.kind.name)
                    put("heading_path", ch.headingPath.joinToString(PATH_SEP))
                    put("page_start", ch.pageStart)
                    put("page_end", ch.pageEnd)
                    put("prev_chunk_id", ch.prevChunkId)
                    put("next_chunk_id", ch.nextChunkId)
                    put("raw_text", ch.rawText)
                    put("contextual_text", ch.contextualText)
                    put("asset_path", ch.assetPath)
                    if (vecBytes != null) put("embedding", vecBytes)
                })
            }
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
    }

    fun listPapers(): List<SavedPaperMeta> {
        val db = readableDatabase
        val out = mutableListOf<SavedPaperMeta>()
        db.rawQuery(
            """
            SELECT d.doc_id,
                   d.title,
                   d.page_count,
                   d.output_dir,
                   d.updated_at,
                   d.summary,
                   (SELECT COUNT(*) FROM parent_sections s WHERE s.doc_id = d.doc_id),
                   (SELECT COUNT(*) FROM child_chunks c WHERE c.doc_id = d.doc_id),
                   (SELECT COUNT(*) FROM child_chunks c WHERE c.doc_id = d.doc_id AND c.kind = 'TABLE'),
                   (SELECT COUNT(*) FROM child_chunks c WHERE c.doc_id = d.doc_id AND c.kind = 'FIGURE'),
                   (SELECT COUNT(*) FROM child_chunks c WHERE c.doc_id = d.doc_id AND c.embedding IS NOT NULL)
            FROM documents d
            ORDER BY d.updated_at DESC
            """.trimIndent(),
            null,
        ).use { c ->
            while (c.moveToNext()) {
                val chunkCount = c.getInt(7)
                val embeddedCount = c.getInt(10)
                out += SavedPaperMeta(
                    docId = c.getString(0),
                    title = c.getString(1),
                    pageCount = c.getInt(2),
                    sectionCount = c.getInt(6),
                    chunkCount = chunkCount,
                    tableCount = c.getInt(8),
                    figureCount = c.getInt(9),
                    hasDenseVectors = chunkCount > 0 && embeddedCount == chunkCount,
                    outputDir = c.getString(3),
                    updatedAt = c.getLong(4),
                    summary = c.getString(5),
                )
            }
        }
        return out
    }

    fun loadPaper(docId: String): Pair<HybridDocumentIndex, SavedPaperMeta>? {
        val loaded = load(docId) ?: return null
        val meta = listPapers().firstOrNull { it.docId == docId } ?: return null
        return loaded.first to meta
    }

    fun updateSummary(docId: String, summary: String) {
        val db = writableDatabase
        val values = ContentValues().apply {
            put("summary", summary)
            put("updated_at", System.currentTimeMillis())
        }
        db.update("documents", values, "doc_id = ?", arrayOf(docId))
    }

    fun deletePaper(docId: String): String? {
        val db = writableDatabase
        var outputDir: String? = null
        db.beginTransaction()
        try {
            db.rawQuery("SELECT output_dir FROM documents WHERE doc_id = ?", arrayOf(docId)).use { c ->
                if (c.moveToFirst()) outputDir = c.getString(0)
            }
            db.delete("child_chunks", "doc_id = ?", arrayOf(docId))
            db.delete("parent_sections", "doc_id = ?", arrayOf(docId))
            db.delete("documents", "doc_id = ?", arrayOf(docId))
            db.setTransactionSuccessful()
        } finally {
            db.endTransaction()
        }
        return outputDir
    }

    fun load(docId: String): Pair<HybridDocumentIndex, String>? {
        val db = readableDatabase
        var title = ""
        var pageCount = 0
        var outputDir = ""
        db.rawQuery(
            "SELECT title, page_count, output_dir FROM documents WHERE doc_id = ?",
            arrayOf(docId),
        ).use { c ->
            if (!c.moveToFirst()) return null
            title = c.getString(0)
            pageCount = c.getInt(1)
            outputDir = c.getString(2)
        }

        val chunks = mutableListOf<DocumentChunk>()
        val vectors = mutableListOf<FloatArray>()
        var allHaveVectors = true
        db.rawQuery(
            """
            SELECT chunk_id, parent_section_id, kind, heading_path, page_start, page_end,
                   prev_chunk_id, next_chunk_id, raw_text, contextual_text, asset_path, embedding
            FROM child_chunks WHERE doc_id = ? ORDER BY ord ASC
            """.trimIndent(),
            arrayOf(docId),
        ).use { c ->
            while (c.moveToNext()) {
                val blob = c.getBlob(11)
                if (blob != null) vectors += bytesToFloatArray(blob) else allHaveVectors = false
                chunks += DocumentChunk(
                    id = c.getString(0),
                    parentSectionId = c.getString(1),
                    kind = ChunkKind.valueOf(c.getString(2)),
                    headingPath = c.getString(3).split(PATH_SEP),
                    pageStart = c.getInt(4),
                    pageEnd = c.getInt(5),
                    prevChunkId = c.getString(6),
                    nextChunkId = c.getString(7),
                    rawText = c.getString(8),
                    contextualText = c.getString(9),
                    assetPath = c.getString(10),
                )
            }
        }

        val chunksByParent = chunks.groupBy { it.parentSectionId }
        val sections = mutableListOf<DocumentSection>()
        db.rawQuery(
            """
            SELECT section_id, title, level, heading_path, page_start, page_end, parent_section_id, body
            FROM parent_sections WHERE doc_id = ? ORDER BY ord ASC
            """.trimIndent(),
            arrayOf(docId),
        ).use { c ->
            while (c.moveToNext()) {
                val secId = c.getString(0)
                val secChunks = chunksByParent[secId].orEmpty()
                sections += DocumentSection(
                    id = secId,
                    title = c.getString(1),
                    level = c.getInt(2),
                    headingPath = c.getString(3).split(PATH_SEP),
                    pageStart = c.getInt(4),
                    pageEnd = c.getInt(5),
                    parentSectionId = c.getString(6),
                    body = c.getString(7),
                    childChunkIds = secChunks.map { it.id },
                    tableChunkIds = secChunks.filter { it.kind == ChunkKind.TABLE }.map { it.id },
                    figureChunkIds = secChunks.filter { it.kind == ChunkKind.FIGURE }.map { it.id },
                )
            }
        }

        val tree = DocumentTree(docId, title, pageCount, sections, chunks)
        val index = HybridDocumentIndex(tree, if (allHaveVectors && vectors.size == chunks.size) vectors else null)
        return index to outputDir
    }

    companion object {
        private const val DB_VERSION = 2
        private const val PATH_SEP = "\u001F"

        fun floatArrayToBytes(values: FloatArray): ByteArray {
            val buf = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            for (v in values) buf.putFloat(v)
            return buf.array()
        }

        fun bytesToFloatArray(bytes: ByteArray): FloatArray {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val out = FloatArray(bytes.size / 4)
            for (i in out.indices) out[i] = buf.float
            return out
        }
    }
}
