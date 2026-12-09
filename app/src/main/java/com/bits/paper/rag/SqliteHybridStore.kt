package com.bits.paper.rag

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Local SQLite persistence for the Structure-Aware Parent-Child Markdown tree and
 * Matryoshka 256-dim embeddings (schema identical to iOS SQLite/FTS5).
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
                updated_at INTEGER NOT NULL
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
        db.execSQL("DROP TABLE IF EXISTS child_chunks")
        db.execSQL("DROP TABLE IF EXISTS parent_sections")
        db.execSQL("DROP TABLE IF EXISTS documents")
        onCreate(db)
    }

    fun save(index: HybridDocumentIndex, outputDir: String) {
        val db = writableDatabase
        val tree = index.tree
        val embeddings = index.embeddings
        db.beginTransaction()
        try {
            db.delete("child_chunks", "doc_id = ?", arrayOf(tree.docId))
            db.delete("parent_sections", "doc_id = ?", arrayOf(tree.docId))
            db.delete("documents", "doc_id = ?", arrayOf(tree.docId))

            db.insert("documents", null, ContentValues().apply {
                put("doc_id", tree.docId)
                put("title", tree.title)
                put("page_count", tree.pageCount)
                put("output_dir", outputDir)
                put("updated_at", System.currentTimeMillis())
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
        private const val DB_VERSION = 1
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
