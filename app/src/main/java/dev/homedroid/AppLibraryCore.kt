package dev.homedroid

import java.io.File

object AppLibraryCore {
    fun defaultDirectory(
        hasServices: Boolean,
        sharedLibrary: Boolean,
        storagePath: String,
        alpineRoot: File,
        appDataDir: File,
    ): File = if (!hasServices || sharedLibrary) {
        File(alpineRoot, storagePath.trimStart('/'))
    } else {
        File(appDataDir, "storage")
    }

    fun matches(name: String, id: String, query: String, installed: Boolean, filter: Int): Boolean {
        val inGroup = when (filter) {
            1 -> installed
            2 -> !installed
            else -> true
        }
        return inGroup && (name.contains(query, ignoreCase = true) || id.contains(query, ignoreCase = true))
    }
}
