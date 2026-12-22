package dev.homedroid

object LlamaSettingsCore {
    const val MAX_CONTEXT_TOKENS = Int.MAX_VALUE
    const val LEGACY_MAX_CONTEXT_TOKENS = 32768
    const val LEGACY_DEFAULT_CONTEXT_TOKENS = 4096
    private val cacheTypes = setOf("f16", "q8_0", "q4_0")

    fun validContextSize(value: Int): Boolean =
        value == 0 || value in 512..MAX_CONTEXT_TOKENS

    fun validCacheType(value: String): Boolean = value in cacheTypes

    /** A configured size of zero delegates context selection to the model; it is not a known budget. */
    fun contextBudgetTokens(contextSize: Int): Int? = contextSize.takeIf { it > 0 }

    /** Value mirrored to the old preference key so older APKs can still read a valid setting. */
    fun legacyContextSize(contextSize: Int): Int = when {
        contextSize <= 0 -> LEGACY_DEFAULT_CONTEXT_TOKENS
        else -> contextSize.coerceAtMost(LEGACY_MAX_CONTEXT_TOKENS)
    }

    /**
     * If an older APK changed the legacy key while this APK was rolled back, adopt that value.
     * Otherwise retain the extended value stored by this version.
     */
    fun storedContextSize(extended: Int?, legacy: Int, legacySnapshot: Int?): Int = when {
        extended == null -> legacy
        legacySnapshot != null && legacy != legacySnapshot -> legacy
        else -> extended
    }

    fun runtimeArgs(contextSize: Int, cacheType: String): List<String> {
        require(validContextSize(contextSize))
        require(validCacheType(cacheType))
        val args = listOf(
            "-c", contextSize.toString(),
            "--cache-type-k", cacheType,
            "--cache-type-v", cacheType,
        )
        return if (cacheType == "f16") args else args + listOf("--flash-attn", "on")
    }
}
