package dev.homedroid

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LlamaSettingsCoreTest {
    @Test fun contextCanUseModelDefaultOrAConfiguredWindow() {
        assertTrue(LlamaSettingsCore.validContextSize(0))
        assertTrue(LlamaSettingsCore.validContextSize(512))
        assertTrue(LlamaSettingsCore.validContextSize(32768))
        assertTrue(LlamaSettingsCore.validContextSize(LlamaSettingsCore.MAX_CONTEXT_TOKENS))
        assertFalse(LlamaSettingsCore.validContextSize(511))
        assertFalse(LlamaSettingsCore.validContextSize(Int.MIN_VALUE))
    }

    @Test fun extendedContextMirrorsAValueOlderApksCanRead() {
        assertEquals(4096, LlamaSettingsCore.legacyContextSize(0))
        assertEquals(32768, LlamaSettingsCore.legacyContextSize(32768))
        assertEquals(32768, LlamaSettingsCore.legacyContextSize(65536))
        assertEquals(32768, LlamaSettingsCore.legacyContextSize(Int.MAX_VALUE))
    }

    @Test fun extendedContextSurvivesAnUnchangedLegacyMirror() {
        assertEquals(65536, LlamaSettingsCore.storedContextSize(65536, 32768, 32768))
        assertEquals(0, LlamaSettingsCore.storedContextSize(0, 4096, 4096))
    }

    @Test fun legacyEditsDuringRollbackAreAdoptedOnTheNextRead() {
        assertEquals(16384, LlamaSettingsCore.storedContextSize(65536, 16384, 32768))
        assertEquals(4096, LlamaSettingsCore.storedContextSize(0, 4096, 4096))
        assertEquals(8192, LlamaSettingsCore.storedContextSize(null, 8192, null))
    }

    @Test fun quantizedCacheEnablesFlashAttentionForBothCacheTensors() {
        assertEquals(
            listOf("-c", "131072", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"),
            LlamaSettingsCore.runtimeArgs(131072, "q8_0"),
        )
        assertEquals(
            listOf("-c", "65536", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "--flash-attn", "on"),
            LlamaSettingsCore.runtimeArgs(65536, "q4_0"),
        )
    }

    @Test fun runtimeArgsPreserveTheFullSupportedIntegerContextRange() {
        assertEquals(
            listOf("-c", Int.MAX_VALUE.toString(), "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"),
            LlamaSettingsCore.runtimeArgs(Int.MAX_VALUE, "q8_0"),
        )
    }

    @Test fun floatingPointCacheDoesNotForceFlashAttention() {
        assertEquals(
            listOf("-c", "0", "--cache-type-k", "f16", "--cache-type-v", "f16"),
            LlamaSettingsCore.runtimeArgs(0, "f16"),
        )
    }

    @Test fun modelDefaultContextDoesNotBecomeABriefingBudget() {
        assertEquals(null, LlamaSettingsCore.contextBudgetTokens(0))
        assertEquals(4096, LlamaSettingsCore.contextBudgetTokens(4096))
        assertEquals(131072, LlamaSettingsCore.contextBudgetTokens(131072))
    }

    @Test fun onlyTestedCacheTypesAreAccepted() {
        assertTrue(LlamaSettingsCore.validCacheType("f16"))
        assertTrue(LlamaSettingsCore.validCacheType("q8_0"))
        assertTrue(LlamaSettingsCore.validCacheType("q4_0"))
        assertFalse(LlamaSettingsCore.validCacheType("q8_1"))
        assertFalse(LlamaSettingsCore.validCacheType("unknown"))
    }

    @Test fun settingsParseOnlyExactInRangeIntegers() {
        assertEquals(0, LlamaSettingsCore.intValue(0))
        assertEquals(4096, LlamaSettingsCore.intValue(4096L))
        assertEquals(2147483647, LlamaSettingsCore.intValue(2147483647.0))
        assertEquals(null, LlamaSettingsCore.intValue("4096"))
        assertEquals(null, LlamaSettingsCore.intValue(4096.5))
        assertEquals(null, LlamaSettingsCore.intValue(2147483648L))
        assertEquals(null, LlamaSettingsCore.intValue(Double.NaN))
    }

    @Test fun modelSelectionMustBeABasenameForAGgufFile() {
        assertTrue(LlamaSettingsCore.validModelFileName("Qwen3-1.7B-Q4_K_M.gguf"))
        assertTrue(LlamaSettingsCore.validModelFileName("model.part-2.gguf"))
        assertFalse(LlamaSettingsCore.validModelFileName("../outside.gguf"))
        assertFalse(LlamaSettingsCore.validModelFileName("folder/model.gguf"))
        assertFalse(LlamaSettingsCore.validModelFileName("model.bin"))
    }

    @Test fun switchingStorageClearsOnlyThePreviouslySelectedModelWhenItIsAbsent() {
        assertEquals(
            null,
            LlamaSettingsCore.modelAfterDirectoryChange("model.gguf", "model.gguf", true, false),
        )
        assertEquals(
            "model.gguf",
            LlamaSettingsCore.modelAfterDirectoryChange("model.gguf", "model.gguf", true, true),
        )
        assertEquals(
            "new-model.gguf",
            LlamaSettingsCore.modelAfterDirectoryChange("model.gguf", "new-model.gguf", true, false),
        )
        assertEquals(
            "model.gguf",
            LlamaSettingsCore.modelAfterDirectoryChange("model.gguf", "model.gguf", false, false),
        )
    }
}


    @Test fun modelDownloadRemainsActiveWhileItsChecksumIsBeingChecked() {
        assertTrue(LlamaSettingsCore.modelDownloadActive("running"))
        assertTrue(LlamaSettingsCore.modelDownloadActive("checking"))
        assertFalse(LlamaSettingsCore.modelDownloadActive("done"))
        assertFalse(LlamaSettingsCore.modelDownloadActive("failed"))
        assertFalse(LlamaSettingsCore.modelDownloadActive(null))
    }
