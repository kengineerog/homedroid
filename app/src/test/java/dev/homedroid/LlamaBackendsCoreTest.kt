package dev.homedroid

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files

class LlamaBackendsCoreTest {
    @get:Rule val tmp = TemporaryFolder()

    private fun runtime(): File = tmp.newFolder("runtime").also {
        for (n in listOf(
            "llama-server", "llama-bench", "libggml-base.so", "libggml.so", "libllama.so", "libc++_shared.so",
            "libggml-vulkan.so", "libggml-opencl.so", "libggml-cpu-a.so", "libggml-cpu-b.so",
        )) File(it, n).writeText(n)
    }

    @Test fun cpuRuntimeContainsCommonAndCpuLibrariesButNoGpuBackend() {
        val rt = runtime()
        val cpu = File(rt, LlamaBackendsCore.CPU_DIR)
        cpu.mkdirs()
        File(cpu, "libggml-vulkan.so").writeText("old")
        File(cpu, "libggml-cpu-gone.so").writeText("old")

        LlamaBackendsCore.syncCpuDir(rt, cpu)

        assertEquals(
            listOf(
                "libc++_shared.so", "libggml-base.so", "libggml-cpu-a.so", "libggml-cpu-b.so",
                "libggml.so", "libllama.so", "llama-bench", "llama-server",
            ),
            cpu.list()!!.sorted(),
        )
        assertTrue(File(cpu, "libggml-cpu-a.so").isFile)
        assertEquals("libggml-cpu-a.so", File(cpu, "libggml-cpu-a.so").readText())
        assertFalse(File(cpu, "libggml-vulkan.so").exists())
        assertFalse(File(cpu, "libggml-opencl.so").exists())
    }

    @Test fun gpuRuntimeFoldersLoadOnlyTheirOwnBackend() {
        val rt = runtime()
        val vulkan = File(rt, LlamaBackendsCore.VULKAN_DIR)
        val opencl = File(rt, LlamaBackendsCore.OPENCL_DIR)

        LlamaBackendsCore.syncBackendDir(rt, vulkan, "vulkan")
        LlamaBackendsCore.syncBackendDir(rt, opencl, "opencl")

        assertTrue(File(vulkan, "libggml-vulkan.so").exists())
        assertFalse(File(vulkan, "libggml-opencl.so").exists())
        assertTrue(File(opencl, "libggml-opencl.so").exists())
        assertFalse(File(opencl, "libggml-vulkan.so").exists())
        for (dir in listOf(vulkan, opencl)) {
            assertTrue(File(dir, "llama-server").exists())
            assertTrue(File(dir, "libggml-cpu-a.so").exists())
            assertTrue(File(dir, "libggml-base.so").exists())
            assertTrue(File(dir, "libggml.so").exists())
            assertTrue(File(dir, "libllama.so").exists())
        }
    }

    @Test fun syncReplacesStaleCopiesAndWrongLinks() {
        val rt = runtime()
        val cpu = File(rt, LlamaBackendsCore.CPU_DIR)
        cpu.mkdirs()
        File(cpu, "libggml-cpu-a.so").writeText("from an older runtime, longer")
        val wrongLink = File(cpu, "libggml-cpu-b.so")
        val linkSupported = runCatching {
            Files.createSymbolicLink(wrongLink.toPath(), File(tmp.root, "elsewhere").toPath())
            true
        }.getOrDefault(false)
        if (!linkSupported) wrongLink.writeText("stale copy that is not the current runtime file")

        LlamaBackendsCore.syncCpuDir(rt, cpu)

        assertEquals("libggml-cpu-a.so", File(cpu, "libggml-cpu-a.so").readText())
        assertTrue(wrongLink.isFile)
        if (linkSupported) {
            assertTrue(Files.isSymbolicLink(wrongLink.toPath()))
            assertEquals(File(rt, "libggml-cpu-b.so").toPath(), Files.readSymbolicLink(wrongLink.toPath()))
        } else {
            assertEquals("libggml-cpu-b.so", wrongLink.readText())
        }
        LlamaBackendsCore.syncCpuDir(rt, cpu)
        assertEquals(8, cpu.list()!!.size)
    }

    @Test fun backendFilesStaySeparate() {
        val files = listOf(
            "llama-server", "llama-bench", "libllama.so", "libggml-base.so", "libggml.so",
            "libc++_shared.so", "libggml-vulkan.so", "libggml-opencl.so",
            "libggml-cpu-android_armv8.6_1.so", "libggml-cpu-android_armv8.0_1.so", ".sha256",
        )
        assertEquals(
            listOf("libggml-vulkan.so"),
            LlamaBackendsCore.gpuBackendFiles(files, "vulkan"),
        )
        assertEquals(
            listOf("libggml-opencl.so"),
            LlamaBackendsCore.gpuBackendFiles(files, "opencl"),
        )
        assertEquals(
            listOf(
                "libc++_shared.so", "libggml-base.so", "libggml-cpu-android_armv8.0_1.so",
                "libggml-cpu-android_armv8.6_1.so", "libggml.so", "libllama.so",
                "llama-bench", "llama-server",
            ),
            LlamaBackendsCore.cpuRuntimeFiles(files),
        )
    }

    @Test fun gpuDeviceIdsSelectTheMatchingBackend() {
        assertEquals("vulkan", LlamaBackendsCore.backendForDevice("Vulkan0"))
        assertEquals("opencl", LlamaBackendsCore.backendForDevice("GPUOpenCL"))
        assertEquals("opencl", LlamaBackendsCore.backendForDevice("OpenCL0"))
        assertEquals(null, LlamaBackendsCore.backendForDevice("CUDA0"))
    }

    @Test fun gpuLayerCountIsChosenToFitAvailableDeviceMemory() {
        assertEquals(
            listOf("--device", "Vulkan0", "--gpu-layers", "auto", "--fit", "on"),
            LlamaBackendsCore.gpuDeviceArgs("Vulkan0"),
        )
        assertEquals(
            listOf("--device", "GPUOpenCL", "--gpu-layers", "auto", "--fit", "on"),
            LlamaBackendsCore.gpuDeviceArgs("GPUOpenCL"),
        )
    }

    @Test fun llamaBenchUsesIntegerGpuLayerAndSupportedFitFlags() {
        assertEquals(
            listOf("-ngl", "999", "-dev", "Vulkan0", "-fitt", "512", "-fitc", "512"),
            LlamaBackendsCore.gpuBenchmarkArgs("Vulkan0"),
        )
        assertEquals(
            listOf("-ngl", "999", "-dev", "GPUOpenCL", "-fitt", "512", "-fitc", "512"),
            LlamaBackendsCore.gpuBenchmarkArgs("GPUOpenCL"),
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownGpuBackendCannotBeSelected() {
        LlamaBackendsCore.gpuDeviceArgs("CUDA0")
    }

    @Test(expected = IllegalArgumentException::class)
    fun unknownGpuBackendCannotBeBenchmarked() {
        LlamaBackendsCore.gpuBenchmarkArgs("CUDA0")
    }

    @Test fun oldVulkanDriversAreRecognised() {
        assertTrue(LlamaBackendsCore.gpuUnsupported(134, ""))
        assertTrue(LlamaBackendsCore.gpuUnsupported(1, "ggml_vulkan: Error: Vulkan 1.2 required."))
        assertFalse(LlamaBackendsCore.gpuUnsupported(1, "out of memory"))
        assertFalse(LlamaBackendsCore.gpuUnsupported(0, ""))
    }

    @Test fun installableRuntimeRequiresBothGpuBackendsAndCpuPrograms() {
        val valid = listOf(
            "llama-server", "llama-bench", "libc++_shared.so", "libggml-base.so", "libggml.so", "libllama.so",
            "libggml-cpu-android_armv8.6_1.so", "libggml-vulkan.so", "libggml-opencl.so",
        )
        assertEquals(null, LlamaBackendsCore.runtimeBundleProblem(valid))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "llama-bench")!!.contains("llama-bench"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libggml-cpu-android_armv8.6_1.so")!!.contains("CPU backend"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libggml-vulkan.so")!!.contains("Vulkan backend"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libggml-opencl.so")!!.contains("OpenCL backend"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libc++_shared.so")!!.contains("libc++_shared.so"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libggml-base.so")!!.contains("libggml-base.so"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libggml.so")!!.contains("libggml.so"))
        assertTrue(LlamaBackendsCore.runtimeBundleProblem(valid - "libllama.so")!!.contains("libllama.so"))

        val sizes = valid.associateWith { 1024L }
        assertEquals(null, LlamaBackendsCore.runtimeFileProblem(sizes))
        assertTrue(LlamaBackendsCore.runtimeFileProblem(sizes + ("libllama.so" to 0L))!!.contains("libllama.so"))
    }
}
