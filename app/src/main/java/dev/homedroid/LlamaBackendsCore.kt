package dev.homedroid

import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption

object LlamaBackendsCore {
    const val CPU_DIR = ".cpu-backends"
    const val VULKAN_DIR = ".vulkan-backends"
    const val OPENCL_DIR = ".opencl-backends"

    private val CPU_BACKEND = Regex("^libggml-cpu.*\\.so$")
    private val VULKAN_BACKEND = Regex("^libggml-vulkan.*\\.so$")
    private val OPENCL_BACKEND = Regex("^libggml-opencl.*\\.so$")
    private val GPU_BACKENDS = listOf(VULKAN_BACKEND, OPENCL_BACKEND)
    private val COMMON_RUNTIME_FILE = Regex("^(llama-server|llama-bench|lib.*\\.so)$")

    fun cpuBackendFiles(names: List<String>): List<String> =
        names.filter { CPU_BACKEND.matches(it) }.sorted()

    fun gpuBackendFiles(names: List<String>, backend: String): List<String> {
        val pattern = backendPattern(backend)
        return names.filter { pattern.matches(it) }.sorted()
    }

    fun cpuRuntimeFiles(names: List<String>): List<String> = commonRuntimeFiles(names)

    /** Required files for an installable bundle. */
    fun runtimeBundleProblem(names: List<String>): String? {
        val present = names.toSet()
        val missing = buildList {
            if ("llama-server" !in present) add("llama-server")
            if ("llama-bench" !in present) add("llama-bench")
            if ("libc++_shared.so" !in present) add("libc++_shared.so")
            if ("libggml-base.so" !in present) add("libggml-base.so")
            if ("libggml.so" !in present) add("libggml.so")
            if ("libllama.so" !in present) add("libllama.so")
            if (cpuBackendFiles(names).isEmpty()) add("CPU backend")
            if (gpuBackendFiles(names, "vulkan").isEmpty()) add("Vulkan backend")
            if (gpuBackendFiles(names, "opencl").isEmpty()) add("OpenCL backend")
        }
        return missing.takeIf { it.isNotEmpty() }?.joinToString(
            prefix = "Runtime archive is incomplete; missing ",
            separator = ", ",
        )
    }

    /** File sizes catch truncated or zero-byte entries that a name-only archive check misses. */
    fun runtimeFileProblem(fileSizes: Map<String, Long>): String? {
        runtimeBundleProblem(fileSizes.keys.toList())?.let { return it }
        val names = fileSizes.keys.toList()
        val required = listOf(
            "llama-server", "llama-bench", "libc++_shared.so",
            "libggml-base.so", "libggml.so", "libllama.so",
        ) + cpuBackendFiles(names) + gpuBackendFiles(names, "vulkan") + gpuBackendFiles(names, "opencl")
        val empty = required.distinct().filter { (fileSizes[it] ?: 0L) <= 0L }
        return empty.takeIf { it.isNotEmpty() }?.joinToString(
            prefix = "Runtime archive contains empty files: ",
            separator = ", ",
        )
    }

    fun gpuRuntimeFiles(names: List<String>, backend: String): List<String> {
        val selected = backendPattern(backend)
        return (commonRuntimeFiles(names) + names.filter { selected.matches(it) }).distinct().sorted()
    }

    fun backendForDevice(device: String): String? = when {
        device.startsWith("Vulkan", ignoreCase = true) -> "vulkan"
        device.startsWith("GPUOpenCL", ignoreCase = true) ||
            device.startsWith("OpenCL", ignoreCase = true) -> "opencl"
        else -> null
    }

    /** Ask llama-server to select as many GPU layers as fit, keeping the rest on the CPU. */
    fun gpuDeviceArgs(device: String): List<String> {
        require(backendForDevice(device) != null) { "Unknown llama.cpp GPU device: $device" }
        return listOf("--device", device, "--gpu-layers", "auto", "--fit", "on")
    }

    /** llama-bench b13608 uses integer layer counts and --fit-target/--fit-ctx, not server flags. */
    fun gpuBenchmarkArgs(device: String): List<String> {
        require(backendForDevice(device) != null) { "Unknown llama.cpp GPU device: $device" }
        return listOf("-ngl", "999", "-dev", device, "-fitt", "512", "-fitc", "512")
    }

    fun gpuUnsupported(exitCode: Int, output: String): Boolean =
        exitCode == 134 || output.contains("Vulkan 1.2 required", ignoreCase = true)

    fun syncCpuDir(runtimeDir: File, cpuDir: File) {
        syncDir(runtimeDir, cpuDir, cpuRuntimeFiles(runtimeDir.list().orEmpty().toList()))
    }

    fun syncBackendDir(runtimeDir: File, backendDir: File, backend: String) {
        syncDir(runtimeDir, backendDir, gpuRuntimeFiles(runtimeDir.list().orEmpty().toList(), backend))
    }

    private fun commonRuntimeFiles(names: List<String>): List<String> = names
        .filter { name -> COMMON_RUNTIME_FILE.matches(name) && GPU_BACKENDS.none { it.matches(name) } }
        .sorted()

    private fun backendPattern(backend: String): Regex = when (backend) {
        "vulkan" -> VULKAN_BACKEND
        "opencl" -> OPENCL_BACKEND
        else -> throw IllegalArgumentException("Unknown llama.cpp backend: $backend")
    }

    private fun syncDir(runtimeDir: File, targetDir: File, wanted: List<String>) {
        targetDir.mkdirs()
        targetDir.listFiles()?.filter { it.name !in wanted }?.forEach { it.deleteRecursively() }
        for (name in wanted) {
            val src = File(runtimeDir, name)
            if (!src.isFile) continue
            val link = File(targetDir, name)
            if (isCurrent(src, link)) continue
            Files.deleteIfExists(link.toPath())
            try {
                Files.createSymbolicLink(link.toPath(), src.absoluteFile.toPath())
            } catch (_: Exception) {
                Files.copy(src.toPath(), link.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.COPY_ATTRIBUTES)
            }
        }
    }

    private fun isCurrent(src: File, link: File): Boolean {
        val p = link.toPath()
        if (Files.isSymbolicLink(p)) return try {
            Files.readSymbolicLink(p) == src.absoluteFile.toPath() && src.exists()
        } catch (_: Exception) {
            false
        }
        return link.isFile && link.length() == src.length() && link.lastModified() == src.lastModified()
    }
}
