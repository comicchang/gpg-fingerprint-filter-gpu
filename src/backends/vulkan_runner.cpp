// Vulkan compute backend: pure GLSL 4.50 kernels compiled to SPIR-V at run time (libshaderc when
// the build found it, otherwise the `glslangValidator --stdin -S comp` CLI fallback) plus a
// dual-slot VkCommandBuffer/VkFence async pipeline.
//
// Failure tolerance: on a host without the Vulkan loader/driver, without a compute-capable device
// or without a GLSL compiler, list_vulkan_devices() returns an empty vector and
// create_vulkan_runner() throws, so --backend auto / --device-info skip Vulkan instead of
// aborting the host.
//
// Shader binding layout (see generate_fused_kernel(Vulkan, ...)):
//   set 0, binding 0: std430 readonly buffer with the job struct (c0 + extra[] or Sha256SearchJob)
//   set 0, binding 1: std430 buffer with GpuMatchBuffer (count + offsets[64])
//   push constant 0 : { u32 base_time; u32 total_offsets; } (8 bytes)
//   specialization constant 0: local_size_x (= thread_per_block)

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(GPG_FILTER_HAVE_SHADERC)
#include <shaderc/shaderc.hpp>
#endif

#include "error_check.hpp"
#include "gpg_helper.hpp"
#include "gpu_runner.hpp"
#include "pattern_compiler.hpp"
#include "platform_compat.hpp"

namespace {

// Push constants: 8 bytes, layout-identical to PushConstants in the generated GLSL.
struct PushConstants {
    u32 base_time;
    u32 total_offsets;
};
static_assert(sizeof(PushConstants) == 8, "Vulkan push constants must stay 8 bytes");

void vk_check(const char *what, VkResult result) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(what) + " failed (VkResult " +
                                 std::to_string(static_cast<int>(result)) + ")");
}

// Vulkan create-info structs: `T s = vk_struct<T>(VK_STRUCTURE_TYPE_X)` zero-initializes every
// field and sets sType/pNext, which is warning-free under -Wmissing-field-initializers.
template <typename T>
T vk_struct(VkStructureType type) {
    T s{};
    s.sType = type;
    return s;
}

struct VulkanDeviceRef {
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    u32 queue_family = 0;
};

// True when the device exposes a queue family that supports compute.
bool find_compute_queue_family(VkPhysicalDevice physical, u32 &out_family) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    if (count == 0)
        return false;
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    for (uint32_t i = 0; i < count; i++) {
        if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            out_family = i;
            return true;
        }
    }
    return false;
}

// Instance extensions: only the Metal-compatibility portability enumeration when advertised,
// so a plain Linux Vulkan loader needs no extension at all.
std::vector<const char *> instance_extensions() {
    std::vector<const char *> exts;
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS || count == 0)
        return exts;
    std::vector<VkExtensionProperties> props(count);
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, props.data()) != VK_SUCCESS)
        return exts;
    for (const auto &prop : props) {
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
        if (std::strcmp(prop.extensionName, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0)
            exts.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif
    }
    return exts;
}

// Returns VK_NULL_HANDLE (never throws) when no Vulkan loader/driver is present.
VkInstance create_instance() {
    VkApplicationInfo app = vk_struct<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = "gpg-fingerprint-filter-gpu";
    app.pEngineName = "gpg-filter-vulkan";
    app.apiVersion = VK_API_VERSION_1_1;

    const std::vector<const char *> exts = instance_extensions();
    VkInstanceCreateInfo ci = vk_struct<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
    ci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
#ifdef VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME
    for (const char *ext : exts) {
        if (std::strcmp(ext, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0)
            ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
#endif

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return instance;
}

std::vector<VulkanDeviceRef> enumerate_vulkan_devices(VkInstance instance) {
    std::vector<VulkanDeviceRef> refs;
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0)
        return refs;
    std::vector<VkPhysicalDevice> devices(count);
    if (vkEnumeratePhysicalDevices(instance, &count, devices.data()) != VK_SUCCESS)
        return refs;
    for (VkPhysicalDevice physical : devices) {
        VulkanDeviceRef ref;
        ref.physical = physical;
        vkGetPhysicalDeviceProperties(physical, &ref.props);
        if (!find_compute_queue_family(physical, ref.queue_family))
            continue;
        refs.push_back(ref);
    }
    return refs;
}

std::string device_detail(const VulkanDeviceRef &ref) {
    const VkPhysicalDeviceLimits &limits = ref.props.limits;
    const char *type = "other";
    switch (ref.props.deviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: type = "discrete GPU"; break;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: type = "integrated GPU"; break;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: type = "virtual GPU"; break;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: type = "CPU"; break;
    default: break;
    }
    return std::string("Vulkan ") + type + ", API " +
           std::to_string(VK_VERSION_MAJOR(ref.props.apiVersion)) + "." +
           std::to_string(VK_VERSION_MINOR(ref.props.apiVersion)) + ", " +
           std::to_string(limits.maxComputeWorkGroupInvocations) + " max invocations/group, " +
           std::to_string(limits.maxComputeWorkGroupCount[0]) + " max groups";
}

// ---- GLSL -> SPIR-V -------------------------------------------------------------------------

std::string temp_path(const char *suffix) {
    static std::atomic<unsigned> counter{0};
    const std::string dir = platform_compat::temp_directory();
    return platform_compat::join_path(
            dir, "gpg-vulkan-" + std::to_string(platform_compat::process_id()) + "-" +
                         std::to_string(counter.fetch_add(1)) + suffix);
}

bool read_file(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin)
        return false;
    out.assign(std::istreambuf_iterator<char>(fin), std::istreambuf_iterator<char>());
    return true;
}

std::string read_text(const std::string &path) {
    std::vector<uint8_t> bytes;
    if (!read_file(path, bytes))
        return {};
    return std::string(bytes.begin(), bytes.end());
}

// glslangValidator fallback (spec: `glslangValidator -V --stdin -S comp`), writing the SPIR-V to
// a temporary file because the CLI cannot stream binary SPIR-V back through a pipe.
std::vector<uint32_t> compile_with_glslang(const std::string &source, std::string &log) {
    const std::string spv_path = temp_path(".spv");
    const std::string err_path = temp_path(".log");
    const std::string cmd = "glslangValidator -V --target-env vulkan1.1 --stdin -S comp -o " +
                            platform_compat::shell_quote(spv_path) + " 2>" +
                            platform_compat::shell_quote(err_path);

    FILE *pipe = platform_compat::popen_write(cmd);
    if (!pipe) {
        log = "failed to launch glslangValidator (is it on PATH?)";
        return {};
    }
    if (!source.empty())
        std::fwrite(source.data(), 1, source.size(), pipe);
    const int rc = platform_compat::pclose_stream(pipe);
    log = read_text(err_path);
    std::remove(err_path.c_str());

    std::vector<uint8_t> bytes;
    if (rc != 0 || !read_file(spv_path, bytes)) {
        std::remove(spv_path.c_str());
        if (log.empty())
            log = "glslangValidator exited with status " + std::to_string(rc);
        return {};
    }
    std::remove(spv_path.c_str());

    if (bytes.size() % 4 != 0 || bytes.empty()) {
        log = "glslangValidator produced a malformed SPIR-V module";
        return {};
    }
    std::vector<uint32_t> spirv(bytes.size() / 4);
    std::memcpy(spirv.data(), bytes.data(), bytes.size());
    return spirv;
}

#if defined(GPG_FILTER_HAVE_SHADERC)
std::vector<uint32_t> compile_with_shaderc(const std::string &source, std::string &log) {
    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    if (!compiler) {
        log = "shaderc_compiler_initialize failed";
        return {};
    }
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    if (options)
        shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan,
                                                shaderc_env_version_vulkan_1_1);
    shaderc_compilation_result_t result =
        shaderc_compile_into_spv(compiler, source.data(), source.size(), shaderc_compute_shader,
                                 "gpg_filter.comp", "main", options);
    std::vector<uint32_t> spirv;
    if (!result) {
        log = "shaderc_compile_into_spv failed";
    } else if (shaderc_result_get_compilation_status(result) != shaderc_compilation_status_success) {
        const char *msg = shaderc_result_get_error_message(result);
        log = msg ? msg : "shaderc compilation failed";
    } else {
        const size_t len = shaderc_result_get_length(result);
        const char *bytes = shaderc_result_get_bytes(result);
        if (bytes && len > 0 && len % 4 == 0) {
            spirv.resize(len / 4);
            std::memcpy(spirv.data(), bytes, len);
        } else {
            log = "shaderc returned a malformed SPIR-V module";
        }
    }
    if (result)
        shaderc_result_release(result);
    if (options)
        shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);
    return spirv;
}
#endif

std::vector<uint32_t> compile_glsl_to_spirv(const std::string &source, std::string &log) {
#if defined(GPG_FILTER_HAVE_SHADERC)
    // Prefer the in-process compiler; the log from it only matters when the CLI fallback runs.
    std::string shaderc_log;
    std::vector<uint32_t> spirv = compile_with_shaderc(source, shaderc_log);
    if (!spirv.empty())
        return spirv;
    log = "shaderc: " + shaderc_log;
#endif
    return compile_with_glslang(source, log);
}

} // namespace

std::vector<GpuDeviceInfo> list_vulkan_devices() {
    std::vector<GpuDeviceInfo> devs;
    VkInstance instance = create_instance();
    if (instance == VK_NULL_HANDLE)
        return devs;
    std::vector<VulkanDeviceRef> refs = enumerate_vulkan_devices(instance);
    devs.reserve(refs.size());
    for (size_t i = 0; i < refs.size(); i++) {
        GpuDeviceInfo info;
        info.ordinal = static_cast<int>(i);
        info.backend = "vulkan";
        info.name = refs[i].props.deviceName;
        if (info.name.empty())
            info.name = "Vulkan device #" + std::to_string(i);
        info.is_gpu = refs[i].props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
        info.detail = device_detail(refs[i]);
        devs.push_back(std::move(info));
    }
    vkDestroyInstance(instance, nullptr);
    return devs;
}

namespace {

class VulkanDeviceRunner final : public GpuDeviceRunner {
public:
    VulkanDeviceRunner(int device_ordinal, u32 time_offset, u32 thread_per_block,
                       const CompiledPattern &pattern);
    ~VulkanDeviceRunner() noexcept override;

    VulkanDeviceRunner(const VulkanDeviceRunner &) = delete;
    VulkanDeviceRunner &operator=(const VulkanDeviceRunner &) = delete;

    const GpuDeviceInfo &device_info() const override { return info_; }
    void ensure_kernel_compiled(u32 n_chunk) override;
    void submit_async(int slot, GPGKey &&key, u32 base_time) override;
    std::optional<CollectedBatch> collect_slot(int slot) override;
    void submit_async_job(int slot, const PreparedSearchJob &job) override;
    std::optional<CollectedJobBatch> collect_job_slot(int slot) override;
    bool slot_busy(int slot) const override { return slots_[slot].busy; }

private:
    struct CompiledKernel {
        VkShaderModule module = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    struct PipelineSlot {
        VkBuffer job_buf = VK_NULL_HANDLE;
        VkDeviceMemory job_mem = VK_NULL_HANDLE;
        void *job_map = nullptr;
        VkBuffer out_buf = VK_NULL_HANDLE;
        VkDeviceMemory out_mem = VK_NULL_HANDLE;
        void *out_map = nullptr;
        VkDescriptorSet desc = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        std::optional<GPGKey> key;
        u32 base_time = 0;
        u32 total_offsets = 0;
        bool busy = false;
    };

    GpuDeviceInfo info_;
    u32 time_offset_;
    u32 thread_per_block_;
    u32 grid_blocks_;
    size_t job_bytes_;
    CompiledPattern pattern_;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    u32 queue_family_ = 0;
    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    std::map<u32, CompiledKernel> kernel_cache_;
    PipelineSlot slots_[NUM_SLOTS];
    bool subgroup_supported_ = false;
    bool cleanup_done_ = false;

    void cleanup() noexcept;
    u32 host_memory_type(u32 type_bits, VkMemoryPropertyFlags required) const;
    void create_slot_buffers(PipelineSlot &s);
    VkDescriptorSet create_descriptor_set(PipelineSlot &s);
};

VulkanDeviceRunner::VulkanDeviceRunner(int device_ordinal, u32 time_offset,
                                       u32 thread_per_block, const CompiledPattern &pattern)
    : time_offset_(time_offset),
      thread_per_block_(thread_per_block),
      grid_blocks_(1),
      job_bytes_(std::max(sizeof(Sha1KeyPrecomp), sizeof(Sha256SearchJob))),
      pattern_(pattern) {
    if (time_offset_ == 0)
        throw std::runtime_error("time_offset must be >= 1");
    if (thread_per_block_ == 0 || (thread_per_block_ % 32u) != 0 || thread_per_block_ > 1024u)
        throw std::runtime_error("thread_per_block must be a multiple of 32 in [32, 1024]");

    try {
        instance_ = create_instance();
        if (instance_ == VK_NULL_HANDLE)
            throw std::runtime_error("no Vulkan instance available (loader or driver missing)");

        std::vector<VulkanDeviceRef> refs = enumerate_vulkan_devices(instance_);
        if (refs.empty())
            throw std::runtime_error("no Vulkan compute device on this machine");
        if (device_ordinal < 0 || static_cast<size_t>(device_ordinal) >= refs.size())
            throw std::runtime_error("Vulkan device ordinal " + std::to_string(device_ordinal) +
                                     " out of range (found " + std::to_string(refs.size()) + ")");

        const VulkanDeviceRef &ref = refs[static_cast<size_t>(device_ordinal)];
        physical_ = ref.physical;
        queue_family_ = ref.queue_family;

        // Round-75 early exit needs a subgroup-wide all(). This path is opt-in until native
        // AMD/NVIDIA hardware has been measured: unset or GPG_VULKAN_SUBGROUP=0 keeps the
        // portable full-80-round kernel. On MoltenVK the post-unroll gain is neutral, and the
        // old pre-unroll +6.64% is not additive.
        const char *sg = std::getenv("GPG_VULKAN_SUBGROUP");
        if (sg && std::atoi(sg) != 0) {
            VkPhysicalDeviceSubgroupProperties subgroup_props{};
            subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceProperties2 props2 =
                vk_struct<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
            props2.pNext = &subgroup_props;
            vkGetPhysicalDeviceProperties2(physical_, &props2);
            // `subgroupAll` is a VOTE operation, not just BASIC; require both bits.
            const VkFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT;
            subgroup_supported_ =
                subgroup_props.subgroupSize > 0 &&
                (subgroup_props.supportedOperations & need) == need;
        }

        info_.ordinal = device_ordinal;
        info_.backend = "vulkan";
        info_.name = ref.props.deviceName;
        if (info_.name.empty())
            info_.name = "Vulkan device #" + std::to_string(device_ordinal);
        info_.is_gpu = ref.props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU;
        info_.detail = device_detail(ref);

        const u32 max_invocations = ref.props.limits.maxComputeWorkGroupInvocations;
        if (max_invocations > 0 && thread_per_block_ > max_invocations)
            throw std::runtime_error("thread_per_block " + std::to_string(thread_per_block_) +
                                     " exceeds this Vulkan device's max compute invocations/group " +
                                     std::to_string(max_invocations));

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_ci =
            vk_struct<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        queue_ci.queueFamilyIndex = queue_family_;
        queue_ci.queueCount = 1;
        queue_ci.pQueuePriorities = &priority;
        // Enable the Metal portability subset when the loader advertises it (MoltenVK).
        std::vector<const char *> device_exts;
#ifdef VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME
        {
            uint32_t count = 0;
            if (vkEnumerateDeviceExtensionProperties(physical_, nullptr, &count, nullptr) ==
                    VK_SUCCESS &&
                count > 0) {
                std::vector<VkExtensionProperties> props(count);
                if (vkEnumerateDeviceExtensionProperties(physical_, nullptr, &count,
                                                         props.data()) == VK_SUCCESS) {
                    for (const auto &prop : props) {
                        if (std::strcmp(prop.extensionName,
                                        VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) == 0)
                            device_exts.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
                    }
                }
            }
        }
#endif
        VkDeviceCreateInfo device_ci = vk_struct<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        device_ci.queueCreateInfoCount = 1;
        device_ci.pQueueCreateInfos = &queue_ci;
        device_ci.enabledExtensionCount = static_cast<uint32_t>(device_exts.size());
        device_ci.ppEnabledExtensionNames = device_exts.empty() ? nullptr : device_exts.data();
        vk_check("vkCreateDevice", vkCreateDevice(physical_, &device_ci, nullptr, &device_));
        vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

        // Descriptor set layout: job (binding 0) + match ring buffer (binding 1).
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (u32 i = 0; i < 2; i++) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo layout_ci = vk_struct<VkDescriptorSetLayoutCreateInfo>(
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        layout_ci.bindingCount = 2;
        layout_ci.pBindings = bindings;
        vk_check("vkCreateDescriptorSetLayout",
                 vkCreateDescriptorSetLayout(device_, &layout_ci, nullptr, &desc_layout_));

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = sizeof(PushConstants);
        VkPipelineLayoutCreateInfo pipeline_ci = vk_struct<VkPipelineLayoutCreateInfo>(
            VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        pipeline_ci.setLayoutCount = 1;
        pipeline_ci.pSetLayouts = &desc_layout_;
        pipeline_ci.pushConstantRangeCount = 1;
        pipeline_ci.pPushConstantRanges = &push_range;
        vk_check("vkCreatePipelineLayout",
                 vkCreatePipelineLayout(device_, &pipeline_ci, nullptr, &pipeline_layout_));

        VkDescriptorPoolSize pool_size{};
        pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_size.descriptorCount = NUM_SLOTS * 2;
        VkDescriptorPoolCreateInfo pool_ci =
            vk_struct<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pool_ci.maxSets = NUM_SLOTS;
        pool_ci.poolSizeCount = 1;
        pool_ci.pPoolSizes = &pool_size;
        vk_check("vkCreateDescriptorPool",
                 vkCreateDescriptorPool(device_, &pool_ci, nullptr, &desc_pool_));

        VkCommandPoolCreateInfo cmd_pool_ci =
            vk_struct<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        cmd_pool_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cmd_pool_ci.queueFamilyIndex = queue_family_;
        vk_check("vkCreateCommandPool",
                 vkCreateCommandPool(device_, &cmd_pool_ci, nullptr, &cmd_pool_));

        // Grid size for the 2-way ILP grid-stride loop, clamped to the device's workgroup limits.
        const uint64_t per_block = static_cast<uint64_t>(thread_per_block_) * 2ULL;
        const uint64_t max_needed_blocks =
            (static_cast<uint64_t>(time_offset_) + per_block - 1ULL) / per_block;
        uint64_t max_groups = ref.props.limits.maxComputeWorkGroupCount[0];
        if (max_groups == 0)
            max_groups = 65535;
        grid_blocks_ = static_cast<u32>(std::max<uint64_t>(
            1ULL, std::min<uint64_t>(max_needed_blocks, std::min<uint64_t>(max_groups, 4096ULL))));

        for (int i = 0; i < NUM_SLOTS; i++) {
            PipelineSlot &s = slots_[i];
            create_slot_buffers(s);
            s.desc = create_descriptor_set(s);

            VkCommandBufferAllocateInfo cmd_ci =
                vk_struct<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            cmd_ci.commandPool = cmd_pool_;
            cmd_ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cmd_ci.commandBufferCount = 1;
            vk_check("vkAllocateCommandBuffers",
                     vkAllocateCommandBuffers(device_, &cmd_ci, &s.cmd));

            VkFenceCreateInfo fence_ci =
                vk_struct<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
            vk_check("vkCreateFence", vkCreateFence(device_, &fence_ci, nullptr, &s.fence));
        }
    } catch (...) {
        cleanup();
        throw;
    }
}

VulkanDeviceRunner::~VulkanDeviceRunner() noexcept {
    cleanup();
}

u32 VulkanDeviceRunner::host_memory_type(u32 type_bits, VkMemoryPropertyFlags required) const {
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical_, &memory);
    for (u32 i = 0; i < memory.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) == 0)
            continue;
        if ((memory.memoryTypes[i].propertyFlags & required) == required)
            return i;
    }
    throw std::runtime_error("Vulkan device has no host-visible coherent memory type");
}

void VulkanDeviceRunner::create_slot_buffers(PipelineSlot &s) {
    const auto make = [&](size_t size, VkBuffer &buf, VkDeviceMemory &mem, void *&map,
                          const char *what) {
        VkBufferCreateInfo ci = vk_struct<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        ci.size = size;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(what, vkCreateBuffer(device_, &ci, nullptr, &buf));

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buf, &req);
        VkMemoryAllocateInfo alloc =
            vk_struct<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = host_memory_type(req.memoryTypeBits,
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vk_check("vkAllocateMemory", vkAllocateMemory(device_, &alloc, nullptr, &mem));
        vk_check("vkBindBufferMemory", vkBindBufferMemory(device_, buf, mem, 0));
        // Persistently mapped: both buffers are small (<= 3.4 KB) and host-coherent, so each
        // submission only memcpy()s the job and zeroes the 260-byte match ring buffer.
        if (vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS)
            throw std::runtime_error("vkMapMemory failed for the Vulkan job/match buffer");
    };
    make(job_bytes_, s.job_buf, s.job_mem, s.job_map, "vkCreateBuffer(job)");
    make(sizeof(GpuMatchBuffer), s.out_buf, s.out_mem, s.out_map, "vkCreateBuffer(matches)");
}

VkDescriptorSet VulkanDeviceRunner::create_descriptor_set(PipelineSlot &s) {
    VkDescriptorSetAllocateInfo alloc =
        vk_struct<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    alloc.descriptorPool = desc_pool_;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &desc_layout_;
    VkDescriptorSet set = VK_NULL_HANDLE;
    vk_check("vkAllocateDescriptorSets", vkAllocateDescriptorSets(device_, &alloc, &set));

    VkDescriptorBufferInfo job_info{};
    job_info.buffer = s.job_buf;
    job_info.offset = 0;
    job_info.range = VK_WHOLE_SIZE;
    VkDescriptorBufferInfo match_info{};
    match_info.buffer = s.out_buf;
    match_info.offset = 0;
    match_info.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[2]{};
    for (u32 i = 0; i < 2; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = (i == 0) ? &job_info : &match_info;
    }
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
    return set;
}

void VulkanDeviceRunner::cleanup() noexcept {
    if (cleanup_done_)
        return;
    cleanup_done_ = true;
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        for (auto &entry : kernel_cache_) {
            if (entry.second.pipeline)
                vkDestroyPipeline(device_, entry.second.pipeline, nullptr);
            if (entry.second.module)
                vkDestroyShaderModule(device_, entry.second.module, nullptr);
        }
        kernel_cache_.clear();
        for (auto &s : slots_) {
            s.key.reset();
            s.busy = false;
            if (s.fence)
                vkDestroyFence(device_, s.fence, nullptr);
            if (s.job_map)
                vkUnmapMemory(device_, s.job_mem);
            if (s.out_map)
                vkUnmapMemory(device_, s.out_mem);
            if (s.job_buf)
                vkDestroyBuffer(device_, s.job_buf, nullptr);
            if (s.out_buf)
                vkDestroyBuffer(device_, s.out_buf, nullptr);
            if (s.job_mem)
                vkFreeMemory(device_, s.job_mem, nullptr);
            if (s.out_mem)
                vkFreeMemory(device_, s.out_mem, nullptr);
            s.job_map = nullptr;
            s.out_map = nullptr;
        }
        if (cmd_pool_)
            vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        if (desc_pool_)
            vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (pipeline_layout_)
            vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
        if (desc_layout_)
            vkDestroyDescriptorSetLayout(device_, desc_layout_, nullptr);
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void VulkanDeviceRunner::ensure_kernel_compiled(u32 n_chunk) {
    if (kernel_cache_.find(n_chunk) != kernel_cache_.end())
        return;

    std::string log;
    std::vector<uint32_t> spirv;
    const char *use_slang = std::getenv("GPG_VULKAN_SLANG");
    if (use_slang && std::atoi(use_slang) != 0) {
        const std::string slang_src =
            generate_fused_kernel(GpuBackendKind::Slang, n_chunk, pattern_, subgroup_supported_);
        spirv = compile_slang_to_spirv(slang_src, log, subgroup_supported_);
        if (spirv.empty()) {
            std::fprintf(stderr, "[vulkan] GPG_VULKAN_SLANG fallback to GLSL: %s\n", log.c_str());
            log.clear();
        }
    }
    if (spirv.empty()) {
        std::string source =
            generate_fused_kernel(GpuBackendKind::Vulkan, n_chunk, pattern_, subgroup_supported_);
        spirv = compile_glsl_to_spirv(source, log);
        if (spirv.empty() && subgroup_supported_) {
            // A driver may advertise BASIC subgroup ops but still reject the ballot extension.
            // Fall back to the portable full-80-round kernel instead of failing the whole backend.
            std::fprintf(stderr, "[vulkan] subgroup early-exit compile failed; falling back: %s\n",
                         log.c_str());
            subgroup_supported_ = false;
            source = generate_fused_kernel(GpuBackendKind::Vulkan, n_chunk, pattern_, false);
            log.clear();
            spirv = compile_glsl_to_spirv(source, log);
        }
    }
    if (spirv.empty())
        throw std::runtime_error("Vulkan GLSL -> SPIR-V compilation failed on '" + info_.name +
                                 "':\n" + log);

    CompiledKernel kernel;
    VkShaderModuleCreateInfo module_ci =
        vk_struct<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    module_ci.codeSize = spirv.size() * sizeof(uint32_t);
    module_ci.pCode = spirv.data();
    vk_check("vkCreateShaderModule", vkCreateShaderModule(device_, &module_ci, nullptr,
                                                          &kernel.module));

    // Specialization constant 0 = local_size_x, so one SPIR-V module serves every block size.
    VkSpecializationMapEntry spec_entry{};
    spec_entry.constantID = 0;
    spec_entry.offset = 0;
    spec_entry.size = sizeof(u32);
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = 1;
    spec_info.pMapEntries = &spec_entry;
    spec_info.dataSize = sizeof(u32);
    spec_info.pData = &thread_per_block_;

    VkPipelineShaderStageCreateInfo stage =
        vk_struct<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = kernel.module;
    stage.pName = "main";
    stage.pSpecializationInfo = &spec_info;

    VkComputePipelineCreateInfo pipeline_ci =
        vk_struct<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    pipeline_ci.stage = stage;
    pipeline_ci.layout = pipeline_layout_;
    const VkResult result =
        vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr,
                                 &kernel.pipeline);
    if (result != VK_SUCCESS) {
        vkDestroyShaderModule(device_, kernel.module, nullptr);
        throw std::runtime_error("vkCreateComputePipelines failed (VkResult " +
                                 std::to_string(static_cast<int>(result)) + ") on '" + info_.name +
                                 "'");
    }
    vkDestroyShaderModule(device_, kernel.module, nullptr);
    kernel.module = VK_NULL_HANDLE; // the pipeline keeps its own reference

    std::fprintf(stderr, "[vulkan] SPIR-V compiled %s (chunk=%u, %zu bytes) for %s\n",
                 pattern_.sha256 ? "sha256_vanity_fused" : "sha1_vanity_fused", n_chunk,
                 spirv.size() * sizeof(uint32_t), info_.name.c_str());
    kernel_cache_.emplace(n_chunk, kernel);
}

void VulkanDeviceRunner::submit_async(int slot, GPGKey &&key, u32 base_time) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);

    // Shared host-side preparation: underflow guard, v4/v5/v6 tag validation, padded job bytes.
    const PreparedSearchJob job = prepare_search_job(key, pattern_, base_time, time_offset_);
    const u32 chunks = job.n_chunk;
    DIE_ON_ERR(job.payload_bytes() <= job_bytes_);

    ensure_kernel_compiled(chunks);
    const VkPipeline pipeline = kernel_cache_.at(chunks).pipeline;

    // Host-visible coherent buffers: direct writes are visible to the next dispatch. The slot is
    // idle (collected), so its previous dispatch has already been fenced.
    std::memcpy(s.job_map, job.payload(), job.payload_bytes());
    std::memset(s.out_map, 0, sizeof(GpuMatchBuffer));

    vk_check("vkResetCommandBuffer", vkResetCommandBuffer(s.cmd, 0));
    VkCommandBufferBeginInfo begin =
        vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check("vkBeginCommandBuffer", vkBeginCommandBuffer(s.cmd, &begin));
    vkCmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1,
                            &s.desc, 0, nullptr);
    const PushConstants pc{base_time, job.total_offsets};
    vkCmdPushConstants(s.cmd, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(s.cmd, grid_blocks_, 1, 1);
    vk_check("vkEndCommandBuffer", vkEndCommandBuffer(s.cmd));

    VkSubmitInfo submit = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &s.cmd;
    vk_check("vkResetFences", vkResetFences(device_, 1, &s.fence));
    vk_check("vkQueueSubmit", vkQueueSubmit(queue_, 1, &submit, s.fence));

    s.key.emplace(std::move(key));
    s.base_time = base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;
}

std::optional<VulkanDeviceRunner::CollectedBatch> VulkanDeviceRunner::collect_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    vk_check("vkWaitForFences", vkWaitForFences(device_, 1, &s.fence, VK_TRUE, UINT64_MAX));

    GpuMatchBuffer matches;
    std::memcpy(&matches, s.out_map, sizeof(matches));

    CollectedBatch batch{std::move(*s.key), {}, s.total_offsets};
    batch.matched_timestamps = collect_matched_timestamps(matches, s.base_time, s.total_offsets);

    s.key.reset();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
    return batch;
}

void VulkanDeviceRunner::submit_async_job(int slot, const PreparedSearchJob &job) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    DIE_ON_ERR(!s.busy);
    if (job.total_offsets == 0)
        throw std::runtime_error("PreparedSearchJob::total_offsets must be >= 1");
    if (job.sha256 != pattern_.sha256)
        throw std::runtime_error("PreparedSearchJob hash mode does not match pattern");

    const u32 chunks = job.n_chunk;
    DIE_ON_ERR(job.payload_bytes() <= job_bytes_);
    ensure_kernel_compiled(chunks);
    const VkPipeline pipeline = kernel_cache_.at(chunks).pipeline;

    std::memcpy(s.job_map, job.payload(), job.payload_bytes());
    std::memset(s.out_map, 0, sizeof(GpuMatchBuffer));

    vk_check("vkResetCommandBuffer", vkResetCommandBuffer(s.cmd, 0));
    VkCommandBufferBeginInfo begin =
        vk_struct<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_check("vkBeginCommandBuffer", vkBeginCommandBuffer(s.cmd, &begin));
    vkCmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1,
                            &s.desc, 0, nullptr);
    const PushConstants pc{job.base_time, job.total_offsets};
    vkCmdPushConstants(s.cmd, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(s.cmd, grid_blocks_, 1, 1);
    vk_check("vkEndCommandBuffer", vkEndCommandBuffer(s.cmd));

    VkSubmitInfo submit = vk_struct<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &s.cmd;
    vk_check("vkResetFences", vkResetFences(device_, 1, &s.fence));
    vk_check("vkQueueSubmit", vkQueueSubmit(queue_, 1, &submit, s.fence));

    s.key.reset();
    s.base_time = job.base_time;
    s.total_offsets = job.total_offsets;
    s.busy = true;
}

std::optional<VulkanDeviceRunner::CollectedJobBatch> VulkanDeviceRunner::collect_job_slot(int slot) {
    DIE_ON_ERR(slot >= 0 && slot < NUM_SLOTS);
    PipelineSlot &s = slots_[slot];
    if (!s.busy)
        return std::nullopt;

    vk_check("vkWaitForFences", vkWaitForFences(device_, 1, &s.fence, VK_TRUE, UINT64_MAX));

    GpuMatchBuffer matches;
    std::memcpy(&matches, s.out_map, sizeof(matches));

    CollectedJobBatch batch{collect_matched_offsets(matches, s.total_offsets),
                            s.base_time,
                            s.total_offsets};
    s.key.reset();
    s.base_time = 0;
    s.total_offsets = 0;
    s.busy = false;
    return batch;
}

} // namespace

std::unique_ptr<GpuDeviceRunner> create_vulkan_runner(int device_ordinal, u32 time_offset,
                                                      u32 thread_per_block,
                                                      const CompiledPattern &pattern) {
    return std::make_unique<VulkanDeviceRunner>(device_ordinal, time_offset, thread_per_block,
                                                pattern);
}

const GpuBackendPluginV1 &gpg_filter_plugin_vulkan() {
    static const GpuBackendPluginV1 plugin{GPG_FILTER_PLUGIN_ABI_VERSION, "vulkan",
                                           &list_vulkan_devices, &create_vulkan_runner};
    return plugin;
}

#if defined(GPG_FILTER_PLUGIN) && GPG_FILTER_PLUGIN
extern "C" GPG_FILTER_PLUGIN_EXPORT const GpuBackendPluginV1 *gpg_filter_backend_v1() {
    return &gpg_filter_plugin_vulkan();
}
#endif
