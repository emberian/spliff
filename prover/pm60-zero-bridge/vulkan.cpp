#include "gpu.hpp"
#include <vulkan/vulkan.h>
#define VK_CHECK(expr) check((expr) == VK_SUCCESS, #expr)
struct Vulkan : PackedCommit {
    VkInstance instance{};
    VkDevice dev{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeLayout{};
    VkDescriptorPool descPool{};
    VkDescriptorSet desc{};
    VkPipeline dot{}, pop{};
    VkPhysicalDeviceMemoryProperties memory{};
    struct Buffer {
        VkBuffer buf{};
        VkDeviceMemory mem{};
        void *ptr{};
    } x, key, out, staging;
    static constexpr size_t keyBytes = RANK * L * D * 8, ioBytes = 8 * 1024 * 1024, signBytes = 16 * L * 8;
    void alloc(Buffer &b, VkDeviceSize size, bool host = false) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = size;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                   VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VK_CHECK(vkCreateBuffer(dev, &ci, nullptr, &b.buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buf, &req);
        u32 props = host ? (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                         : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        u32 i = 0;
        while (i < memory.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << i)) || (memory.memoryTypes[i].propertyFlags & props) != props))
            i++;
        check(i < memory.memoryTypeCount, "Vulkan memory flags");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = i;
        VK_CHECK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
        if (host)
            VK_CHECK(vkMapMemory(dev, b.mem, 0, size, 0, &b.ptr));
    }
    VkPipeline pipeline(const char *file) {
        auto code = readfile(file);
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = code.size();
        info.pCode = (u32 *)code.data();
        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(dev, &info, nullptr, &module));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = pipeLayout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        VkPipeline p;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p));
        vkDestroyShaderModule(dev, module, nullptr);
        return p;
    }
    void begin() {
        VK_CHECK(vkResetCommandPool(dev, pool, 0));
        VkCommandBufferBeginInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK_CHECK(vkBeginCommandBuffer(cmd, &ci));
    }
    void finish() {
        VK_CHECK(vkEndCommandBuffer(cmd));
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(queue));
    }
    void barrier(VkAccessFlags src, VkAccessFlags dst) {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = src;
        m.dstAccessMask = dst;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             1, &m, 0, nullptr, 0, nullptr);
    }
    explicit Vulkan(const Key &a) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&info, nullptr, &instance));
        u32 n = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        vector<VkPhysicalDevice> phys(n);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &n, phys.data()));
        VkPhysicalDevice gpu{};
        for (auto g : phys) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(g, &props);
            if (props.vendorID == 0x1002 && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
                gpu = g;
                fprintf(stderr, "%s\n", props.deviceName);
                break;
            }
        }
        check(gpu, "AMD Vulkan device");
        vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
        vector<VkQueueFamilyProperties> fam(n);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, fam.data());
        u32 q = 0;
        while (q < n && !(fam[q].queueFlags & VK_QUEUE_COMPUTE_BIT))
            q++;
        check(q < n, "Vulkan queue");
        float priority = 1;
        VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qc.queueFamilyIndex = q;
        qc.queueCount = 1;
        qc.pQueuePriorities = &priority;
        VkPhysicalDeviceVulkan13Features f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        f.shaderIntegerDotProduct = VK_TRUE;
        f.maintenance4 = VK_TRUE;
        VkPhysicalDeviceFeatures base{};
        base.shaderInt64 = VK_TRUE;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dc.pNext = &f;
        dc.pEnabledFeatures = &base;
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &qc;
        VK_CHECK(vkCreateDevice(gpu, &dc, nullptr, &dev));
        vkGetDeviceQueue(dev, q, 0, &queue);
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex = q;
        VK_CHECK(vkCreateCommandPool(dev, &cp, nullptr, &pool));
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = pool;
        ca.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(dev, &ca, &cmd));
        VkDescriptorSetLayoutBinding slots[3];
        for (u32 i = 0; i < 3; i++)
            slots[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sl.bindingCount = 3;
        sl.pBindings = slots;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &sl, nullptr, &layout));
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &layout;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &push;
        VK_CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &pipeLayout));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 1;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &size;
        VK_CHECK(vkCreateDescriptorPool(dev, &dp, nullptr, &descPool));
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = descPool;
        da.descriptorSetCount = 1;
        da.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(dev, &da, &desc));
        dot = pipeline("commit.spv");
        pop = pipeline("binary.spv");
        alloc(x, ioBytes);
        alloc(key, keyBytes + signBytes);
        alloc(out, keyBytes);
        alloc(staging, keyBytes, true);
        VkBuffer handles[] = {x.buf, key.buf, out.buf};
        for (int i = 0; i < 3; i++) {
            VkDescriptorBufferInfo buf{handles[i], 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet = desc;
            wr.dstBinding = i;
            wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr.descriptorCount = 1;
            wr.pBufferInfo = &buf;
            vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        }
        Key signedKey = a;
        for (auto &r : signedKey)
            for (auto &v : r.a)
                v = (v + 0x8080808080808080ULL) ^ 0x8080808080808080ULL;
        auto packed = pack_key(signedKey);
        memcpy(staging.ptr, packed.data(), keyBytes);
        begin();
        VkBufferCopy copy{0, 0, keyBytes};
        vkCmdCopyBuffer(cmd, staging.buf, key.buf, 1, &copy);
        barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        finish();
    }
    ~Vulkan() {
        for (auto b : {x, key, out, staging}) {
            if (b.ptr)
                vkUnmapMemory(dev, b.mem);
            vkDestroyBuffer(dev, b.buf, nullptr);
            vkFreeMemory(dev, b.mem, nullptr);
        }
        vkDestroyPipeline(dev, dot, nullptr);
        vkDestroyPipeline(dev, pop, nullptr);
        vkDestroyDescriptorPool(dev, descPool, nullptr);
        vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
        vkDestroyDescriptorSetLayout(dev, layout, nullptr);
        vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
    void run(int n, int m, bool gram, size_t bytes) {
        begin();
        VkBufferCopy copy{0, 0, u64(n) * L * 8};
        vkCmdCopyBuffer(cmd, staging.buf, x.buf, 1, &copy);
        if (m && !gram) {
            VkBufferCopy proj{copy.size, keyBytes, signBytes};
            vkCmdCopyBuffer(cmd, staging.buf, key.buf, 1, &proj);
        }
        barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m ? pop : dot);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &desc, 0, nullptr);
        u32 pc[] = {u32(m), u32(gram)};
        vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
        if (m)
            vkCmdDispatch(cmd, n / 16, m / 16, 1);
        else
            vkCmdDispatch(cmd, 4, 16, RANK);
        barrier(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy read{0, 0, bytes};
        vkCmdCopyBuffer(cmd, out.buf, staging.buf, 1, &read);
        barrier(VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
        finish();
    }
    void commit(const u64 *w, Image *c) override {
        auto v = (u64 *)staging.ptr;
        par(L, [&](int r) {
            for (int j = 0; j < PANEL; j++)
                v[r * PANEL + j] = w[j * L + r];
        });
        run(PANEL, 0, false, keyBytes);
        combine((i32 *)staging.ptr, c);
    }
    void counts(const u64 *a, int n, const u64 *b, int m, u32 *o, bool gram) override {
        check(n <= 1024 && (gram ? n == m && a == b : m == 16 && n == 256), "Vulkan shape");
        memcpy(staging.ptr, a, n * L * 8);
        if (!gram)
            memcpy((u64 *)staging.ptr + n * L, b, signBytes);
        run(n, m, gram, n * m * 4);
        memcpy(o, staging.ptr, n * m * 4);
    }
};
Backend *make_gpu(const Key &a) {
    return new Vulkan(a);
}
