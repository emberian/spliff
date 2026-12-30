#pragma once
#include <vulkan/vulkan.h>
#include "common.hpp"
#ifdef ARITY
#include "ring.hpp"
#endif
#define VK_OK(call)                                                                                    \
    do {                                                                                               \
        VkResult status_ = (call);                                                                     \
        if (status_ != VK_SUCCESS) {                                                                   \
            fprintf(stderr, "Vulkan error %s = %d\n", #call, status_);                                 \
            abort();                                                                                   \
        }                                                                                              \
    } while (0)

struct Gpu
#ifdef ARITY
    : pcs::Device
#endif
{
    struct Buffer {
        VkBuffer handle{};
        VkDeviceMemory mem{};
        VkDeviceSize bytes{};
        u8 *map{};
        bool coherent{};
    };
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice dev{};
    VkQueue queue{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceProperties properties{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorSetLayout layout{};
    VkPipelineLayout pipeLayout{};
    VkDescriptorPool descriptors{};
    std::map<string, VkPipeline> pipes;
    vector<Buffer *> all;
#ifdef ARITY
    Buffer upload, readback, w, v, wt, raw, y, g, alpha, z, mix, point, a, b, partial, hamlut, scratch,
        b4Key, b4Tw, b4Inv, b4Lut, values, imageBuf, vf;
    Buffer coeff[pcs::last], layer[pcs::last + 1], keysGPU[pcs::last + 1], io, constants, params, signs,
        challenges, poly, mixColumns;
    bool binaryOpening{};
#else
    Buffer upload, readback, w, v, wt, key, lut, tw, part, c, g, nz, neg, base, u, j2, jmask, y, alpha,
        z;
    u32 m, rings, tiles, len;
    static constexpr u32 block = 160;
    Buffer scratch;
#endif
    VkQueryPool queries{};
    double dispatchMs = 0;
    bool timed = false, recording = false;
#ifdef ARITY
    const Shape shape;

    int digitLayer{};
    const u32 batches;
#endif
    static constexpr VkDeviceSize fillCap = 1ull << 28;
    VkDeviceSize cap = 0;
    bool use32 = false;

    void init() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Gram fold";
        app.apiVersion = VK_API_VERSION_1_4;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VK_OK(vkCreateInstance(&ci, nullptr, &instance));
        u32 n = 0;
        VK_OK(vkEnumeratePhysicalDevices(instance, &n, nullptr));
        vector<VkPhysicalDevice> devices(n);
        VK_OK(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
        for (auto d : devices) {
            VkPhysicalDeviceProperties prop;
            vkGetPhysicalDeviceProperties(d, &prop);
            if (prop.vendorID != 0x1002 || prop.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
                continue;
            if (getenv("EXPECT_RX") && (prop.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                                        (prop.deviceID != 0x73df && !strstr(prop.deviceName, "6750"))))
                continue;
            physical = d;
            properties = prop;
            break;
        }
        CHECK(physical && properties.apiVersion >= VK_API_VERSION_1_3);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        VkPhysicalDeviceMaintenance3Properties maint{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
                                               &maint};
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                              &p13};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
        vkGetPhysicalDeviceProperties2(physical, &p2);
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
        vkGetPhysicalDeviceFeatures2(physical, &f2);
        cap = maint.maxMemoryAllocationSize;
        CHECK(f2.features.shaderInt64);
        CHECK(f13.shaderIntegerDotProduct && f13.maintenance4);
        CHECK((sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
              (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT));
        use32 = f13.subgroupSizeControl && p13.minSubgroupSize <= 32 && p13.maxSubgroupSize >= 32 &&
                (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                !getenv("DEFAULT_WAVE");
        auto &lim = properties.limits;
#ifdef ARITY
        CHECK(use32 && (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) &&
              (sg.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT) &&
              (sg.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT) && lim.maxComputeSharedMemorySize >= 32768 &&
              lim.maxComputeWorkGroupInvocations >= 512 && lim.maxComputeWorkGroupSize[0] >= 512 &&
              lim.maxPerStageDescriptorStorageBuffers >= 5);
#else
        CHECK(lim.maxComputeSharedMemorySize >= 9216 && lim.maxComputeWorkGroupInvocations >= 256 &&
              lim.maxComputeWorkGroupSize[0] >= 256 && lim.maxPerStageDescriptorStorageBuffers >= 5);
#endif
        printf("DEVICE %s id=%04x api=%u.%u.%u subgroupDefault=%u requested=%u storageMax=%u "
               "sharedMax=%u packedDotAccel(s,mix)=%u,%u\n",
               properties.deviceName, properties.deviceID, VK_VERSION_MAJOR(properties.apiVersion),
               VK_VERSION_MINOR(properties.apiVersion), VK_VERSION_PATCH(properties.apiVersion),
               sg.subgroupSize, use32 ? 32 : 0, lim.maxStorageBufferRange,
               lim.maxComputeSharedMemorySize, p13.integerDotProduct4x8BitPackedSignedAccelerated,
               p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
        vector<VkQueueFamilyProperties> qp(n);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, qp.data());
        u32 family = 0;
        while (family < n && !(qp[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
            family++;
        CHECK(family < n && qp[family].timestampValidBits == 64);
        float priority = 0.5f;
        VkDeviceQueueCreateInfo qc{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qc.queueFamilyIndex = family;
        qc.queueCount = 1;
        qc.pQueuePriorities = &priority;
        VkPhysicalDeviceVulkan13Features enable{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        enable.shaderIntegerDotProduct = true;
        enable.subgroupSizeControl = use32;
        enable.maintenance4 = true;
        VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable};
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderInt64 = true;
        dc.pEnabledFeatures = &enabled;
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &qc;
        // Integer dot is core since 1.3. Also name the extension when exposed.
        VK_OK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, nullptr));
        vector<VkExtensionProperties> ext(n);
        VK_OK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, ext.data()));
        const char *dot = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        for (auto &e : ext)
            if (!strcmp(dot, e.extensionName)) {
                dc.enabledExtensionCount = 1;
                dc.ppEnabledExtensionNames = &dot;
            }
        printf("shaderIntegerDotProduct=1 extension=%u\n", dc.enabledExtensionCount);
        VK_OK(vkCreateDevice(physical, &dc, nullptr, &dev));
        vkGetDeviceQueue(dev, family, 0, &queue);
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2;
        VK_OK(vkCreateQueryPool(dev, &qi, nullptr, &queries));
        VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pc.queueFamilyIndex = family;
        VK_OK(vkCreateCommandPool(dev, &pc, nullptr, &pool));
        VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ac.commandPool = pool;
        ac.commandBufferCount = 1;
        ac.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VK_OK(vkAllocateCommandBuffers(dev, &ac, &cmd));
        VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK_OK(vkCreateFence(dev, &fc, nullptr, &fence));
        VkDescriptorSetLayoutBinding bindings[5] = {};
        for (u32 i = 0; i < 5; i++)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                           nullptr};
        VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lc.bindingCount = 5;
        lc.pBindings = bindings;
        VK_OK(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &layout));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 40};
        VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plc.setLayoutCount = 1;
        plc.pSetLayouts = &layout;
        plc.pushConstantRangeCount = 1;
        plc.pPushConstantRanges = &range;
        VK_OK(vkCreatePipelineLayout(dev, &plc, nullptr, &pipeLayout));
        VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 160};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = 32;
        dp.poolSizeCount = 1;
        dp.pPoolSizes = &sz;
        VK_OK(vkCreateDescriptorPool(dev, &dp, nullptr, &descriptors));
#ifdef ARITY
        const char *prefix = "block-";
        const char *shaders[] = {
            "BIN1",       "GRAM",       "SLICE",      "FOLD",        "HAMMING",
            "MIX",        "REDUCE",     "INTERP",     "SWIZZLE",     Rank == 7 ? "COMMIT7" : "COMMIT8",
            "B4INV",      "QFORWARD",   "QMAC",       "QINVERSE",    "DIGITS",
            "BITCOL",     "BITROW",     "BITROT",     "BITFOLD",     "TRACESHA",
            "TRACESIMON", "TRACEBLAKE", "TRACEPACK",  "AGGREGATE",   "NORM",
            "AUX",        "SIGNS",      "BRIDGE",     "SIDE",        "CHECKSIDE",
            "MERGEROW",   "OPENROW",    "COMBINEZ",   "ROWTABLE",    "FOLDSUM",
            "IMGQ",       "EVALQ",      "DIGITROUND", "DIGITINTERP", "PACK",
            "BANKQ",      "TARGET", "LIFT", "DUAL"};
#else
        const char *prefix = "";
        const char *shaders[] = {"SWIZZLE", "COMMIT", "COMBINE", "FIRST",
                                 "MASKS",   "SECOND", "GRAM",    "FOLD"};
#endif
        for (string name : shaders) {
            std::ifstream file(prefix + name + ".spv", std::ios::binary | std::ios::ate);
            CHECK(file);
            size_t bytes = file.tellg();
            CHECK(bytes > 0 && bytes % 4 == 0);
            vector<u32> code(bytes / 4);
            file.seekg(0);
            CHECK(file.read((char *)code.data(), bytes));
            VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mc.codeSize = bytes;
            mc.pCode = code.data();
            VkShaderModule mod;
            VK_OK(vkCreateShaderModule(dev, &mc, nullptr, &mod));
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr,
                32};
            VkComputePipelineCreateInfo cc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cc.layout = pipeLayout;
            cc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            if (use32)
                cc.stage.pNext = &wave;
            cc.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cc.stage.module = mod;
            cc.stage.pName = "main";
            VK_OK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cc, nullptr, &pipes[name]));
            vkDestroyShaderModule(dev, mod, nullptr);
        }
    }
    void alloc(Buffer &b, VkDeviceSize bytes, bool stage = false) {
        b.bytes = bytes;
        CHECK(bytes && bytes <= cap && (stage || bytes <= properties.limits.maxStorageBufferRange));
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size = bytes;
        ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if (!stage || &b == &readback)
            ci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK_OK(vkCreateBuffer(dev, &ci, nullptr, &b.handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.handle, &req);
        CHECK(req.size <= cap);
        VkMemoryPropertyFlags need =
            stage ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
                  : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        u32 idx = 0;
        while (idx < memory.memoryTypeCount && (!(req.memoryTypeBits & (1u << idx)) ||
                                                (memory.memoryTypes[idx].propertyFlags & need) != need))
            idx++;
        CHECK(idx < memory.memoryTypeCount);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = idx;
        VK_OK(vkAllocateMemory(dev, &ai, nullptr, &b.mem));
        VK_OK(vkBindBufferMemory(dev, b.handle, b.mem, 0));
        if (stage) {
            b.coherent = (memory.memoryTypes[idx].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VK_OK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, (void **)&b.map));
            printf("STAGING %s bytes=%lu HOST_CACHED=1 coherent=%d type=%u\n",
                   &b == &readback ? "readback" : "upload", bytes, b.coherent, idx);
        }
        all.push_back(&b);
    }
    void barrier() {
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &m, 0, nullptr, 0, nullptr);
    }
    VkDeviceSize offset{};
    void begin() {
        if (recording) {
            barrier();
            return;
        }
        recording = true;
        offset = 0;
        timed = false;
        VK_OK(vkResetCommandPool(dev, pool, 0));
        VK_OK(vkResetDescriptorPool(dev, descriptors, 0));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_OK(vkBeginCommandBuffer(cmd, &bi));
        barrier();
    }
    void send(Buffer &dst, const void *src) {
        CHECK(offset + dst.bytes <= upload.bytes);
        memcpy(upload.map + offset, src, dst.bytes);
        VkBufferCopy region{offset, 0, dst.bytes};
        vkCmdCopyBuffer(cmd, upload.handle, dst.handle, 1, &region);
        offset += dst.bytes;
    }
    void clear(Buffer &dst) {
        for (VkDeviceSize i = 0; i < dst.bytes; i += fillCap)
            vkCmdFillBuffer(cmd, dst.handle, i, std::min(fillCap, dst.bytes - i), 0);
    }
    void run(const char *name, u32 x, u32 y, u32 z, std::initializer_list<Buffer *> buffers,
             array<u32, 4> pc = {}) {
        barrier();
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptors;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet ds;
        VK_OK(vkAllocateDescriptorSets(dev, &ai, &ds));
        VkDescriptorBufferInfo info[5] = {};
        VkWriteDescriptorSet wr[5] = {};
        u32 i = 0;
        for (auto b : buffers) {
            CHECK(i < 5);
            info[i] = {b->handle, 0, b->bytes};
            wr[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr[i].dstSet = ds;
            wr[i].dstBinding = i;
            wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            wr[i].pBufferInfo = &info[i];
            i++;
        }
        vkUpdateDescriptorSets(dev, i, wr, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes.at(name));
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc.data());
        CHECK(x <= 65535 && y <= 65535 && z <= 65535);
        vkCmdDispatch(cmd, x, y, z);
    }
    void timer() {
        if (timed)
            return;
        barrier();
        vkCmdResetQueryPool(cmd, queries, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 0);
        timed = true;
    }
    void submit(Buffer *result = nullptr, VkDeviceSize bytes = 0) {
        if (timed)
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
        if (result) {
            if (!bytes)
                bytes = result->bytes;
            CHECK(bytes <= result->bytes && bytes <= readback.bytes);
            bool direct = result == &readback;
            if (!direct) {
                barrier();
                VkBufferCopy region{0, 0, bytes};
                vkCmdCopyBuffer(cmd, result->handle, readback.handle, 1, &region);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = direct ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            auto stage = direct ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
            vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        recording = false;
        VK_OK(vkEndCommandBuffer(cmd));
        if (offset && !upload.coherent) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, upload.mem, 0,
                                   VK_WHOLE_SIZE};
            VK_OK(vkFlushMappedMemoryRanges(dev, 1, &mr));
        }
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VK_OK(vkResetFences(dev, 1, &fence));
        VK_OK(vkQueueSubmit(queue, 1, &si, fence));
    }
    void wait(void *dst = nullptr, size_t bytes = 0) {
        VK_OK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        if (timed) {
            u64 q[2];
            VK_OK(vkGetQueryPoolResults(dev, queries, 0, 2, sizeof(q), q, 8,
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            dispatchMs += double(q[1] - q[0]) * properties.limits.timestampPeriod * 1e-6;
        }
        if (!dst)
            return;
        if (!readback.coherent) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, readback.mem, 0,
                                   VK_WHOLE_SIZE};
            VK_OK(vkInvalidateMappedMemoryRanges(dev, 1, &mr));
        }
        memcpy(dst, readback.map, bytes);
    }
    template <class U> void finish(Buffer &b, Shared<U> &out) {
        CHECK(b.bytes == out.size());
        submit(&b);
        wait(out.p, out.size());
    }
#ifdef ARITY
    Gpu(const Dag &s, const vector<pcs::KeyMap> &keys) : shape(s), batches(K * s.blocks() / 256) {
        init();
        VkDeviceSize packed = VkDeviceSize(K) * s.stride() * 4;
        VkDeviceSize leaves = (VkDeviceSize(1) << s.bits) * (K / 256);
        for (auto buf : {&w, &v, &wt})
            alloc(*buf, packed);
        allocateOuter(keys, leaves);
        alloc(io, s.iosize() * sizeof(u16));
        alloc(constants, sizeof(RC));
        alloc(scratch, 4);
        alloc(values, 128ull << 20);
        alloc(imageBuf, 64ull << 20);
        static_assert(pcs::height[pcs::last] == 16384 && pcs::responseN == 23424);
        alloc(raw, VkDeviceSize(R) * H / 4);
        alloc(y, VkDeviceSize(R) * K * s.blocks() * 4);
        alloc(g, VkDeviceSize(K) * K * 4);
        alloc(alpha, VkDeviceSize(K) * T);
        alloc(z, VkDeviceSize(T) * s.blocks() * H * 4);
        alloc(vf, VkDeviceSize(T) * s.blocks() * H * 4);
        alloc(a, leaves * sizeof(Pair));
        alloc(b, a.bytes);
        alloc(mix, sizeof(F) * (2 * T + 3));
        alloc(point, sizeof(F));
        alloc(hamlut, 8192 * sizeof(F));
        alloc(partial, ((leaves + 511) / 512) * sizeof(Round));
        alloc(upload, 32ull << 20, true);
        alloc(readback, 32ull << 20, true);
        auto &key=*keys.front().b4;
        alloc(b4Key,key.compressed.size());
        alloc(b4Lut,key.lut.size());
        alloc(b4Tw,key.tw.size());
        alloc(b4Inv,key.tw.size());
        Shoup inv[512];
        for (int i = 0; i < 2; i++)
            std::copy_n(key.n[i].inv, 256, inv + i * 256);
        begin();
        send(constants, RC);
        vector<u32> byteKey(key.compressed.n);
        par(64, [&](int group) {
            for (int r = 0; r < L; r += 4)
                for (int h = 0; h < Rank; ++h)
                    for (int f = 0; f < 8; ++f) {
                        auto dst = &byteKey[(((group * (L / 4) + r / 4) * Rank + h) * 8 + f) * 4];
                        for (int j = 0; j < 4; ++j) {
                            u32 x = key.key[((group * L + r + j) * 8 + f) * Rank + h].w;
                            for (int b = 0; b < 4; ++b)
                                reinterpret_cast<u8 *>(dst + b)[j] = x >> (8 * b);
                        }
                    }
        });
        send(b4Key, byteKey.data());
        send(b4Lut, key.lut.p);
        send(b4Tw, key.tw.p);
        send(b4Inv, inv);
        submit();
        wait();
        for (int i = 0; i < pcs::last; ++i) {
            alloc(coeff[i], keys[i].a.size() * sizeof(u64));
            begin();
            send(coeff[i], keys[i].a.data());
            submit();
            wait();
        }
        for (int i = 1; i <= pcs::last; i++) {
            begin();
            send(keysGPU[i], keys[i].freq.data());
            submit();
            wait();
        }
    }
    void push(Buffer &b, const void *src, size_t n, size_t dst = 0) {
        CHECK(dst + n <= b.bytes && offset + n <= upload.bytes);
        memcpy(upload.map + offset, src, n);
        VkBufferCopy region{offset, dst, n};
        vkCmdCopyBuffer(cmd, upload.handle, b.handle, 1, &region);
        offset += n;
    }
#include "outer_gpu.inc"
    void traceDevice(const Statement &s) {
        begin();
        CHECK(s.pub.size() * sizeof(u16) == io.bytes);
        send(io, s.pub.data());
        clear(scratch);
        bool split = s.lanes == 16;
        timer();
        if (!split && size_t(s.m / 32) != s.stride()) {
            // Padding belongs to the proof. Zero the tail of every column.
            for (int i = 0; i < K; ++i) {
                size_t off = i * s.stride() + s.m / 32;
                for (auto buf : {&w, &v})
                    clearRange(*buf, off * 4, (s.stride() - s.m / 32) * 4);
            }
        }
        run(s.sim ? "TRACESIMON" : s.blake ? "TRACEBLAKE" : "TRACESHA", s.count() / 256, 1, 1,
            {&io, split ? &wt : &w, split ? &a : &v, &scratch, &constants},
            {u32(s.n), u32(s.lanes), u32(s.stride())});
        if (split)
            run("TRACEPACK", s.stride() / 256, K, 1, {&wt, &a, &w, &v},
                {u32(s.n / 2), u32(s.stride())});
        u32 bad;
        submit(&scratch);
        wait(&bad, sizeof(bad));
        require(!bad, "trace output");
    }
    void project(const Projection &j) {
        begin();
        send(raw, j.raw.p);
        clear(scratch);
        timer();
        u32 tail = (shape.m - (shape.blocks() - 1) * H) / 128;
        CHECK(tail && tail % 8 == 0 && shape.m % 128 == 0);
        // Dense blocks already occupy the full pitch. Keep those loads contiguous.
        run("BIN1", batches * 4, R / 32, 1, {&w, &raw, &y},
            {512, tail == 512 ? 1u : u32(shape.blocks()), tail});
        run("NORM", batches * 64, 1, 1, {&y, &scratch}, {batches * 256, B_proj_sq});
        u32 bad;
        submit(&scratch);
        wait(&bad, sizeof(bad));
        require(!bad, "projection norm");
    }
    void gram(int n, u32 *out, bool sliced) {
        begin();
        clear(g);
        timer();
        if (sliced)
            run("SLICE", u32(v.bytes / 16 / 256), 1, 1, {&v, &wt}, {u32(v.bytes / 8192)});
        u32 groups = n / 64, segments = n == 256 ? 128 : 16;
        run("GRAM", groups * (groups + 1) / 2, segments, 1, {sliced ? &wt : &v, sliced ? &wt : &v, &g},
            {u32(v.bytes / n / 16), segments, groups});
        if (!sliced) {
            submit();
            wait();
            return;
        }
        VkDeviceSize bytes = VkDeviceSize(n) * n * 4;
        submit(&g, bytes);
        wait(out, bytes);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++)
                out[i * n + j] = out[j * n + i];
    }
    void fold(const Fold &f, bool cone) {
        begin();
        if (!cone) {
            u32 packed[K / 4][T] = {};
            for (int i = 0; i < K; i++)
                for (int j = 0; j < T; j++)
                    packed[i / 4][j] |= u32(u8(f.alpha[i * T + j])) << (8 * (i % 4));
            send(alpha, packed);
        }
        if (!cone && shape.m < shape.blocks() * H)
            for (int j = 0; j < T; j++)
                clearRange(z, (size_t(j) * shape.blocks() * H + shape.m) * 4,
                           (shape.blocks() * H - shape.m) * 4);
        timer();
        run("FOLD", shape.m / 128, 1, 1, {cone ? &v : &w, &alpha, cone ? &vf : &z},
            {u32(shape.stride()), K, T, u32(shape.blocks() * H)});
        submit();
        wait();
    }
    F target(const Fold &f, const Mixer &m) {
        // The signed column weights are short host inputs. Both Gram
        // contractions, including the V6 term, read the resident triangle.
        array<Pair, K> weights;
        for (int j = 0; j < K; ++j)
            weights[j] = m.dot(&f.alpha[j * T]);
        begin();
        push(params, weights.data(), sizeof(weights));
        send(point, &m.gamma);
        timer();
        run("TARGET", K / 128, 1, 1, {&g, &params, &point, &values}, {K});
        array<F, K> result;
        submit(&values, sizeof(result));
        wait(result.data(), sizeof(result));
        F total{};
        for (auto x : result)
            total = total + x;
        return total;
    }
    void contract(const Mixer &m, F gamma) {
        array<F, 2 * T + 3> coeff{};
        for (int j = 0; j < T; ++j) {
            coeff[j] = m.a[j];
            coeff[T + j] = m.d[j];
            coeff[2 * T] = coeff[2 * T] + m.a[j].times(Zmax);
            coeff[2 * T + 1] = coeff[2 * T + 1] + m.d[j].times(Zmax);
        }
        coeff[2 * T + 2] = gamma;
        begin();
        send(mix, coeff.data());
        timer();
        run("MIX", (1u << shape.bits) / 256, 1, 1, {&vf, &mix, &a}, {u32(shape.m), Zmax, T, u32(shape.blocks() * H)});
        submit();
        wait();
    }
    void hamming(const F *table) {
        begin();
        send(hamlut, table);
        timer();
        run("HAMMING", (1u << shape.bits) / 256 * (K / 256), 1, 1, {&wt, &hamlut, &a},
            {u32(shape.blocks() * 256), u32(shape.stride() * K / 256), 1u << (shape.bits - 8)});
        submit();
        wait();
    }
    template <class Submit> Pair rounds(u32 len, Submit consume) {
        return linear(len, pcs::lg(len), consume).front();
    }
#else
    Gpu(const Key &k, const Projection &p)
        : m(p.m), rings(k.rings), tiles((rings + block - 1) / block), len(p.len) {
        init();
        alloc(upload, k.compressed.size() + k.lut.size() + k.tw.size(), true);
        alloc(readback, size_t(T) * m * 2, true);
        for (auto b : {&w, &v, &wt})
            alloc(*b, VkDeviceSize(m) * 32);
        alloc(key, k.compressed.size());
        alloc(lut, k.lut.size());
        alloc(tw, k.tw.size());
        alloc(part, size_t(tiles) * 2048 * K * 4);
        alloc(c, 2048 * K * 4);
        alloc(g, K * K * 4);
        alloc(y, K * K * 4);
        alloc(nz, p.nz.size());
        alloc(neg, p.neg.size());
        alloc(base, p.base.size());
        alloc(u, p.u.size());
        alloc(j2, p.j2.size());
        alloc(jmask, VkDeviceSize(K) * len);
        alloc(alpha, K * T);
        alloc(z, VkDeviceSize(T) * m * 2);
        size_t maxbuf = 0, sum = 0;
        for (auto b : all) {
            sum += b->bytes;
            maxbuf = std::max(maxbuf, size_t(b->bytes));
        }
        printf("ARENA buffers=%zu maxBytes=%zu sumBytes=%zu maxShared=9216\n", all.size(), maxbuf, sum);
        begin();
        send(key, k.compressed.p);
        send(lut, k.lut.p);
        send(tw, k.tw.p);
        submit();
        wait();
    }
    void startCommit(Shared<u32> &in) {
        begin();
        send(w, in.p);
        array<u32, 4> cfg = {rings, block, tiles, 0};
        run("SWIZZLE", rings / 32, 32, 1, {&w, &wt}, cfg);
        run("COMMIT", 32, 2, tiles, {&wt, &key, &lut, &tw, &part}, cfg);
        run("COMBINE", 2048, 1, 1, {&part, &c}, cfg);
        submit(&c);
    }
    void endCommit(Shared<u32> &out) { wait(out.p, out.size()); }
    void first(Projection &p) {
        begin();
        send(nz, p.nz.p);
        send(neg, p.neg.p);
        send(base, p.base.p);
        run("FIRST", 64, K * p.blocks / 4, 1, {&w, &nz, &neg, &base, &u});
        finish(u, p.u);
    }
    void second(Projection &p, Shared<i32> &out) {
        begin();
        send(j2, p.j2.p);
        clear(y);
        run("MASKS", len / 512, K, 1, {&j2, &jmask});
        run("SECOND", 32, 32, 12, {&u, &jmask, &y}, {len / 4, 12});
        finish(y, out);
    }
    void startGram(Shared<u32> &in) {
        begin();
        send(v, in.p);
        clear(g);
        run("GRAM", 528, 16, 1, {&v, &g}, {m / 32, 16});
        submit(&g);
    }
    void endGram(Shared<u32> &out) {
        wait(out.p, out.size());
        for (int a = 0; a < K; a++)
            for (int b = 0; b < a; b++)
                out[a * K + b] = out[b * K + a];
    }
    void fold(const Fold &f, bool cone, Shared<i16> &out) {
        begin();
        if (!cone) {
            u32 packed[64][T] = {};
            for (int i = 0; i < K; i++)
                for (int j = 0; j < T; j++)
                    packed[i / 4][j] |= u32(u8(f.alpha[i * T + j])) << (8 * (i % 4));
            send(alpha, packed);
        }
        run("FOLD", m / 128, 1, 1, {cone ? &v : &w, &alpha, &z}, {m / 32});
        finish(z, out);
    }
#endif
    ~Gpu() {
        VK_OK(vkDeviceWaitIdle(dev));
        for (auto b : all) {
            if (b->map)
                vkUnmapMemory(dev, b->mem);
            vkDestroyBuffer(dev, b->handle, nullptr);
            vkFreeMemory(dev, b->mem, nullptr);
        }
        for (auto &p : pipes)
            vkDestroyPipeline(dev, p.second, nullptr);
        vkDestroyDescriptorPool(dev, descriptors, nullptr);
        vkDestroyPipelineLayout(dev, pipeLayout, nullptr);
        vkDestroyDescriptorSetLayout(dev, layout, nullptr);
        vkDestroyQueryPool(dev, queries, nullptr);
        vkDestroyFence(dev, fence, nullptr);
        vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
};
