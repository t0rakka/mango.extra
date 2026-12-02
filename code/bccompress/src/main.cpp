/*
    bccompress workbench — file → TextureEncoder → sampleable VkImage → quad.

    Milestone 1: CPU BC encode (mango TextureCompression) on screen.
    Compute BC1 is stubbed; same API will light up when the backend lands.
*/
#define MANGO_IMPLEMENT_MAIN
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <mango/mango.hpp>
#include <mango/vulkan/vulkan.hpp>
#include <mango/vulkan/compiler.hpp>

#include "texture_encoder.hpp"

using namespace mango;
using namespace mango::image;
using namespace mango::vulkan;
using namespace bccompress;

namespace
{

    struct Args
    {
        std::string filename;
        std::string format = "bc1";
        int effort = 1;
        bool list = false;
        bool validate = false;
    };

    std::pair<int, int> windowSizeForImage(int width, int height, int maxExtent = 1280)
    {
        if (width <= 0 || height <= 0)
            return { 640, 480 };

        const float aspect = float(width) / float(height);
        int outW;
        int outH;
        if (width >= height)
        {
            outW = std::min(width, maxExtent);
            outH = int(std::lround(float(outW) / aspect));
        }
        else
        {
            outH = std::min(height, maxExtent);
            outW = int(std::lround(float(outH) * aspect));
        }
        return { std::max(outW, 64), std::max(outH, 64) };
    }

    void aspectFitViewport(VkExtent2D extent, int imageWidth, int imageHeight,
                           VkViewport& viewport, VkRect2D& scissor)
    {
        const float imageAspect = float(imageWidth) / float(imageHeight);
        const float windowAspect = float(extent.width) / float(extent.height);

        float vpW = float(extent.width);
        float vpH = float(extent.height);
        float vpX = 0.0f;
        float vpY = 0.0f;

        if (windowAspect > imageAspect)
        {
            vpW = float(extent.height) * imageAspect;
            vpX = (float(extent.width) - vpW) * 0.5f;
        }
        else if (windowAspect < imageAspect)
        {
            vpH = float(extent.width) / imageAspect;
            vpY = (float(extent.height) - vpH) * 0.5f;
        }

        viewport = { vpX, vpY, vpW, vpH, 0.0f, 1.0f };
        scissor =
        {
            .offset = { int32_t(std::floor(vpX)), int32_t(std::floor(vpY)) },
            .extent =
            {
                u32(std::max(1.0f, std::ceil(vpW))),
                u32(std::max(1.0f, std::ceil(vpH))),
            },
        };
    }

    static const char* g_vertexShader = R"(#version 450
    layout(location = 0) in vec2 inPosition;
    layout(location = 1) in vec2 inUV;
    layout(location = 0) out vec2 fragUV;
    void main()
    {
        gl_Position = vec4(inPosition, 0.0, 1.0);
        fragUV = inUV;
    }
)";

    static const char* g_fragmentShader = R"(#version 450
    layout(location = 0) in vec2 fragUV;
    layout(location = 0) out vec4 outColor;
    layout(binding = 0) uniform sampler2D uTexture;
    layout(binding = 1) uniform ExposureBlock { float exposure; } uExposure;
    void main()
    {
        vec2 uv = vec2(fragUV.x, 1.0 - fragUV.y);
        vec3 color = texture(uTexture, uv).rgb;
        float e = uExposure.exposure;
        if (e > 0.0)
            color = vec3(1.0) - exp(-color * e);
        outColor = vec4(color, 1.0);
    }
)";

    struct Vertex
    {
        float position[2];
        float uv[2];
    };

    class WorkbenchWindow : public VulkanWindow
    {
        std::unique_ptr<Bitmap> m_source;
        EncodeOptions m_options;
        std::string m_title_extra;

        EncodedTexture m_encoded;
        TextureEncoder* m_encoder = nullptr;

        VkShaderModule m_vertexShader = VK_NULL_HANDLE;
        VkShaderModule m_fragmentShader = VK_NULL_HANDLE;
        VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
        VkPipeline m_graphicsPipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout m_descriptorSetLayout = VK_NULL_HANDLE;
        VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
        VkDescriptorSet m_descriptorSet = VK_NULL_HANDLE;

        VkBuffer m_vertexBuffer = VK_NULL_HANDLE;
        VkDeviceMemory m_vertexMemory = VK_NULL_HANDLE;
        VkBuffer m_indexBuffer = VK_NULL_HANDLE;
        VkDeviceMemory m_indexMemory = VK_NULL_HANDLE;
        VkBuffer m_exposureBuffer = VK_NULL_HANDLE;
        VkDeviceMemory m_exposureMemory = VK_NULL_HANDLE;
        VkSampler m_sampler = VK_NULL_HANDLE;

        float m_exposure = 0.0f;
        bool m_ready = false;

        u32 findMemoryType(u32 typeBits, VkMemoryPropertyFlags props) const
        {
            VkPhysicalDeviceMemoryProperties memProps;
            vkGetPhysicalDeviceMemoryProperties(physicalDevice(), &memProps);
            for (u32 i = 0; i < memProps.memoryTypeCount; ++i)
            {
                if ((typeBits & (1u << i)) &&
                    (memProps.memoryTypes[i].propertyFlags & props) == props)
                    return i;
            }
            return 0;
        }

        void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                          VkMemoryPropertyFlags props,
                          VkBuffer& buffer, VkDeviceMemory& memory)
        {
            VkBufferCreateInfo info
            {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = size,
                .usage = usage,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            };
            vkCreateBuffer(device(), &info, nullptr, &buffer);
            VkMemoryRequirements req;
            vkGetBufferMemoryRequirements(device(), buffer, &req);
            VkMemoryAllocateInfo alloc
            {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = req.size,
                .memoryTypeIndex = findMemoryType(req.memoryTypeBits, props),
            };
            vkAllocateMemory(device(), &alloc, nullptr, &memory);
            vkBindBufferMemory(device(), buffer, memory, 0);
        }

        void createShaders()
        {
            Compiler compiler;
            Shader vs = compiler.compile(g_vertexShader, ShaderStage::Vertex);
            Shader fs = compiler.compile(g_fragmentShader, ShaderStage::Fragment);
            if (!vs || !fs)
            {
                printLine(Print::Error, "Shader compilation failed.");
                return;
            }
            m_vertexShader = Compiler::createShaderModule(device(), vs);
            m_fragmentShader = Compiler::createShaderModule(device(), fs);
        }

        void createGeometry()
        {
            const Vertex vertices[] =
            {
                { { -1.0f, -1.0f }, { 0.0f, 1.0f } },
                { {  1.0f, -1.0f }, { 1.0f, 1.0f } },
                { {  1.0f,  1.0f }, { 1.0f, 0.0f } },
                { { -1.0f,  1.0f }, { 0.0f, 0.0f } },
            };
            const u16 indices[] = { 0, 1, 2, 2, 3, 0 };

            createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                m_vertexBuffer, m_vertexMemory);
            createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                m_indexBuffer, m_indexMemory);
            createBuffer(sizeof(float), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                m_exposureBuffer, m_exposureMemory);

            void* data = nullptr;
            vkMapMemory(device(), m_vertexMemory, 0, sizeof(vertices), 0, &data);
            std::memcpy(data, vertices, sizeof(vertices));
            vkUnmapMemory(device(), m_vertexMemory);

            vkMapMemory(device(), m_indexMemory, 0, sizeof(indices), 0, &data);
            std::memcpy(data, indices, sizeof(indices));
            vkUnmapMemory(device(), m_indexMemory);

            vkMapMemory(device(), m_exposureMemory, 0, sizeof(float), 0, &data);
            std::memcpy(data, &m_exposure, sizeof(float));
            vkUnmapMemory(device(), m_exposureMemory);
        }

        void createDescriptors()
        {
            VkDescriptorSetLayoutBinding bindings[2] =
            {
                { 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
                { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr },
            };
            VkDescriptorSetLayoutCreateInfo layoutInfo
            {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                .bindingCount = 2,
                .pBindings = bindings,
            };
            vkCreateDescriptorSetLayout(device(), &layoutInfo, nullptr, &m_descriptorSetLayout);

            VkDescriptorPoolSize poolSizes[2] =
            {
                { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 },
                { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 },
            };
            VkDescriptorPoolCreateInfo poolInfo
            {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                .maxSets = 1,
                .poolSizeCount = 2,
                .pPoolSizes = poolSizes,
            };
            vkCreateDescriptorPool(device(), &poolInfo, nullptr, &m_descriptorPool);

            VkDescriptorSetAllocateInfo alloc
            {
                .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                .descriptorPool = m_descriptorPool,
                .descriptorSetCount = 1,
                .pSetLayouts = &m_descriptorSetLayout,
            };
            vkAllocateDescriptorSets(device(), &alloc, &m_descriptorSet);

            VkFormatProperties props {};
            vkGetPhysicalDeviceFormatProperties(physicalDevice(), m_encoded.format, &props);
            const bool linearOk =
                (props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;

            VkSamplerCreateInfo samplerInfo
            {
                .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                .magFilter = linearOk ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                .minFilter = linearOk ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
                .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                .maxLod = 1.0f,
            };
            vkCreateSampler(device(), &samplerInfo, nullptr, &m_sampler);

            VkDescriptorImageInfo imageInfo
            {
                .sampler = m_sampler,
                .imageView = m_encoded.view,
                .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            };
            VkDescriptorBufferInfo bufferInfo
            {
                .buffer = m_exposureBuffer,
                .offset = 0,
                .range = sizeof(float),
            };
            VkWriteDescriptorSet writes[2] =
            {
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = m_descriptorSet,
                    .dstBinding = 0,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                    .pImageInfo = &imageInfo,
                },
                {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = m_descriptorSet,
                    .dstBinding = 1,
                    .descriptorCount = 1,
                    .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                    .pBufferInfo = &bufferInfo,
                },
            };
            vkUpdateDescriptorSets(device(), 2, writes, 0, nullptr);
        }

        void createPipeline()
        {
            VkPipelineShaderStageCreateInfo stages[2] =
            {
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = m_vertexShader, .pName = "main" },
                { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = m_fragmentShader, .pName = "main" },
            };

            VkVertexInputBindingDescription binding { 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
            VkVertexInputAttributeDescription attrs[2] =
            {
                { 0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, position) },
                { 1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv) },
            };
            VkPipelineVertexInputStateCreateInfo vertexInput
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
                .vertexBindingDescriptionCount = 1,
                .pVertexBindingDescriptions = &binding,
                .vertexAttributeDescriptionCount = 2,
                .pVertexAttributeDescriptions = attrs,
            };
            VkPipelineInputAssemblyStateCreateInfo inputAssembly
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            };
            VkPipelineViewportStateCreateInfo viewportState
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                .viewportCount = 1,
                .scissorCount = 1,
            };
            VkPipelineRasterizationStateCreateInfo raster
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                .polygonMode = VK_POLYGON_MODE_FILL,
                .cullMode = VK_CULL_MODE_NONE,
                .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
                .lineWidth = 1.0f,
            };
            VkPipelineMultisampleStateCreateInfo multisample
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
            };
            VkPipelineColorBlendAttachmentState blendAttachment
            {
                .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
            };
            VkPipelineColorBlendStateCreateInfo blend
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                .attachmentCount = 1,
                .pAttachments = &blendAttachment,
            };
            VkDynamicState dynamicStates[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
            VkPipelineDynamicStateCreateInfo dynamic
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                .dynamicStateCount = 2,
                .pDynamicStates = dynamicStates,
            };

            VkPipelineLayoutCreateInfo layoutInfo
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount = 1,
                .pSetLayouts = &m_descriptorSetLayout,
            };
            vkCreatePipelineLayout(device(), &layoutInfo, nullptr, &m_pipelineLayout);

            VkFormat colorFormat = swapchain().getFormat();
            VkPipelineRenderingCreateInfo rendering
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                .colorAttachmentCount = 1,
                .pColorAttachmentFormats = &colorFormat,
            };

            VkGraphicsPipelineCreateInfo pipelineInfo
            {
                .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
                .pNext = &rendering,
                .stageCount = 2,
                .pStages = stages,
                .pVertexInputState = &vertexInput,
                .pInputAssemblyState = &inputAssembly,
                .pViewportState = &viewportState,
                .pRasterizationState = &raster,
                .pMultisampleState = &multisample,
                .pColorBlendState = &blend,
                .pDynamicState = &dynamic,
                .layout = m_pipelineLayout,
            };
            vkCreateGraphicsPipelines(device(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &m_graphicsPipeline);
        }

        void destroyResources()
        {
            if (device() == VK_NULL_HANDLE)
                return;

            vkDeviceWaitIdle(device());

            if (m_graphicsPipeline) vkDestroyPipeline(device(), m_graphicsPipeline, nullptr);
            if (m_pipelineLayout) vkDestroyPipelineLayout(device(), m_pipelineLayout, nullptr);
            if (m_descriptorPool) vkDestroyDescriptorPool(device(), m_descriptorPool, nullptr);
            if (m_descriptorSetLayout) vkDestroyDescriptorSetLayout(device(), m_descriptorSetLayout, nullptr);
            if (m_sampler) vkDestroySampler(device(), m_sampler, nullptr);
            if (m_vertexShader) vkDestroyShaderModule(device(), m_vertexShader, nullptr);
            if (m_fragmentShader) vkDestroyShaderModule(device(), m_fragmentShader, nullptr);

            if (m_vertexBuffer) vkDestroyBuffer(device(), m_vertexBuffer, nullptr);
            if (m_vertexMemory) vkFreeMemory(device(), m_vertexMemory, nullptr);
            if (m_indexBuffer) vkDestroyBuffer(device(), m_indexBuffer, nullptr);
            if (m_indexMemory) vkFreeMemory(device(), m_indexMemory, nullptr);
            if (m_exposureBuffer) vkDestroyBuffer(device(), m_exposureBuffer, nullptr);
            if (m_exposureMemory) vkFreeMemory(device(), m_exposureMemory, nullptr);

            if (m_encoder)
                m_encoder->destroy(m_encoded);

            delete m_encoder;
            m_encoder = nullptr;
            m_ready = false;
        }

        void recordCommandBuffer(VkCommandBuffer commandBuffer, u32 imageIndex, VkExtent2D extent)
        {
            vkResetCommandBuffer(commandBuffer, 0);
            VkCommandBufferBeginInfo begin { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            vkBeginCommandBuffer(commandBuffer, &begin);

            swapchain().transitionImageToColorAttachment(commandBuffer, imageIndex);

            VkRenderingAttachmentInfo colorAttachment
            {
                .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                .imageView = swapchain().getImageView(imageIndex),
                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .clearValue = { .color = {{ 0.05f, 0.05f, 0.08f, 1.0f }} },
            };
            VkRenderingInfo renderingInfo
            {
                .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                .renderArea = { .extent = extent },
                .layerCount = 1,
                .colorAttachmentCount = 1,
                .pColorAttachments = &colorAttachment,
            };
            vkCmdBeginRendering(commandBuffer, &renderingInfo);

            if (m_ready && m_graphicsPipeline)
            {
                vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_graphicsPipeline);
                VkViewport viewport {};
                VkRect2D scissor {};
                aspectFitViewport(extent, int(m_encoded.width), int(m_encoded.height), viewport, scissor);
                vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
                vkCmdSetScissor(commandBuffer, 0, 1, &scissor);
                vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    m_pipelineLayout, 0, 1, &m_descriptorSet, 0, nullptr);
                VkBuffer vbs[] = { m_vertexBuffer };
                VkDeviceSize offsets[] = { 0 };
                vkCmdBindVertexBuffers(commandBuffer, 0, 1, vbs, offsets);
                vkCmdBindIndexBuffer(commandBuffer, m_indexBuffer, 0, VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(commandBuffer, 6, 1, 0, 0, 0);
            }

            vkCmdEndRendering(commandBuffer);
            swapchain().transitionImageToPresent(commandBuffer, imageIndex);
            vkEndCommandBuffer(commandBuffer);
        }

    public:
        WorkbenchWindow(VulkanContext& context, int w, int h,
                        std::unique_ptr<Bitmap> source, EncodeOptions options, std::string titleExtra)
            : VulkanWindow(context, w, h, 0)
            , m_source(std::move(source))
            , m_options(options)
            , m_title_extra(std::move(titleExtra))
        {
            if (m_options.compression == TextureCompression::BC6H_UF16 ||
                m_options.compression == TextureCompression::BC6H_SF16)
            {
                m_exposure = 1.8f;
            }
        }

        void onDeviceReady() override
        {
            printLine("Device format availability:");
            for (const auto& cap : TextureEncoder::queryAll(physicalDevice()))
            {
                printLine("  {:5}  cpu={}  compute={}  sample={}  {}",
                    cap.name,
                    cap.encode_cpu ? "Y" : "n",
                    cap.encode_compute ? "Y" : "n",
                    cap.sample_gpu ? "Y" : "n",
                    getString(cap.vk_format));
            }

            m_encoder = new TextureEncoder(physicalDevice(), device(), graphicsQueue(), commandPool());

            printLine("Encoding {} ({} x {}) …",
                formatName(m_options.compression), m_source->width, m_source->height);

            m_encoded = m_encoder->encode(*m_source, m_options);
            if (!m_encoded.report.success)
            {
                printLine(Print::Error, "Encode failed: {}", m_encoded.report.error);
                requestQuit();
                return;
            }

            const auto& r = m_encoded.report;
            printLine("Encode OK: backend={}  {:.2f} ms  blocks={} KB  display={}",
                r.backend_name, r.encode_ms, r.block_bytes / 1024,
                r.display == DisplayPath::CompressedSample ? "compressed-sample" : "cpu-decode-upload");
            if (!r.warning.empty())
                printLine(Print::Warning, "{}", r.warning);

            setTitle(fmt::format("bccompress — {} [{}] {}",
                r.format_name, r.backend_name, m_title_extra));

            createShaders();
            createGeometry();
            createDescriptors();
            createPipeline();
            m_ready = true;

            printLine("Rendering. ESC quit, F fullscreen.");
        }

        ~WorkbenchWindow()
        {
            destroyResources();
        }

        void onFrame(const FrameInfo& info) override
        {
            MANGO_UNREFERENCED(info);
            auto frame = beginDraw();
            if (!frame)
                return;
            const VkExtent2D extent = swapchainExtent();
            VkCommandBuffer cmd = commandBuffer(frame.imageIndex());
            recordCommandBuffer(cmd, frame.imageIndex(), extent);
            frame.submitAndPresent(graphicsQueue(), cmd);
        }

        void onKeyPress(Keycode code, u32 mask) override
        {
            MANGO_UNREFERENCED(mask);
            if (code == KEYCODE_ESC)
                requestQuit();
            else if (code == KEYCODE_F)
                toggleFullscreen();
        }
    };

    void printCaps(VkPhysicalDevice physical)
    {
        printLine("format  cpu  compute  sample  vkFormat");
        printLine("------  ---  -------  ------  --------");
        for (const auto& cap : TextureEncoder::queryAll(physical))
        {
            printLine("{:6}  {:3}  {:7}  {:6}  {}",
                cap.name,
                cap.encode_cpu ? "Y" : "n",
                cap.encode_compute ? "Y" : "n",
                cap.sample_gpu ? "Y" : "n",
                getString(cap.vk_format));
        }
    }

} // namespace

int mangoMain(const CommandLine& commands)
{
    Args args;

    commands.usage("[options] <image>");
    commands.option("--format", "bc1|bc1a|bc2|bc3|bc4|bc5|bc6h|bc7 (default: bc1)",
        [&](std::string_view value) { args.format = std::string(value); });
    commands.option("--effort", "encode effort 0..9 (reserved for backends)",
        [&](std::string_view value) { args.effort = int(std::strtol(std::string(value).c_str(), nullptr, 10)); });
    commands.flag("--list", "list BC format availability (needs a window/device) and exit",
        [&]() { args.list = true; });
    commands.flag("--validate", "enable Vulkan validation",
        [&]() { args.validate = true; });
    commands.positional([&](std::string_view token) { args.filename = std::string(token); });

    if (!commands.parse())
        return 1;

    if (!args.list && args.filename.empty())
    {
        commands.printHelp();
        printLine("");
        printLine("Encode RGBA → BC via TextureEncoder (CPU today), upload VkImage, render a quad.");
        printLine("Example:  bccompress --format bc1 photo.png");
        return 1;
    }

    const u32 compression = compressionFromName(args.format);
    if (!args.list && compression == TextureCompression::NONE)
    {
        printLine(Print::Error, "Unknown --format '{}'.", args.format);
        return 1;
    }

    try
    {
        std::vector<const char*> enabledLayers;
        if (args.validate)
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");

        std::vector<const char*> enabledExtensions = requiredSurfaceExtensions();
        InstanceExtensionProperties instanceExtensionProperties;
        if (instanceExtensionProperties.contains(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME))
            enabledExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);

        VkApplicationInfo applicationInfo
        {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "bccompress",
            .applicationVersion = 1,
            .pEngineName = "mango",
            .engineVersion = 1,
            .apiVersion = VK_MAKE_VERSION(1, 3, 0),
        };

        Instance instance(applicationInfo, enabledLayers, enabledExtensions);

        if (args.list)
        {
            u32 count = 0;
            vkEnumeratePhysicalDevices(instance, &count, nullptr);
            if (!count)
            {
                printLine(Print::Error, "No Vulkan physical devices.");
                return 1;
            }
            std::vector<VkPhysicalDevice> devices(count);
            vkEnumeratePhysicalDevices(instance, &count, devices.data());
            printCaps(devices[0]);
            return 0;
        }

        VulkanContext context(instance);

        auto bitmap = std::make_unique<Bitmap>(
            args.filename, Format(32, Format::UNORM, Format::RGBA, 8, 8, 8, 8));
        if (!bitmap->image)
        {
            printLine(Print::Error, "Failed to load '{}'.", args.filename);
            return 1;
        }

        EncodeOptions options;
        options.compression = compression;
        options.effort = args.effort;
        options.prefer_compute = true;

        std::unique_ptr<Bitmap> encodeSource;
        if (compression == TextureCompression::BC6H_UF16 ||
            compression == TextureCompression::BC6H_SF16)
        {
            encodeSource = std::make_unique<Bitmap>(
                bitmap->width, bitmap->height,
                Format(128, Format::FLOAT32, Format::RGBA, 32, 32, 32, 32));
            encodeSource->blit(0, 0, *bitmap);
        }
        else
        {
            encodeSource = std::move(bitmap);
        }

        auto [ww, wh] = windowSizeForImage(encodeSource->width, encodeSource->height);
        std::string title = args.filename;
        if (auto slash = title.find_last_of("/\\"); slash != std::string::npos)
            title = title.substr(slash + 1);

        WorkbenchWindow window(context, ww, wh, std::move(encodeSource), options, title);
        if (!window.isDeviceReady())
        {
            printLine(Print::Error, "Vulkan device/swapchain setup failed (check MoltenVK / GPU drivers).");
            return 1;
        }

        EventLoopConfig config;
        config.mode = FrameMode::Continuous;
        config.trackDisplayRefreshRate = true;
        config.waitForFrame = true;

        EventLoop loop;
        loop.attach(window, config);
        loop.run();
    }
    catch (Exception& e)
    {
        printLine(Print::Error, "{}", e.what());
        return 1;
    }

    return 0;
}
