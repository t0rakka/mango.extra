#include "bc1_compute.hpp"

namespace bccompress
{

    Bc1ComputeAvailability queryBc1Compute(VkPhysicalDevice /*physicalDevice*/)
    {
        // Future: check subgroup size, storage buffer limits, maybe a probe
        // pipeline. For now the backend is explicitly absent.
        return {};
    }

} // namespace bccompress
