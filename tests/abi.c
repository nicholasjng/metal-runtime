#include "c_api.h"

int main(void) {
    uint32_t version = mr_abi_version();
    if (version >> 16 != MR_ABI_VERSION >> 16 || version < MR_ABI_VERSION) return 1;
    uint64_t need = MR_CAP_BLIT | MR_CAP_VIEWS | MR_CAP_PLANS | MR_CAP_POOLS | MR_CAP_COMPLETION |
                    MR_CAP_TUNING;
    return (mr_capabilities() & need) == need ? 0 : 2;
}
