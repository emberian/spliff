// Keep the BNNS descriptor ABI in the SDK. The graph API supersedes the
// filter API on macOS 15, but these calls also support older Apple Silicon.
#include <Accelerate/Accelerate.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
int spliff_bnns_i8(const int8_t *digits, const int8_t *weights, int32_t *sums,
                   size_t k, size_t n) {
    BNNSLayerParametersFullyConnected layer = {
        .i_desc = {.layout = BNNSDataLayoutVector, .size = {k},
                   .data_type = BNNSDataTypeInt8, .data_scale = 1},
        .w_desc = {.layout = BNNSDataLayoutRowMajorMatrix, .size = {k, n},
                   .data_type = BNNSDataTypeInt8, .data_scale = 1,
                   .data = (void *)weights},
        .o_desc = {.layout = BNNSDataLayoutVector, .size = {n},
                   .data_type = BNNSDataTypeInt32, .data_scale = 1},
        .activation = {.function = BNNSActivationFunctionIdentity},
    };
    BNNSFilter filter = BNNSFilterCreateLayerFullyConnected(&layer, NULL);
    if (!filter)
        return -1;
    int status = BNNSFilterApplyBatch(filter, 32, digits, k, sums, n);
    BNNSFilterDestroy(filter);
    return status;
}
#pragma clang diagnostic pop
