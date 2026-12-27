// A check of the conversions of 8-bit floats in Ada's instructions, for the tests.

#include "../fp8.cuh"

// Floats that a thread of `e4m3_differs` converts.
constexpr uint32_t CHECKED = 1 << 12;

// Block of 256 threads of 4,096: converts every f32 by `E4m3InHardware` and by `E4m3InSteps`, alone and as each of two.
// Adds to `found` how many numbers give another value, how many another code or value of it, and how many NaN a number;
// its last is the least bits of a float that differs.
extern "C" __global__ void __launch_bounds__(256) e4m3_differs(uint32_t* found) {
    const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * CHECKED;
    uint32_t values = 0, codes = 0, numbers = 0, least = ~0u;
    for (uint32_t i = 0; i < CHECKED; ++i) {
        const uint32_t bits = first + i;
        const float x = __uint_as_float(bits), other = __uint_as_float(~bits);
        const float want = E4m3InSteps::nearest(E4m3InSteps::within(x));
        const float alone = E4m3InHardware::nearest(E4m3InHardware::within(x));
        float eight[4][2] = {{x, other}};
        E4m3InHardware::round_eight(eight, 1.0f, 1.0f);
        const float(&two)[2] = eight[0];
        const float beside = E4m3InSteps::nearest(E4m3InSteps::within(other));
        bool value = !isnan(other) && __float_as_uint(two[1]) != __float_as_uint(beside), code = false, number = false;
        if (isnan(x)) {
            number = !isnan(alone) || !isnan(two[0]);
        } else {
            value = value || __float_as_uint(alone) != __float_as_uint(want) ||
                    __float_as_uint(two[0]) != __float_as_uint(want);
            const unsigned own = E4m3InHardware::code(fabsf(want));
            code = own != E4m3InSteps::code(fabsf(want)) || E4m3InHardware::value(own) != fabsf(want) ||
                   __half2float(E4m3InHardware::half(own)) != fabsf(want) ||
                   E4m3InSteps::value(own) != fabsf(want) || __half2float(E4m3InSteps::half(own)) != fabsf(want);
        }
        values += value;
        codes += code;
        numbers += number;
        least = value || code || number ? min(least, bits) : least;
    }
    atomicAdd(&found[0], values);
    atomicAdd(&found[1], codes);
    atomicAdd(&found[2], numbers);
    atomicMin(&found[3], least);
}
