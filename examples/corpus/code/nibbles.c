/* Pack and unpack signed 4-bit values, two per byte, low nibble first. */

#include <stddef.h>
#include <stdint.h>

enum {
    NIBBLE_MIN = -7,
    NIBBLE_MAX = 7
};

/* Returns 0 on success, -1 if a value is out of range or n is odd. */
static int nibbles_pack(const int8_t *values, size_t n, uint8_t *out)
{
    if (n % 2)
        return -1;
    for (size_t i = 0; i < n; i += 2) {
        int8_t a = values[i], b = values[i + 1];
        if (a < NIBBLE_MIN || a > NIBBLE_MAX || b < NIBBLE_MIN || b > NIBBLE_MAX)
            return -1;
        out[i / 2] = (uint8_t)((a & 15) | ((b & 15) << 4));
    }
    return 0;
}

static void nibbles_unpack(const uint8_t *in, size_t n, float scale, float *out)
{
    for (size_t i = 0; i < n / 2; i++) {
        int32_t b = (int8_t)in[i];
        int32_t low = (int32_t)((uint32_t)b << 28) >> 28;
        int32_t high = b >> 4;
        out[2 * i] = scale * (float)low;
        out[2 * i + 1] = scale * (float)high;
    }
}

/* Mean of |values|, the base of the quantization step. */
static float nibbles_mean_abs(const float *w, size_t n)
{
    double sum = 0.0;
    for (size_t i = 0; i < n; i++)
        sum += w[i] < 0 ? -w[i] : w[i];
    return n ? (float)(sum / (double)n) : 0.0f;
}

static int8_t nibbles_round(float w, float step)
{
    float q = w / step;
    int32_t r = (int32_t)(q < 0 ? q - 0.5f : q + 0.5f);
    if (r < NIBBLE_MIN)
        r = NIBBLE_MIN;
    if (r > NIBBLE_MAX)
        r = NIBBLE_MAX;
    return (int8_t)r;
}
