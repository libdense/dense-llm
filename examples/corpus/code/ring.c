/* Fixed-size ring of float vectors with power-of-two capacity. */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    RING_SLOTS = 128,
    RING_MASK = RING_SLOTS - 1
};

typedef struct {
    float *slots;      /* RING_SLOTS * width floats */
    size_t width;      /* floats per slot */
    uint32_t written;  /* total vectors written so far */
} ring_t;

static void ring_init(ring_t *r, float *storage, size_t width)
{
    r->slots = storage;
    r->width = width;
    r->written = 0;
}

static float *ring_slot(const ring_t *r, uint32_t position)
{
    return r->slots + (size_t)(position & RING_MASK) * r->width;
}

static void ring_push(ring_t *r, const float *v)
{
    memcpy(ring_slot(r, r->written), v, r->width * sizeof(float));
    r->written++;
}

static uint32_t ring_live(const ring_t *r)
{
    return r->written < RING_SLOTS ? r->written : RING_SLOTS;
}

/* Distance from the newest vector to the vector in slot s. */
static uint32_t ring_distance(const ring_t *r, uint32_t s)
{
    return (r->written - 1 - s) & RING_MASK;
}

/* Sum of the live vectors, each weighted by w[distance]. */
static void ring_weighted_sum(const ring_t *r, const float *w, float *out)
{
    uint32_t live = ring_live(r);
    memset(out, 0, r->width * sizeof(float));
    for (uint32_t s = 0; s < live; s++) {
        const float *v = r->slots + (size_t)s * r->width;
        float k = w[ring_distance(r, s)];
        for (size_t i = 0; i < r->width; i++)
            out[i] += k * v[i];
    }
}
