// Runs the pick of OpenCL's route.h on the host, a CPU thread for each thread of a block of 256: for each token on
// stdin, its Score and the logits of 256 experts, prints the 8 experts picked.

#include <float.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <tgmath.h>

#define THREADS 256
#define USED 8

typedef unsigned uint;
typedef struct {
    float x, y;
} float2;

#define __global
#define __local
#define min(a, b) ((a) < (b) ? (a) : (b))

static _Thread_local int threadIdx_x;
static pthread_barrier_t block, warps[THREADS / 32];
static float lanes[THREADS];

static void syncthreads(void) { pthread_barrier_wait(&block); }

// `value` in lane `lane` of the thread's warp.
static float shfl_f(float value, int lane) {
    pthread_barrier_t* warp = &warps[threadIdx_x / 32];
    lanes[threadIdx_x] = value;
    pthread_barrier_wait(warp);
    const float got = lanes[threadIdx_x / 32 * 32 + lane];
    pthread_barrier_wait(warp);
    return got;
}

static float warp_sum(float value) {
    float sum = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
        sum += shfl_f(value, lane);
    }
    return sum;
}

static float warp_max(float value) {
    float most = -INFINITY;
    for (int lane = 0; lane < 32; ++lane) {
        most = fmax(most, shfl_f(value, lane));
    }
    return most;
}

static float ldcg_f(const float* at) { return *at; }
static float sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }
static float2 float2_of(float x, float y) { return (float2){x, y}; }

static float as_float(int bits) {
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static int as_int(float value) {
    int bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

#include "route.h"

static struct {
    uint32_t score;
    float logits[THREADS];
} token;
static float bias[THREADS], weights[USED];
static uint ids[USED];
static size_t tokens;
static struct RouteShared shared;

static void* routed(void* thread) {
    threadIdx_x = (int)(intptr_t)thread;
    for (;;) {
        if (threadIdx_x == 0) {
            tokens = fread(&token, sizeof token, 1, stdin);
        }
        syncthreads();
        if (tokens == 0) {
            return NULL;
        }
        route_token(token.logits, bias, ids, weights, THREADS, USED, 1, 1.0f, (int)token.score, THREADS, &shared);
        syncthreads();
        for (int pick = 0; threadIdx_x == 0 && pick < USED; ++pick) {
            printf("%u\n", ids[pick]);
        }
    }
}

int main(void) {
    pthread_barrier_init(&block, NULL, THREADS);
    for (int warp = 0; warp < THREADS / 32; ++warp) {
        pthread_barrier_init(&warps[warp], NULL, 32);
    }
    pthread_t threads[THREADS];
    for (intptr_t i = 0; i < THREADS; ++i) {
        if (pthread_create(&threads[i], NULL, routed, (void*)i) != 0) {
            return 1;
        }
    }
    for (int i = 0; i < THREADS; ++i) {
        pthread_join(threads[i], NULL);
    }
    return 0;
}
