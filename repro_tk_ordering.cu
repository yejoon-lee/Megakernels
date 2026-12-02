#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static constexpr int PAYLOAD_VECS = 16; // 256 bytes (2x 128B cache lines)
static constexpr int NUM_ITERS = 200000;
static constexpr uint32_t IMPOSSIBLE_VAL = 0x80000001u;

struct Mismatch {
    int iter;
    uint32_t expected;
    uint32_t observed;
    int vec_idx;
};

struct alignas(128) SharedState {
    alignas(128) uint4 payload[PAYLOAD_VECS];
    alignas(128) int bar_flag;
    alignas(128) int ready_flag;
    alignas(128) int smid_prod;
    alignas(128) int smid_cons;
    alignas(128) int consumer_claimed;
    alignas(128) unsigned long long stale_iters;
    alignas(128) unsigned long long stale_words;
    alignas(128) int mismatch_count;
    Mismatch mismatches[8];
};

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t ret;
    asm volatile("mov.u32 %0, %smid;" : "=r"(ret));
    return ret;
}

__device__ __forceinline__ uint4 ldg_v4_weak(const uint4 *ptr) {
    uint4 val;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(ptr));
    return val;
}

__device__ __forceinline__ void stg_v4_weak(uint4 *ptr, const uint4 &val) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}

template <bool ORDERED, bool USE_NANOSLEEP>
__global__ void tk_ordering_repro_kernel(SharedState *s, int num_iters,
                                         uint32_t impossible_val) {
    if (threadIdx.x != 0) {
        return;
    }

    uint32_t my_smid = get_smid();
    bool is_producer = (blockIdx.x == 0);
    bool is_consumer = false;

    if (is_producer) {
        atomicExch(&s->smid_prod, static_cast<int>(my_smid) + 1);
    } else {
        int prod_plus1;
        while ((prod_plus1 = *(volatile int *)&s->smid_prod) == 0) {
        }
        uint32_t prod_smid = static_cast<uint32_t>(prod_plus1 - 1);
        if (my_smid != prod_smid) {
            if (atomicCAS(&s->consumer_claimed, 0, 1) == 0) {
                is_consumer = true;
                atomicExch(&s->smid_cons, static_cast<int>(my_smid) + 1);
            }
        }
        if (!is_consumer) {
            return;
        }
    }

    if (is_producer) {
        for (int iter = 1; iter <= num_iters; ++iter) {
            // Reverse handshake: wait until consumer finishes reading iter - 1.
            while (*(volatile int *)&s->ready_flag < iter) {
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");

            uint32_t v = static_cast<uint32_t>(iter);
            uint4 wval = make_uint4(v, v, v, v);
#pragma unroll
            for (int i = 0; i < PAYLOAD_VECS; ++i) {
                stg_v4_weak(&s->payload[i], wval);
            }

            if constexpr (ORDERED) {
                asm volatile("fence.release.gpu;" ::: "memory");
            }

            // Exact TK producer signal: plain relaxed atomicAdd on barrier counter.
            atomicAdd(&s->bar_flag, 1);
        }
    } else {
        // Pre-warm consumer L1 cache with initial payload (0) before iteration 1,
        // simulating buffer reuse across layers/steps.
        uint32_t warmup_acc = 0;
#pragma unroll
        for (int i = 0; i < PAYLOAD_VECS; ++i) {
            uint4 r = ldg_v4_weak(&s->payload[i]);
            warmup_acc ^= (r.x ^ r.y ^ r.z ^ r.w) + static_cast<uint32_t>(i);
        }
        int init_inc = (warmup_acc == impossible_val) ? 2 : 1;
        atomicAdd(&s->ready_flag, init_inc);

        unsigned long long local_stale_iters = 0;
        unsigned long long local_stale_words = 0;

        for (int iter = 1; iter <= num_iters; ++iter) {
            // Exact TK consumer wait: volatile load polling (with optional __nanosleep(1)).
            while (*(volatile int *)&s->bar_flag < iter) {
                if constexpr (USE_NANOSLEEP) {
                    __nanosleep(1);
                }
            }

            if constexpr (ORDERED) {
                asm volatile("fence.acquire.gpu;" ::: "memory");
            }

            uint32_t expected = static_cast<uint32_t>(iter);
            uint32_t acc = 0;
            bool iter_stale = false;

#pragma unroll
            for (int i = 0; i < PAYLOAD_VECS; ++i) {
                uint4 r = ldg_v4_weak(&s->payload[i]);
                acc ^= (r.x ^ r.y ^ r.z ^ r.w) + static_cast<uint32_t>(i);

                int bad = (r.x != expected) + (r.y != expected) +
                          (r.z != expected) + (r.w != expected);
                if (bad > 0) {
                    if (!iter_stale) {
                        int slot = atomicAdd(&s->mismatch_count, 1);
                        if (slot < 8) {
                            uint32_t obs = (r.x != expected) ? r.x
                                         : (r.y != expected) ? r.y
                                         : (r.z != expected) ? r.z
                                                             : r.w;
                            s->mismatches[slot] = {iter, expected, obs, i};
                        }
                    }
                    iter_stale = true;
                    local_stale_words += static_cast<unsigned long long>(bad);
                }
            }

            if (iter_stale) {
                local_stale_iters++;
            }

            // Data-dependent reverse handshake without any GPU fence on consumer,
            // so we do not flush consumer's L1 cache.
            int inc = (acc == impossible_val) ? 2 : 1;
            atomicAdd(&s->ready_flag, inc);
        }

        s->stale_iters = local_stale_iters;
        s->stale_words = local_stale_words;
    }
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

template <bool ORDERED, bool USE_NANOSLEEP>
static void run_case(const char *label, SharedState *d_state, SharedState *h_state,
                     unsigned long long &out_stale_iters) {
    CUDA_CHECK(cudaMemset(d_state, 0, sizeof(SharedState)));
    tk_ordering_repro_kernel<ORDERED, USE_NANOSLEEP>
        <<<32, 32>>>(d_state, NUM_ITERS, IMPOSSIBLE_VAL);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_state, d_state, sizeof(SharedState),
                          cudaMemcpyDeviceToHost));

    if (h_state->smid_prod == 0 || h_state->smid_cons == 0) {
        std::fprintf(stderr, "[%s] Failed to assign producer/consumer SMs!\n",
                     label);
        std::exit(2);
    }
    int sm_prod = h_state->smid_prod - 1;
    int sm_cons = h_state->smid_cons - 1;
    if (sm_prod == sm_cons) {
        std::fprintf(stderr, "[%s] Producer and consumer ran on same SM %d!\n",
                     label, sm_prod);
        std::exit(2);
    }

    double pct = 100.0 * static_cast<double>(h_state->stale_iters) /
                 static_cast<double>(NUM_ITERS);
    std::printf("%-34s | prod SM=%3d, cons SM=%3d | iters=%d | stale_iters=%llu (%.2f%%) | stale_words=%llu\n",
                label, sm_prod, sm_cons, NUM_ITERS, h_state->stale_iters, pct,
                h_state->stale_words);

    int shown = h_state->mismatch_count < 3 ? h_state->mismatch_count : 3;
    for (int i = 0; i < shown; ++i) {
        const auto &m = h_state->mismatches[i];
        std::printf("    sample[%d]: iter=%d vec=%d expected=%u observed=%u\n",
                    i, m.iter, m.vec_idx, m.expected, m.observed);
    }
    out_stale_iters = h_state->stale_iters;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SMs=%d, cc=%d.%d)\n", prop.name,
                prop.multiProcessorCount, prop.major, prop.minor);

    SharedState *d_state = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, sizeof(SharedState)));
    SharedState h_state{};

    unsigned long long r_tight = 0, r_sleep = 0, o_tight = 0, o_sleep = 0;
    run_case<false, false>("Relaxed (TK, tight spin)", d_state, &h_state, r_tight);
    run_case<false, true>("Relaxed (TK, __nanosleep(1))", d_state, &h_state, r_sleep);
    run_case<true, false>("Ordered (fence.gpu, tight spin)", d_state, &h_state, o_tight);
    run_case<true, true>("Ordered (fence.gpu, __nanosleep(1))", d_state, &h_state, o_sleep);

    CUDA_CHECK(cudaFree(d_state));

    if ((r_tight == 0 && r_sleep == 0) || o_tight != 0 || o_sleep != 0) {
        return 1;
    }
    return 0;
}
