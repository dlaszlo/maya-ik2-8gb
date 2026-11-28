// src/ik2/ik2_main.cu - maya-ik2: Inkling 2 (thinkingmachines/Inkling-2-Small, 594B / ~17B active) on one or two
// GPUs, from an `inkling2` GGUF in llama.cpp PR #32187's layout (docs/INKLING2.md; unsloth/Inkling-2-Small-GGUF's
// files: NVFP4, IQ3_XXS / IQ4_XS and Q*_K experts).
//
//   * The dense weights (attention, router, head) decoded once to FP16 in VRAM (the router in F32); cuBLAS' FP16 GEMMs
//     with F32 sums.  The attention (relative bias, sinks, sliding window, L2 clips) fused: an mma.sync kernel, and a
//     wgmma one on Hopper (sm_90a); the KV cache in FP16 (IK2_KV=fp8: E4M3).
//   * The routed experts as the GGUF holds them, all in pinned host memory (~323 GiB for UD-Q4_K_XL), and a cache of
//     them in VRAM (--cache-gb, at most what the GPU has room for).  A prompt goes through layer by layer in passes of
//     up to 16384 tokens, so each pass streams every expert it misses once, the next layer's prefetched while this one
//     runs; a scan-resistant eviction keeps a pass from flushing the cache.  IK2_WARM fills the cache at load with the
//     experts tokens pick most (a profile written with IK2_POP_OUT).
//   * Decode a token at a time; with IK2_CPU=1 a missing expert is computed on the CPU (AVX-512) when that is sooner
//     than its copy.  Two GPUs (--gpus 2): IK2_EP=1 deals each layer's experts to both (expert parallel - each with its
//     own cache and PCIe link), else the layers are split between them.
//
//   maya-ik2 --model FIRST-SHARD.gguf --serve [--max-context 262144] [--cache-gb 60] [--gpus 1] [--threads 8]
//            [--eos a,b]
//   maya-ik2 --model FIRST-SHARD.gguf --tokens 1,2,3|@FILE [--gen N] [--chunk 2048] [--dump DIR]
// --serve: Maya's engine protocol on stdin / stdout (serve/server.py's StrataEngine: INFO / READY, GEN, PP, T, DONE,
// STOP); --serve-ik2 the older @-line one.  --dump: each layer's output (blk.L.out) and the log-probabilities of every
// prompt position, F32 raw files ([T][C], [T][n_vocab]) - what tools/ik2_compare.py holds against ref/inkling2.py's
// seams.  Settings (IK2_*): docs/SETTINGS.md.
#include "ik2_cpu.hpp"
#include "ik2_cache_policy.hpp"
#include "ik2_cpu_deep.hpp"
#include "ik2_draft.hpp"
#include "ik2_kernels.cuh"
#include "ik2_spec_ctl.hpp"
#include "ik2_sample_tail.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <array>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sched.h>
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
static inline cudaError_t memPrefetchAsyncCompat(const void* devPtr, size_t count, int dstDevice, cudaStream_t stream = 0) {
    cudaMemLocation loc{};
    if (dstDevice < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = dstDevice;
    }
    return cudaMemPrefetchAsync(devPtr, count, loc, 0, stream);
}
#define cudaMemPrefetchAsync memPrefetchAsyncCompat

static inline cudaError_t memAdviseCompat(const void* devPtr, size_t count, cudaMemoryAdvise advice, int device) {
    cudaMemLocation loc{};
    if (device < 0) {
        loc.type = cudaMemLocationTypeHost;
        loc.id = 0;
    } else {
        loc.type = cudaMemLocationTypeDevice;
        loc.id = device;
    }
    return cudaMemAdvise(devPtr, count, advice, loc);
}
#define cudaMemAdvise memAdviseCompat
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <set>
#include <functional>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <memory>
#include <string>
#include <thread>
#include <csignal>
#include <iostream>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace k = ik2::k;

#define CU(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "maya-ik2: %s: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)
#define CB(x)                                                                                              \
    do {                                                                                                   \
        cublasStatus_t e_ = (x);                                                                           \
        if (e_ != CUBLAS_STATUS_SUCCESS) {                                                                 \
            std::fprintf(stderr, "maya-ik2: %s: cuBLAS status %d (line %d)\n", #x, (int) e_, __LINE__);    \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

[[noreturn]] void die(const std::string& m) {
    std::fprintf(stderr, "maya-ik2: %s\n", m.c_str());
    std::exit(1);
}

std::string fmt_gib(size_t b) {
    char m[32];
    std::snprintf(m, sizeof m, "%.2f GiB", b / 1073741824.0);
    return m;
}
std::string g_fit_hint;   // the start's note when the experts did not fit, for the late check
bool g_serve_note = false;   // --serve (Maya's protocol): notes also as NOTE lines, which serve/server.py prints
// a line for the log, and under --serve the same as a NOTE (the server relays NOTE, INFO and VRAM lines only)
void note(const std::string& m) {
    std::printf("%s\n", m.c_str());
    if (g_serve_note) std::printf("NOTE maya-ik2: %s\n", m.c_str());
    std::fflush(stdout);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- the files

struct Shards {
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::vector<std::string> paths;
    std::map<std::string, std::pair<int, const strata::TensorInfo*>> by_name;

    explicit Shards(const std::string& first) {
        std::vector<std::string> ps{first};
        const size_t at = first.find("-00001-of-");
        if (at != std::string::npos) {
            const int n = std::atoi(first.c_str() + at + 10);
            for (int i = 2; i <= n; ++i) {
                char num[16];
                std::snprintf(num, sizeof num, "%05d", i);
                std::string p = first;
                p.replace(at + 1, 5, num);
                ps.push_back(p);
            }
        }
        for (const auto& p : ps) {
            files.emplace_back(new strata::GgufFile(p));
            paths.push_back(p);
            for (const auto& t : files.back()->tensors()) by_name[t.name] = {(int) files.size() - 1, &t};
        }
    }
    const strata::TensorInfo* info(const std::string& n) const {
        auto it = by_name.find(n);
        return it == by_name.end() ? nullptr : it->second.second;
    }
    // (measurement) IK2_X_DENSE4=attn|head|all: the attention's / the output head's Q8_0 matrices with their values
    // rounded to 16 levels a block of 32 (as Q4_0 would hold them) - what a 4-bit copy would compute.  The bytes stay
    // Q8_0: this measures the quality, not the speed.
    const uint8_t* data(const std::string& n) const {
        auto it = by_name.find(n);
        if (it == by_name.end()) die("no tensor " + n);
        const uint8_t* p = files[it->second.first]->tensor_data(*it->second.second);
        static const char* x4 = getenv("IK2_X_DENSE4");
        if (!x4) return p;
        const auto& t = *it->second.second;
        const std::string sel = x4;
        const bool head = n == "output.weight";
        bool attn = false;
        for (const char* suf : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_gate.weight",
                                ".attn_output.weight", ".attn_rel.weight"})
            attn = attn || (n.size() > std::strlen(suf) && n.compare(n.size() - std::strlen(suf), std::string::npos, suf) == 0);
        if ((int) t.type != 8 || !((attn && sel != "head") || (head && sel != "attn"))) return p;
        static std::map<std::string, std::vector<uint8_t>> copies;
        auto& c = copies[n];
        if (c.empty()) {
            const size_t nblk = t.elements() / 32;
            c.assign(p, p + nblk * 34);
            // IK2_X_DENSE4_NV=1: the values as NVFP4 would hold them instead (a scale every 16 values, the levels
            // 0 1 2 3 4 6 8 12 times it, the scale of the least squared error at and below the largest value / 12)
            static const bool nv = getenv("IK2_X_DENSE4_NV") && std::atoi(getenv("IK2_X_DENSE4_NV"));
            for (size_t sub = 0; nv && sub < nblk * 2; ++sub) {
                static const float lv[8] = {0, 1, 2, 3, 4, 6, 8, 12};
                int8_t* q = (int8_t*) (c.data() + (sub / 2) * 34 + 2 + (sub & 1) * 16);
                int m = 0;
                for (int i = 0; i < 16; ++i) m = std::max(m, std::abs((int) q[i]));
                if (!m) continue;
                float best_e = -1.0f;
                int8_t best[16] = {};
                for (int kk = 0; kk <= 6; ++kk) {
                    const float sc = m / 12.0f * std::exp2(-kk / 8.0f);
                    float e = 0.0f;
                    int8_t r[16];
                    for (int i = 0; i < 16; ++i) {
                        const float x = std::fabs((float) q[i]) / sc;
                        const int li = x < 3.5f ? (int) (x + 0.5f) : x < 5.0f ? 4 : x < 7.0f ? 5 : x < 10.0f ? 6 : 7;
                        const float y = lv[li] * sc;
                        e += (y - std::fabs((float) q[i])) * (y - std::fabs((float) q[i]));
                        r[i] = (int8_t) std::clamp((int) std::lround(q[i] < 0 ? -y : y), -127, 127);
                    }
                    if (best_e < 0 || e < best_e) best_e = e, std::memcpy(best, r, 16);
                }
                std::memcpy(q, best, 16);
            }
            for (size_t bl = 0; !nv && bl < nblk; ++bl) {
                int8_t* q = (int8_t*) (c.data() + bl * 34 + 2);
                int m = 0, at = 0;
                for (int i = 0; i < 32; ++i)
                    if (std::abs((int) q[i]) > m) m = std::abs((int) q[i]), at = i;
                if (!m) continue;
                const float step = q[at] < 0 ? m / 8.0f : m / 7.0f;
                for (int i = 0; i < 32; ++i) {
                    const int v = std::clamp((int) std::lround(q[i] / step), -8, 7);
                    q[i] = (int8_t) std::clamp((int) std::lround(v * step), -127, 127);
                }
            }
        }
        return c.data();
    }
    uint64_t file_offset(const std::string& n) const {
        auto it = by_name.find(n);
        return files[it->second.first]->data_start() + it->second.second->offset;
    }
    int file_of(const std::string& n) const { return by_name.at(n).first; }
    double num(const std::string& key) const {
        const auto* v = files[0]->get(key);
        if (!v) die("no key " + key);
        return v->num();
    }
    const strata::MetaValue* get(const std::string& key) const { return files[0]->get(key); }
};

size_t tensor_bytes(const strata::TensorInfo& t) {
    // (the blocks decoded here first: strata's block_geometry names NVFP4 but has no geometry for it)
    if (k::block_values((int) t.type)) return (size_t) (t.elements() / k::block_values((int) t.type)) * k::block_bytes((int) t.type);
    int e = 0, b = 0;
    if (!strata::block_geometry(t.type, e, b)) die(std::string("type ") + t.type_name() + " of " + t.name);
    return (size_t) (t.elements() / e) * b;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- the model

struct Config {
    int n_layer, C, H, KV, D, E, K, F, window, d_rel, extent, extent_swa, block, n_vocab, n_rows;
    // A looped model (Inkling-2-Mini): the layers core0 .. core1 - 1 (whole blocks) run n_pass times a token, so a
    // token is n_visit layer visits (n_layer without a loop).  rank: the rank of the loop's message gates.
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    float eps, route_scale, qk_clip, rel_clip, alpha, n_floor, gate_cap, up_cap, logit_cap;
    std::vector<bool> sliding;   // by layer
};

// a dense matrix as the GGUF holds it, in VRAM: its blocks [N][K]
struct Mat {
    // (IK2_DENSE=q8 with Q8_0 blocks and K a multiple of 128: the blocks taken apart - the int8 values [N][K] and the
    //  blocks' FP16 scales [N][K / 32] - which a warp reads 128 values an instruction; raw is then null)
    int8_t* q8 = nullptr;
    uint16_t* q8d = nullptr;
    uint8_t* raw = nullptr;     // IK2_DENSE=q8: the blocks, one token's products straight over them
    uint16_t* f16 = nullptr;    // else (the default): an FP16 copy, every product a cuBLAS GEMM - measured faster on an
    int type = 0, N = 0, K = 0; // RTX PRO 6000 (16 against 21 ms a token), for 4 GiB more VRAM
    float scale = 1.0f;         // raw: the products are this times the blocks' (upload_nvfp4)
};

struct Layer {
    int dev = 0;   // the GPU it runs on (--gpus: the layers in equal runs)
    bool sliding;
    // FP16 [out][in] (fused projections on !g_dense_q8, or when quant types match on g_dense_q8)
    Mat wq, wk, wv, wr, wgate, wo;
    Mat wqkvrg, wqrg, wk_dyn, wv_dyn;
    uint16_t *sink16 = nullptr;                    // F16 [H][C] (used in g_dense_q8; fused in !g_dense_q8)
    uint16_t *router16 = nullptr;                  // F16 [E][C]
    float *probs_b;                                // F32 [E]
    float *attn_norm, *q_in_norm, *k_in_norm, *v_in_norm, *ffn_norm;
    float *q_clip, *r_clip, *rel_proj;             // [H][D], [H][d_rel], [extent][d_rel]
    float *res_score, *ffn_res_score;              // [nq][C], [C]
    int n_res_q;
    float *sc_k, *sc_v, *sc_attn, *sc_mlp;         // [C'][4]
    uint16_t *sc_k_dyn16 = nullptr, *sc_v_dyn16 = nullptr;   // F16 [KV * 4][C] (used in g_dense_q8; fused in !g_dense_q8)
    // the experts: types, bytes an expert, host blocks, scales (host)
    int ty[3];
    size_t eb[3];            // bytes of a role's part of an expert
    size_t stride[3];        // bytes between two experts' parts in host[r] (eb, or 2 eb in a fused gate_up, or slot_bytes)
    const uint8_t* host[3];
    bool host_contig = false;
    size_t slot_bytes = 0;
    std::vector<float> scale[3];                   // empty: 1
    // a looped core's layer: its later passes' message gates by module (0 q's, 1 k's, 2 v's, 3 the MoE's) -
    // down [rank][2 C], forget and gain [rank][C] - and the four messages' queries [4][C] in that order (F32)
    float *lp_down[4] = {}, *lp_forget[4] = {}, *lp_gain[4] = {}, *lp_query = nullptr;
    uint16_t* lp_bf[4][3] = {};
    // the resident token path (every expert in VRAM): where each expert's blocks are, and the experts' scales, on the
    // device ([E] each; a scale's null: 1)
    uint8_t* tier_cold = nullptr;
    const uint8_t** tab_blob = nullptr;
    float* tab_sc[3] = {};
    std::vector<const uint8_t*> tab_h;             // (tab_blob on the host: a short prompt's groups)
    // the state: of the visit being run (bind_visit)
    uint16_t *kc = nullptr, *vc = nullptr;         // FP16 [kv_cap][KV * D] (IK2_KV=f16)
    uint8_t *kc8 = nullptr, *vc8 = nullptr;        // FP8 E4M3 [kv_cap][KV * D] (IK2_KV=fp8)
    int kv_cap = 0;
    const int* page_table = nullptr;               // device [g_kv_max_pages] for paged global KV (null if unpaged/sliding)
    float *h_k, *h_v, *h_attn, *h_mlp;             // conv histories [3][C']
    float *rec_old[4] = {}, *rec_x[4] = {};        // (speculative) the convs' histories and inputs of a verify window
};

// Multi-slot serving (--parallel N): global visits share a paged KV pool (kKvPageSize = 256 positions/page),
// while sliding visits and conv histories are contiguous [g_parallel][...] per slot.
constexpr int kMaxParallel = 8;
int g_parallel = 1;
int g_kv_total_pages = 0;       // physical pages in shared global KV pool (0 when g_parallel == 1)
int g_kv_max_pages = 0;         // max logical pages per slot
int* g_kv_pt_d = nullptr;       // device [g_parallel][g_kv_max_pages] page tables (null when g_parallel == 1)

// A layer visit and its own state.  Without a loop a visit is a layer; a looped core's layer is visited once a pass,
// each time with that visit's K / V cache and conv histories (the weights, and the experts in the cache, are the
// layer's).  bind_visit() points the layer's state at a visit's (and slot's) before it runs.
struct Visit {
    int l = 0;        // the layer
    int pass = 0;     // the core's pass (0: its first, or a layer outside the core)
    uint16_t *kc = nullptr, *vc = nullptr;
    uint8_t *kc8 = nullptr, *vc8 = nullptr;
    int kv_cap = 0;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    float *rec_old[4] = {}, *rec_x[4] = {};
};

struct Model {
    Config c;
    std::vector<Layer> L;
    std::vector<Visit> V;   // the visits of a token, in order
    Mat out_w;            // [n_rows][C]
    float *out_norm, *out_res_score, *embd_norm;
    float* lp_query_all = nullptr;   // a looped core's message queries, layer by layer ([n_core][4][C]: Layer::lp_query's)
    const uint8_t* embd;  // host Q8_0 [n_rows][C]
    int embd_type;
};

inline Layer& bind_visit(Model& M, int v, int slot = 0) {
    const Visit& Vi = M.V[v];
    Layer& Ly = M.L[Vi.l];
    const size_t C = M.c.C, KD = (size_t) M.c.KV * M.c.D;
    const size_t kv_off = (Ly.sliding && slot > 0) ? (size_t) slot * Vi.kv_cap * KD : 0;
    Ly.kc = Vi.kc ? Vi.kc + kv_off : nullptr;
    Ly.vc = Vi.vc ? Vi.vc + kv_off : nullptr;
    Ly.kc8 = Vi.kc8 ? Vi.kc8 + kv_off : nullptr;
    Ly.vc8 = Vi.vc8 ? Vi.vc8 + kv_off : nullptr;
    Ly.kv_cap = Vi.kv_cap;
    Ly.page_table = (!Ly.sliding && g_kv_pt_d) ? (g_kv_pt_d + (size_t) slot * g_kv_max_pages) : nullptr;
    Ly.h_k = Vi.h_k + (size_t) slot * 3 * KD;
    Ly.h_v = Vi.h_v + (size_t) slot * 3 * KD;
    Ly.h_attn = Vi.h_attn + (size_t) slot * 3 * C;
    Ly.h_mlp = Vi.h_mlp + (size_t) slot * 3 * C;
    for (int i = 0; i < 4; ++i) Ly.rec_old[i] = Vi.rec_old[i], Ly.rec_x[i] = Vi.rec_x[i];
    return Ly;
}

// ---- the device helpers

cublasHandle_t g_blas;
cudaStream_t g_s;
cudaStream_t g_cs;          // the experts' copies of the token path, beside the compute stream
cudaEvent_t g_ev;
bool g_overlap = true;      // IK2_OVERLAP=0: the copies on the compute stream, before the experts
// The CPU lane (IK2_CPU=1: on): a missing NVFP4 expert computed in host memory by the pool while the others' blocks
// are copied; its own blocks follow on the copy stream without being waited for ("lazy"), so it is in VRAM next time.
ik2::cpu::Pool* g_pool = nullptr;
// the physical cores this process may use: the distinct (package, core) pairs of the CPUs that are online and in its
// affinity mask (sched_getaffinity: taskset, a cgroup's cpuset, a container's CPUs); Linux sysfs; 0 when not known
int physical_cores() {
    const int n_max = 4096;
    cpu_set_t* m = CPU_ALLOC(n_max);
    const size_t ms = CPU_ALLOC_SIZE(n_max);
    if (!m) return 0;
    CPU_ZERO_S(ms, m);
    if (sched_getaffinity(0, ms, m) != 0) { CPU_FREE(m); return 0; }
    std::set<std::pair<int, int>> cores;
    for (int i = 0; i < n_max; ++i) {
        if (!CPU_ISSET_S(i, ms, m)) continue;
        const std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(i);
        std::ifstream on(d + "/online");   // (cpu0 often has no such file: online)
        int o = 1;
        if (on && !(on >> o)) o = 1;
        if (!o) continue;
        std::ifstream fc(d + "/topology/core_id"), fp(d + "/topology/physical_package_id");
        int core = -1, pkg = 0;
        if (!fc || !(fc >> core)) continue;
        if (fp) fp >> pkg;
        cores.insert({pkg, core});
    }
    CPU_FREE(m);
    return (int) cores.size();
}
double g_t_cpu_f[2] = {0.5e-3, 1.0e-3};   // seconds an expert on the pool, NVFP4 and Q8_0 (measured as it runs)
double& g_t_cpu = g_t_cpu_f[0];
bool g_cpu_q8 = false;                     // IK2_CPU_Q8=1: Q8_0 experts on the CPU lane too
double g_t_up = 0.36e-3;   // seconds an expert: the link's (an RTX 4060's PCIe 4.0 x8; IK2_UP_MS=auto: timed at load)
bool g_up_auto = false;
bool g_x_skip_l0 = false;   // (IK2_X_SKIP_L0: a measurement - layer 0's q / k / v products left out, results meaningless)
bool g_x_cpu_take = false;
unsigned long long g_x_taken = 0;   // (IK2_X_CPU_TAKE, P5: a plain token's visit without CPU work gives the CPU one expert)
uint64_t g_n_cpu = 0, g_n_wait = 0;
double g_cpu_busy = 0;   // the CPU lane's batches: their time in all, how many
long g_cpu_batches = 0;
bool g_lazy_cpu = false;   // IK2_LAZY_CPU=1: an expert still arriving from a lazy copy computed on the CPU
int g_lazy_max = 0, g_lazy_per = 0;   // IK2_LAZY_MAX, IK2_LAZY_PER: lazy batches in flight, lazy copies a call (0: any)
// IK2_LAZY_FIT_MS=T: a lazy copy is started only where it fits under the CPU lane's work of the same layer visit -
// as many copies as the visit's CPU experts' time holds at T ms a copy.  A copy in flight holds up the compute
// stream (an RTX 4060: 0.3 ms of the next visit's attention for each copy not hidden under a wait for the CPU).
double g_lazy_fit = 0;
// IK2_LAZY_PICK=1 (K6): which of a call's missing experts gets its lazy copies - the one the most of the call's tokens
// picked, then the one the cache policy rates likeliest to be picked again - instead of the first in pick order
bool g_lazy_pick = false;
// IK2_CPU_SUM=0: off.  One token's CPU-lane rows are summed with their weights on the host and go up as one row
// (9 KB).  A host-to-device copy of 28 KB and more - three experts' rows - is the copy engine's, where it queues
// behind a lazy copy in flight (4.5 MB: 375 us); up to 24 KB a copy travels with the commands and does not wait.
// IK2_CPU_SUM=2: a verify window's too, a row a token (its picks on the CPU summed in their order, as one token's):
// a 16-token window's hundred-odd rows (a megabyte a visit) go up as 16.  The sums' order is not the GPU combine's.
int g_cpu_sum = 1;
constexpr int kTokSlots = 128;      // the token path's picks a call at most (a verify window: 16 tokens of 8 picks)
bool g_cpu_group = true;            // IK2_CPU_GROUP=0: every (token, expert) pick of the CPU lane a job of its own
bool g_win_observe = true;          // IK2_WIN_OBSERVE=0: the cache policy does not see a verify window's picks
// IK2_WIN_FIXED=1: a verify window's routing and the cache policy see only what was there before the window - the
// cache bias marks the experts in VRAM as the window starts (not as its own copies come in), and the policy learns
// from the window's picks of the inputs kept, after the verdict (win_learn).  Off: as before; it changes the
// arithmetic a little (the routing of a window's later visits).
bool g_win_fixed = false;
std::vector<uint8_t> g_win_has;     // [n_layer * E]: in VRAM at the window's start
struct WinPicks {
    int vis, l;
    std::vector<int> top;           // [T][K]
};
std::vector<WinPicks> g_win_picks;   // the window's visits in order
int g_win_k = 0;
// (IK2_WIN_FIXED with IK2_SUFFIX_REDO: the redo's one-token forwards learn nothing as they run - their picks wait
//  here, a token's visits a vector, until the caller's win_learn gives the count kept, a cancellation's too)
bool g_win_defer = false;
std::vector<std::vector<WinPicks>> g_redo_picks;
// IK2_REFILL: after a prompt read in layer-major passes the cache slots lent to its scratch come back filled, not
// empty - 1: with the experts the prompt's last pass picked, ranked as the cache policy's rate learns picks (the
// prompt's end weighs most), and the policy (IK2_CACHE_POLICY=schedule) learns that pass's picks too; 2: with the
// experts those slots held before they were lent.  0: off (the slots come back empty, as before).
int g_refill = 0;
bool g_sup_last = false;                 // (the layer-major pass that ends the prompt: its picks are learnt)
ik2::cache::Schedule g_refill_rank;      // (IK2_REFILL=1: the prompt's picks at the policy's rate, for the ranking)
ik2::cache::Schedule g_refill_rank0;     // (... as it starts: each prompt's ranking its own)
bool g_refill_carry = false;             // (IK2_REFILL_CARRY=1, a measurement: the last pass's only, on the earlier's)
// (IK2_REFILL_ORDER=1: a looped layer's visits of a prompt pass learnt token-major - token t's every visit, then token
//  t + 1's - as the decoded tokens show them, not visit after visit; their picks wait here until the layer's last visit)
int g_refill_order = 0;
std::vector<std::vector<std::vector<int>>> g_refill_pend;   // [layer][visit of the pass][T * K]
std::vector<int> g_refill_nvis;                             // [layer]: its visits a token
std::vector<int> g_lent_owners;          // (IK2_REFILL=2: the experts in the slots lend gave out)
unsigned long long g_n_cpu_grouped = 0;   // picks that shared another pick's job
// a verify window's forward calls on the cache path (g_rec, T > 1): where their time goes and what their picks were
struct WinTl {
    unsigned long long calls = 0, tokens = 0, hit = 0, waited = 0, cpu = 0, cpu_jobs = 0, lazy = 0;
    double total = 0, sync = 0, pool = 0, pick = 0;   // (pick: the rows' sampling after the forward)
} g_wtl;
// Experiments that change the model's arithmetic (measured against the unchanged model with IK2_FORCE and
// IK2_LOGITS_OUT; off unless set):
//   IK2_X_K=N           N experts a token instead of the file's expert_used_count
//   IK2_X_LOOPS=N       the looped core run N times instead of the file's num_loops
//   IK2_X_CACHE_BIAS=B  cache-aware routing on the token path: B added to the router's score (a sigmoid, 0 .. 1) of
//                       every expert that is in VRAM, so that near ties go to the experts already there
float g_x_cache_bias = 0.0f;
float* g_x_bias_d = nullptr;
std::vector<std::vector<float>> g_x_bias_h;   // a layer's own bias, read back once
uint64_t g_n_lazy_copies = 0;
// (measurement, bench-2026-11-24/astra)
//   IK2_LAZY_AFTER=1     a visit's lazy copy is queued once its CPU experts are done, not before: the copy reads the
//                        same host memory the CPU lane does, and this way it runs beside the next visit's attention
//   IK2_X_MISS_SKIP=f    changes the arithmetic: a pick missing from VRAM whose share of the visit's weights is under
//                        f is left out, the others' weights scaled up to the same sum (one token, the cache path)
bool g_lazy_after = false;
float g_x_miss_skip = 0.0f;
uint64_t g_n_miss_skip = 0;
cudaStream_t g_ls = nullptr;          // IK2_LAZY_STREAM=1: lazy copies on their own stream
bool g_cpu_lazy = true;   // IK2_CPU_LAZY=0: a CPU-computed expert is not copied in afterwards (the link carries less)
constexpr int kRing = 256;
cudaEvent_t g_ring[kRing];                   // a lazy batch's end on the copy stream, by sequence number
uint64_t g_seq_next = 1, g_seq_done = 0;
void lazy_poll() {
    while (g_seq_done + 1 < g_seq_next && cudaEventQuery(g_ring[(g_seq_done + 1) % kRing]) == cudaSuccess) ++g_seq_done;
}

// IK2_TL=1 (temporary instrumentation): where the main thread's time goes in a one-token forward on the cache path
struct Timeline {
    bool on = false;
    int level = 0;
    double gpu_hits = 0, gpu_prev = 0;   // (IK2_TL=2: the GPU's own experts; the previous visit's GPU work left)
    double head_wait = 0, head_mm = 0, head_copy = 0;   // (IK2_TL=2: the head's: the last visit's GPU work, the
                                                        //  product (and softcap / argmax), the copy to the host)
    double t = 0, launch_attn = 0, sync_wait = 0, decide = 0, launch_hits = 0, pool_wait = 0, tail = 0, head = 0, other = 0;
    long tokens = 0, inputs = 0;
    void lap(double& acc) {
        if (!on) return;
        const double n = now();
        if (t > 0) acc += n - t;
        t = n;
    }
} g_tl, g_tlw;   // (g_tlw: the same for a verify window - g_rec, T > 1)
Timeline* g_tl_cur = nullptr;   // (the one this forward call laps: run_head's IK2_TL=2 laps)
// IK2_PROF=1: the stream waited for at each phase's end, its time added to the phase (slower, but where it goes)
bool g_prof = false;
bool g_mv = true;   // IK2_MV=0: a few tokens' experts through the FP16 GEMMs too
// How often each expert is picked by a token (prefill and decode), [n_layer * E]: IK2_POP_OUT=FILE writes it at
// the end (int32 n_layer, int32 E, then uint64 counts); IK2_WARM=FILE fills the expert cache with the most picked
// experts at load, so the first requests do not start from an empty cache.
std::vector<uint64_t> g_pop;
int g_pop_E = 0;
void pop_count(int l, const int* top, int S) {
    if (g_pop.empty()) return;
    for (int i = 0; i < S; ++i) ++g_pop[(size_t) l * g_pop_E + top[i]];
}
void pop_dump() {
    const char* f = getenv("IK2_POP_OUT");
    if (!f || g_pop.empty()) return;
    FILE* o = std::fopen(f, "wb");
    if (!o) return;
    const int32_t hdr[2] = {(int32_t) (g_pop.size() / g_pop_E), (int32_t) g_pop_E};
    std::fwrite(hdr, 4, 2, o);
    std::fwrite(g_pop.data(), 8, g_pop.size(), o);
    std::fclose(o);
}
int g_pop_E_ep = 0;
// IK2_EP=1 with --gpus 2: expert parallel. Every layer's attention and dense weights (and the KV cache) on GPU 0;
// expert e of every layer belongs to GPU e & 1, each GPU with its own cache over all layers and its own PCIe link.
// In decode a layer's picks go to their GPUs at once, both links copying the misses side by side.
bool g_ep = false;
cudaEvent_t g_ep_x, g_ep_cp[2], g_ep_done;
// IK2_TP=1 with --gpus 2: the experts tensor-parallel instead. GPU d holds half of every expert: rows [d F/2, ..) of
// gate and up and rows [d C/2, ..) of down, so every miss is half on each link. A layer: each GPU its half of h
// (gate/up/SwiGLU), the halves swapped (P2P), each GPU its half of the output rows (down), concatenated on GPU 0.
// Attention, dense weights and the KV cache on GPU 0 as with IK2_EP.
bool g_tp = false;
cudaEvent_t g_tp_h[2];
int g_tp_F = 0, g_tp_C = 0;
inline bool dual() { return g_ep || g_tp; }
// which GPU an expert belongs to, [n_layer * E]: IK2_EP_SPLIT = GPU 1's share of the picks (0.5; GPU 0 also holds the
// attention, the dense weights and the KV cache). With IK2_WARM's profile each layer's experts are dealt by how often
// they are picked, so the two GPUs' shares come out as asked; without it by a hash of the expert.
std::vector<uint8_t> g_ep_own;
inline int ep_owner(int l, int e) { return g_ep_own[(size_t) l * g_pop_E_ep + e]; }
bool g_flash = true;   // IK2_FLASH=0: the prefill's attention (FP16 KV) through the logits in memory and cuBLAS, not fused
int g_n_sm = 0;
bool g_group = true;   // IK2_GROUP=0: 2 .. 8 tokens' experts a slot at a time, their attention a head at a time
bool g_group_exp = true, g_group_attn = true;   // (IK2_GROUP=1: the experts grouped only, 2: the attention only)
int g_attn_multi_max = 1;   // IK2_ATTN_MULTI=N (1 .. 16): a verify window of up to N tokens on attn_multi, a longer one on the
                            // flash path (measured, rec4: the flash path is ahead from 3 tokens on - 8: 9 ms a window - and even at 2)
// The attention runs on the split and flash kernels only (IK2_FLASH and IK2_RELB on, D = 128; set at load): no call
// keeps a query x context score matrix or an FP16 copy of the KV, so on the cache path W.lg holds the kernels'
// partials (attn_scratch_floats) and no more.
bool g_attn_flash_only = false;
FILE* g_trace = nullptr;   // IK2_TRACE=FILE: each layer's picks, records of int32 (layer, T, K, T x K experts)
struct Prof {
    double attn = 0, route = 0, upload = 0, experts = 0, rest = 0;
    double t = 0;
    void start() {
        if (g_prof) cudaStreamSynchronize(g_s), t = now();
    }
    void lap(double& acc) {
        if (!g_prof) return;
        cudaStreamSynchronize(g_s);
        const double n = now();
        acc += n - t;
        t = n;
    }
} g_pf;

template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CU(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

// Y [T][N] (ldy) = X [T][K] FP16 . W [N][K]^T FP16, F32 sums
void gemm16(const uint16_t* W, int N, int Kd, const uint16_t* X, int T, float* Y, int ldy, float beta = 0.0f,
            float alpha = 1.0f) {
    const float one = alpha;
    CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, N, T, Kd, &one, W, CUDA_R_16F, Kd, X, CUDA_R_16F, Kd, &beta, Y,
                    CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

uint8_t* g_stage = nullptr;   // a raw tensor on its way to its FP16 decode
size_t g_stage_bytes = 0;

bool g_dense_q8 = false;
// IK2_DENSE_MV=1: keep a layer's dense matrices as planar Q8_0 (int8 values + FP16 block scales) *as well as* the
// FP16 copy, and take a token's product over the planar form (k::mv_q8p, a warp a row) instead of a hipBLAS f16
// GEMM.  A Q8_0 matrix is 34 / 32 = 1.0625 bytes a value against FP16's 2, so at T = 1 - where the GEMM's macro tile
// is 16 rows deep and 1 is live - the product both reads half the weight bytes and skips the tensor cores.  Measured
// (tests/ik2_dense_bench.cu, the decode shapes): 27-48% less GPU time a call than the f16 GEMM.  The FP16 copy stays
// for T > 1 (prefill and the block path run GEMMs over it), so this costs VRAM: +0.55 GiB of dense weights here.
bool g_dense_mv = false;
// The KV cache in FP16 (IK2_KV=fp8: E4M3, half the bytes).  Against ref/inkling2.py over 48 tokens FP16 kept every
// top-1 token (KL mean 8.5e-4) and FP8 changed 5 (KL 8.3e-3): Inkling's router is full of near-ties, so FP8's 1.5% in
// layer 0's attention output already moves 7 of 48 tokens' experts.  The full layers' cache is 32 KB a token in FP16.
bool g_kv_fp8 = false;
bool g_kv_managed = false;
bool g_managed_experts = false;
size_t g_kv_room = 0;

struct PrefillTail {
    uint8_t* begin;
    size_t bytes;
};
std::vector<PrefillTail> prefill_tails;
size_t parked_bytes = 0;
bool tails_parked = false;

template <class T> T* work_alloc(size_t count, size_t hot_bytes = 2ULL << 20) {
    const size_t n = count * sizeof(T);
    if (!g_managed_experts || !(getenv("IK2_PARK_WORK") && atoi(getenv("IK2_PARK_WORK"))) ||
        n <= hot_bytes + (2ULL << 20))
        return dalloc<T>(count);
    T* p = nullptr;
    CU(cudaMallocManaged(&p, n));
    CU(cudaMemPrefetchAsync(p, n, 0, g_s));
    const size_t first = (hot_bytes + 65535) & ~size_t(65535);
    prefill_tails.push_back({(uint8_t*)p + first, n - first});
    parked_bytes += n - first;
    return p;
}
void place_tails(bool host) {
    if (prefill_tails.empty() || tails_parked == host) return;
    CU(cudaStreamSynchronize(g_s));
    for (auto tail : prefill_tails)
        CU(cudaMemPrefetchAsync(tail.begin, tail.bytes, host ? cudaCpuDeviceId : 0, g_s));
    CU(cudaStreamSynchronize(g_s));
    tails_parked = host;
    std::fprintf(stderr, "scratch tails: %.3f GiB moved to %s\n", double(parked_bytes) / (1ULL << 30),
                 host ? "host" : "GPU");
}
template <class T> T* kv_alloc(size_t n, bool sliding) {
    if (sliding || !g_kv_managed) return dalloc<T>(n);
    T* ptr = nullptr;
    CU(cudaMallocManaged(&ptr, n * sizeof(T)));
    return ptr;
}
// Q8_0 blocks (2 bytes of FP16 scale, 32 int8 values) taken apart into m.q8 / m.q8d on the device; false if the
// matrix cannot be kept so (another type, or K not a multiple of 128)
bool upload_planar(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values) {
    if (m.type != k::kQ8_0 || m.K % 128) return false;
    size_t n = 0;
    for (size_t v : part_values) n += v;
    std::vector<int8_t> q(n);
    std::vector<uint16_t> d(n / 32);
    size_t b = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const uint8_t* p = parts[i];
        for (size_t j = 0; j < part_values[i] / 32; ++j, ++b, p += 34) {
            std::memcpy(&d[b], p, 2);
            std::memcpy(&q[b * 32], p + 2, 32);
        }
    }
    m.q8 = dalloc<int8_t>(n);
    m.q8d = dalloc<uint16_t>(n / 32);
    CU(cudaMemcpy(m.q8, q.data(), n, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(m.q8d, d.data(), n / 32 * 2, cudaMemcpyHostToDevice));
    return true;
}

// (IK2_DENSE_MV) the FP16 copy of a matrix that is also kept planar: T > 1's products are GEMMs over it, a token's
// are the planar GEMV.  Built from the blocks the matrix itself holds, so the GGUF is still read once; call it after
// upload_planar / try_load_fused_raw, never instead of them.
void add_f16_shadow(Mat& m) {
    if (m.f16 || !(m.q8 || m.raw)) return;
    m.f16 = dalloc<uint16_t>((size_t) m.N * m.K);
    if (m.q8) k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, m.f16, g_s);
    else k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, m.f16, g_s);
}

bool upload_nvfp4(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values,
                  const std::vector<std::string>& names);
Mat load_mat(const Shards& S, const std::string& n, int N, int Kd, bool q4 = false) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != (uint64_t) N * Kd) die(n + ": " + std::to_string(t->elements()) + " values");
    if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
        die(n + ": type " + t->type_name() + " not read here");
    Mat m;
    m.type = (int) t->type, m.N = N, m.K = Kd;
    const size_t nb = tensor_bytes(*t);
    if (g_dense_q8) {
        if (q4 && upload_nvfp4(m, {S.data(n)}, {(size_t) N * Kd}, {n})) return m;
        if (upload_planar(m, {S.data(n)}, {(size_t) N * Kd})) return m;
        m.raw = dalloc<uint8_t>(nb);
        CU(cudaMemcpy(m.raw, S.data(n), nb, cudaMemcpyHostToDevice));
        return m;
    }
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
    CU(cudaMemcpy(g_stage, S.data(n), nb, cudaMemcpyHostToDevice));
    m.f16 = dalloc<uint16_t>((size_t) N * Kd);
    k::decode_f16(m.type, g_stage, (size_t) N * Kd, m.f16, g_s);
    CU(cudaStreamSynchronize(g_s));
    return m;
}

// IK2_DENSE4=head|attn|all: the output head / the attention's matrices (Q8_0 in the file, 8.5 bits a value) kept
// as NVFP4 blocks (4.5 bits: the experts' format - 64 values a block, a UE4M3 scale every 16 values, the values
// 0 1 2 3 4 6 8 12 times it, signed), written here from the file's blocks.  On a card the experts do not fit on, a
// token's time is the bytes it reads: at 128k on 8 GB about 3 GiB, 1.3 of it the attention's matrices (27 MiB a
// layer visit) and 0.47 the head.  This halves those reads and leaves the bytes for the expert cache; the products
// are not the file's any more (measured against the unchanged model with IK2_FORCE and IK2_LOGITS_OUT).
// A sub-block's scale is the one of the seven codes at and below its largest value / 12 with the least squared
// error.  UE4M3's normal range starts at 2^-7 and the matrices' values are far smaller, so the blocks hold the
// matrix divided by m.scale, which the products multiply back (mv_blocks' scale, the GEMM's alpha).
int g_dense4 = 0;   // bit 0: the head, bit 1: the attention
std::string g_dense4_note;
// IK2_DENSE4_FILE=path: the NVFP4 blocks and scales of the matrices IK2_DENSE4 converts, from an offline encoder
// (bench-2026-11-25/gptq/gptq_nvfp4.py: GPTQ against calibration inputs) instead of the rule below.  A record an
// engine matrix: "IK2D4\0\0\0", uint32 version 1, uint32 records; each: uint32 parts, per part uint32 name length,
// the GGUF tensor's name, uint32 rows; uint32 K; float32 scale; uint64 bytes; the blocks as `out` below holds them.
// Looked up by the parts' names in order; a matrix the file lacks, or whose rows / K / bytes differ, stops the load.
struct D4Rec {
    std::vector<uint32_t> rows;
    uint32_t K = 0;
    float scale = 0;
    std::vector<uint8_t> blocks;
};
std::map<std::string, D4Rec> g_d4_file;
// IK2_DENSE4_LAYERS=a-b,c,...: the layers whose attention IK2_DENSE4 converts (default: every layer)
bool d4_layer(int l) {
    static std::vector<char> on;
    static bool all = true, parsed = false;
    if (!parsed) {
        parsed = true;
        if (const char* v = getenv("IK2_DENSE4_LAYERS")) {
            all = false;
            on.assign(1024, 0);
            std::string s = v;
            size_t i = 0;
            while (i < s.size()) {
                size_t j = s.find(',', i);
                if (j == std::string::npos) j = s.size();
                const std::string t = s.substr(i, j - i);
                int a = -1, b = -1;
                if (std::sscanf(t.c_str(), "%d-%d", &a, &b) == 2) {
                } else if (std::sscanf(t.c_str(), "%d", &a) == 1) b = a;
                for (int k = std::max(0, a); k <= b && k < 1024; ++k) on[k] = 1;
                i = j + 1;
            }
        }
    }
    return all || (l >= 0 && l < (int) on.size() && on[l]);
}
std::string g_d4_path;
int g_d4_used = 0;
void d4_file_read(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) die("IK2_DENSE4_FILE: cannot open " + path);
    auto rd = [&](void* p, size_t n) {
        if (std::fread(p, 1, n, f) != n) die("IK2_DENSE4_FILE: " + path + " ends early");
    };
    char magic[8];
    uint32_t ver = 0, n = 0;
    rd(magic, 8), rd(&ver, 4), rd(&n, 4);
    if (std::memcmp(magic, "IK2D4\0\0\0", 8) || ver != 1) die("IK2_DENSE4_FILE: " + path + " is not version 1");
    for (uint32_t i = 0; i < n; ++i) {
        D4Rec r;
        uint32_t np = 0;
        rd(&np, 4);
        std::string key;
        for (uint32_t j = 0; j < np; ++j) {
            uint32_t len = 0, rows = 0;
            rd(&len, 4);
            std::string nm(len, '\0');
            rd(nm.data(), len), rd(&rows, 4);
            key += (j ? "|" : "") + nm;
            r.rows.push_back(rows);
        }
        uint64_t nb = 0;
        rd(&r.K, 4), rd(&r.scale, 4), rd(&nb, 8);
        r.blocks.resize(nb);
        rd(r.blocks.data(), nb);
        g_d4_file[key] = std::move(r);
    }
    std::fclose(f);
}
bool upload_nvfp4(Mat& m, const std::vector<const uint8_t*>& parts, const std::vector<size_t>& part_values,
                  const std::vector<std::string>& names) {
    if (m.type != k::kQ8_0 || m.K % 64) return false;
    if (!g_d4_path.empty() && names[0].find(".attn_") != std::string::npos) {   // (the attention's: the head keeps the rule)
        std::string key;
        for (size_t j = 0; j < names.size(); ++j) key += (j ? "|" : "") + names[j];
        const auto it = g_d4_file.find(key);
        if (it == g_d4_file.end()) die("IK2_DENSE4_FILE: no record for " + key);
        const D4Rec& r = it->second;
        bool ok = r.K == (uint32_t) m.K && r.rows.size() == part_values.size();
        size_t values = 0;
        for (size_t j = 0; ok && j < part_values.size(); ++j)
            ok = (size_t) r.rows[j] * m.K == part_values[j], values += part_values[j];
        if (!ok || r.blocks.size() != values / 64 * 36) die("IK2_DENSE4_FILE: the record for " + key + " does not fit");
        m.type = k::kNVFP4;
        m.scale = r.scale;
        m.raw = dalloc<uint8_t>(r.blocks.size());
        CU(cudaMemcpy(m.raw, r.blocks.data(), r.blocks.size(), cudaMemcpyHostToDevice));
        ++g_d4_used;
        g_dense4_note = "IK2_DENSE4: " + std::to_string(g_d4_used) + " matrices from " + g_d4_path;
        return true;
    }
    std::vector<size_t> sub0{0};   // the first sub-block of each part
    for (size_t v : part_values) sub0.push_back(sub0.back() + v / 16);
    const size_t n_sub = sub0.back();
    auto half = [](uint16_t h) {
        const int e = (h >> 10) & 31, mt = h & 1023;
        const float v = e == 0 ? std::ldexp((float) mt, -24) : std::ldexp((float) (mt + 1024), e - 25);
        return (h & 0x8000) ? -v : v;
    };
    auto value16 = [&](size_t sub, float* v) {   // the 16 values of a sub-block
        const size_t pi = (size_t) (std::upper_bound(sub0.begin(), sub0.end(), sub) - sub0.begin()) - 1;
        const size_t ls = sub - sub0[pi];
        const uint8_t* b = parts[pi] + (ls / 2) * 34;
        const float d = half((uint16_t) (b[0] | (b[1] << 8)));
        const int8_t* q = (const int8_t*) b + 2 + (ls & 1) * 16;
        for (int j = 0; j < 16; ++j) v[j] = d * (float) q[j];
    };
    const int n_th = (int) std::clamp<size_t>(std::min<size_t>(std::thread::hardware_concurrency(), n_sub / 65536), 1, 16);
    std::vector<float> th_max(n_th, 0.0f);
    auto each = [&](auto f) {
        std::vector<std::thread> th;
        for (int i = 0; i < n_th; ++i) th.emplace_back([&, i] { f(i, n_sub * i / n_th, n_sub * (i + 1) / n_th); });
        for (auto& x : th) x.join();
    };
    each([&](int i, size_t a, size_t b) {
        float v[16], mx = 0.0f;
        for (size_t sub = a; sub < b; ++sub) {
            value16(sub, v);
            for (int j = 0; j < 16; ++j) mx = std::max(mx, std::fabs(v[j]));
        }
        th_max[i] = mx;
    });
    const float w_max = *std::max_element(th_max.begin(), th_max.end());
    if (!(w_max > 0)) return false;
    const float scale = w_max / 12.0f / 128.0f;   // (the largest sub-block's scale is 128; UE4M3 goes up to 240)
    float sc[127];
    for (int c = 0; c < 127; ++c) sc[c] = c < 8 ? (float) c * 0x1.0p-10f : std::ldexp(1.0f + (c & 7) / 8.0f, (c >> 3) - 8);
    std::vector<uint8_t> out(n_sub / 4 * 36);
    std::vector<double> th_err(n_th, 0.0), th_pow(n_th, 0.0);
    each([&](int i, size_t a, size_t b) {
        static const float lv[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        float v[16];
        double err = 0, pw = 0;
        for (size_t sub = a; sub < b; ++sub) {
            value16(sub, v);
            float mx = 0.0f;
            for (int j = 0; j < 16; ++j) v[j] /= scale, mx = std::max(mx, std::fabs(v[j])), pw += (double) v[j] * v[j];
            uint8_t* blk = out.data() + (sub / 4) * 36;
            const int sb = (int) (sub & 3);
            const int c0 = std::min((int) (std::lower_bound(sc + 1, sc + 127, mx / 12.0f) - sc), 126);
            int best_c = 0;
            float best_e = 0.0f;
            uint8_t best_q[16] = {};
            if (mx > 0) {
                best_e = -1.0f;
                for (int c = std::max(1, c0 - 6); c <= c0; ++c) {
                    const float inv = 1.0f / sc[c];
                    float e = 0.0f;
                    uint8_t q[16];
                    for (int j = 0; j < 16; ++j) {
                        const float x = std::min(std::fabs(v[j]) * inv, 12.0f);
                        const int li = x < 3.5f ? (int) (x + 0.5f) : x < 5.0f ? 4 : x < 7.0f ? 5 : x < 10.0f ? 6 : 7;
                        const float dlt = std::fabs(v[j]) - lv[li] * sc[c];
                        e += dlt * dlt;
                        q[j] = (uint8_t) (li | (v[j] < 0 && li ? 8 : 0));
                    }
                    if (best_e < 0 || e < best_e) best_e = e, best_c = c, std::memcpy(best_q, q, 16);
                }
            }
            err += best_e;
            blk[sb] = (uint8_t) best_c;
            for (int j = 0; j < 8; ++j) blk[4 + sb * 8 + j] = (uint8_t) (best_q[j] | (best_q[8 + j] << 4));
        }
        th_err[i] = err, th_pow[i] = pw;
    });
    double err = 0, pw = 0;
    for (int i = 0; i < n_th; ++i) err += th_err[i], pw += th_pow[i];
    m.type = k::kNVFP4;
    m.scale = scale;
    m.raw = dalloc<uint8_t>(out.size());
    CU(cudaMemcpy(m.raw, out.data(), out.size(), cudaMemcpyHostToDevice));
    static double tot_err = 0, tot_n = 0, tot_mib = 0;
    tot_err += std::sqrt(err / std::max(pw, 1e-30)), tot_n += 1, tot_mib += out.size() / 1048576.0;
    g_dense4_note = "IK2_DENSE4: " + std::to_string((int) tot_n) + " matrices as NVFP4, " + std::to_string((int) tot_mib) +
                    " MiB (mean relative error " + std::to_string(tot_err / tot_n) + ")";
    return true;
}

struct SegPack {
    float* dst[6];
    int off[7];
    int n;
};
// (float4 a thread when every width is a multiple of 4 - the segments' lookup unrolled, so the parameters stay in
// the constant bank instead of being copied to local memory for a dynamic index)
__global__ void unpack_segments4_kernel(const float4* __restrict__ src, int T, SegPack p) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const int stride4 = p.off[p.n] >> 2;
    if (c4 >= stride4 || t >= T) return;
    const float4 v = src[(size_t) t * stride4 + c4];
    const int col = c4 << 2;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            *(float4*) (p.dst[s] + (size_t) t * w + (col - p.off[s])) = v;
        }
    }
}
__global__ void unpack_segments_kernel(const float* __restrict__ src, int T, SegPack p) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const int stride = p.off[p.n];
    if (col >= stride || t >= T) return;
    const float v = src[(size_t) t * stride + col];
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        if (s < p.n && col >= p.off[s] && col < p.off[s + 1]) {
            const int w = p.off[s + 1] - p.off[s];
            p.dst[s][(size_t) t * w + (col - p.off[s])] = v;
        }
    }
}
void unpack_segments(const float* src, int T, const std::initializer_list<std::pair<float*, int>>& segs, cudaStream_t s) {
    SegPack p{};
    p.n = (int) segs.size();
    int off = 0, idx = 0;
    bool vec = ((uintptr_t) src & 15) == 0;
    p.off[0] = 0;
    for (const auto& sg : segs) {
        p.dst[idx] = sg.first;
        vec = vec && (sg.second & 3) == 0 && ((uintptr_t) sg.first & 15) == 0;
        off += sg.second;
        p.off[++idx] = off;
    }
    if (vec) {
        const dim3 grid((unsigned) ((off / 4 + 255) / 256), (unsigned) T);
        unpack_segments4_kernel<<<grid, 256, 0, s>>>((const float4*) src, T, p);
    } else {
        const dim3 grid((unsigned) ((off + 255) / 256), (unsigned) T);
        unpack_segments_kernel<<<grid, 256, 0, s>>>(src, T, p);
    }
}

struct MatPart {
    std::string name;
    int N = 0;
    std::vector<float> f32;
};

void ensure_stage(size_t nb) {
    if (nb > g_stage_bytes) {
        if (g_stage) cudaFree(g_stage);
        g_stage = dalloc<uint8_t>(g_stage_bytes = nb);
    }
}

Mat load_fused_f16(const Shards& S, const std::vector<MatPart>& parts, int Kd) {
    int N_tot = 0;
    for (const auto& pt : parts) N_tot += pt.N;
    Mat m;
    m.N = N_tot;
    m.K = Kd;
    m.f16 = dalloc<uint16_t>((size_t) N_tot * Kd);
    int row = 0;
    for (const auto& pt : parts) {
        if (pt.f32.empty()) {
            const auto* t = S.info(pt.name);
            if (!t) die("no tensor " + pt.name);
            if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
            if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
                die(pt.name + ": type " + t->type_name() + " not read here");
            const size_t nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data(pt.name), nb, cudaMemcpyHostToDevice));
            k::decode_f16((int) t->type, g_stage, (size_t) pt.N * Kd, m.f16 + (size_t) row * Kd, g_s);
        } else {
            const size_t nb = pt.f32.size() * 4;
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, pt.f32.data(), nb, cudaMemcpyHostToDevice));
            k::to_f16((const float*) g_stage, pt.f32.size(), m.f16 + (size_t) row * Kd, g_s);
        }
        row += pt.N;
    }
    CU(cudaStreamSynchronize(g_s));
    return m;
}

bool try_load_fused_raw(const Shards& S, const std::vector<MatPart>& parts, int Kd, Mat& out, bool q4 = false) {
    int ty = -1, N_tot = 0;
    size_t nb_tot = 0;
    for (const auto& pt : parts) {
        if (!pt.f32.empty()) return false;
        const auto* t = S.info(pt.name);
        if (!t) die("no tensor " + pt.name);
        if (t->elements() != (uint64_t) pt.N * Kd) die(pt.name + ": " + std::to_string(t->elements()) + " values");
        if (!k::block_values((int) t->type) || Kd % k::block_values((int) t->type))
            die(pt.name + ": type " + t->type_name() + " not read here");
        if (ty < 0) ty = (int) t->type;
        else if (ty != (int) t->type) return false;
        N_tot += pt.N;
        nb_tot += tensor_bytes(*t);
    }
    out = Mat{};
    out.type = ty;
    out.N = N_tot;
    out.K = Kd;
    {
        std::vector<const uint8_t*> ps;
        std::vector<size_t> vs;
        std::vector<std::string> names;
        for (const auto& pt : parts) ps.push_back(S.data(pt.name)), vs.push_back((size_t) pt.N * Kd), names.push_back(pt.name);
        if (q4 && upload_nvfp4(out, ps, vs, names)) return true;
        if (upload_planar(out, ps, vs)) return true;
    }
    out.raw = dalloc<uint8_t>(nb_tot);
    size_t off = 0;
    for (const auto& pt : parts) {
        const size_t nb = tensor_bytes(*S.info(pt.name));
        CU(cudaMemcpy(out.raw + off, S.data(pt.name), nb, cudaMemcpyHostToDevice));
        off += nb;
    }
    return true;
}

// one token's product over a dense matrix kept as the GGUF's blocks, or planar
void mv1(const Mat& m, const float* x, float* y) {
    if (m.q8) k::mv_q8p(m.q8, m.q8d, m.N, m.K, x, y, g_s);
    else k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s, m.scale);
}
// ... with up to two short convs on its rows: the planar Q8 product has them as its epilogue (a launch less each;
// those rows of y are then not written), any other matrix gets the product and then the convs
void mv1c(const Mat& m, const float* x, float* y, const k::MvConv& c0, const k::MvConv& c1 = k::MvConv{}) {
    if (m.q8) {
        k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, x, y, c0, c1, g_s);
        return;
    }
    k::mv_blocks(m.type, m.raw, m.N, m.K, x, y, g_s, m.scale);
    for (const k::MvConv* cv : {&c0, &c1})
        if (cv->n) k::conv4_res(y + cv->r0, cv->hist, cv->w, cv->dyn, cv->heads, 1, cv->n, cv->res, cv->y, g_s);
}

bool g_rec = false;
bool allow_short_batch_products() {
    static const bool verify_only = getenv("IK2_VERIFY_ONLY") && atoi(getenv("IK2_VERIFY_ONLY"));
    return !verify_only || g_rec;
}
uint16_t* g_w16 = nullptr;   // a matrix's FP16 decode for the prompt path's GEMMs (the largest of a layer's)
size_t g_w16_n = 0;          // values it holds
// IK2_W16_KEEP=1: a layer-major prompt pass whose scratch the cache lends keeps a visit's dense matrices' FP16 decodes
// (a part of that scratch, g_w16k: every planar matrix of the largest layer) for the visit's later sub-chunks, so a
// matrix is decoded once a visit instead of once a sub-chunk (the same values, the same GEMMs)
bool g_w16k_on = false;
size_t g_w16k_vals = 0;      // (the largest layer's planar matrices, values)
uint16_t* g_w16k = nullptr;  // (the pass's: null outside one)
size_t g_w16k_used = 0;
std::vector<std::pair<const int8_t*, uint16_t*>> g_w16k_tab;   // (the visit's decodes so far)
const uint16_t* w16k_get(const int8_t* q8, const uint16_t* q8d, size_t n) {
    if (!g_w16k) return nullptr;
    for (const auto& e : g_w16k_tab)
        if (e.first == q8) return e.second;
    if (g_w16k_used + n > g_w16k_vals) return nullptr;
    uint16_t* w = g_w16k + g_w16k_used;
    g_w16k_used += (n + 127) / 128 * 128;   // (256 bytes apart, as the buffers cuBLAS is given elsewhere)
    k::decode_q8p_f16(q8, q8d, n, w, g_s);
    g_w16k_tab.push_back({q8, w});
    return w;
}
// Y [T][N] = X [T][K] . W^T: one token straight over the blocks (x32), more through an FP16 decode and a GEMM (x16).
// A matrix larger than the decode buffer (the head: its few rows of logits) goes a token at a time over its blocks.
void matmul(const Mat& m, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    if (m.f16) {   // (an FP16 shadow of scaled blocks, add_f16_shadow, holds the blocks' values: the scale here)
        gemm16(m.f16, m.N, m.K, x16, T, Y, ldy, 0.0f, m.raw ? m.scale : 1.0f);
        return;
    }
    static const bool use_q8_tile = getenv("IK2_Q8_TILE") && atoi(getenv("IK2_Q8_TILE"));
    if (use_q8_tile && allow_short_batch_products() && m.q8 && T >= 2 && T <= 16 && m.K % 32 == 0) {
        k::q8_tile(m.q8, m.q8d, m.N, m.K, x16, T, Y, ldy, g_s);
        return;
    }
    if (m.q8 && T >= 4 && (size_t)m.N * m.K > g_w16_n && g_w16_n >= (size_t)m.K) {
        const int rows = (int)(g_w16_n / m.K);
        for (int r = 0; r < m.N; r += rows) {
            const int n = std::min(rows, m.N - r);
            k::decode_q8p_f16(m.q8 + (size_t)r * m.K, m.q8d + (size_t)r * (m.K / 32), (size_t)n * m.K, g_w16, g_s);
            gemm16(g_w16, n, m.K, x16, T, Y + r, ldy);
        }
        return;
    }
    if (m.K <= 8192 && (T == 1 || (size_t) m.N * m.K > g_w16_n)) {
        // (more tokens over a matrix of NVFP4 blocks - the head: its rows read once for up to 8 of them; IK2_MV_MULTI=0:
        //  a token at a time; IK2_MV_CHECK=1: both, compared bit for bit - a measurement switch;
        //  IK2_MV_MULTI=2, the default: an NVFP4 matrix's tokens on the tensor cores, their FP16 rows - not bit for bit,
        //  the same KL on rec4 and 4.1x faster for 8 tokens; 1: the bit-exact kernel)
        static const int multi = getenv("IK2_MV_MULTI") ? atoi(getenv("IK2_MV_MULTI")) : 2;
        static const bool check = getenv("IK2_MV_CHECK") && atoi(getenv("IK2_MV_CHECK"));
        if (T > 1 && !m.q8 && multi) {
            bool mma = multi == 2 && x16 && m.type == k::kNVFP4 && ldy == m.N && m.N % 16 == 0 && m.K % 64 == 0;
            for (int t0 = 0; mma && t0 < T; t0 += k::kGroupMax)
                mma = k::mv_nvfp4_mma(m.raw, m.N, m.K, x16 + (size_t) t0 * m.K, std::min(k::kGroupMax, T - t0),
                                      Y + (size_t) t0 * ldy, m.scale, g_s);
            if (!mma) k::mv_blocks_multi(m.type, m.raw, m.N, m.K, x32, m.K, T, Y, ldy, g_s, m.scale);
            if (check) {
                static float* ref = nullptr;
                static size_t ref_n = 0;
                const size_t n = (size_t) T * m.N;
                if (n > ref_n) {
                    if (ref) CU(cudaFree(ref));
                    CU(cudaMalloc(&ref, n * 4));
                    ref_n = n;
                }
                for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, ref + (size_t) t * m.N);
                std::vector<float> a((size_t) m.N), b((size_t) m.N);
                size_t bad = 0;
                for (int t = 0; t < T; ++t) {
                    CU(cudaMemcpyAsync(a.data(), Y + (size_t) t * ldy, (size_t) m.N * 4, cudaMemcpyDeviceToHost, g_s));
                    CU(cudaMemcpyAsync(b.data(), ref + (size_t) t * m.N, (size_t) m.N * 4, cudaMemcpyDeviceToHost, g_s));
                    CU(cudaStreamSynchronize(g_s));
                    for (int r = 0; r < m.N; ++r) bad += std::memcmp(&a[r], &b[r], 4) != 0;
                }
                static size_t n_cmp = 0, n_bad = 0;
                n_cmp += n, n_bad += bad;
                if (bad || (n_cmp / n) % 200 == 1)
                    std::fprintf(stderr, "IK2_MV_CHECK: %d tokens x %d rows, %zu differ; so far %zu of %zu\n", T, m.N,
                                 bad, n_bad, n_cmp);
            }
            return;
        }
        for (int t = 0; t < T; ++t) mv1(m, x32 + (size_t) t * m.K, Y + (size_t) t * ldy);
        return;
    }
    if (m.q8) {
        if (const uint16_t* kept = w16k_get(m.q8, m.q8d, (size_t) m.N * m.K)) {   // (IK2_W16_KEEP)
            gemm16(kept, m.N, m.K, x16, T, Y, ldy, 0.0f, 1.0f);
            return;
        }
        k::decode_q8p_f16(m.q8, m.q8d, (size_t) m.N * m.K, g_w16, g_s);
    } else {
        k::decode_f16(m.type, m.raw, (size_t) m.N * m.K, g_w16, g_s);
    }
    gemm16(g_w16, m.N, m.K, x16, T, Y, ldy, 0.0f, m.q8 ? 1.0f : m.scale);
}

std::vector<float> host_f32(const Shards& S, const std::string& n, size_t expect) {
    const auto* t = S.info(n);
    if (!t) die("no tensor " + n);
    if (t->elements() != expect) die(n + ": " + std::to_string(t->elements()) + " values, expected " + std::to_string(expect));
    std::vector<float> v(expect);
    const uint8_t* p = S.data(n);
    if (t->type == 0) {
        std::memcpy(v.data(), p, expect * 4);
    } else if (t->type == 30) {
        for (size_t i = 0; i < expect; ++i) v[i] = bf16_to_f32((uint16_t) (p[2 * i] | (p[2 * i + 1] << 8)));
    } else if (k::block_values((int) t->type)) {
        k::decode_host((int) t->type, p, expect, v.data());
    } else {
        die(n + ": type " + t->type_name());
    }
    return v;
}
float* dev_f32(const std::vector<float>& v) {
    float* p = dalloc<float>(v.size());
    CU(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
uint16_t* dev_f16(const std::vector<float>& v) {
    const size_t nb = v.size() * 4;
    ensure_stage(nb);
    CU(cudaMemcpy(g_stage, v.data(), nb, cudaMemcpyHostToDevice));
    uint16_t* p = dalloc<uint16_t>(v.size());
    k::to_f16((const float*) g_stage, v.size(), p, g_s);
    CU(cudaStreamSynchronize(g_s));
    return p;
}
// The GGUF can store expanded BF16 in nominal F32 tensors. Only build the
// compact decode copy when every discarded bit is zero.
uint16_t* exact_bf16(const std::vector<float>& values) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        uint32_t word;
        std::memcpy(&word, &values[i], sizeof(word));
        if (word & 0xffffu) return nullptr;
        bits[i] = word >> 16;
    }
    uint16_t* device = dalloc<uint16_t>(bits.size());
    CU(cudaMemcpy(device, bits.data(), bits.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    return device;
}

float* load_f32(const Shards& S, const std::string& n, size_t expect) { return dev_f32(host_f32(S, n, expect)); }
uint16_t* load_f16(const Shards& S, const std::string& n, size_t expect) { return dev_f16(host_f32(S, n, expect)); }

// ---- loading the experts into pinned host memory: pread from the files, several at once

#ifdef _WIN32
inline void* ik2_anon_alloc(size_t bytes) {
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}
inline void ik2_anon_free(void* p, size_t) {
    if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#else
inline void* ik2_anon_alloc(size_t bytes) {
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void ik2_anon_free(void* p, size_t bytes) {
    if (p) ::munmap(p, bytes);
}
#endif

struct Pinned {
    struct Block {
        void* ptr = nullptr;
        size_t bytes = 0;
        bool mapped = false;
        bool registered = false;
    };
    std::vector<Block> blocks;
    ~Pinned() {
        for (const auto& b : blocks) {
            if (b.mapped) {
                if (b.registered) cudaHostUnregister(b.ptr);
                ik2_anon_free(b.ptr, b.bytes);
            } else if (b.ptr) {
                cudaFreeHost(b.ptr);
            }
        }
    }
};

void read_into_strided(const std::string& path, uint64_t off, int n_exp, size_t exp_bytes, size_t dst_stride,
                       uint8_t* dst) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const DWORD want = (DWORD) std::min(chunk, exp_bytes - done);
            OVERLAPPED ov{};
            const uint64_t pos = eoff + done;
            ov.Offset = (DWORD) (pos & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD) (pos >> 32);
            DWORD got = 0;
            if (!ReadFile(h, ep + done, want, &got, &ov) || got == 0) {
                CloseHandle(h);
                die("read failed: " + path);
            }
            done += (size_t) got;
        }
    }
    CloseHandle(h);
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    const size_t chunk = 64ull << 20;
    for (int e = 0; e < n_exp; ++e) {
        size_t done = 0;
        uint8_t* ep = dst + (size_t) e * dst_stride;
        const uint64_t eoff = off + (uint64_t) e * exp_bytes;
        while (done < exp_bytes) {
            const ssize_t r = ::pread(fd, ep + done, std::min(chunk, exp_bytes - done), (off_t) (eoff + done));
            if (r <= 0) die("read failed: " + path);
            done += (size_t) r;
        }
    }
    posix_fadvise(fd, (off_t) off, (off_t) ((uint64_t) n_exp * exp_bytes), POSIX_FADV_DONTNEED);
    ::close(fd);
#endif
}

// ---- the expert cache in VRAM: per-size-class pools, O(1) S3-FIFO with ghost history

// GPU d's half of role r (0 gate, 1 up, 2 down) of an expert: offset in the role's part, bytes (IK2_TP)
inline void tp_part(const Layer& Ly, int d, int r, size_t& off, size_t& bytes) {
    const size_t rows = r < 2 ? (size_t) g_tp_F : (size_t) g_tp_C, rb = Ly.eb[r] / rows, half = rows / 2;
    off = (size_t) d * half * rb, bytes = half * rb;
}
inline size_t tp_bytes(const Layer& Ly, int d) {
    size_t o, b, t = 0;
    for (int r = 0; r < 3; ++r) tp_part(Ly, d, r, o, b), t += b;
    return t;
}
struct ExpertCache {
    static constexpr uint8_t kMaxFreq = 7;
    struct Pool {
        size_t slot_bytes = 0;
        int n_slots = 0, prob_cap = 0, n_layers = 0;
        int n_active = 0;               // slots in use as cache; [n_active, n_own) lent out (lend)
        int n_own = 0;                  // slots in data; [n_own, n_slots) are borrowed ones (kv_lend_init)
        int n_ext_on = 0;               // borrowed slots in use now
        uint8_t* data = nullptr;
        std::vector<uint8_t*> ext;      // borrowed slot (s - n_own) -> its address
        std::vector<uint8_t> ext_on;    // borrowed slot (s - n_own) in use as cache
        uint8_t* at(int s) const { return s < n_own ? data + (size_t) s * slot_bytes : ext[s - n_own]; }
        int live() const { return n_active + n_ext_on; }
        std::vector<int> owner;         // slot -> expert idx (l * E + e), -1 if free
        std::vector<uint64_t> used;     // slot -> last tick
        std::vector<uint64_t> sseq;     // slot -> lazy batch seq (0: none)
        std::vector<uint8_t> qid;       // 0=free, 1=prob, 2=main
        std::vector<uint8_t> freq;      // saturating access counter [0..kMaxFreq]
        std::vector<int> prev, next;
        int prob_head = -1, prob_tail = -1, prob_sz = 0;
        int main_head = -1, main_tail = -1, main_sz = 0;
        int free_head = -1;
        uint64_t ghost_seq = 1;
    };

    int n_layers = 0, E = 0;
    std::vector<Pool> pools;
    std::vector<int> layer_pool;       // layer l -> pool index (-1 if on another GPU)
    std::vector<int> loc;              // l * E + e -> slot in pools[layer_pool[l]], or -1
    std::vector<uint64_t> ghost_at;    // l * E + e -> ghost_seq when evicted in decode (0: none)
    int last_handle = -1;
    bool scan = false;   // a long prefill's pass (evict_scan; IK2_SCAN=0: off)
    int tp = -1;         // IK2_TP: this GPU's half of every expert (its index), not whole experts
    uint64_t tick = 0, hits = 0, misses = 0, bytes_up = 0;
    double t_up = 0;
    ik2::cache::Schedule schedule;
    uint64_t admission_skips = 0;

    // Current picks are pinned before looking for victims; a lazy copy still in flight is never evicted.
    // Keep the original FIFO queues consistent, so prefill/lend/give_back can still use them unchanged.
    int schedule_victim(const Pool& P, uint64_t t) const {
        int best = -1;
        float lowest = 0.0f;
        for (int s = 0; s < P.n_slots; ++s) {   // (a slot lent out or taken back has no owner)
            if (P.owner[s] < 0 || P.used[s] >= t || P.sseq[s] > g_seq_done) continue;
            const float value = schedule.value(P.owner[s]);
            if (best < 0 || value < lowest) best = s, lowest = value;
        }
        return best;
    }
    bool worth_admitting(int l, int e, uint64_t t) const {
        if (!schedule.active || schedule.admit_always) return true;
        const Pool& P = pools[layer_pool[l]];
        if (P.free_head >= 0) return true;
        const int s = schedule_victim(P, t);
        return s >= 0 && schedule.value(l * E + e) > schedule.value(P.owner[s]);
    }
    // (learn = false: the slots stamped, the policy's priorities not changed - see IK2_WIN_FIXED)
    void observe_decode(int visit, int l, const int* top, int count, uint64_t t, bool learn = true) {
        if (learn) schedule.observe(visit, l, top, count);
        else schedule.at(visit);
        if (!schedule.active) return;
        Pool& P = pools[layer_pool[l]];
        for (int i = 0; i < count; ++i) {
            const int s = loc[l * E + top[i]];
            if (s >= 0) P.used[s] = t;
        }
    }

    static void push_back(Pool& P, int q, int s) {
        P.qid[s] = (uint8_t) q;
        P.prev[s] = -1;
        P.next[s] = -1;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (tl < 0) hd = tl = s;
        else P.next[tl] = s, P.prev[s] = tl, tl = s;
        ++sz;
    }
    static int pop_front(Pool& P, int q) {
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        const int s = hd;
        if (s < 0) return -1;
        hd = P.next[s];
        if (hd >= 0) P.prev[hd] = -1;
        else tl = -1;
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
        return s;
    }
    static int evict_from_prob(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        const int n = P.prob_sz;
        for (int i = 0; i < n; ++i) {
            const int s = pop_front(P, 1);
            if (P.used[s] >= t) {
                push_back(P, 1, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    push_back(P, 1, s);
                    continue;
                }
            }
            if (P.freq[s] > 0) {
                P.freq[s] = std::min<uint8_t>(P.freq[s] - 1, 1);
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    static int evict_from_main(Pool& P, uint64_t t, bool& saw_busy_lazy) {
        int pinned_run = 0;
        while (P.main_sz > 0 && pinned_run < P.main_sz) {
            const int s = pop_front(P, 2);
            if (P.used[s] >= t) {
                ++pinned_run;
                push_back(P, 2, s);
                continue;
            }
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) {
                    saw_busy_lazy = true;
                    ++pinned_run;
                    push_back(P, 2, s);
                    continue;
                }
            }
            pinned_run = 0;
            if (P.freq[s] > 0) {
                --P.freq[s];
                push_back(P, 2, s);
                continue;
            }
            return s;
        }
        return -1;
    }
    // A pass that streams nearly every expert of every layer in order (a long prefill), once the cache is full:
    // the victim is the most recently taken probation slot that is free to go (in practice an expert of the layer
    // just computed), not the oldest. Under the usual order such a pass, larger than the cache, evicts the experts of
    // the layers it is about to reach, and the next pass finds none of them (32k after other prompts: 9% hits);
    // like this, the streamed experts take turns in a few slots and the rest of the cache stays for the next pass.
    static int evict_scan(Pool& P, uint64_t t) {
        for (int s = P.prob_tail; s >= 0; s = P.prev[s]) {
            if (P.used[s] >= t) continue;
            if (P.sseq[s] > g_seq_done) {
                lazy_poll();
                if (P.sseq[s] > g_seq_done) continue;
            }
            unlink(P, s);
            return s;
        }
        return -1;
    }
    static int alloc_slot(Pool& P, uint64_t t, bool scan = false) {
        if (P.free_head >= 0) {
            const int s = P.free_head;
            P.free_head = P.next[s];
            P.next[s] = P.prev[s] = -1;
            return s;
        }
        if (scan) {
            const int s = evict_scan(P, t);
            if (s >= 0) return s;
        }
        for (int attempt = 0; attempt < 2; ++attempt) {
            bool saw_busy_lazy = false;
            int s = -1;
            if (P.prob_sz > P.prob_cap || P.main_sz == 0) {
                s = evict_from_prob(P, t, saw_busy_lazy);
                if (s < 0) s = evict_from_main(P, t, saw_busy_lazy);
            } else {
                s = evict_from_main(P, t, saw_busy_lazy);
                if (s < 0) {
                    const int prev_main = P.main_sz;
                    s = evict_from_prob(P, t, saw_busy_lazy);
                    if (s < 0 && P.main_sz > prev_main) s = evict_from_main(P, t, saw_busy_lazy);
                }
            }
            if (s >= 0) return s;
            if (attempt == 0 && saw_busy_lazy) {
                CU(cudaStreamSynchronize(g_cs));
                if (g_ls) CU(cudaStreamSynchronize(g_ls));
                g_seq_done = g_seq_next - 1;
                continue;
            }
            break;
        }
        die("expert cache: no slot free");
    }

    void init(const std::vector<Layer>& L, int dev, int n_layers_in, int E_in, size_t budget) {
        n_layers = n_layers_in;
        E = E_in;
        layer_pool.assign(n_layers, -1);
        loc.assign((size_t) n_layers * E, -1);
        ghost_at.assign((size_t) n_layers * E, 0);
        struct Group {
            size_t sb;
            std::vector<int> layers;
        };
        std::map<size_t, std::vector<int>> by_sb;
        for (int l = 0; l < n_layers; ++l) {
            if (dev >= 0 && L[l].dev != dev) continue;   // (dev -1: every layer, an expert-parallel GPU)
            const size_t eb = tp >= 0 ? tp_bytes(L[l], tp) : L[l].eb[0] + L[l].eb[1] + L[l].eb[2];
            const size_t sb = (eb + 255) / 256 * 256;
            by_sb[sb].push_back(l);
        }
        std::vector<Group> grps;
        for (auto& kv : by_sb) grps.push_back({kv.first, std::move(kv.second)});
        auto min_req_bytes = [&]() {
            size_t s = 0;
            for (const auto& g : grps) s += (size_t) std::min(E, (int) g.layers.size() * E) * g.sb;
            return s;
        };
        while (grps.size() > 1 && (min_req_bytes() > budget || grps.size() > 4)) {
            size_t best_waste = SIZE_MAX;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < grps.size(); ++i) {
                const size_t w = grps[i].layers.size() * (grps[i + 1].sb - grps[i].sb);
                if (w < best_waste) best_waste = w, best_i = i;
            }
            grps[best_i + 1].layers.insert(grps[best_i + 1].layers.end(), grps[best_i].layers.begin(),
                                           grps[best_i].layers.end());
            grps.erase(grps.begin() + (ptrdiff_t) best_i);
        }
        const size_t hard_min = min_req_bytes();
        if (hard_min > budget)
            die("--cache-gb too small: need at least " + std::to_string((hard_min + (1 << 20) - 1) >> 20) + " MiB");
        size_t soft_min = 0;
        for (const auto& g : grps) soft_min += (size_t) std::min(E + 16, (int) g.layers.size() * E) * g.sb;
        const int min_base = soft_min <= budget ? E + 16 : E;

        pools.resize(grps.size());
        std::vector<int> pmin(grps.size()), pmax(grps.size());
        for (size_t p = 0; p < grps.size(); ++p) {
            pools[p].slot_bytes = grps[p].sb;
            pools[p].n_layers = (int) grps[p].layers.size();
            for (int l : grps[p].layers) layer_pool[l] = (int) p;
            pmax[p] = pools[p].n_layers * E;
            pmin[p] = std::min(min_base, pmax[p]);
        }
        auto used_for = [&](double spl) {
            size_t u = 0;
            for (size_t p = 0; p < pools.size(); ++p) {
                const int ns = std::clamp((int) std::floor(pools[p].n_layers * spl), pmin[p], pmax[p]);
                u += (size_t) ns * pools[p].slot_bytes;
            }
            return u;
        };
        double lo = 0.0, hi = (double) E;
        for (int it = 0; it < 60; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (used_for(mid) <= budget) lo = mid;
            else hi = mid;
        }
        size_t used = 0;
        for (size_t p = 0; p < pools.size(); ++p) {
            pools[p].n_slots = std::clamp((int) std::floor(pools[p].n_layers * lo), pmin[p], pmax[p]);
            used += (size_t) pools[p].n_slots * pools[p].slot_bytes;
        }
        size_t rem = budget - used;
        bool grew = true;
        if (const char* fs = getenv("IK2_POOL_SLOTS")) {   // (measurement: "a,b" - the pools' slots as given)
            int a = 0, b = 0;
            if (std::sscanf(fs, "%d,%d", &a, &b) == 2 && pools.size() == 2) pools[0].n_slots = a, pools[1].n_slots = b, grew = false;
        }
        while (grew) {
            grew = false;
            for (size_t p = 0; p < pools.size(); ++p) {
                if (pools[p].n_slots < pmax[p] && pools[p].slot_bytes <= rem) {
                    ++pools[p].n_slots;
                    rem -= pools[p].slot_bytes;
                    grew = true;
                }
            }
        }
        for (size_t p = 0; p < pools.size(); ++p) {
            Pool& P = pools[p];
            P.prob_cap = std::max(1, P.n_slots / 5);
            P.data = dalloc<uint8_t>((size_t) P.n_slots * P.slot_bytes);
            P.owner.assign(P.n_slots, -1);
            P.used.assign(P.n_slots, 0);
            P.sseq.assign(P.n_slots, 0);
            P.qid.assign(P.n_slots, 0);
            P.freq.assign(P.n_slots, 0);
            P.prev.assign(P.n_slots, -1);
            P.next.assign(P.n_slots, -1);
            for (int s = 0; s < P.n_slots - 1; ++s) P.next[s] = s + 1;
            P.free_head = P.n_slots > 0 ? 0 : -1;
            P.n_active = P.n_own = P.n_slots;
        }
    }
    // IK2_KV_LEND=1: the unused ends of the full-attention visits' K / V arrays as cache slots.  --max-context sets
    // the arrays' size (2 GiB at 128k with FP8), a conversation fills them from the front, and the expert cache
    // beside them is what decides the speed on a small card.  The slots lie from an array's end down, a level being
    // one slot in each array; kv_rows() is told the context's end before every forward and takes back the levels the
    // rows are about to reach (their experts are dropped: computed by the CPU lane or copied again like any miss),
    // and puts levels back in use when the context is shorter again.
    struct KvLend {
        int pool = -1, n_arr = 0, levels = 0, on = 0, margin = 0;
        size_t arr_bytes = 0, row_bytes = 0;
        uint64_t taken = 0, given = 0;
    } kv;
    void kv_lend_init(int p, const std::vector<uint8_t*>& arrs, size_t arr_bytes, size_t row_bytes, int margin_rows) {
        Pool& P = pools[p];
        const int n_arr = (int) arrs.size();
        int levels = (int) (arr_bytes / P.slot_bytes);
        levels = std::min(levels, n_arr > 0 ? std::max(0, P.n_layers * E - P.n_slots) / n_arr : 0);
        if (levels <= 0) return;
        kv.pool = p, kv.n_arr = n_arr, kv.levels = levels, kv.on = 0, kv.margin = margin_rows;
        kv.arr_bytes = arr_bytes, kv.row_bytes = row_bytes;
        const int k = levels * n_arr;
        P.ext.resize(k);
        for (int j = 0; j < levels; ++j)
            for (int a = 0; a < n_arr; ++a) P.ext[(size_t) j * n_arr + a] = arrs[a] + arr_bytes - (size_t) (j + 1) * P.slot_bytes;
        P.ext_on.assign(k, 0);
        P.n_slots += k;
        P.owner.resize(P.n_slots, -1);
        P.used.resize(P.n_slots, 0);
        P.sseq.resize(P.n_slots, 0);
        P.qid.resize(P.n_slots, 0);
        P.freq.resize(P.n_slots, 0);
        P.prev.resize(P.n_slots, -1);
        P.next.resize(P.n_slots, -1);
    }
    int kv_levels_for(int rows, size_t slack) const {
        const size_t need = (size_t) (rows + kv.margin) * kv.row_bytes + slack;
        if (need >= kv.arr_bytes) return 0;
        return (int) std::min<size_t>((size_t) kv.levels, (kv.arr_bytes - need) / pools[kv.pool].slot_bytes);
    }
    // rows: the context's end after the forward about to run (its K / V rows are [0, rows))
    void kv_rows(int rows) {
        if (kv.pool < 0) return;
        Pool& P = pools[kv.pool];
        int target = kv.on;
        const int must = kv_levels_for(rows, 0);
        if (must < kv.on) {
            target = must;
        } else {   // (back in use only with half a slot to spare: no flapping around a boundary)
            const int may = kv_levels_for(rows, P.slot_bytes / 2);
            if (may > kv.on) target = may;
        }
        if (target == kv.on) return;
        // Nothing may be in flight on either side of the boundary: a copy into a slot being taken back (a prefetched
        // expert nobody waited for), or K / V rows still being written where a slot is about to be.
        CU(cudaStreamSynchronize(g_s));
        CU(cudaStreamSynchronize(g_cs));
        if (g_ls) CU(cudaStreamSynchronize(g_ls));
        g_seq_done = g_seq_next - 1;
        for (int i = std::min(target, kv.on) * kv.n_arr; i < std::max(target, kv.on) * kv.n_arr; ++i) {
            const int s = P.n_own + i;
            if (target < kv.on) {
                unlink(P, s);
                if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
                P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
                P.ext_on[i] = 0;
                ++kv.taken;
            } else {
                P.ext_on[i] = 1;
                ++kv.given;
            }
        }
        kv.on = target;
        P.n_ext_on = target * kv.n_arr;
        P.prob_cap = std::max(1, P.live() / 5);
        rebuild_free(P);
    }
    int total_slots() const {
        int s = 0;
        for (const auto& P : pools) s += P.n_slots;
        return s;
    }
    size_t total_bytes() const {
        size_t b = 0;
        for (const auto& P : pools) b += (size_t) P.n_slots * P.slot_bytes;
        return b;
    }
    uint64_t& slot_sseq(int handle) { return pools[handle >> 20].sseq[handle & 0xfffff]; }
    uint64_t& slot_used(int handle) { return pools[handle >> 20].used[handle & 0xfffff]; }
    // the slot of expert e of layer l, its blocks copied in if missing; pinned for this tick (not evicted in it)
    // st: the stream the copy is queued on; *missed (given): whether it was copied in now
    // copy false: the slot is taken but its blocks are the caller's to copy in (copy_in)
    uint8_t* get(const Layer& Ly, int l, int e, uint64_t t, cudaStream_t st = nullptr, bool* missed = nullptr,
                 bool copy = true, bool is_prefill = false) {
        if (!st) st = g_s;
        if (missed) *missed = false;
        const int idx = l * E + e;
        const int p = layer_pool[l];
        Pool& P = pools[p];
        if (loc[idx] >= 0) {
            const int s = loc[idx];
            ++hits;
            P.used[s] = t;
            if (P.freq[s] < kMaxFreq) ++P.freq[s];
            last_handle = (p << 20) | s;
            return P.at(s);
        }
        ++misses;
        if (missed) *missed = true;
        int best = schedule.active && P.free_head < 0 ? schedule_victim(P, t) : -1;
        if (best >= 0) unlink(P, best);
        else best = alloc_slot(P, t, scan);
        if (P.owner[best] >= 0) {
            const int old_idx = P.owner[best];
            loc[old_idx] = -1;
            if (!is_prefill) ghost_at[old_idx] = P.ghost_seq;
        }
        if (!is_prefill) ++P.ghost_seq;
        const bool is_ghost = !is_prefill && ghost_at[idx] != 0 && (P.ghost_seq - ghost_at[idx]) <= (uint64_t) P.live();
        P.owner[best] = idx;
        P.used[best] = t;
        P.sseq[best] = 0;
        P.freq[best] = is_ghost ? 1 : 0;
        push_back(P, is_ghost ? 2 : 1, best);
        loc[idx] = best;
        last_handle = (p << 20) | best;
        uint8_t* dst = P.at(best);
        if (copy) copy_in(Ly, e, dst, st);
        return dst;
    }
    static void unlink(Pool& P, int s) {
        const int q = P.qid[s];
        if (!q) return;
        int& hd = q == 1 ? P.prob_head : P.main_head;
        int& tl = q == 1 ? P.prob_tail : P.main_tail;
        int& sz = q == 1 ? P.prob_sz : P.main_sz;
        if (P.prev[s] >= 0) P.next[P.prev[s]] = P.next[s];
        else hd = P.next[s];
        if (P.next[s] >= 0) P.prev[P.next[s]] = P.prev[s];
        else tl = P.prev[s];
        P.prev[s] = P.next[s] = -1;
        P.qid[s] = 0;
        --sz;
    }
    static void rebuild_free(Pool& P) {
        P.free_head = -1;
        auto add = [&](int s) {
            if (P.owner[s] < 0 && P.qid[s] == 0) P.next[s] = P.free_head, P.prev[s] = -1, P.free_head = s;
        };
        for (int s = P.n_slots - 1; s >= P.n_own; --s)
            if (P.ext_on[s - P.n_own]) add(s);
        for (int s = P.n_active - 1; s >= 0; --s) add(s);
    }
    // Lends the last k cache slots of pool p as one block of scratch (the experts in them are dropped), for a long
    // prefill whose passes stream the experts anyway; give_back() makes them cache slots again. Nothing may be in
    // flight on those slots (the caller synchronizes first).
    uint8_t* lend(int p, int k) {
        Pool& P = pools[p];
        if (k <= 0 || k > P.n_active) return nullptr;
        const int s0 = P.n_active - k;
        g_lent_owners.clear();
        for (int s = s0; s < P.n_active; ++s) {
            unlink(P, s);
            if (P.owner[s] >= 0) g_lent_owners.push_back(P.owner[s]);
            if (P.owner[s] >= 0) loc[P.owner[s]] = -1, P.owner[s] = -1;
            P.used[s] = 0, P.sseq[s] = 0, P.freq[s] = 0;
        }
        P.n_active = s0;
        rebuild_free(P);
        return P.data + (size_t) s0 * P.slot_bytes;
    }
    void give_back(int p) {
        Pool& P = pools[p];
        P.n_active = P.n_own;
        rebuild_free(P);
    }
    bool has(int l, int e) const { return loc[l * E + e] >= 0; }
    void copy_in(const Layer& Ly, int e, uint8_t* dst, cudaStream_t st) {
        if (tp >= 0) {   // (gate's half, up's half, down's half, packed)
            size_t off = 0;
            for (int r = 0; r < 3; ++r) {
                size_t o, b;
                tp_part(Ly, tp, r, o, b);
                CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r] + o, b, cudaMemcpyHostToDevice, st));
                off += b, bytes_up += b;
            }
            return;
        }
        if (Ly.host_contig) {
            CU(cudaMemcpyAsync(dst, Ly.host[0] + (size_t) e * Ly.slot_bytes, Ly.slot_bytes, cudaMemcpyHostToDevice, st));
            bytes_up += Ly.slot_bytes;
            return;
        }
        size_t off = 0;
        for (int r = 0; r < 3; ++r) {
            CU(cudaMemcpyAsync(dst + off, Ly.host[r] + (size_t) e * Ly.stride[r], Ly.eb[r], cudaMemcpyHostToDevice, st));
            off += Ly.eb[r];
            bytes_up += Ly.eb[r];
        }
    }
};

// ---- the forward

struct Work {
    static constexpr int kPackRing = 4;
    static constexpr int kMissBatch = 24;
    int Tm, ctx, nk_max, T_sup = 0;
    size_t blk_ld = 0, lg_cap = 0;
    float *h, *res, *r, *a, *tmp, *xq, *xk, *xv, *q, *kk, *vv, *rr, *gate, *sink, *dyn, *kconv, *vconv, *o, *lg;
    float *qkv;         // fused projection staging (aliases gu32)
    float *blocks;      // [n_blk][blk_ld][C]
    uint16_t *x16, *xk16, *xv16, *xq16_sup = nullptr;
    uint16_t *kv_k16 = nullptr, *kv_v16 = nullptr;
    int kv_tmp_cap = 0;
    int* pos;
    float* rlog;
    int* route_d;       // contiguous [S] top (int) followed by [S] weights (float)
    // the experts
    uint16_t *ex16, *w16, *h16;
    float *gu32, *y32, *sg, *su, *wt;
    int *gidx, *inv;
    const uint8_t** blob;
    int* tok;
    uint8_t *pack_h[kPackRing] = {}, *pack_d[kPackRing] = {};   // ring-buffered token path tables
    uint16_t* tp_h = nullptr;   // IK2_TP: the whole h, [S][F] FP16 (each GPU fills its half, then the other's)
    uint8_t* tp_pk = nullptr;   // (the decode's tables of this layer on the device: canonical blobs at +1536)
    float *y_h[kPackRing] = {};                                 // ring-buffered CPU lane outputs [64][C]
    int pack_slot = 0;
    float *x_h = nullptr;                                       // CPU lane inputs [8][C], pinned
    float *emb_h = nullptr;                                     // pinned host staging
    int *pos_h = nullptr, *route_h = nullptr;
    int *gidx_h[2] = {}, *inv_h[2] = {};
    float *sg_h[2] = {}, *su_h[2] = {}, *wt_h[2] = {};
    int *argmax_d = nullptr, *argmax_h = nullptr;
    std::vector<cudaEvent_t> miss_ev;
    // prefill: the next layer's experts copied in while this one runs (prefetch_layer)
    // the prefetches in flight, a ring by layer: their batches' events, expert -> its batch
    // (-1: not prefetched), the layer each slot is for
    static constexpr int kPfRing = 4;
    std::vector<cudaEvent_t> pf_evs[kPfRing];
    std::vector<int> pf_bs[kPfRing];
    int pf_layers[kPfRing] = {-1, -1, -1, -1};
    std::vector<int> miss_pos;   // expert -> its index among this layer's misses (-1: not one)
    std::vector<uint32_t> use;   // [layer * E + e] how many tokens each expert ran in prefills so far
    std::vector<uint64_t> use_tot;   // [layer] their sum
    float* wtr = nullptr;        // [S] the routing weight of each expert-sorted row
    float* wtr_h[2] = {nullptr, nullptr};
    // prefill attention: the relative bias of up to kRelbRows queries x heads, [rows * H][extent] (IK2_RELB=0: off)
    static constexpr int kRelbRows = 512;
    float* relb = nullptr;
    int relb_ext = 0;
    uint16_t* lg16 = nullptr;   // the prefill attention's probabilities (FP16, lg_cap of them; aliases gu32)
    size_t gu32_bytes = 0;   // (gu32's size: a lent scratch only replaces it when it needs more)
    size_t gu32_cap = 0;     // (the bytes gu32 points at now: gu32_bytes, or a lent scratch's)
    int T_host = 0;          // tokens the pinned host staging (pos_h, route_h, gidx_h, ..) holds
    std::vector<int> cnt, start, fill, hit_exps, miss_exps;
    std::vector<uint8_t*> slot_ptrs;
    std::vector<uint32_t> seen_stamp, gi_stamp;
    std::vector<char> seen_late;
    std::vector<int> gi_idx;
    uint32_t stamp = 0;
    float* logits;
    // A looped core's passes ([Tm][C] each): the stream the core was first given; the bank of the pass before (the
    // blocks it added after its first, then its final stream); a layer's four messages (q's, k's, v's, the MoE's);
    // its three attention inputs before the messages.
    float *lp_pre = nullptr, *lp_bank = nullptr, *lp_msg = nullptr, *lp_in = nullptr;
    float* lp_msg_all = nullptr;   // a token's messages of a pass, every core layer's ([n_core][4][C]): one launch a pass
    float* lp_g = nullptr;   // the message gates' scratch [3][Tm][2 rank + 2]
    float *lp_a = nullptr, *lp_f = nullptr;   // ... of a chunk's: [3][Tm][rank] and [2][Tm][C]
    float* logits_h = nullptr;   // the resident token path's logits, pinned [n_vocab]
    int *cand_d = nullptr, *cand_h = nullptr, *cand_part = nullptr;   // ... its candidates (k::cand_topk's out), scratch
    // a short prompt's experts by groups, every expert in VRAM (forward): the tables, pinned and on the device -
    // [rg_groups] pointers | n [rg_groups] | tok, row [rg_groups][kGroupMax] | sg, su, wt, id [rg_slots]
    uint8_t *rg_h = nullptr, *rg_d = nullptr;
    int rg_slots = 0, rg_groups = 0;
    size_t rg_bytes = 0;
};

// --serve: SIGUSR1 asks the request running to stop (its client went away) at its next token or prompt chunk
volatile std::sig_atomic_t g_cancel = 0;
// IK2_STATS=1: per request, how many tokens the prefill's experts each ran ([0] 1, [1] 2, [2] 3-7, [3] 8+)
uint64_t g_cnt_hist[4] = {0, 0, 0, 0};
// IK2_STATS: a request's experts by where they came from: used and already cached / used and prefetched for this
// pass / used and copied after the routing / prefetched and not used
uint64_t g_src_hist[4] = {0, 0, 0, 0};
extern "C" void on_usr1(int) { g_cancel = 1; }

// Speculative decoding: g_taps [8][g_taps_ld][C] gets the drafter's taps of every position a forward call runs (the
// stream at the start of layers 5, 11, .., 41, the final normed hidden); with g_rec each short conv's history and
// inputs are kept, so that a verify window's rejected part can be taken back (rollback()).
float* g_taps = nullptr;
int g_taps_ld = 0, g_final_tap = 7;   // (the final normed hidden: tap 7, a looped model's 3)
// IK2_TAPS16=1: a layer-major prompt pass whose scratch the cache lends keeps the drafter's taps in FP16 (g_taps16,
// g_taps_ld rows a tap; half their bytes, so longer passes: the drafter rounds its mix of them to BF16 anyway)
bool g_taps16_on = false;
uint16_t* g_taps16 = nullptr;
// a tap's rows [n][C] of the pass (src F32) into the taps, F32 or FP16
void tap_store(int tap, size_t row0, const float* src, size_t n, int C, cudaStream_t s) {
    const size_t at = ((size_t) tap * g_taps_ld + row0) * C;
    if (g_taps16) k::to_f16(src, n * C, g_taps16 + at, s);
    else CU(cudaMemcpyAsync(g_taps + at, src, n * C * 4, cudaMemcpyDeviceToDevice, s));
}
// the drafter's context for a prompt pass's n rows at p0 (and with last its f_rnn), from the taps as they are
void draft_pass(ik2::draft::Drafter* d, int n, int p0, bool last) {
    if (g_taps16) {
        ik2::draft::write_context(d, g_taps16, g_taps_ld, 0, n, p0);
        if (last) ik2::draft::set_f_rnn(d, g_taps16, g_taps_ld, n - 1);
    } else {
        ik2::draft::write_context(d, g_taps, g_taps_ld, 0, n, p0);
        if (last) ik2::draft::set_f_rnn(d, g_taps, g_taps_ld, n - 1);
    }
}
// the drafter's tap a visit's stream (at its start) is, or -1
inline int draft_tap(const Config& c, int l, int vis) {
    if (c.n_pass == 1) return (l % 6 == 5 && l < c.n_layer - 1) ? l / 6 : -1;
    return vis == 5 ? 0 : vis == 23 ? 1 : vis == 41 ? 2 : -1;
}
void conv_rec(Layer& Ly, int which, const float* x, const float* hist, int T, int Cc) {
    if (!g_rec) return;
    CU(cudaMemcpyAsync(Ly.rec_old[which], hist, (size_t) 3 * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
    CU(cudaMemcpyAsync(Ly.rec_x[which], x, (size_t) T * Cc * 4, cudaMemcpyDeviceToDevice, g_s));
}
// IK2_REC_FUSED=0: a verify window's conv records two copies each and its rollback a launch a conv (the comparison)
bool g_rec_fused = true;
// a short conv (conv4_res) and, in a verify window, its record: a window of up to kConvFusedMaxT tokens in one launch -
// conv_block writes the record as it runs, with the fused kernel's arithmetic - as the resident path's windows do
void conv_res_rec(Layer& Ly, int which, const float* x, float* hist, const float* w, const float* dyn, int heads, int T,
                  int Cc, const float* res, float* y) {
    if (g_rec && g_rec_fused && T <= k::kConvFusedMaxT) {
        k::conv_block(x, Cc, hist, w, dyn, heads * 4, heads, T, Cc, res, Cc, y, Cc, Ly.rec_old[which], Ly.rec_x[which],
                      g_s);
        return;
    }
    conv_rec(Ly, which, x, hist, T, Cc);
    k::conv4_res(x, hist, w, dyn, heads, T, Cc, res, y, g_s);
}

// The pictures of the request running (GENI): the image encoder's rows (maya-vision's SVE1 records, [n][C] F32), each
// in place of one image token of the prompt - the model reads them as they are, without the embedding's norm.
struct Pictures {
    std::vector<float> rows;
    std::vector<int> row_at;   // a prompt position's row (-1: a token)
    int n = 0;
    void clear() { rows.clear(), row_at.clear(), n = 0; }
    int at(int pos) const { return n && pos < (int) row_at.size() ? row_at[pos] : -1; }
};
Pictures g_img;
// the rows of `path` for the image tokens of ids in order; sig[i]: a hash of position i's row (0: a token), the
// kept state's key beside the ids.  -> an error's text, or empty
std::string load_pictures(const std::string& path, const std::vector<int>& ids, int image_token, int C, Pictures& P,
                          std::vector<uint64_t>& sig) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot read the pictures' file";
    for (;;) {
        int32_t h[5];
        if (std::fread(h, 4, 5, f) != 5) break;
        if (h[0] != 0x31455653 || h[1] <= 0 || h[4] != C) {
            std::fclose(f);
            return "the pictures' file is not the image encoder's for this model";
        }
        const size_t at = P.rows.size(), n = (size_t) h[1] * C;
        P.rows.resize(at + n);
        if (std::fread(P.rows.data() + at, 4, n, f) != n) {
            std::fclose(f);
            return "the pictures' file is cut short";
        }
    }
    std::fclose(f);
    const int n_rows = (int) (P.rows.size() / C);
    P.row_at.assign(ids.size(), -1);
    int k = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != image_token) continue;
        if (k >= n_rows) return "the prompt has more image tokens than its pictures have rows";
        P.row_at[i] = k;
        uint64_t hsh = 1469598103934665603ull;   // FNV-1a over the row's bytes
        const uint8_t* b = (const uint8_t*) (P.rows.data() + (size_t) k * C);
        for (size_t j = 0; j < (size_t) C * 4; ++j) hsh = (hsh ^ b[j]) * 1099511628211ull;
        sig[i] = hsh | 1;
        ++k;
    }
    if (k != n_rows) return "the prompt's image tokens and its pictures' rows do not match";
    P.n = n_rows;
    return "";
}
// the pictures' rows of positions pos0 .. pos0 + T - 1 over their tokens' embeddings in h [T][C]
void place_pictures(float* h, int T, int pos0, int C, cudaStream_t s) {
    if (!g_img.n) return;
    for (int t = 0; t < T;) {
        const int r = g_img.at(pos0 + t);
        if (r < 0) {
            ++t;
            continue;
        }
        int n = 1;
        while (t + n < T && g_img.at(pos0 + t + n) == r + n) ++n;
        CU(cudaMemcpyAsync(h + (size_t) t * C, g_img.rows.data() + (size_t) r * C, (size_t) n * C * 4,
                           cudaMemcpyHostToDevice, s));
        t += n;
    }
}

// a GPU's own: its streams and cuBLAS handle, work buffers and expert cache; use_dev() makes it the current one (the
// globals g_s, g_cs, g_ev, g_blas the kernels and copies go to)
struct DevCtx {
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ev = nullptr;
    cublasHandle_t blas = nullptr;
    Work W{};
    ExpertCache EC;
};
std::vector<DevCtx> g_dev;
int g_cur = -1;
Work& dev_work(int d) { return g_dev[d].W; }
ExpertCache& dev_cache(int d) { return g_dev[d].EC; }
void use_dev(int d) {
    if (d == g_cur) return;
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;   // (the previous device's)
    CU(cudaSetDevice(d));
    g_cur = d;
    g_s = g_dev[d].s, g_cs = g_dev[d].cs, g_ev = g_dev[d].ev, g_blas = g_dev[d].blas;
}

// (kCand: sampling's candidates - the resident token path finds the largest logits on the device, g_cand; any other
// path gives the logits as kLogits does and leaves g_cand.n at -1)
enum class OutMode { kNone, kArgmax, kLogits, kCand };
constexpr int kCandK = 1000, kCandCap = 4096;   // the largest logits sampling looks at; the candidates a token keeps
struct Cand {
    int n = -1;                    // candidates of the last kCand token (-1: its logits were given instead)
    const int* idx = nullptr;      // [n] token ids, in no order
    const float* val = nullptr;    // [n] their logits
} g_cand;
// (the cache path's kCand for a window: each row's k::cand_topk out, [16][2 + 2 kCandCap], pinned; rows whose
//  candidates overflowed read their logits from the device - W.logits, valid until the next forward)
int* g_rcand_d = nullptr;
int* g_rcand_h = nullptr;
int g_rcand_rows = 0;
const float* g_rcand_logits = nullptr;   // (the device rows, n_rows apart)
int g_rcand_ld = 0;
// IK2_HEAD_EXACT=N: a row's N largest logits computed again on the CPU from the file's 8-bit head (output.weight's
// Q8_0 rows, in host memory) before sampling sees them - the head on the GPU an approximation of it (IK2_DENSE4=head)
// for every other token only.  The candidates (kCand) and the logits a row gives (kLogits) both; argmax rows not.
int g_head_exact = 0;
const uint8_t* g_head_q8 = nullptr;   // [n_rows][C / 32] Q8_0 blocks (2 bytes of FP16 scale, 32 int8)
float* g_head_x = nullptr;            // pinned [16][C]: the rows' normed final streams
float f16_to_f32_host(uint16_t h) {
    const uint32_t sg = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {   // (zero, or subnormal: m 2^-24)
        const float v = std::ldexp((float) m, -24);
        return sg ? -v : v;
    }
    const uint32_t f = sg | (e == 31 ? 0x7f800000u | (m << 13) : ((e + 112) << 23) | (m << 13));
    float r;
    std::memcpy(&r, &f, 4);
    return r;
}
// the softcapped logit of token v for the normed stream x: the Q8_0 row's dot product, in FP32
float head_exact(int v, const float* x, int C, float cap) {
    const uint8_t* row = g_head_q8 + (size_t) v * (C / 32) * 34;
    float acc = 0;
    for (int b = 0; b < C / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;
        const float d = f16_to_f32_host((uint16_t) (blk[0] | (blk[1] << 8)));
        const int8_t* q = (const int8_t*) (blk + 2);
        const float* xb = x + (size_t) b * 32;
        float s = 0;
        for (int i = 0; i < 32; ++i) s += (float) q[i] * xb[i];
        acc += d * s;
    }
    return cap * std::tanh(acc / cap);
}
// the N largest of n (value, token) pairs (val[i], idx[i]) given their exact logits, in place
void head_exact_top(float* val, const int* idx, int n, const float* x, int C, float cap) {
    const int N = std::min(g_head_exact, n);
    if (N <= 0) return;
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::nth_element(ord.begin(), ord.begin() + (N - 1), ord.end(), [&](int a, int b) {
        return val[a] > val[b] || (val[a] == val[b] && (idx ? idx[a] < idx[b] : a < b));
    });
    for (int j = 0; j < N; ++j) val[ord[j]] = head_exact(idx ? idx[ord[j]] : ord[j], x, C, cap);
}

int g_rcand_C = 0;     // (the last kCand forward's width and softcap, for IK2_HEAD_EXACT)
float g_rcand_cap = 0;
// IK2_SAMPLE_TAIL=1: sampling over the whole vocabulary, not the 1000 largest logits only.  The device adds to each
// row's candidates the mass the rest of the row has at the request's temperature (k::cand_tail: [max, sum]); the
// sampler draws over the 1000 and that tail as one more entry, and only if it lands there does the row's whole
// logits come to the host for a token of the tail.  With top_p < 1 whose nucleus the 1000 do not hold, or top_k past
// 1000, the row's logits come every time.  (A draft outside the 1000 counts as part of the tail: its own chance is
// at most the tail's.)  On the cache path, one request at a time; the resident path keeps the 1000.
bool g_sample_tail = false;
float g_tail_inv_t = 0;                  // (1 / the request's temperature; 0: none taken)
float *g_tail_d = nullptr, *g_tail_h = nullptr;   // ([16][2], device and pinned host)
int g_tail_rows = 0;                     // (the last kCand forward's rows with a tail)
uint64_t g_tail_n = 0, g_tail_hits = 0, g_tail_full = 0;   // (rows sampled this way; landed in the tail; whole rows)
// row t's logits of the last kCand forward, from the device (IK2_HEAD_EXACT: its largest rescored, as rcand's)
void rcand_row(int t, int n_vocab, std::vector<float>& row) {
    row.resize((size_t) n_vocab);
    CU(cudaMemcpy(row.data(), g_rcand_logits + (size_t) t * g_rcand_ld, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost));
    if (g_head_exact)
        head_exact_top(row.data(), nullptr, n_vocab, g_head_x + (size_t) t * g_rcand_C, g_rcand_C, g_rcand_cap);
}
// row t's candidates (logit, token) of the last cache-path kCand forward
void rcand(int t, int n_vocab, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_rcand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] <= kCandCap) {
        const int* idx = r + 2;
        const float* val = (const float*) (r + 2 + kCandCap);
        cd.resize(r[0]);
        for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
        if (g_head_exact && g_rcand_rows > 1) {   // (a window's row: its largest candidates exact; one row already is)
            std::vector<float> v(r[0]);
            for (int i = 0; i < r[0]; ++i) v[i] = val[i];
            head_exact_top(v.data(), idx, r[0], g_head_x + (size_t) t * g_rcand_C, g_rcand_C, g_rcand_cap);
            for (int i = 0; i < r[0]; ++i) cd[i].first = v[i];
        }
        return;
    }
    std::vector<float> row((size_t) n_vocab);
    CU(cudaMemcpy(row.data(), g_rcand_logits + (size_t) t * g_rcand_ld, (size_t) n_vocab * 4, cudaMemcpyDeviceToHost));
    // (IK2_HEAD_EXACT: an overflowed row's largest logits exact too - the device's rows are the 4-bit head's)
    if (g_head_exact)
        head_exact_top(row.data(), nullptr, n_vocab, g_head_x + (size_t) t * g_rcand_C, g_rcand_C, g_rcand_cap);
    cd.resize(n_vocab);
    for (int v = 0; v < n_vocab; ++v) cd[v] = {row[v], v};
}

__global__ void gather_f16_16_kernel(const uint16_t* __restrict__ x16, const int* __restrict__ idx, int n, int C,
                                     uint16_t* __restrict__ y16) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const uint4* src = (const uint4*) (x16 + (size_t) idx[row] * C);
    uint4* dst = (uint4*) (y16 + (size_t) row * C);
    const int n4 = C >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = src[i];
}

// out[idx[row]] += wr[row] * y[row] over rows (one expert's tokens: each token at most once, so no two rows collide)
__global__ void scatter_add_rows_kernel(const float* __restrict__ y, const int* __restrict__ idx,
                                        const float* __restrict__ wr, int C, float* __restrict__ out, int ld) {
    const int row = blockIdx.x;
    const float w = wr[row];
    const float4* src = (const float4*) (y + (size_t) row * C);
    float4* dst = (float4*) (out + (size_t) idx[row] * ld);
    for (int i = threadIdx.x; i < (C >> 2); i += blockDim.x) {
        const float4 a = src[i];
        float4 b = dst[i];
        b.x += w * a.x, b.y += w * a.y, b.z += w * a.z, b.w += w * a.w;
        dst[i] = b;
    }
}

// Y [T] rows (ldy) = rows [r0, r0 + n) of a dense matrix over X: a fused projection's part that takes its own input
Mat mat_rows(const Mat& m, int r0, int n) {   // the rows [r0, r0 + n) of a matrix
    Mat p = m;
    p.N = n;
    if (m.f16) p.f16 = m.f16 + (size_t) r0 * m.K;
    else if (m.q8) p.q8 = m.q8 + (size_t) r0 * m.K, p.q8d = m.q8d + (size_t) r0 * (m.K >> 5);
    else p.raw = m.raw + (size_t) r0 * (m.K / k::block_values(m.type)) * k::block_bytes(m.type);
    return p;
}
void matmul_rows(const Mat& m, int r0, int n, const float* x32, const uint16_t* x16, int T, float* Y, int ldy) {
    matmul(mat_rows(m, r0, n), x32, x16, T, Y, ldy);
}

// A looped layer's message gates over a chunk of tokens.  A gate is two matrix products - g = D [rms(x); rms(m)],
// then F g and G g - and k::loop_gates' kernels take them a token at a time: over a prefill chunk that was a quarter
// of the prefill.  Here the products go through cuBLAS and the kernels are what is left around them.
constexpr int kLoopGemmMin = 32;   // tokens from which the products are cuBLAS's
void loop_gates_chunk(Work& W, const k::LoopGate* gt, int n, int T, int C, int R, float eps) {
    if (T < kLoopGemmMin) {
        k::loop_gates(gt, n, T, C, R, eps, W.lp_g, g_s);
        return;
    }
    const float one = 1.0f, zero = 0.0f;
    float *a1 = W.lp_a, *a2 = a1 + (size_t) T * R, *g = a2 + (size_t) T * R;
    float *f = W.lp_f, *gn = f + (size_t) T * C;
    for (int j = 0; j < n; ++j) {
        // a1 [T][R] = x D_x^T, a2 = m D_m^T (D [R][2 C]: its rows' halves)
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D, 2 * C, gt[j].x, C, &zero, a1, R));
        CB(cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, R, T, C, &one, gt[j].D + C, 2 * C, gt[j].m, C, &zero, a2, R));
        k::loop_gate_mix(gt[j].x, gt[j].m, a1, a2, T, C, R, eps, g, g_s);
        // f [T][C] = g F, gn = g G (F, G [R][C])
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].F, C, g, R, &zero, f, C));
        CB(cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, C, T, R, &one, gt[j].G, C, g, R, &zero, gn, C));
        k::loop_gate_blend(gt[j].x, gt[j].m, f, gn, (size_t) T * C, gt[j].y, g_s);
    }
}

// IK2_COV_OUT=dir (a calibration switch, with IK2_COV_LAYERS=a-b, default all): each layer's attention inputs'
// second moments for the GPTQ encoder (tools: bench-2026-11-25/gptq) - H = sum x x^T over the prompt's tokens
// (calls of more than one token; the three passes of a looped layer summed), from the FP16 rows the products take:
// role 0 the q input (q, r, gate rows), 1 k's, 2 v's (a sliding layer outside a looped pass: the same rows as q's),
// 3 attn_output's (HD).  On the GPU, FP32 (cublasGemmEx); written at the end as dir/L<l>.<q|k|v|o>.cov:
// int32 K, int64 rows, then K x K float32.
struct CovAcc {
    std::string dir;
    int l0 = 0, l1 = -1;
    std::vector<std::array<float*, 4>> h;
    std::vector<std::array<long long, 4>> n;
    std::vector<std::array<int, 4>> k;
} g_cov;
void cov_add(int l, int role, const uint16_t* x16, int T, int K) {
    if (g_cov.dir.empty() || T < 2 || l < g_cov.l0 || l > g_cov.l1) return;
    float*& H = g_cov.h[l][role];
    if (!H) {
        CU(cudaMalloc(&H, (size_t) K * K * 4));
        CU(cudaMemsetAsync(H, 0, (size_t) K * K * 4, g_s));
        g_cov.k[l][role] = K;
    }
    if (g_cov.k[l][role] != K) die("IK2_COV_OUT: an input's width changed");
    const float one = 1.0f;
    // (x16 row-major [T][K] is column-major [K][T]: H [K][K] += X X^T)
    CB(cublasGemmEx(g_blas, CUBLAS_OP_N, CUBLAS_OP_T, K, K, T, &one, x16, CUDA_R_16F, K, x16, CUDA_R_16F, K, &one, H,
                    CUDA_R_32F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    g_cov.n[l][role] += T;
}
void cov_write() {
    if (g_cov.dir.empty()) return;
    CU(cudaStreamSynchronize(g_s));
    const char* nm[4] = {"q", "k", "v", "o"};
    for (size_t l = 0; l < g_cov.h.size(); ++l)
        for (int r = 0; r < 4; ++r) {
            if (!g_cov.h[l][r]) continue;
            const int K = g_cov.k[l][r];
            std::vector<float> v((size_t) K * K);
            CU(cudaMemcpy(v.data(), g_cov.h[l][r], v.size() * 4, cudaMemcpyDeviceToHost));
            const std::string path = g_cov.dir + "/L" + std::to_string(l) + "." + nm[r] + ".cov";
            FILE* f = std::fopen(path.c_str(), "wb");
            if (!f) die("IK2_COV_OUT: cannot write " + path);
            const int32_t k32 = K;
            const int64_t rows = g_cov.n[l][r];
            std::fwrite(&k32, 4, 1, f), std::fwrite(&rows, 8, 1, f), std::fwrite(v.data(), 4, v.size(), f);
            std::fclose(f);
            std::printf("IK2_COV_OUT: layer %zu %s: K %d, %lld rows (%.1f a column)\n", l, nm[r], K, (long long) rows,
                        (double) rows / K);
        }
}

// The attention scratch (W.lg, floats) run_layer_attn's kernels take for T queries over at most nk keys when they are
// the split and flash ones (g_attn_flash_only): a token's split partials (attn_decode), a few tokens' (attn_multi, a
// verify window - rec - as g_rec), or one kRelbRows step's flash splits; a head's partial is its D sums, max and sum
size_t attn_scratch_floats(const Config& c, int T, int nk, bool rec, int n_sm) {
    const size_t part = (size_t) c.H * (c.D + 2);
    const int P = std::min(128, std::max(1, (nk + 63) / 64));
    if (T == 1) return P > 1 ? (size_t) P * part : 0;
    if (T <= (rec ? g_attn_multi_max : 8) && g_group && g_group_attn) return (size_t) T * P * part;
    const int Tq = std::min(T, Work::kRelbRows);
    return (size_t) k::attn_flash_splits(Tq, c.H, nk, n_sm) * Tq * part;
}
// the floats a token's fused q / k / v (/ r / gate) projections take in W.qkv (gu32), as the work buffers are sized
size_t qkv_floats(const Config& c) {
    const size_t HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D, HR = (size_t) c.H * c.d_rel;
    return std::max(2 * HD + 2 * KD + HR + c.H, (2 * HD + HR + c.H) + 2 * (KD + (size_t) c.KV * 4));
}
// the most of it any call of up to Work::kRelbRows queries a step over up to ctx keys takes
size_t attn_scratch_most(const Config& c, int ctx, int n_sm) {
    size_t most = 0;
    for (int rec = 0; rec < 2; ++rec)
        for (int T = 1; T <= Work::kRelbRows; ++T) most = std::max(most, attn_scratch_floats(c, T, ctx, rec, n_sm));
    return most;
}

// One layer's attention + post-attention conv + residual into r_out ([T][C]).
// h_in ([T][C]) is unmodified and acts as the residual input; when l % c.block == 0, it is saved to blk(nb).
// msg: a looped core's later pass - the layer's messages [4][T][C] (q's, k's, v's, the MoE's), which gate its q, k and
// v inputs before their norms (so a sliding layer too projects each from its own input).
void run_layer_attn(const Model& M, Layer& Ly, int l, int T, int pos0, const float* h_in, const int* pos_p, int nb,
                    size_t blk_off, float* r_out, Work& W, const float* msg = nullptr) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + ((size_t) i * W.blk_ld + blk_off) * C; };

    if ((size_t) T * qkv_floats(c) * 4 > W.gu32_cap) die("a layer's projections overrun gu32 (W.qkv)");
    const bool need_x32 = g_dense_q8 && T == 1;
    const uint16_t* xk16 = W.x16;
    const uint16_t* xv16 = W.x16;
    const float *in_q = h_in, *in_k = h_in, *in_v = h_in;
    if (msg) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        float* y32[3] = {W.xq, W.xk, W.xv};
        k::LoopGate gt[3];
        for (int j = 0; j < 3; ++j)
            gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                     Ly.lp_forget[j], Ly.lp_gain[j], y32[j]};
        loop_gates_chunk(W, gt, 3, T, C, c.rank, 1e-6f);
        for (int j = 0; j < 3; ++j)
            k::rms_f16(y32[j], nw[j], T, C, c.eps, y16[j], need_x32 ? y32[j] : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    } else if (l > 0) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::RmsOuts outs{};
        if (Ly.sliding) {
            outs.w[0] = Ly.attn_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = need_x32 ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = in_k = in_v = W.xq;
        } else {
            outs.w[0] = Ly.q_in_norm, outs.w[1] = Ly.k_in_norm, outs.w[2] = Ly.v_in_norm;
            outs.y16[0] = W.x16, outs.y16[1] = W.xk16, outs.y16[2] = W.xv16;
            if (need_x32) outs.y32[0] = W.xq, outs.y32[1] = W.xk, outs.y32[2] = W.xv;
            k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            in_q = W.xq, in_k = W.xk, in_v = W.xv;
            xk16 = W.xk16, xv16 = W.xv16;
        }
    } else if (Ly.sliding) {
        k::rms_f16(in_q, Ly.attn_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        in_q = in_k = in_v = W.xq;
    } else {
        k::rms_f16(in_q, Ly.q_in_norm, T, C, c.eps, W.x16, need_x32 ? W.xq : nullptr, g_s);
        k::rms_f16(in_k, Ly.k_in_norm, T, C, c.eps, W.xk16, need_x32 ? W.xk : nullptr, g_s);
        k::rms_f16(in_v, Ly.v_in_norm, T, C, c.eps, W.xv16, need_x32 ? W.xv : nullptr, g_s);
        in_q = W.xq, in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    }
    const int HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    if (!g_cov.dir.empty())   // (IK2_COV_OUT: the rows the products below take)
        cov_add(l, 0, W.x16, T, C), cov_add(l, 1, xk16, T, C), cov_add(l, 2, xv16, T, C);
    float *q_p = W.q, *k_p = W.kk, *v_p = W.vv, *r_p = W.rr, *gate_p = W.gate, *sink_p = W.sink;
    float *kd_p = W.dyn, *vd_p = W.dyn;
    if (Ly.sliding) {
        if (Ly.wqkvrg.N > 0) {
            if (msg) {   // the fused rows by the input they take: q | k | v | r, gate (and the sink)
                const int N = Ly.wqkvrg.N;
                matmul_rows(Ly.wqkvrg, 0, HD, in_q, W.x16, T, W.qkv, N);
                matmul_rows(Ly.wqkvrg, HD, KD, in_k, xk16, T, W.qkv + HD, N);
                matmul_rows(Ly.wqkvrg, HD + KD, KD, in_v, xv16, T, W.qkv + HD + KD, N);
                matmul_rows(Ly.wqkvrg, HD + 2 * KD, N - HD - 2 * KD, in_q, W.x16, T, W.qkv + HD + 2 * KD, N);
            } else {
                matmul(Ly.wqkvrg, in_q, W.x16, T, W.qkv, Ly.wqkvrg.N);
            }
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                k_p = q_p + HD;
                v_p = k_p + KD;
                r_p = v_p + KD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T,
                                    {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.kk, KD}, {W.vv, KD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        conv_res_rec(Ly, 0, k_p, Ly.h_k, Ly.sc_k, nullptr, 0, T, KD, nullptr, W.kconv);
        conv_res_rec(Ly, 1, v_p, Ly.h_v, Ly.sc_v, nullptr, 0, T, KD, nullptr, W.vconv);
    } else {
        if (Ly.wqrg.N > 0) {
            matmul(Ly.wqrg, in_q, W.x16, T, W.qkv, Ly.wqrg.N);
            const bool has_sink = !g_dense_q8;
            if (T == 1) {
                q_p = W.qkv;
                r_p = q_p + HD;
                gate_p = r_p + HR;
                if (has_sink) sink_p = gate_p + HD;
            } else {
                if (has_sink)
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}, {W.sink, c.H}}, g_s);
                else
                    unpack_segments(W.qkv, T, {{W.q, HD}, {W.rr, HR}, {W.gate, HD}}, g_s);
            }
            if (!has_sink) gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        } else {
            matmul(Ly.wq, in_q, W.x16, T, q_p, HD);
            matmul(Ly.wr, in_q, W.x16, T, r_p, HR);
            matmul(Ly.wgate, in_q, W.x16, T, gate_p, HD);
            gemm16(Ly.sink16, c.H, C, W.x16, T, sink_p, c.H);
        }
        if (!g_dense_q8) {
            const int off_k = T == 1 ? Ly.wqrg.N : 0;
            const int off_v = T == 1 ? Ly.wqrg.N + Ly.wk_dyn.N : 0;
            matmul(Ly.wk_dyn, in_k, xk16, T, W.qkv + off_k, Ly.wk_dyn.N);
            if (T == 1) {
                k_p = W.qkv + off_k;
                kd_p = k_p + KD;
            } else {
                unpack_segments(W.qkv + off_k, T, {{W.kk, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_res_rec(Ly, 0, k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, nullptr, W.kconv);

            matmul(Ly.wv_dyn, in_v, xv16, T, W.qkv + off_v, Ly.wv_dyn.N);
            if (T == 1) {
                v_p = W.qkv + off_v;
                vd_p = v_p + KD;
            } else {
                unpack_segments(W.qkv + off_v, T, {{W.vv, KD}, {W.dyn, c.KV * 4}}, g_s);
            }
            conv_res_rec(Ly, 1, v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, nullptr, W.vconv);
        } else {
            matmul(Ly.wk, in_k, xk16, T, k_p, KD);
            gemm16(Ly.sc_k_dyn16, c.KV * 4, C, xk16, T, kd_p, c.KV * 4);
            conv_res_rec(Ly, 0, k_p, Ly.h_k, Ly.sc_k, kd_p, c.KV, T, KD, nullptr, W.kconv);

            matmul(Ly.wv, in_v, xv16, T, v_p, KD);
            gemm16(Ly.sc_v_dyn16, c.KV * 4, C, xv16, T, vd_p, c.KV * 4);
            conv_res_rec(Ly, 1, v_p, Ly.h_v, Ly.sc_v, vd_p, c.KV, T, KD, nullptr, W.vconv);
        }
    }
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f;
    const float v_scale = 32.0f;
    const float k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;
    // Long prefill revisits a whole global K/V span. Migrate it in bulk before
    // the flash kernel so warps never have to fault it in one page at a time.
    if (g_kv_managed && !Ly.sliding && T > 8 && pos0 + T > 196608) {
        const size_t bytes = (size_t)(pos0 + T) * KD * (g_kv_fp8 ? 1 : 2);
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.kc8 : (void*)Ly.kc, bytes, Ly.dev, g_s));
        CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)Ly.vc8 : (void*)Ly.vc, bytes, Ly.dev, g_s));
    }
    if (g_kv_fp8) {
        k::prep_qkv_r_fp8(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, k_scale, v_scale, g_s, Ly.page_table);
    } else {
        k::prep_qkv_r_f16(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, T, c.H, c.KV, c.D, c.d_rel,
                          c.qk_clip, c.rel_clip, c.eps, Ly.sliding ? nullptr : pos_p, c.alpha, c.n_floor, pos0,
                          Ly.kv_cap, g_s, Ly.page_table);
    }

    const int extent = Ly.sliding ? c.extent_swa : c.extent;
    const int window = Ly.sliding ? c.window : (1 << 30);
    const int k0 = Ly.sliding ? std::max(0, pos0 - c.window + 1) : 0;
    const int nk = pos0 + T - k0;
    const float one = 1.0f, zero = 0.0f;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const int attn_kv_cap = Ly.sliding ? Ly.kv_cap : 0;
    // (the split kernels' partials have to fit in W.lg: a smaller scratch would change their splits, or overrun it)
    auto lg_fits = [&](size_t need, const char* what) {
        if (need > W.lg_cap)
            die(std::string("the attention scratch: ") + what + " takes " + std::to_string(need) + " floats, W.lg holds " +
                std::to_string(W.lg_cap));
    };
    if (T == 1) {
        lg_fits(attn_scratch_floats(c, 1, nk, g_rec, 0), "a token");
        if (g_kv_fp8) {
            k::attn_decode_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0,
                               qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                               Ly.page_table);
        } else {
            k::attn_decode_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, k0, nk, pos0, qk_scale,
                               Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else if (T <= (g_rec ? g_attn_multi_max : 8) && g_group && g_group_attn) {
        lg_fits(attn_scratch_floats(c, T, nk, g_rec, 0), "a few tokens");
        if (g_kv_fp8) {
            k::attn_multi_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0,
                              qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s,
                              Ly.page_table);
        } else {
            k::attn_multi_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, attn_kv_cap, T, c.H, c.KV, k0, nk, pos0, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
    } else {
        k::to_f16(q_p, (size_t) T * HD, W.x16, g_s);
        uint16_t* lg16 = W.lg16;
        const int GQA = c.H / c.KV;
        // softmax rows (with the relative bias and the sink) -> lg16: the bias as one small GEMM (K = d_rel) first
        auto attn_probs = [&](int Tq, int nk_s, int ts, int k0_s) {
            if (W.relb && extent <= W.relb_ext) {
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                k::attn_probs_bias_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, W.relb, extent, window,
                                       sink_p + (size_t) ts * c.H, g_s);
            } else {
                k::attn_probs_f16(W.lg, lg16, c.H, Tq, nk_s, pos0 + ts, k0_s, qk_scale, r_p + (size_t) ts * HR,
                                  c.d_rel, Ly.rel_proj, extent, window, sink_p + (size_t) ts * c.H, g_s);
            }
        };
        if ((g_flash || Ly.page_table) && c.D == 128 && W.relb && extent <= W.relb_ext) {
            if (!g_n_sm) CU(cudaDeviceGetAttribute(&g_n_sm, cudaDevAttrMultiProcessorCount, Ly.dev));
            for (int ts = 0; ts < T; ts += Work::kRelbRows) {
                const int Tq = std::min(Work::kRelbRows, T - ts);
                const float one_f = 1.0f, zero_f = 0.0f;
                CB(cublasGemmEx(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, extent, Tq * c.H, c.d_rel, &one_f, Ly.rel_proj,
                                CUDA_R_32F, c.d_rel, r_p + (size_t) ts * HR, CUDA_R_32F, c.d_rel, &zero_f, W.relb,
                                CUDA_R_32F, extent, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
                const int k_lo = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
                const int ns = k::attn_flash_splits(Tq, c.H, pos0 + ts + Tq - k_lo, g_n_sm);
                lg_fits((size_t) ns * Tq * c.H * (c.D + 2), "the flash kernel's splits");
                if (g_kv_fp8)
                    k::attn_flash_fp8(W.x16 + (size_t) ts * HD, HD, Ly.kc8, Ly.vc8, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale * k_inv, v_inv, W.relb, extent, window,
                                      sink_p + (size_t) ts * c.H, W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s,
                                      Ly.page_table);
                else
                    k::attn_flash_f16(W.x16 + (size_t) ts * HD, HD, Ly.kc, Ly.vc, attn_kv_cap, c.H, c.KV, c.D, Tq,
                                      pos0 + ts, qk_scale, W.relb, extent, window, sink_p + (size_t) ts * c.H,
                                      W.o + (size_t) ts * HD, HD, W.lg, W.lg_cap, ns, g_s, Ly.page_table);
            }
        } else
        for (int ts = 0; ts < T;) {
            const int k0_s = Ly.sliding ? std::max(0, pos0 + ts - c.window + 1) : 0;
            const int nk_ub = pos0 + T - k0_s;
            int Tq = std::max(1, std::min(T - ts, (int) (W.lg_cap / ((size_t) c.H * nk_ub))));
            if (W.relb) Tq = std::min(Tq, Work::kRelbRows);
            const int nk_s = pos0 + ts + Tq - k0_s;
            const long long qn = (long long) Tq * nk_s;
            if (g_kv_fp8) {
                if (!W.kv_k16) die("the attention through logits in memory without its FP16 KV buffers");
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv, W.kv_k16,
                                            W.kv_v16, g_s, Ly.page_table);
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Kp = W.kv_k16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, nk_c, Tq, c.D, &one, Kp, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + k_off, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int k_off = 0; k_off < nk_s; k_off += W.kv_tmp_cap) {
                    const int nk_c = std::min(W.kv_tmp_cap, nk_s - k_off);
                    if (nk_s > W.kv_tmp_cap) {
                        k::unpack_kv_fp8_to_f16(Ly.kc8, Ly.vc8, attn_kv_cap, k0_s + k_off, nk_c, KD, k_inv, v_inv,
                                                W.kv_k16, W.kv_v16, g_s, Ly.page_table);
                    }
                    const float beta = k_off == 0 ? zero : one;
                    for (int g = 0; g < c.KV; ++g) {
                        const uint16_t* Vp = W.kv_v16 + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, nk_c, &one, Vp, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + k_off, CUDA_R_16F, nk_s, qn, &beta,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            } else {
                const int start = attn_kv_cap > 0 ? (k0_s % attn_kv_cap) : k0_s;
                const int n1 = attn_kv_cap > 0 ? std::min(nk_s, attn_kv_cap - start) : nk_s;
                const int n2 = nk_s - n1;
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Kp1 = Ly.kc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n1, Tq, c.D, &one, Kp1, CUDA_R_16F, KD, 0,
                        W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                        W.lg + (size_t) g * GQA * qn, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Kp2 = Ly.kc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_T, CUBLAS_OP_N, n2, Tq, c.D, &one, Kp2, CUDA_R_16F, KD, 0,
                            W.x16 + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_16F, HD, (long long) c.D, &zero,
                            W.lg + (size_t) g * GQA * qn + n1, CUDA_R_32F, nk_s, qn, GQA, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT));
                    }
                }
                attn_probs(Tq, nk_s, ts, k0_s);
                for (int g = 0; g < c.KV; ++g) {
                    const uint16_t* Vp1 = Ly.vc + (size_t) start * KD + (size_t) g * c.D;
                    CB(cublasGemmStridedBatchedEx(
                        g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n1, &one, Vp1, CUDA_R_16F, KD, 0,
                        lg16 + (size_t) g * GQA * qn, CUDA_R_16F, nk_s, qn, &zero,
                        W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    if (n2 > 0) {
                        const uint16_t* Vp2 = Ly.vc + (size_t) g * c.D;
                        CB(cublasGemmStridedBatchedEx(
                            g_blas, CUBLAS_OP_N, CUBLAS_OP_N, c.D, Tq, n2, &one, Vp2, CUDA_R_16F, KD, 0,
                            lg16 + (size_t) g * GQA * qn + n1, CUDA_R_16F, nk_s, qn, &one,
                            W.o + (size_t) ts * HD + (size_t) g * GQA * c.D, CUDA_R_32F, HD, (long long) c.D, GQA,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                    }
                }
            }
            ts += Tq;
        }
    }
    k::gate_mul_f16(W.o, gate_p, (size_t) T * HD, W.x16, g_dense_q8 && T == 1, g_s);
    if (!g_cov.dir.empty()) cov_add(l, 3, W.x16, T, HD);
    matmul(Ly.wo, W.o, W.x16, T, W.tmp, C);
    if (l % c.block == 0) {
        CU(cudaMemcpyAsync(blk(nb), h_in, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        conv_res_rec(Ly, 2, W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, nullptr, r_out);
    } else {
        conv_res_rec(Ly, 2, W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, T, C, h_in, r_out);
    }
}

// ---- the cache path's plain token (K1): its attention and router with the resident path's launches
// A forward() of one token outside a verify window (T == 1, !g_rec; not the resident path, no --dump, no IK2_COV_OUT,
// one GPU, one slot) - a decoded token, or a prompt's one-token call through forward() - takes run_token_attn on the
// layers that qualify (g_tok_ok); every other call, and every layer that does not qualify, run_layer_attn as before.
// The state (K / V, conv histories, messages) is laid out the same on both, so a layer falls back on its own.
//   IK2_TOK_MERGE (bits, 0: off): 1 run_token_attn with run_layer_attn's very launches (the base the others build on;
//                 every other bit, IK2_TOK_MMA and IK2_TOK_F32 imply it), 2 a looped pass's messages for every core
//                 layer in one launch, 4 the MoE's combine and its conv in one launch, 8 the products with their convs
//                 as the epilogue (and a looped sliding layer's q, k and v products one launch), 16 a looped layer's
//                 message gates from their 16-bit copies (exact ones: a gate's F32 values are BF16's, made at load;
//                 the resident path's IK2_GATE_BF16 - half the gates' bytes read, 54 MiB more VRAM).  All bit for bit.
//   IK2_TOK_MMA   1: the attention on the tensor cores on every layer, 2: on the full layers only (rounding: FP16 q
//                 and probabilities; the kernel the resident path's tokens take, its splits as many as fill the device).
//   IK2_TOK_F32   1: the sinks in the clips' launch, the full layers' dynamic taps and a looped layer's norms by the
//                 F32 kernels the resident path takes instead of cuBLAS over FP16 rows; 2: the router too (rounding;
//                 the router's can move a near tie to another expert).
//   IK2_TOK_CHECK=n: the first n such tokens through both paths from the same state, compared (a measurement switch,
//                 meaningful in the deterministic mode: IK2_CPU=0, no cache policy).
bool g_fast = false;        // set at load: every expert resident, one GPU, the dense weights as blocks (IK2_FAST=0: no)
int g_mma_split = 1;        // its blocks a K / V head (k::attn_decode_mma_blocks: the device filled once)
int g_tok_merge = 0, g_tok_mma = 0, g_tok_f32 = 0;
bool g_tok_merge_set = false, g_tok_mma_set = false;   // (unset on the cache path: IK2_TOK_MERGE=31, IK2_TOK_MMA=1)
bool g_tok_on = false;
bool g_tok_mma_ok = false;    // the tensor-core attention's shape (D = 128, H / KV <= 8, KV | H, every ring >= 16)
std::vector<char> g_tok_ok;   // by layer: its matrices planar Q8_0 and fused, the small ones FP16 (run_token_attn's)
int g_tok_force = 0;          // (IK2_TOK_CHECK: 1 the token path whatever, 2 run_layer_attn whatever)
int g_tok_check = 0;          // (IK2_TOK_CHECK: the tokens still to check)
bool g_tok_picks_on = false;  // (IK2_TOK_CHECK: every visit's picks, in order)
std::vector<int> g_tok_picks;
struct TokCount {             // (the coverage: how often each part ran)
    unsigned long long tokens = 0, attn = 0, fallback = 0, msg_pass = 0, combine = 0, conv = 0, mma = 0, f32 = 0,
                       router = 0;
} g_tok_n;
bool tok_scope(int T, const std::string& dump) {
    return g_tok_on && g_tok_force != 2 && T == 1 && !g_rec && !g_fast && dump.empty() && g_cov.dir.empty();
}
// IK2_TL=3: the token path's steps timed by events on the stream (nothing synchronised between them), summed by the
// kind of visit (sliding / full, with or without a looped pass's messages).  A step's time is from the event before
// it to its own: the GPU's time on it, and any time it sat idle for the host's next launch.
struct TokTl {
    enum { kMsg, kNorm, kProj, kSink, kDyn, kConv, kPrep, kAttn, kGate, kOut, kMoeNorm, kRouter, kRoute, kExperts,
           kCombine, kSteps };
    static constexpr int kEv = 24;
    bool on = false;
    std::vector<cudaEvent_t> ev;
    std::vector<signed char> step;
    std::vector<int> n, kind;
    double ms[4][kSteps] = {};
    long visits[4] = {}, tokens = 0;
    int vis = -1;
    void init(int n_visit) {
        on = true;
        ev.resize((size_t) n_visit * kEv), step.assign(ev.size(), -1), n.assign(n_visit, 0), kind.assign(n_visit, 0);
        for (auto& e : ev) CU(cudaEventCreate(&e));
    }
    void rec(int s) {
        const int i = n[vis]++;
        if (i >= kEv) die("IK2_TL=3: too many events a visit");
        step[(size_t) vis * kEv + i] = (signed char) s;
        CU(cudaEventRecord(ev[(size_t) vis * kEv + i], g_s));
    }
    void begin(int v, int k) {
        if (!on) return;
        vis = v, n[v] = 0, kind[v] = k;
        rec(-1);
    }
    void mark(int s) {
        if (on && vis >= 0) rec(s);
    }
    void end_token() {   // (after the token's last launch: the stream is synchronised)
        if (!on || vis < 0) return;
        CU(cudaStreamSynchronize(g_s));
        for (size_t v = 0; v < n.size(); ++v) {
            if (n[v] < 2) continue;
            for (int i = 1; i < n[v]; ++i) {
                float t = 0;
                CU(cudaEventElapsedTime(&t, ev[v * kEv + i - 1], ev[v * kEv + i]));
                ms[kind[v]][step[v * kEv + i]] += t;
            }
            ++visits[kind[v]], n[v] = 0;
        }
        ++tokens, vis = -1;
    }
    void print() const {
        if (!on || !tokens) return;
        static const char* name[kSteps] = {"messages", "norm",  "products", "sink",   "dyn taps",  "k / v conv",
                                           "clips",    "attention", "gate", "output", "MoE norm", "router",
                                           "routing and copies", "experts (and the host)", "combine"};
        static const char* kn[4] = {"sliding", "full", "sliding, messages", "full, messages"};
        std::printf("token path steps (IK2_TL=3, events), ms a token over %ld tokens:\n", tokens);
        double all[kSteps] = {};
        for (int k = 0; k < 4; ++k) {
            if (!visits[k]) continue;
            std::printf("  %s (%.1f visits a token):", kn[k], (double) visits[k] / tokens);
            for (int s = 0; s < kSteps; ++s)
                if (ms[k][s] > 0) std::printf(" %s %.3f,", name[s], ms[k][s] / tokens), all[s] += ms[k][s];
            std::printf("\n");
        }
        std::printf("  all:");
        double sum = 0;
        for (int s = 0; s < kSteps; ++s)
            if (all[s] > 0) std::printf(" %s %.3f,", name[s], all[s] / tokens), sum += s == kExperts ? 0 : all[s];
        std::printf(" (but the experts: %.3f)\n", sum / tokens);
    }
} g_ttl;

// One token's attention + post-attention conv + residual into r_out ([C]), on a layer that qualifies (g_tok_ok): as
// run_layer_attn's T == 1 branch (IK2_DENSE=q8: the products straight over the planar blocks, F32 inputs), with the
// IK2_TOK_* changes.  Always the Work's buffers of now (the prefill's large passes lend and take back some of them).
void run_token_attn(const Model& M, Layer& Ly, int l, int pos0, const float* h_in, int nb, float* r_out, Work& W,
                    const float* msg) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    const bool conv = g_tok_merge & 8, f32 = g_tok_f32 >= 1;
    const bool mma = g_tok_mma_ok && (g_tok_mma == 1 || (g_tok_mma == 2 && !Ly.sliding));
    const bool skip_p = g_x_skip_l0 && l == 0;   // (IK2_X_SKIP_L0, a measurement)
    if (skip_p && !Ly.sliding) die("IK2_X_SKIP_L0: layer 0 is a full one (only a sliding layer's products are left out)");
    auto blk = [&](int i) { return W.blocks + ((size_t) i * W.blk_ld) * C; };
    if (qkv_floats(c) * 4 > W.gu32_cap) die("a layer's projections overrun gu32 (W.qkv)");
    ++g_tok_n.attn;
    g_tok_n.conv += conv, g_tok_n.mma += mma, g_tok_n.f32 += f32;
    // the norms: W.xq (q's and, on a sliding layer without messages, k's and v's input), W.xk, W.xv in F32, and the
    // FP16 rows the cuBLAS products take (W.x16, W.xk16, W.xv16) unless IK2_TOK_F32
    const uint16_t* xk16 = W.x16;
    const uint16_t* xv16 = W.x16;
    const float *in_k = W.xq, *in_v = W.xq;
    if (msg) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, W.lp_in, g_s);
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        float* y32[3] = {W.xq, W.xk, W.xv};
        k::LoopGate gt[3];
        for (int j = 0; j < 3; ++j)
            gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * C, msg + (size_t) j * C, Ly.lp_down[j],
                     Ly.lp_forget[j], Ly.lp_gain[j], y32[j]};
        if (g_tok_merge & 16)   // (their exact 16-bit copies, where every gate has them)
            for (int j = 0; j < 3; ++j) gt[j].compact[0] = Ly.lp_bf[j][0], gt[j].compact[1] = Ly.lp_bf[j][1],
                                        gt[j].compact[2] = Ly.lp_bf[j][2];
        k::loop_gates(gt, 3, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
        if (f32)
            k::rms_multi(k::RmsJobs{{y32[0], y32[1], y32[2]}, {nw[0], nw[1], nw[2]}, {y32[0], y32[1], y32[2]}}, 3, C,
                         c.eps, g_s);
        else
            for (int j = 0; j < 3; ++j) k::rms_f16(y32[j], nw[j], 1, C, c.eps, y16[j], y32[j], g_s);
        in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    } else if (l > 0) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = h_in;
        k::RmsOuts outs{};
        if (Ly.sliding) {
            outs.w[0] = Ly.attn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        } else {
            outs.w[0] = Ly.q_in_norm, outs.w[1] = Ly.k_in_norm, outs.w[2] = Ly.v_in_norm;
            outs.y16[0] = W.x16, outs.y16[1] = W.xk16, outs.y16[2] = W.xv16;
            outs.y32[0] = W.xq, outs.y32[1] = W.xk, outs.y32[2] = W.xv;
            in_k = W.xk, in_v = W.xv;
            xk16 = W.xk16, xv16 = W.xv16;
        }
        k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, c.eps, outs, g_s);
    } else if (Ly.sliding) {
        k::rms_f16(h_in, Ly.attn_norm, 1, C, c.eps, W.x16, W.xq, g_s);
    } else {
        k::rms_f16(h_in, Ly.q_in_norm, 1, C, c.eps, W.x16, W.xq, g_s);
        k::rms_f16(h_in, Ly.k_in_norm, 1, C, c.eps, W.xk16, W.xk, g_s);
        k::rms_f16(h_in, Ly.v_in_norm, 1, C, c.eps, W.xv16, W.xv, g_s);
        in_k = W.xk, in_v = W.xv;
        xk16 = W.xk16, xv16 = W.xv16;
    }
    g_ttl.mark(TokTl::kNorm);
    // the products: q | k | v | r | gate (a sliding layer), q | r | gate and k, v (a full one); the short convs of k
    // and v in their products' launch (IK2_TOK_MERGE & 8) or after
    float *q_p = W.qkv, *k_p, *v_p, *r_p, *gate_p, *sink_p = W.sink;
    float *kd_p = W.dyn, *vd_p = W.dyn;
    if (Ly.sliding) {
        const Mat& m = Ly.wqkvrg;
        k_p = q_p + HD, v_p = k_p + KD, r_p = v_p + KD, gate_p = r_p + HR;
        const k::MvConv ck{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv};
        const k::MvConv cv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv};
        if (skip_p) {
            g_ttl.mark(TokTl::kProj);
        } else if (conv) {
            if (msg)   // (q, k and v each with its input: k's and v's rows take theirs, one launch)
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv, ck, cv, g_s, k::MvAlt{W.xk, HD, KD},
                               k::MvAlt{W.xv, HD + KD, KD});
            else
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv, ck, cv, g_s);
            g_ttl.mark(TokTl::kProj);
        } else {
            if (msg) {
                const int N = m.N;
                matmul_rows(m, 0, HD, W.xq, W.x16, 1, W.qkv, N);
                matmul_rows(m, HD, KD, in_k, xk16, 1, W.qkv + HD, N);
                matmul_rows(m, HD + KD, KD, in_v, xv16, 1, W.qkv + HD + KD, N);
                matmul_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.xq, W.x16, 1, W.qkv + HD + 2 * KD, N);
            } else {
                matmul(m, W.xq, W.x16, 1, W.qkv, m.N);
            }
            g_ttl.mark(TokTl::kProj);
        }
        if (!f32) {
            gemm16(Ly.sink16, c.H, C, W.x16, 1, sink_p, c.H);
            g_ttl.mark(TokTl::kSink);
        }
        if (!conv) {
            k::conv4_res(k_p, Ly.h_k, Ly.sc_k, nullptr, 0, 1, KD, nullptr, W.kconv, g_s);
            k::conv4_res(v_p, Ly.h_v, Ly.sc_v, nullptr, 0, 1, KD, nullptr, W.vconv, g_s);
            g_ttl.mark(TokTl::kConv);
        }
    } else {
        mv1(Ly.wqrg, W.xq, W.qkv);
        r_p = q_p + HD, gate_p = r_p + HR;
        k_p = W.kk, v_p = W.vv;
        g_ttl.mark(TokTl::kProj);
        if (!f32) {
            gemm16(Ly.sink16, c.H, C, W.x16, 1, sink_p, c.H);
            g_ttl.mark(TokTl::kSink);
        }
        if (conv) {   // (both taps first, so two areas; then each product with its conv)
            vd_p = W.dyn + (size_t) c.KV * 4;
            if (f32) {
                k::mv_f16(Ly.sc_k_dyn16, c.KV * 4, C, in_k, kd_p, g_s);
                k::mv_f16(Ly.sc_v_dyn16, c.KV * 4, C, in_v, vd_p, g_s);
            } else {
                gemm16(Ly.sc_k_dyn16, c.KV * 4, C, xk16, 1, kd_p, c.KV * 4);
                gemm16(Ly.sc_v_dyn16, c.KV * 4, C, xv16, 1, vd_p, c.KV * 4);
            }
            g_ttl.mark(TokTl::kDyn);
            mv1c(Ly.wk, in_k, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, kd_p, c.KV, nullptr, W.kconv});
            mv1c(Ly.wv, in_v, v_p, k::MvConv{0, KD, Ly.h_v, Ly.sc_v, vd_p, c.KV, nullptr, W.vconv});
            g_ttl.mark(TokTl::kProj);
        } else {   // (as run_layer_attn: k's product, taps and conv, then v's in the same taps' area)
            for (int j = 0; j < 2; ++j) {
                const Mat& m = j ? Ly.wv : Ly.wk;
                float* x_p = j ? v_p : k_p;
                mv1(m, j ? in_v : in_k, x_p);
                g_ttl.mark(TokTl::kProj);
                if (f32) k::mv_f16(j ? Ly.sc_v_dyn16 : Ly.sc_k_dyn16, c.KV * 4, C, j ? in_v : in_k, kd_p, g_s);
                else gemm16(j ? Ly.sc_v_dyn16 : Ly.sc_k_dyn16, c.KV * 4, C, j ? xv16 : xk16, 1, kd_p, c.KV * 4);
                g_ttl.mark(TokTl::kDyn);
                k::conv4_res(x_p, j ? Ly.h_v : Ly.h_k, j ? Ly.sc_v : Ly.sc_k, kd_p, c.KV, 1, KD, nullptr,
                             j ? W.vconv : W.kconv, g_s);
                g_ttl.mark(TokTl::kConv);
            }
        }
    }
    // the clips, the token's K and V into the cache at its position (W.pos: pos0), the attention.  (W.x16: with the
    // tensor cores the clipped q's FP16 copy - the sink's cuBLAS product above is done with the norm's rows by then)
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    const float k_inv = 1.0f / k_scale, v_inv = 1.0f / v_scale;   // (run_layer_attn's very scales)
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    uint16_t* q16 = mma ? W.x16 : nullptr;
    const uint16_t* sink_w = f32 ? Ly.sink16 : nullptr;   // (IK2_TOK_F32: the sinks in this launch, from W.xq)
    if (g_kv_fp8)
        k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                             c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, k_scale,
                             v_scale, q16, g_s, sink_w, W.xq, C, sink_p, Ly.page_table);
    else
        k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                             c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16, g_s,
                             sink_w, W.xq, C, sink_p, Ly.page_table);
    g_ttl.mark(TokTl::kPrep);
    const int extent = Ly.sliding ? c.extent_swa : c.extent;
    const int window = Ly.sliding ? c.window : (1 << 30);
    const int k0 = Ly.sliding ? std::max(0, pos0 - c.window + 1) : 0;
    const int nk = pos0 + 1 - k0;
    const int ring = Ly.sliding ? Ly.kv_cap : 0;
    if (mma) {   // (the gate and the output's FP16 copy in its merge; the resident path's splits)
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        if (k::attn_decode_mma_scratch(c.H, ns) > W.lg_cap) die("the attention scratch: the tensor cores' partials");
        if (g_kv_fp8)
            k::attn_decode_mma_fp8(q16, r_p, sink_p, Ly.kc8, Ly.vc8, ring, c.H, c.KV, nullptr, pos0, ns,
                                   qk_scale * k_inv, v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                                   W.x16, g_s, Ly.page_table);
        else
            k::attn_decode_mma_f16(q16, r_p, sink_p, Ly.kc, Ly.vc, ring, c.H, c.KV, nullptr, pos0, ns, qk_scale,
                                   Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s, Ly.page_table);
        g_ttl.mark(TokTl::kAttn);
    } else {
        if (attn_scratch_floats(c, 1, nk, false, 0) > W.lg_cap) die("the attention scratch: a token's partials");
        if (g_kv_fp8)
            k::attn_decode_fp8(q_p, r_p, sink_p, Ly.kc8, Ly.vc8, ring, c.H, c.KV, c.D, k0, nk, pos0, qk_scale * k_inv,
                               v_inv, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        else
            k::attn_decode_f16(q_p, r_p, sink_p, Ly.kc, Ly.vc, ring, c.H, c.KV, c.D, k0, nk, pos0, qk_scale,
                               Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        g_ttl.mark(TokTl::kAttn);
        k::gate_mul_f16(W.o, gate_p, (size_t) HD, W.x16, true, g_s);
        g_ttl.mark(TokTl::kGate);
    }
    // the output product and its conv (and the stream added, but where a block starts: there it joins the blocks)
    const bool first = l % c.block == 0;
    if (first) CU(cudaMemcpyAsync(blk(nb), h_in, (size_t) C * 4, cudaMemcpyDeviceToDevice, g_s));
    if (conv) {
        mv1c(Ly.wo, W.o, W.tmp, k::MvConv{0, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, first ? nullptr : h_in, r_out});
    } else {
        mv1(Ly.wo, W.o, W.tmp);
        k::conv4_res(W.tmp, Ly.h_attn, Ly.sc_attn, nullptr, 0, 1, C, first ? nullptr : h_in, r_out, g_s);
    }
    g_ttl.mark(TokTl::kOut);
}

// A layer-major prefill pass of many tokens uses nearly every expert of a layer, so the ones not in VRAM can be
// copied in before the layer's routing is known: while the previous layer's experts and this layer's attention run.
// The copy stream then has no idle gap between layers. Slots are taken at the current tick, which keeps the previous
// layer's slots (still being computed) from being evicted; only done when the pool holds both layers with room.
// IK2_STEER_CHECK=1 (a test of IK2_X_WIN_STEER's rollback): each steered window's routing is done again with the rows
// from a split on replaced (their scores reversed: other experts picked), and the rows before the split must route
// exactly as they did: the kernel reads no later row (a window's rejected proposals are always a suffix).  It does not
// repeat the forward: through the cache's state (IK2_X_CACHE_BIAS's mask) a rejected row can still change a kept row's
// routing at a later layer - this checks the kernel only.
// Every split 1..T-1 of every window; the count goes to stderr at exit.
struct SteerCheck {
    long long windows = 0, rows = 0, differ = 0;
    ~SteerCheck() {
        if (windows) std::fprintf(stderr, "IK2_STEER_CHECK: %lld windows, %lld kept rows compared, %lld routed otherwise\n",
                                  windows, rows, differ);
    }
};
static SteerCheck g_steer_check;
static void steer_check(const float* rlog, const float* bias, int T, int E, int K, float scale, float beta, const int* top,
                        const float* w) {
    static float* d_log = nullptr; static int* d_top = nullptr; static float* d_w = nullptr;
    if (!d_log) {
        CU(cudaMalloc(&d_log, (size_t) 64 * 512 * 4)); CU(cudaMalloc(&d_top, (size_t) 64 * 64 * 4));
        CU(cudaMalloc(&d_w, (size_t) 64 * 64 * 4));
    }
    if (T > 64 || K > 64) return;
    std::vector<float> lh((size_t) T * E), ph((size_t) T * E);
    std::vector<int> t0((size_t) T * K), t1((size_t) T * K);
    std::vector<float> w0((size_t) T * K), w1((size_t) T * K);
    CU(cudaMemcpyAsync(lh.data(), rlog, lh.size() * 4, cudaMemcpyDeviceToHost, g_s));
    CU(cudaMemcpyAsync(t0.data(), top, t0.size() * 4, cudaMemcpyDeviceToHost, g_s));
    CU(cudaMemcpyAsync(w0.data(), w, w0.size() * 4, cudaMemcpyDeviceToHost, g_s));
    CU(cudaStreamSynchronize(g_s));
    ++g_steer_check.windows;
    for (int sp = 1; sp < T; ++sp) {
        ph = lh;
        for (int t = sp; t < T; ++t)
            for (int e = 0; e < E; ++e) ph[(size_t) t * E + e] = lh[(size_t) t * E + (E - 1 - e)];
        CU(cudaMemcpyAsync(d_log, ph.data(), ph.size() * 4, cudaMemcpyHostToDevice, g_s));
        k::route_steer(d_log, bias, T, E, K, scale, beta, d_top, d_w, g_s);
        CU(cudaMemcpyAsync(t1.data(), d_top, t1.size() * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaMemcpyAsync(w1.data(), d_w, w1.size() * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        for (int t = 0; t < sp; ++t) {
            ++g_steer_check.rows;
            if (std::memcmp(&t0[(size_t) t * K], &t1[(size_t) t * K], (size_t) K * 4) ||
                std::memcmp(&w0[(size_t) t * K], &w1[(size_t) t * K], (size_t) K * 4)) ++g_steer_check.differ;
        }
    }
}

// IK2_SUP_ROOM=1: a layer-major prompt keeps one layer's slots (and the 64 or 80 of margin) out of what it lends,
// not two; the next layer's prefetch takes what is left of the pool, its likeliest experts first (0: the prefetch
// only with room for a whole layer, two layers kept - a long context on a small card then lends next to nothing)
bool g_sup_room = false;
void prefetch_layer(Model& M, int l, Work& W, ExpertCache& EC, int T, const Work* Wpop = nullptr, int own = -1, int ahead = 1) {
    const int pr = ((l % Work::kPfRing) + Work::kPfRing) % Work::kPfRing;
    W.pf_layers[pr] = -1;
    if (getenv("IK2_PREFETCH") && !std::atoi(getenv("IK2_PREFETCH"))) return;
    if (!g_overlap || g_prof || l >= M.c.n_layer || (!dual() && M.L[l].dev != g_cur)) return;
    const Work& U = Wpop ? *Wpop : W;   // (whose picks so far: under EP, GPU 0's)
    const int E = M.c.E, pi = EC.layer_pool[l];
    if (pi < 0) return;
    // (the experts it may copy: a whole layer, or with IK2_SUP_ROOM what the pool has past the layers before it)
    const int room = g_sup_room ? EC.pools[pi].live() - ahead * E - 64 : E;
    if (room <= 0 || (!g_sup_room && EC.pools[pi].live() < (ahead + 1) * E + 64)) return;
    Layer& Ly = M.L[l];
    const uint64_t t = EC.tick + (uint64_t) ahead;   // (the tick its layer will run in: kept till then)
    W.pf_bs[pr].assign(E, -1);
    // Only the experts this pass will likely use: P(used) = 1 - (1 - p_e)^(T K) from the prefills so far (p_e the
    // expert's share of the layer's tokens); with little history yet, all of them (IK2_PF_P: the threshold)
    const bool known = !U.use_tot.empty() && U.use_tot[l] >= (uint64_t) 16 * E;
    // (0.999, not 0.5: a request's tokens are alike, so the independent-picks estimate is far too high - at 0.5 a
    // fifth of the prefetched experts went unused; 500 / 800 new tokens 4.2 / 4.3 -> 3.5 / 3.6 s, 21.8k unchanged)
    const double thr = getenv("IK2_PF_P") ? std::atof(getenv("IK2_PF_P")) : 0.999;
    const double picks = (double) T * M.c.K;
    std::vector<int> order(E);   // (IK2_SUP_ROOM with less room than a layer: the most picked so far first)
    for (int e = 0; e < E; ++e) order[e] = e;
    if (room < E && known)
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return U.use[(size_t) l * E + a] > U.use[(size_t) l * E + b];
        });
    int n = 0;
    for (int e : order) {
        if (n >= room) break;
        if (EC.has(l, e) || (own >= 0 && ep_owner(l, e) != own)) continue;
        if (known) {
            const double pe = (U.use[(size_t) l * E + e] + 0.5) / (U.use_tot[l] + 0.5 * E);
            if (1.0 - std::pow(1.0 - pe, picks) < thr) continue;
        }
        // (the slot is taken at the current tick, so that no slot of the layer still being computed - its tick - is
        //  the one given up: the copy would overwrite its expert under the running kernels.  Then it is kept till t.)
        uint8_t* dst = EC.get(Ly, l, e, EC.tick, g_cs, nullptr, false, true);
        EC.slot_used(EC.last_handle) = t;
        EC.copy_in(Ly, e, dst, g_cs);
        W.pf_bs[pr][e] = n / Work::kMissBatch;
        if (++n % Work::kMissBatch == 0) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch - 1], g_cs));
    }
    if (n % Work::kMissBatch) CU(cudaEventRecord(W.pf_evs[pr][n / Work::kMissBatch], g_cs));
    W.pf_layers[pr] = l;
}

// Each token sums its experts in ascending expert order, exactly as the scalar scatter loop.
__global__ void combine_prefill_groups(const float* y, const int* rows, const float* weights, int C, int K,
                                       float* out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < C / 4; j += blockDim.x) {
        float4 sum = make_float4(0, 0, 0, 0);
        for (int k = 0; k < K; ++k) {
            const int row = rows[t * K + k];
            const float w = weights[row];
            const float4 v = ((const float4*)(y + (size_t)row * C))[j];
            sum.x += w * v.x;
            sum.y += w * v.y;
            sum.z += w * v.z;
            sum.w += w * v.w;
        }
        ((float4*)(out + (size_t)t * C))[j] = sum;
    }
}

void run_prefill_moe(const Model& M, Layer& Ly, int l, int T, const uint16_t* xq16, const int* top, const float* w,
                     const float* r_in, float* h_out, Work& W, ExpertCache& EC, double& t_exp) {
    const Config& c = M.c;
    const int C = c.C, F = c.F, S = T * c.K;
    const double te0 = now();
    if (g_seq_done + 1 < g_seq_next) {
        CU(cudaStreamSynchronize(g_cs));
        if (g_ls) CU(cudaStreamSynchronize(g_ls));
        g_seq_done = g_seq_next - 1;
    }
    std::fill(W.cnt.begin(), W.cnt.end(), 0);
    for (int i = 0; i < S; ++i) ++W.cnt[top[i]];
    if (W.use.empty()) W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
    const int prl = l % Work::kPfRing;
    const bool pf_here = W.pf_layers[prl] == l && (int) W.pf_bs[prl].size() == c.E;
    for (int e = 0; e < c.E; ++e) {
        W.use[(size_t) l * c.E + e] += W.cnt[e];
        const int k = W.cnt[e];
        if (k) ++g_cnt_hist[k == 1 ? 0 : k == 2 ? 1 : k < 8 ? 2 : 3];
        const bool pfd = pf_here && W.pf_bs[prl][e] >= 0;
        if (k) ++g_src_hist[pfd ? 1 : EC.has(l, e) ? 0 : 2];
        else if (pfd) ++g_src_hist[3];
    }
    W.use_tot[l] += S;
    W.start[0] = 0;
    for (int e = 0; e < c.E; ++e) W.start[e + 1] = W.start[e] + W.cnt[e];
    for (int e = 0; e < c.E; ++e) W.fill[e] = W.start[e];

    const int ps = l & 1;
    int* gidx = W.gidx_h[ps];
    int* inv = W.inv_h[ps];
    float* sg = W.sg_h[ps];
    float* su = W.su_h[ps];
    float* wt = W.wt_h[ps];
    float* wtr = W.wtr_h[ps];
    for (int i = 0; i < S; ++i) {
        const int e = top[i], row = W.fill[e]++;
        gidx[row] = i / c.K;
        inv[i] = row;
        sg[row] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
        su[row] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
        wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
        wtr[row] = wt[i];
    }

    // the experts on a GPU: d -1 all of them (one GPU), else the ones it owns (IK2_EP), into X.tmp
    auto exec = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
        const uint64_t tick = ++XC.tick;
        const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
        X.hit_exps.clear();
        X.miss_exps.clear();
        const double tu = now();
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) {
                X.slot_ptrs[e] = nullptr;
                continue;
            }
            if (XC.has(l, e)) {
                X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                X.hit_exps.push_back(e);
            } else {
                X.slot_ptrs[e] = nullptr;
                X.miss_exps.push_back(e);
            }
        }
        for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);

        const int n_miss = (int) X.miss_exps.size();
        const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
        for (int b = 0; b < n_batches; ++b) {
            const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
            for (int m = b0; m < b1; ++m) {
                const int e = X.miss_exps[m];
                XC.copy_in(Ly, e, X.slot_ptrs[e], cst);
            }
            if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
        }
        XC.t_up += now() - tu;
        g_pf.lap(g_pf.upload);

        static const bool batch_prefill = getenv("IK2_BATCH_PREFILL") && atoi(getenv("IK2_BATCH_PREFILL"));
        const bool batch = batch_prefill && d == -1 && !Ly.tab_h.empty() && n_miss == 0 && T >= 64 && C % 8 == 0 &&
                           (size_t)S * (2 * std::max(C, F) + 4 * C) <= X.lg_cap * 4 &&
                           (size_t)S * 2 * F * sizeof(float) <= X.gu32_bytes;
        if (batch) {
            for (int t = 0; t < T; ++t)
                std::sort(inv + t * c.K, inv + (t + 1) * c.K);
        }
        CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.inv, inv, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
        auto gate_up_product = [&](int e, const uint16_t* input, float* output) {
            const uint8_t* blob = X.slot_ptrs[e];
            if (Ly.ty[0] == Ly.ty[1]) {
                k::decode_f16(Ly.ty[0], blob, (size_t)2 * F * C, X.w16, g_s);
            } else {
                k::decode_f16(Ly.ty[0], blob, (size_t)F * C, X.w16, g_s);
                k::decode_f16(Ly.ty[1], blob + Ly.eb[0], (size_t)F * C, X.w16 + (size_t)F * C, g_s);
            }
            gemm16(X.w16, 2 * F, C, input, W.cnt[e], output, 2 * F);
        };
        auto down_product = [&](int e, const uint16_t* hidden, float* output) {
            const uint8_t* down = X.slot_ptrs[e] + Ly.eb[0] + Ly.eb[1];
            k::decode_f16(Ly.ty[2], down, (size_t)C * F, X.w16, g_s);
            gemm16(X.w16, C, F, hidden, W.cnt[e], output, C);
        };
        if (batch) {
            // Attention has finished. Its temporary output is free until the next visit.
            uint16_t* sorted_input = (uint16_t*)X.lg;
            float* sorted_out = (float*)(sorted_input + (size_t)S * std::max(C, F));
            gather_f16_16_kernel<<<S, 256, 0, g_s>>>(xin, X.gidx, S, C, sorted_input);
            for (int e : X.hit_exps) {
                const size_t offset = W.start[e];
                gate_up_product(e, sorted_input + offset * C, X.gu32 + offset * 2 * F);
            }
            k::swiglu_cap_f32(X.gu32, S, F, X.sg, X.su, c.gate_cap, c.up_cap, sorted_input, g_s);
            for (int e : X.hit_exps) {
                const size_t offset = W.start[e];
                down_product(e, sorted_input + offset * F, sorted_out + offset * C);
            }
            combine_prefill_groups<<<T, 256, 0, g_s>>>(sorted_out, X.inv, X.wtr, C, c.K, X.tmp);
            X.pf_layers[l % Work::kPfRing] = -1;
            return;
        }
        CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));

        // Each expert: its tokens gathered, gate/up, SwiGLU, down, then added into tmp with their weights. The experts run
        // in index order whatever is cached (each waiting for its copies), so the sums' order and the result do not
        // depend on the cache. Only [T][C] of scratch: no [T * K][C] copies of the inputs or the outputs.
        auto run_exp = [&](int e) {
            const int cnt_e = W.cnt[e], st_e = W.start[e];
            if ((size_t) cnt_e * 2 * F * 4 > X.gu32_cap) die("an expert's gate / up rows overrun gu32");
            gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
            gate_up_product(e, X.ex16, X.gu32);
            k::swiglu_cap_f32(X.gu32, cnt_e, F, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
            down_product(e, X.h16, X.y32);
            scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, C, X.tmp, C);
        };
        const bool pf = X.pf_layers[l % Work::kPfRing] == l;
        X.miss_pos.assign(c.E, -1);
        for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
        int pf_waited = -1, miss_waited = -1;
        for (int e = 0; e < c.E; ++e) {
            if (!W.cnt[e] || (d >= 0 && ep_owner(l, e) != d)) continue;
            if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
            if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
            run_exp(e);
        }
        X.pf_layers[l % Work::kPfRing] = -1;
    };
    if (g_ep) {   // GPU 1's experts on GPU 1 (the input over, its sums back), GPU 0's meanwhile
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        Work& X1 = dev_work(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        exec(1, X1, dev_cache(1), X1.xq16_sup);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        exec(0, W, EC, xq16);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpyPeerAsync(W.y32, 0, X1.tmp, 1, (size_t) T * C * 4, g_s));
        k::add(W.tmp, W.y32, (size_t) T * C, W.tmp, g_s);
    } else if (g_tp) {
        // tensor-parallel experts: (1) each GPU its half of every expert's h into tp_h (GPU 1 with the input copied
        // over), (2) the halves swapped, (3) each GPU its half of the output rows, GPU 1's columns copied to GPU 0
        const int Fd = F / 2, Cd = C / 2;
        auto tp_gu = [&](int d, Work& X, ExpertCache& XC, const uint16_t* xin) {
            const uint64_t tick = ++XC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            X.hit_exps.clear();
            X.miss_exps.clear();
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) {
                    X.slot_ptrs[e] = nullptr;
                    continue;
                }
                if (XC.has(l, e)) {
                    X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
                    X.hit_exps.push_back(e);
                } else {
                    X.slot_ptrs[e] = nullptr;
                    X.miss_exps.push_back(e);
                }
            }
            for (int e : X.miss_exps) X.slot_ptrs[e] = XC.get(Ly, l, e, tick, cst, nullptr, false, true);
            const int n_miss = (int) X.miss_exps.size();
            const int n_batches = (n_miss + Work::kMissBatch - 1) / Work::kMissBatch;
            for (int b = 0; b < n_batches; ++b) {
                const int b0 = b * Work::kMissBatch, b1 = std::min(n_miss, b0 + Work::kMissBatch);
                for (int m = b0; m < b1; ++m) XC.copy_in(Ly, X.miss_exps[m], X.slot_ptrs[X.miss_exps[m]], cst);
                if (cst != g_s) CU(cudaEventRecord(X.miss_ev[b], cst));
            }
            CU(cudaMemcpyAsync(X.gidx, gidx, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.sg, sg, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.su, su, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            CU(cudaMemcpyAsync(X.wtr, wtr, (size_t) S * 4, cudaMemcpyHostToDevice, g_s));
            size_t o0, b0g, o1, b1u;
            tp_part(Ly, d, 0, o0, b0g);
            tp_part(Ly, d, 1, o1, b1u);
            const bool pf = X.pf_layers[l % Work::kPfRing] == l;
            X.miss_pos.assign(c.E, -1);
            for (int m = 0; m < n_miss; ++m) X.miss_pos[X.miss_exps[m]] = m;
            int pf_waited = -1, miss_waited = -1;
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                if (pf && X.pf_bs[l % Work::kPfRing][e] >= 0 && X.pf_bs[l % Work::kPfRing][e] > pf_waited)
                    CU(cudaStreamWaitEvent(g_s, X.pf_evs[l % Work::kPfRing][pf_waited = X.pf_bs[l % Work::kPfRing][e]], 0));
                if (X.miss_pos[e] >= 0 && cst != g_s && X.miss_pos[e] / Work::kMissBatch > miss_waited)
                    CU(cudaStreamWaitEvent(g_s, X.miss_ev[miss_waited = X.miss_pos[e] / Work::kMissBatch], 0));
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                const uint8_t* sl = X.slot_ptrs[e];
                gather_f16_16_kernel<<<cnt_e, 256, 0, g_s>>>(xin, X.gidx + st_e, cnt_e, C, X.ex16);
                if (Ly.ty[0] == Ly.ty[1]) {
                    k::decode_f16(Ly.ty[0], sl, (size_t) 2 * Fd * C, X.w16, g_s);
                } else {
                    k::decode_f16(Ly.ty[0], sl, (size_t) Fd * C, X.w16, g_s);
                    k::decode_f16(Ly.ty[1], sl + b0g, (size_t) Fd * C, X.w16 + (size_t) Fd * C, g_s);
                }
                gemm16(X.w16, 2 * Fd, C, X.ex16, cnt_e, X.gu32, 2 * Fd);
                k::swiglu_cap_f32(X.gu32, cnt_e, Fd, X.sg + st_e, X.su + st_e, c.gate_cap, c.up_cap, X.h16, g_s);
                CU(cudaMemcpy2DAsync(X.tp_h + (size_t) st_e * F + (size_t) d * Fd, (size_t) F * 2, X.h16, (size_t) Fd * 2,
                                     (size_t) Fd * 2, cnt_e, cudaMemcpyDeviceToDevice, g_s));
            }
            X.pf_layers[l % Work::kPfRing] = -1;
            CU(cudaEventRecord(g_tp_h[d], g_s));
        };
        auto tp_dn = [&](int d, Work& X, const Work& O) {
            // the other GPU's half of h in, then this GPU's rows of down for every expert
            CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
            CU(cudaMemcpy2DAsync(X.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                 (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
            CU(cudaMemsetAsync(X.tmp, 0, (size_t) T * C * 4, g_s));
            size_t o, b0g, b1u;
            tp_part(Ly, d, 0, o, b0g);
            tp_part(Ly, d, 1, o, b1u);
            for (int e = 0; e < c.E; ++e) {
                if (!W.cnt[e]) continue;
                const int cnt_e = W.cnt[e], st_e = W.start[e];
                k::decode_f16(Ly.ty[2], X.slot_ptrs[e] + b0g + b1u, (size_t) Cd * F, X.w16, g_s);
                gemm16(X.w16, Cd, F, X.tp_h + (size_t) st_e * F, cnt_e, X.y32, Cd);
                scatter_add_rows_kernel<<<cnt_e, 256, 0, g_s>>>(X.y32, X.gidx + st_e, X.wtr + st_e, Cd,
                                                               X.tmp + (size_t) d * Cd, C);
            }
        };
        Work& X1 = dev_work(1);
        CU(cudaEventRecord(g_ep_x, g_s));
        use_dev(1);
        CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
        CU(cudaMemcpyPeerAsync(X1.xq16_sup, 1, xq16, 0, (size_t) T * C * 2, g_s));
        tp_gu(1, X1, dev_cache(1), X1.xq16_sup);
        use_dev(0);
        tp_gu(0, W, EC, xq16);
        use_dev(1);
        tp_dn(1, X1, W);
        CU(cudaEventRecord(g_ep_done, g_s));
        use_dev(0);
        tp_dn(0, W, X1);
        CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
        CU(cudaMemcpy2DAsync(W.tmp + Cd, (size_t) C * 4, X1.tmp + Cd, (size_t) C * 4, (size_t) Cd * 4, T,
                             cudaMemcpyDefault, g_s));
    } else {
        exec(-1, W, EC, xq16);
    }
    g_pf.lap(g_pf.experts);
    t_exp += now() - te0;
    conv_res_rec(Ly, 3, W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, r_in, h_out);
}

void run_head(const Model& M, int T, bool all_logits, OutMode out_mode, int nb, const float* h_in, Work& W,
              std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    const int C = c.C;
    const size_t TC = (size_t) T * C;
    g_pf.start();
    if (out_mode != OutMode::kNone || g_taps) {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + (size_t) i * W.blk_ld * C;
        st.st[nb] = h_in;
        if (out_mode != OutMode::kNone && (all_logits || T == 1)) {
            k::RmsOuts outs{};
            outs.w[0] = M.out_norm;
            outs.y16[0] = W.x16;
            outs.y32[0] = (g_taps || g_dense_q8) ? W.xq : nullptr;
            k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        } else {
            k::attn_res(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, W.tmp, g_s);
            k::rms(W.tmp, M.out_norm, T, C, c.eps, W.xq, g_s);
            if (g_taps)
                CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            if (out_mode != OutMode::kNone) k::to_f16(W.xq + (size_t) (T - 1) * C, (size_t) C, W.x16, g_s);
        }
        if (out_mode != OutMode::kNone) {
            const int t0 = all_logits ? 0 : T - 1, nt = T - t0;
            Timeline* tl = g_tl_cur && g_tl_cur->on && g_tl_cur->level >= 2 ? g_tl_cur : nullptr;
            if (tl) {
                CU(cudaStreamSynchronize(g_s));
                tl->lap(tl->head_wait);
            }
            if (out_mode == OutMode::kArgmax) {
                argmax_out->resize(nt);
                for (int i = 0; i < nt; i += 16) {
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    if (n == 1) k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d + i, g_s);
                    else k::argmax_rows(W.logits, c.n_rows, n, c.n_vocab, W.argmax_d + i, g_s);
                }
                if (tl) {
                    CU(cudaStreamSynchronize(g_s));
                    tl->lap(tl->head_mm);
                }
                CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) nt * 4, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                for (int i = 0; i < nt; ++i) (*argmax_out)[i] = W.argmax_h[i];
            } else if (out_mode == OutMode::kCand && nt <= 16) {   // (each row's candidates: k::cand_topk)
                const size_t cs = 2 + 2 * (size_t) kCandCap;
                if (!g_rcand_d) {
                    CU(cudaMalloc(&g_rcand_d, 16 * cs * 4));
                    CU(cudaHostAlloc(&g_rcand_h, 16 * cs * 4, cudaHostAllocPortable));
                }
                matmul(M.out_w, W.xq + (size_t) t0 * C, W.x16, nt, W.logits, c.n_rows);
                k::softcap(W.logits, (size_t) nt * c.n_rows, c.logit_cap, g_s);
                if (tl) {
                    CU(cudaStreamSynchronize(g_s));
                    tl->lap(tl->head_mm);
                }
                // (IK2_HEAD_EXACT=N: N more - the N largest rescored may fall below the next kCandK, which must be
                //  there then, as in the whole row: the candidate path and the logits' path sample the same)
                for (int t = 0; t < nt; ++t)
                    k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap,
                                 kCandK + g_head_exact, kCandCap, W.cand_part, g_rcand_d + t * cs, g_s);
                CU(cudaMemcpyAsync(g_rcand_h, g_rcand_d, (size_t) nt * cs * 4, cudaMemcpyDeviceToHost, g_s));
                g_tail_rows = 0;
                if (g_sample_tail && g_tail_inv_t > 0) {   // (IK2_SAMPLE_TAIL: each row's mass past its candidates)
                    if (!g_tail_d) {
                        CU(cudaMalloc(&g_tail_d, 16 * 2 * 4));
                        CU(cudaHostAlloc(&g_tail_h, 16 * 2 * 4, cudaHostAllocPortable));
                    }
                    for (int t = 0; t < nt; ++t)
                        k::cand_tail(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap,
                                     g_rcand_d + t * cs, g_tail_inv_t, g_tail_d + 2 * t, g_s);
                    CU(cudaMemcpyAsync(g_tail_h, g_tail_d, (size_t) nt * 2 * 4, cudaMemcpyDeviceToHost, g_s));
                    g_tail_rows = nt;
                }
                if (g_head_exact)
                    CU(cudaMemcpyAsync(g_head_x, W.xq + (size_t) t0 * C, (size_t) nt * C * 4, cudaMemcpyDeviceToHost, g_s));
                CU(cudaStreamSynchronize(g_s));
                if (tl) tl->lap(tl->head_copy);
                // (IK2_HEAD_EXACT: a token's row here; a window's rows in rcand, only the ones sampled)
                g_rcand_C = C, g_rcand_cap = c.logit_cap;
                if (g_head_exact && nt == 1 && g_rcand_h[0] <= kCandCap)
                    head_exact_top((float*) (g_rcand_h + 2 + kCandCap), g_rcand_h + 2, g_rcand_h[0], g_head_x, C,
                                   c.logit_cap);
                g_rcand_rows = nt, g_rcand_logits = W.logits, g_rcand_ld = c.n_rows;
                g_cand.n = -1;
                if (nt == 1) {   // (one token: as the resident path's g_cand; overflowed - its logits, this once)
                    if (g_rcand_h[0] <= kCandCap) {
                        g_cand.n = g_rcand_h[0], g_cand.idx = g_rcand_h + 2;
                        g_cand.val = (const float*) (g_rcand_h + 2 + kCandCap);
                    } else {
                        const size_t at = logits_out.size();
                        logits_out.resize(at + (size_t) c.n_vocab);
                        CU(cudaMemcpy(logits_out.data() + at, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
                        if (g_head_exact)   // (as the candidates would have been)
                            head_exact_top(logits_out.data() + at, nullptr, c.n_vocab, g_head_x, C, c.logit_cap);
                    }
                }
            } else {
                for (int i = 0; i < nt; i += 16) {   // (W.logits holds 16 rows)
                    const int n = std::min(16, nt - i);
                    matmul(M.out_w, W.xq + (size_t) (t0 + i) * C, W.x16 + (size_t) i * C, n, W.logits, c.n_rows);
                    k::softcap(W.logits, (size_t) n * c.n_rows, c.logit_cap, g_s);
                    if (tl) {
                        CU(cudaStreamSynchronize(g_s));
                        tl->lap(tl->head_mm);
                    }
                    const size_t at = logits_out.size();
                    logits_out.resize(at + (size_t) n * c.n_vocab);
                    CU(cudaMemcpy2DAsync(logits_out.data() + at, (size_t) c.n_vocab * 4, W.logits,
                                         (size_t) c.n_rows * 4, (size_t) c.n_vocab * 4, n, cudaMemcpyDeviceToHost,
                                         g_s));
                    if (g_head_exact) {
                        CU(cudaMemcpyAsync(g_head_x, W.xq + (size_t) (t0 + i) * C, (size_t) n * C * 4,
                                           cudaMemcpyDeviceToHost, g_s));
                        CU(cudaStreamSynchronize(g_s));
                        for (int t = 0; t < n; ++t)
                            head_exact_top(logits_out.data() + at + (size_t) t * c.n_vocab, nullptr, c.n_vocab,
                                           g_head_x + (size_t) t * C, C, c.logit_cap);
                    }
                }
                CU(cudaStreamSynchronize(g_s));
                if (tl) tl->lap(tl->head_copy);
            }
        }
    }
    g_pf.lap(g_pf.rest);
}

// ---- the resident token path
// When the cache holds every expert of the model (Inkling-2-Mini on a 24 GB card) none is ever missing or evicted, so
// an expert's blocks are found on the device (Layer::tab_blob) and a token needs nothing from the host between its
// embedding and its logits: no routing round trip a layer, no table upload.  The position is read on the device too
// (W.pos), so a token's launches do not change from one token to the next and are replayed as one CUDA graph.  The
// dense weights are the GGUF's blocks (IK2_DENSE=q8, the default when the experts fit), one product a launch.
bool g_fast_want = false;
bool g_graph = true;        // IK2_GRAPH=0: the resident path's launches one by one
bool g_block = true;        // IK2_BLOCK=0: a verify window through forward() instead of the block path
int g_attn_mma = 1;         // a token's attention on the tensor cores (IK2_ATTN_MMA=0: the scalar kernels; 2: the
                            // layers without a window only)
struct FastGraph {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};
bool tier_active = false;
bool stage_cold = false;
FastGraph g_fgraph[2][4]; // by tier, OutMode (single active slot, evicted on slot switch)
int g_fgraph_slot = -1;

struct HostExpertPlan {
    ik2::cpu::TransferBuffers buffers;
    std::vector<std::shared_ptr<ik2::cpu::PackedLayer>> packed;
    std::vector<uint8_t> active;
    bool forced = false;
};
HostExpertPlan host_plan;

void prepare_host_experts(Model& model, size_t bytes_needed, int depth) {
#ifdef IK2_HOST_AVX2
    static int threads = getenv("IK2_DEEP_CPU_THREADS") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_THREADS"))) : 0;
    if (!threads || !__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c"))
        return;
    if (model.c.C % 64 || model.c.F % 64) return;
    const int limit = getenv("IK2_DEEP_CPU_MIN") ? std::max(0, atoi(getenv("IK2_DEEP_CPU_MIN"))) : 524288;
    host_plan.forced = getenv("IK2_DEEP_CPU_TEST") && atoi(getenv("IK2_DEEP_CPU_TEST"));
    const auto& c = model.c;
    if ((!host_plan.forced && (depth < limit || !bytes_needed))) {
        if (host_plan.active.empty()) return;
        bytes_needed = 0;
    }
    struct Choice {
        int layer;
        double visits_per_byte;
        size_t bytes;
        bool q8;
    };
    std::vector<Choice> choices;
    for (int l = 0; l < c.n_layer; ++l) {
        const auto& layer = model.L[l];
        const bool q8 = layer.ty[0] == k::kQ8_0;
        if (layer.ty[1] != layer.ty[0] || layer.ty[2] != layer.ty[0] || (!q8 && layer.ty[0] != k::kNVFP4)) continue;
        const size_t bytes = (size_t)c.E * (layer.eb[0] + layer.eb[1] + layer.eb[2]);
        const int visits = (l >= c.core0 && l < c.core1) ? c.n_pass : 1;
        choices.push_back({l, (double)visits / bytes, bytes, q8});
    }
    std::stable_sort(choices.begin(), choices.end(),
                     [](const Choice& a, const Choice& b) { return a.visits_per_byte < b.visits_per_byte; });
    std::vector<uint8_t> active(c.n_layer);
    size_t placed = 0;
    for (const auto& choice : choices) {
        if (!host_plan.forced && placed >= bytes_needed) break;
        active[choice.layer] = 1;
        placed += choice.bytes;
    }
    if (active == host_plan.active) return;
    auto& buffers = host_plan.buffers;
    if (placed && !buffers.picks) {
        CU(cudaHostAlloc(&buffers.picks, c.K * sizeof(int), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.input, c.C * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.gate_up, c.K * 2 * c.F * sizeof(float), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.hidden, c.K * c.F * sizeof(uint16_t), cudaHostAllocPortable));
        CU(cudaHostAlloc(&buffers.output, c.K * c.C * sizeof(float), cudaHostAllocPortable));
        host_plan.packed.resize(c.n_layer);
    }
    const double start = now();
    try {
        for (const auto& choice : choices) {
            const int l = choice.layer;
            if (!active[l] || host_plan.packed[l]) continue;
            auto& layer = model.L[l];
            host_plan.packed[l] =
                ik2::cpu::pack_layer(c.C, c.F, c.K, c.E, layer.host, layer.stride, threads, choice.q8, buffers);
        }
    } catch (const std::bad_alloc&) {
        threads = 0;
        active.assign(c.n_layer, 0);
        std::fprintf(stderr, "host expert allocation failed, using GPU staging\n");
    }
    // A captured host node owns a stable pointer to each selected packed layer.
    // Synchronize before replacing the graph for a different placement.
    CU(cudaStreamSynchronize(g_s));
    for (auto& graph : g_fgraph[1]) {
        if (graph.exec) CU(cudaGraphExecDestroy(graph.exec));
        if (graph.graph) CU(cudaGraphDestroy(graph.graph));
        graph = {};
    }
    host_plan.active = std::move(active);
    if (!threads) host_plan.packed.clear();
    std::fprintf(stderr, "deep CPU: %zu layers, %d threads, placement %.2f s\n",
                 (size_t)std::count(host_plan.active.begin(), host_plan.active.end(), uint8_t(1)), threads,
                 now() - start);
#endif
}

// one token's launches: its embedding row in W.emb_h and its position in W.pos_h[0] (pinned host; copied first)
// Stage only remote expert blobs with long, coalesced PCIe reads.
__global__ void stage_selected_experts(const uint8_t* const* table, const uint8_t* remote, const int* indices,
                                       const uint8_t** selected, size_t nvec, uint4* scratch) {
    const int slot = blockIdx.y, e = indices[slot];
    if (!remote[e])
        return;
    const uint4* src = (const uint4*)table[e];
    uint4* dst = scratch + (size_t)slot * nvec;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nvec; i += blockDim.x * gridDim.x)
        dst[i] = src[i];
    if (!blockIdx.x && !threadIdx.x)
        selected[slot] = (const uint8_t*)dst;
}

void fast_token_launches(Model& M, Work& W, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel;
    const size_t Cb = (size_t) C * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    // the attention's key splits: fixed, so that the launches are the same at every position
    const int P_sl = std::min(128, std::max(1, (c.window + 63) / 64)), P_full = 128;
    CU(cudaMemcpyAsync(W.tmp, W.emb_h, Cb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, 1, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, W.pos_h, 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        // a looped core's passes (as forward()'s)
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, blk(i), Cb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, Cb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                // the pass's messages, every core layer's at once: the bank stays as it is until the pass ends, and a
                // layer's launch of its own was 7 us on one SM (a job a block: the same sums, 24 launches less a token)
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * C;
                k::attn_res_jobs(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), C, 1e-6f, W.lp_msg_all, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = W.lp_msg_all + (size_t) (l - c.core0) * 4 * C;   // (q, k | v, MoE)
        if (g_taps) {   // (the drafter's taps of the token: row 0)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        }
        // the attention's inputs, normed, in F32: W.xq, W.xk, W.xv (sep: q, k and v each have their own)
        float* x3[3] = {W.xq, W.xk, W.xv};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t)(Ly.n_res_q == 3 ? j : 0) * C,
                             msg + (size_t)j * C,
                             Ly.lp_down[j],
                             Ly.lp_forget[j],
                             Ly.lp_gain[j],
                             x3[j],
                             {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms_multi(k::RmsJobs{{x3[0], x3[1], x3[2]}, {nw[0], nw[1], nw[2]}, {x3[0], x3[1], x3[2]}}, 3, C, c.eps,
                             g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, 1, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms(W.h, nw[j], 1, C, c.eps, x3[j], g_s);
            }
        }
        // the projections, straight over the blocks
        float *q_p, *k_p, *v_p, *r_p, *gate_p, *kd_p = nullptr, *vd_p = nullptr;
        // (k's and v's short convs ride their products' launches - mv1c - and the sinks the clips' launch below)
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            q_p = W.qkv, k_p = q_p + HD, v_p = k_p + KD, r_p = v_p + KD, gate_p = r_p + HR;
            if (!sep) {
                mv1c(m, W.xq, W.qkv, k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                     k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
            } else if (m.q8) {   // (q, k and v each with its input: k's and v's rows take theirs, one launch)
                k::mv_q8p_conv(m.q8, m.q8d, m.N, m.K, W.xq, W.qkv,
                               k::MvConv{HD, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv},
                               k::MvConv{HD + KD, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv}, g_s,
                               k::MvAlt{W.xk, HD, KD}, k::MvAlt{W.xv, HD + KD, KD});
            } else {
                mv1(mat_rows(m, 0, HD), W.xq, W.qkv);
                mv1c(mat_rows(m, HD, KD), W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, nullptr, 0, nullptr, W.kconv});
                mv1c(mat_rows(m, HD + KD, KD), W.xv, v_p,
                     k::MvConv{0, KD, Ly.h_v, Ly.sc_v, nullptr, 0, nullptr, W.vconv});
                mv1(mat_rows(m, HD + 2 * KD, m.N - HD - 2 * KD), W.xq, W.qkv + HD + 2 * KD);
            }
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            mv1(m, W.xq, W.qkv);
            q_p = W.qkv, r_p = q_p + HD, gate_p = r_p + HR;
            k_p = W.kk, v_p = W.vv, kd_p = W.dyn, vd_p = W.dyn + (size_t) c.KV * 4;
            k::mv_f16(Ly.sc_k_dyn16, c.KV * 4, C, W.xk, kd_p, g_s);
            k::mv_f16(Ly.sc_v_dyn16, c.KV * 4, C, W.xv, vd_p, g_s);
            mv1c(Ly.wk, W.xk, k_p, k::MvConv{0, KD, Ly.h_k, Ly.sc_k, kd_p, c.KV, nullptr, W.kconv});
            mv1c(Ly.wv, W.xv, v_p, k::MvConv{0, KD, Ly.h_v, Ly.sc_v, vd_p, c.KV, nullptr, W.vconv});
        }
        // the clips, the token's K and V into the cache at its position, the attention
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int P = Ly.sliding ? P_sl : P_full;
        // the attention on the tensor cores, from an FP16 copy of q (IK2_ATTN_MMA=0: the scalar kernels - a layer
        // without a window, its keys the whole context, is bound by their arithmetic)
        const bool mma = g_attn_mma == 1 || (g_attn_mma == 2 && !Ly.sliding);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = mma ? W.x16 : nullptr;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_at(q_p, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap,
                                 k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma)
                k::attn_decode_mma_fp8(q16, r_p, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, 0, ns,
                                       qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                       W.o, gate_p, W.x16, g_s, Ly.page_table);
            else
                k::attn_decode_fp8_at(q_p, r_p, W.sink, Ly.kc8, Ly.vc8, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg,
                                      W.o, g_s, Ly.page_table);
        } else {
            k::prep_qkv_r_f16_at(q_p, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, Ly.r_clip, c.H, c.KV, c.D, c.d_rel,
                                 c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha, c.n_floor, Ly.kv_cap, q16,
                                 g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            if (mma)
                k::attn_decode_mma_f16(q16, r_p, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, 0, ns, qk_scale,
                                       Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, W.x16, g_s,
                                       Ly.page_table);
            else
                k::attn_decode_f16_at(q_p, r_p, W.sink, Ly.kc, Ly.vc, Ly.sliding ? Ly.kv_cap : 0, c.H, c.KV, W.pos, P,
                                      qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, g_s, Ly.page_table);
        }
        if (!mma) k::gate_mul_f16(W.o, gate_p, (size_t) HD, W.x16, true, g_s);   // (the tensor cores' merge has it)
        // the output projection with its short conv (and the stream added, but where a block starts: there the
        // stream joins the blocks and starts again)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1c(Ly.wo, W.o, W.tmp, k::MvConv{0, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, first ? nullptr : W.h, W.r});
        if (first) ++nb;
        // the MoE: its input, the router and the picks' tables on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq,
                                     msg + (size_t)3 * C,
                                     Ly.lp_down[3],
                                     Ly.lp_forget[3],
                                     Ly.lp_gain[3],
                                     W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, 1, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, 1, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16(Ly.router16, c.E, C, W.xq, W.rlog, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + c.K);
        static const int limb = getenv("IK2_EXPERT_LIMB") ? atoi(getenv("IK2_EXPERT_LIMB")) : 0;
        const bool q8_gate = Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0;
        const bool fast_gate =
            C % 64 == 0 && (((limb & 1) && Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4) || ((limb & 4) && q8_gate));
        const bool fast_down =
            c.F % 64 == 0 && (((limb & 2) && Ly.ty[2] == k::kNVFP4) || ((limb & 8) && Ly.ty[2] == k::kQ8_0));
        static const int exp_mma = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
        const bool exp_tc = exp_mma && !fast_gate && !fast_down && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F);
        k::route_token(W.rlog, Ly.probs_b, c.E, c.K, c.route_scale, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1],
                       Ly.tab_sc[2], rtop, rw, W.blob, W.tok, W.inv, W.sg, W.su, W.wt, g_s, W.xq, C,
                       fast_gate ? W.gu32 : nullptr, q8_gate, exp_tc ? (uint16_t*) W.gu32 : nullptr);

#ifdef IK2_HOST_AVX2
        if ((tier_active || host_plan.forced) && !host_plan.active.empty() && host_plan.active[l]) {
            auto& buf = host_plan.buffers;
            auto* layer = host_plan.packed[l].get();
            // Keep routing and the nonlinear activation on the GPU. Only the
            // exact-order products run on the CPU, with activations crossing PCIe.
            CU(cudaMemcpyAsync(buf.picks, rtop, c.K * sizeof(int), cudaMemcpyDeviceToHost, g_s));
            CU(cudaMemcpyAsync(buf.input, W.xq, C * sizeof(float), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::gate_up_rows, layer));
            CU(cudaMemcpyAsync(W.gu32, buf.gate_up, c.K * 2 * c.F * sizeof(float), cudaMemcpyHostToDevice, g_s));
            k::swiglu_cap_f32(W.gu32, c.K, c.F, W.sg, W.su, c.gate_cap, c.up_cap, W.h16, g_s);
            CU(cudaMemcpyAsync(buf.hidden, W.h16, c.K * c.F * sizeof(uint16_t), cudaMemcpyDeviceToHost, g_s));
            CU(cudaLaunchHostFunc(g_s, ik2::cpu::down_rows, layer));
            CU(cudaMemcpyAsync(W.y32, buf.output, c.K * C * sizeof(float), cudaMemcpyHostToDevice, g_s));
        } else
#endif
        {
            const size_t exbytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            if (stage_cold && tier_active && exbytes % 16 == 0 && exbytes * c.K <= W.lg_cap * sizeof(float))
                stage_selected_experts<<<dim3(128, c.K), 256, 0, g_s>>>(Ly.tab_blob, Ly.tier_cold, rtop, W.blob,
                                                                        exbytes / 16, (uint4*)W.lg);
            if (exp_tc) {
                k::experts_gate_up_swiglu_mma(W.blob, c.K, Ly.eb[0], (const uint16_t*) W.gu32, C, c.F, W.sg, W.su,
                                              c.gate_cap, c.up_cap, W.h16, g_s);
                k::experts_down_mma(W.blob, c.K, Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            } else {
            if (fast_gate)
                k::expert_limb_mv(true, W.blob, Ly.eb[0], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su, c.gate_cap,
                                  c.up_cap, W.gu32, g_s, q8_gate, true);
            else
                k::experts_gate_up_swiglu(W.blob, W.tok, c.K, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, c.F, W.sg, W.su,
                                          c.gate_cap, c.up_cap, W.h16, g_s);
            if (fast_down && C % 2 == 0)
                k::expert_limb_mv(false, W.blob, Ly.eb[0] + Ly.eb[1], C, c.F, c.K, W.xq, W.h16, W.y32, W.sg, W.su,
                                  c.gate_cap, c.up_cap, W.gu32, g_s, Ly.ty[2] == k::kQ8_0, false);
            else
                k::experts_down(W.blob, c.K, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            }
        }
        k::moe_combine_conv(W.y32, W.inv, W.wt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h, g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, Cb, cudaMemcpyDeviceToDevice, g_s));
        mv1(M.out_w, W.xq, W.logits);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (the softcap keeps the logits within +- logit_cap)
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            k::cand_topk(W.logits, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap, W.cand_part, W.cand_d, g_s);
            CU(cudaMemcpyAsync(W.cand_h, W.cand_d, (size_t) (2 + 2 * kCandCap) * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            CU(cudaMemcpyAsync(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// one token through the resident path: its logits appended to logits_out (kLogits) or its argmax (kArgmax)
void fast_token(Model& M, int tok, int pos, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) tok * rb, c.C, W.emb_h);
    W.pos_h[0] = pos;
    if (!g_graph) {
        fast_token_launches(M, W, out_mode, slot);
    } else {
        if (g_fgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int t = 0; t < 2; ++t)
                for (int m = 0; m < 4; ++m) {
                    if (g_fgraph[t][m].exec) CU(cudaGraphExecDestroy(g_fgraph[t][m].exec));
                    if (g_fgraph[t][m].graph) CU(cudaGraphDestroy(g_fgraph[t][m].graph));
                    g_fgraph[t][m] = {};
                }
            g_fgraph_slot = slot;
        }
        FastGraph& G = g_fgraph
                               [(tier_active && (stage_cold || !host_plan.active.empty())) || host_plan.forced]
                               [(int) out_mode];
        if (!G.exec) {   // the first token of this kind: its launches recorded
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_token_launches(M, W, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(1, W.argmax_h[0]);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
    } else if (out_mode == OutMode::kCand) {
        if (W.cand_h[0] <= kCandCap) {
            g_cand.n = W.cand_h[0], g_cand.idx = W.cand_h + 2, g_cand.val = (const float*) (W.cand_h + 2 + kCandCap);
        } else {   // (more than the buffer holds - logits flat past belief: the logits themselves, this once)
            CU(cudaMemcpy(W.logits_h, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
            logits_out.insert(logits_out.end(), W.logits_h, W.logits_h + c.n_vocab);
            g_cand.n = -1;
        }
    }
}


// ---- the block path: the T tokens (2 .. 8) of a speculative step's verify window through the resident path in one
// go - fast_token_launches for several tokens: every position read from the device, the experts grouped on the
// device (an expert's blocks read once for the tokens that picked it), the attention a key's rows read once for the
// window's queries, the convs' histories and inputs kept for a rollback - and its launches replayed as one CUDA graph
// a window size.  The dense products are the tensor cores' (q8_tile, the prompt path's arithmetic).
constexpr int kBlockMax = 8;
struct BlockBufs {
    bool ready = false;
    float* emb_h = nullptr;      // pinned [kBlockMax][C]: the window's embedding rows
    int* pos_h = nullptr;        // pinned [kBlockMax]: its positions
    int* slot_ids_h = nullptr;   // pinned [kMaxParallel]: slot ids for fast_slots
    int* slot_ids_d = nullptr;   // device [kMaxParallel]: slot ids for fast_slots
    float* logits_h = nullptr;   // pinned [kBlockMax][n_vocab] (kLogits)
    const uint8_t** blob = nullptr;   // group_route's arrays, device
    int *n = nullptr, *tok = nullptr, *row = nullptr, *inv = nullptr;
    float *sg = nullptr, *su = nullptr, *wt = nullptr;
    float* lp_msg = nullptr;     // a pass's messages, [n_core][4][kBlockMax][C]
    k::ConvRec* recs[kMaxParallel] = {};   // per-slot visit conv records (rollback_block)
    int n_recs = 0;
    int *cand_d = nullptr, *cand_h = nullptr;   // kCand: each row's k::cand_topk out, [kBlockMax][2 + 2 kCandCap]
};
BlockBufs g_blk;
FastGraph g_bgraph[kBlockMax + 1][4];   // by window size and OutMode (single active slot, evicted on slot switch)
int g_bgraph_slot = -1;
FastGraph g_mgraph[kMaxParallel + 1][2][4];           // multi-slot batch: by B, context tier, and OutMode

void block_init(Model& M) {
    if (g_blk.ready) return;
    const Config& c = M.c;
    const int C = c.C, KD = c.KV * c.D, S = kBlockMax * c.K;
    CU(cudaHostAlloc(&g_blk.emb_h, (size_t) kBlockMax * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.pos_h, (size_t) kBlockMax * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.slot_ids_h, (size_t) kMaxParallel * 4, cudaHostAllocPortable));
    g_blk.slot_ids_d = dalloc<int>(kMaxParallel);
    CU(cudaHostAlloc(&g_blk.logits_h, (size_t) kBlockMax * c.n_vocab * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&g_blk.cand_h, (size_t) kBlockMax * (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    g_blk.cand_d = dalloc<int>((size_t) kBlockMax * (2 + 2 * kCandCap));
    g_blk.blob = dalloc<const uint8_t*>(S);
    g_blk.n = dalloc<int>(S), g_blk.inv = dalloc<int>(S);
    g_blk.tok = dalloc<int>((size_t) S * k::kGroupMax), g_blk.row = dalloc<int>((size_t) S * k::kGroupMax);
    g_blk.sg = dalloc<float>(S), g_blk.su = dalloc<float>(S), g_blk.wt = dalloc<float>(S);
    if (c.n_pass > 1) g_blk.lp_msg = dalloc<float>((size_t) (c.core1 - c.core0) * 4 * kBlockMax * C);
    if (!M.V.empty() && M.V[0].rec_old[0] && M.V[0].rec_x[0]) {
        for (int sl = 0; sl < g_parallel; ++sl) {
            std::vector<k::ConvRec> recs;
            for (auto& Vi : M.V) {
                float* hist[4] = {Vi.h_k + (size_t) sl * 3 * KD, Vi.h_v + (size_t) sl * 3 * KD,
                                  Vi.h_attn + (size_t) sl * 3 * C, Vi.h_mlp + (size_t) sl * 3 * C};
                const int cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) {
                    if (!Vi.rec_old[i] || !Vi.rec_x[i]) die("the block path: the convs' records are not allocated");
                    recs.push_back({Vi.rec_old[i], Vi.rec_x[i], hist[i], cc[i]});
                }
            }
            g_blk.n_recs = (int) recs.size();
            g_blk.recs[sl] = dalloc<k::ConvRec>(recs.size());
            CU(cudaMemcpy(g_blk.recs[sl], recs.data(), recs.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
        }
    }
    g_blk.ready = true;
}

// rows [r0, r0 + n) of a planar Q8_0 matrix times x16 [T][K] (FP16): y [T][ldy] (the tensor cores, q8_tile)
void tile_rows(const Mat& m, int r0, int n, const uint16_t* x16, int T, float* y, int ldy) {
    if (!m.q8) die("the block path: a dense matrix that is not planar Q8_0");
    k::q8_tile(m.q8 + (size_t) r0 * m.K, m.q8d + (size_t) r0 * (m.K >> 5), n, m.K, x16, T, y, ldy, g_s);
}

void fast_block_launches(Model& M, Work& W, int T, OutMode out_mode, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = T * c.K;
    const size_t TC = (size_t) T * C, TCb = TC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, TCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), T, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (M.V[vis].pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * TC;   // [4][T][C]: q, k, v, MoE
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        }
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * TC, msg + (size_t) j * TC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], T, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, T, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], T, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        // the projections (the tensor cores), the k and v short convs (their histories and inputs recorded)
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;   // q | k | v | r | gate
            const int N = m.N;
            if (!sep) {
                tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, T, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, T, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, T, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, T, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_block(W.qkv + HD, N, Ly.h_k, Ly.sc_k, nullptr, 0, 0, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.qkv + HD + KD, N, Ly.h_v, Ly.sc_v, nullptr, 0, 0, T, KD, nullptr, 0, W.vconv, KD,
                          Ly.rec_old[1], Ly.rec_x[1], g_s);
        } else {
            const Mat& m = Ly.wqrg;     // q | r | gate
            const int N = m.N;
            tile_rows(m, 0, N, W.x16, T, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) T * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, T, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, T, vd, DL, g_s);
            tile_rows(Ly.wk, 0, KD, W.xk16, T, W.kk, KD);
            tile_rows(Ly.wv, 0, KD, W.xv16, T, W.vv, KD);
            k::conv_block(W.kk, KD, Ly.h_k, Ly.sc_k, kd, DL, c.KV, T, KD, nullptr, 0, W.kconv, KD, Ly.rec_old[0],
                          Ly.rec_x[0], g_s);
            k::conv_block(W.vv, KD, Ly.h_v, Ly.sc_v, vd, DL, c.KV, T, KD, nullptr, 0, W.vconv, KD, Ly.rec_old[1],
                          Ly.rec_x[1], g_s);
        }
        // the clips, the window's K and V into the cache at its positions, the attention of its queries
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Ly.kv_cap : 0;
        const int ns = Ly.sliding ? std::min(g_mma_split, std::max(1, (c.window + 63) / 64)) : g_mma_split;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc8, W.vconv, Ly.vc8, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, k_scale, v_scale, q16, g_s, Ly.sink16, W.xq, C, W.sink,
                                    Ly.page_table);
            k::attn_block_fp8(q16, r_p, r_ld, W.sink, Ly.kc8, Ly.vc8, ring, c.H, c.KV, W.pos, T, ns, qk_scale / k_scale,
                              1.0f / v_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16,
                              g_s, Ly.page_table);
        } else {
            k::prep_qkv_r_f16_block(q_p, q_ld, Ly.q_clip, W.kconv, Ly.kc, W.vconv, Ly.vc, r_p, r_ld, Ly.r_clip, T, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, !Ly.sliding, c.alpha,
                                    c.n_floor, Ly.kv_cap, q16, g_s, Ly.sink16, W.xq, C, W.sink, Ly.page_table);
            k::attn_block_f16(q16, r_p, r_ld, W.sink, Ly.kc, Ly.vc, ring, c.H, c.KV, W.pos, T, ns, qk_scale,
                              Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s,
                              Ly.page_table);
        }
        // the output projection and its short conv (the stream added, but where a block starts)
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(Ly.wo, 0, C, W.x16, T, W.tmp, C);
        k::conv_block(W.tmp, C, Ly.h_attn, Ly.sc_attn, nullptr, 0, 0, T, C, first ? nullptr : W.h, C, W.r, C,
                      Ly.rec_old[2], Ly.rec_x[2], g_s);
        if (first) ++nb;
        // the MoE: its input, the router, the picks grouped by expert on the device, the experts
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, T, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, T, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, T, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 && c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, T, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, T, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, T, c.K, C, W.tmp, false, g_s);
        k::conv_block(W.tmp, C, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, 0, T, C, W.r, C, W.h, C, Ly.rec_old[3], Ly.rec_x[3],
                      g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {   // the head: every token's logits
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        if (g_taps)
            CU(cudaMemcpyAsync(g_taps + (size_t) g_final_tap * g_taps_ld * C, W.xq, TCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(M.out_w, 0, c.n_rows, W.x16, T, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, T, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) T * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {   // (each row's candidates, as the token path's)
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                k::cand_topk(W.logits + (size_t) t * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + t * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) T * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) T * c.n_rows, c.logit_cap, g_s);
            for (int t = 0; t < T; ++t)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) t * c.n_vocab, W.logits + (size_t) t * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

// The window tok [T] at positions pos0 .. pos0 + T - 1 through the block path: argmax_out [T] (kArgmax) or logits_out
// [T][n_vocab] appended (kLogits).  The convs' records then hold the window (block_rollback takes it back).
void fast_block(Model& M, const int* tok, int T, int pos0, OutMode out_mode, std::vector<float>& logits_out,
                std::vector<int>* argmax_out, int slot = 0) {
    const Config& c = M.c;
    if (T < 1 || T > kBlockMax) die("fast_block: a window of 1 .. 8 tokens");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    for (int t = 0; t < T; ++t) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, c.C, g_blk.emb_h + (size_t) t * c.C);
        g_blk.pos_h[t] = pos0 + t;
    }
    if (!g_graph) {
        fast_block_launches(M, W, T, out_mode, slot);
    } else {
        if (g_bgraph_slot != slot) {
            CU(cudaStreamSynchronize(g_s));
            for (int k = 0; k <= kBlockMax; ++k)
                for (int m = 0; m < 4; ++m) {
                    if (g_bgraph[k][m].exec) CU(cudaGraphExecDestroy(g_bgraph[k][m].exec));
                    if (g_bgraph[k][m].graph) CU(cudaGraphDestroy(g_bgraph[k][m].graph));
                    g_bgraph[k][m] = {};
                }
            g_bgraph_slot = slot;
        }
        FastGraph& G = g_bgraph[T][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_block_launches(M, W, T, out_mode, slot);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax) {
        argmax_out->assign(W.argmax_h, W.argmax_h + T);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) T * c.n_vocab);
    }
}
// row t's candidates of the last kCand window (logit, token); false: more than kept (the row's logits then)
bool block_cands(const Model& M, int t, std::vector<std::pair<float, int>>& cd) {
    const int* r = g_blk.cand_h + (size_t) t * (2 + 2 * kCandCap);
    if (r[0] > kCandCap) return false;
    const int* idx = r + 2;
    const float* val = (const float*) (r + 2 + kCandCap);
    cd.resize(r[0]);
    for (int i = 0; i < r[0]; ++i) cd[i] = {val[i], idx[i]};
    return true;
}
// every conv's history as after the first n tokens of the last window (fast_block's records)
void block_rollback(int n, int slot = 0) {
    k::rollback_block(g_blk.recs[slot], g_blk.n_recs, n, g_s);
}

// ---- multi-slot batched decode path: B concurrent requests (2 .. g_parallel), each on its own slot and position,
// sharing tensor-core dense projections, grouped MoE experts, and a single CUDA graph per (B, tier, OutMode).
void fast_slots_launches(Model& M, Work& W, int B, int tier, OutMode out_mode) {
    const Config& c = M.c;
    const int C = c.C, HD = c.H * c.D, KD = c.KV * c.D, HR = c.H * c.d_rel, S = B * c.K;
    const size_t BC = (size_t) B * C, BCb = BC * 4;
    const float qk_scale = 1.0f / std::sqrt((float) c.D);
    const float k_scale = c.qk_clip <= 28.0f ? 16.0f : 1.0f, v_scale = 32.0f;
    const int ns_cap = std::max(1, (int) (W.lg_cap / ((size_t) B * 4 * c.H * 130)));
    const int ns_full = std::min(ns_cap, tier == 0 ? std::max(2, g_mma_split / std::max(1, B / 2))
                                                   : std::max(g_mma_split, 16));
    const int ns_sl = std::min(ns_full, std::max(1, (c.window + 255) / 256));

    CU(cudaMemcpyAsync(W.tmp, g_blk.emb_h, BCb, cudaMemcpyHostToDevice, g_s));
    k::rms(W.tmp, M.embd_norm, B, C, c.eps, W.h, g_s);
    CU(cudaMemcpyAsync(W.pos, g_blk.pos_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));
    CU(cudaMemcpyAsync(g_blk.slot_ids_d, g_blk.slot_ids_h, (size_t) B * 4, cudaMemcpyHostToDevice, g_s));

    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    int nb = 0, nb_pre = 0, n_bank = 0;
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const Visit& Vi = M.V[vis];
        const int l = Vi.l;
        Layer& Ly = bind_visit(M, vis, 0);   // base pointers (slot 0) for multi-slot kernels
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (Vi.pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, blk(i), BCb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * BC, W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, BCb, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * BC;
                k::attn_res_jobs_block(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), B, C, 1e-6f,
                                       g_blk.lp_msg, g_s);
            }
        }
        if (Vi.pass > 0) msg = g_blk.lp_msg + (size_t) (l - c.core0) * 4 * BC;
        float* x3[3] = {W.xq, W.xk, W.xv};
        uint16_t* y16[3] = {W.x16, W.xk16, W.xv16};
        const float* nw[3] = {Ly.sliding ? Ly.attn_norm : Ly.q_in_norm, Ly.sliding ? Ly.attn_norm : Ly.k_in_norm,
                              Ly.sliding ? Ly.attn_norm : Ly.v_in_norm};
        bool sep = !Ly.sliding;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.h;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, W.lp_in, g_s);
                k::LoopGate gt[3];
                for (int j = 0; j < 3; ++j)
                    gt[j] = {W.lp_in + (size_t) (Ly.n_res_q == 3 ? j : 0) * BC, msg + (size_t) j * BC, Ly.lp_down[j],
                             Ly.lp_forget[j], Ly.lp_gain[j], x3[j], {Ly.lp_bf[j][0], Ly.lp_bf[j][1], Ly.lp_bf[j][2]}};
                k::loop_gates(gt, 3, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                for (int j = 0; j < 3; ++j) k::rms_f16(x3[j], nw[j], B, C, c.eps, y16[j], x3[j], g_s);
                sep = true;
            } else if (l > 0) {
                k::RmsOuts outs{};
                for (int j = 0; j < Ly.n_res_q; ++j) outs.w[j] = nw[j], outs.y16[j] = y16[j], outs.y32[j] = x3[j];
                k::attn_res_rms_f16(st, nb + 1, Ly.res_score, Ly.n_res_q, B, C, 1e-6f, c.eps, outs, g_s);
            } else {
                for (int j = 0; j < (sep ? 3 : 1); ++j) k::rms_f16(W.h, nw[j], B, C, c.eps, y16[j], x3[j], g_s);
            }
        }
        float *q_p, *r_p, *gate_p;
        int q_ld, r_ld, gate_ld;
        if (Ly.sliding) {
            const Mat& m = Ly.wqkvrg;
            const int N = m.N;
            if (!sep) {
                tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            } else {
                tile_rows(m, 0, HD, W.x16, B, W.qkv, N);
                tile_rows(m, HD, KD, W.xk16, B, W.qkv + HD, N);
                tile_rows(m, HD + KD, KD, W.xv16, B, W.qkv + HD + KD, N);
                tile_rows(m, HD + 2 * KD, N - HD - 2 * KD, W.x16, B, W.qkv + HD + 2 * KD, N);
            }
            q_p = W.qkv, r_p = W.qkv + HD + 2 * KD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            k::conv_slots(W.qkv + HD, N, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, nullptr, 0, 0, B, KD, nullptr, 0, W.kconv,
                          KD, g_s);
            k::conv_slots(W.qkv + HD + KD, N, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, nullptr, 0, 0, B, KD, nullptr, 0,
                          W.vconv, KD, g_s);
        } else {
            const Mat& m = Ly.wqrg;
            const int N = m.N;
            tile_rows(m, 0, N, W.x16, B, W.qkv, N);
            q_p = W.qkv, r_p = W.qkv + HD, gate_p = r_p + HR;
            q_ld = r_ld = gate_ld = N;
            const int DL = c.KV * 4;
            float *kd = W.dyn, *vd = W.dyn + (size_t) B * DL;
            k::mv_f16_rows(Ly.sc_k_dyn16, DL, C, W.xk, C, B, kd, DL, g_s);
            k::mv_f16_rows(Ly.sc_v_dyn16, DL, C, W.xv, C, B, vd, DL, g_s);
            tile_rows(Ly.wk, 0, KD, W.xk16, B, W.kk, KD);
            tile_rows(Ly.wv, 0, KD, W.xv16, B, W.vv, KD);
            k::conv_slots(W.kk, KD, Vi.h_k, g_blk.slot_ids_d, Ly.sc_k, kd, DL, c.KV, B, KD, nullptr, 0, W.kconv, KD,
                          g_s);
            k::conv_slots(W.vv, KD, Vi.h_v, g_blk.slot_ids_d, Ly.sc_v, vd, DL, c.KV, B, KD, nullptr, 0, W.vconv, KD,
                          g_s);
        }
        const int extent = Ly.sliding ? c.extent_swa : c.extent;
        const int window = Ly.sliding ? c.window : (1 << 30);
        const int ring = Ly.sliding ? Vi.kv_cap : 0;
        const int* pts = Ly.sliding ? nullptr : g_kv_pt_d;
        const int ns = Ly.sliding ? ns_sl : ns_full;
        uint16_t* q16 = W.x16;
        if (g_kv_fp8) {
            k::prep_qkv_r_fp8_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc8, W.vconv, Vi.vc8, r_p, r_ld, Ly.r_clip, B,
                                    c.H, c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, k_scale, v_scale, q16, g_s,
                                    Ly.sink16, W.xq, C, W.sink);
            k::attn_slots_fp8(q16, r_p, r_ld, W.sink, Vi.kc8, Vi.vc8, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale / k_scale, 1.0f / v_scale, Ly.rel_proj, c.d_rel, extent,
                              window, W.lg, W.o, gate_p, gate_ld, W.x16, g_s);
        } else {
            k::prep_qkv_r_f16_slots(q_p, q_ld, Ly.q_clip, W.kconv, Vi.kc, W.vconv, Vi.vc, r_p, r_ld, Ly.r_clip, B, c.H,
                                    c.KV, c.D, c.d_rel, c.qk_clip, c.rel_clip, c.eps, W.pos, g_blk.slot_ids_d, pts,
                                    g_kv_max_pages, !Ly.sliding, c.alpha, c.n_floor, ring, q16, g_s, Ly.sink16, W.xq, C,
                                    W.sink);
            k::attn_slots_f16(q16, r_p, r_ld, W.sink, Vi.kc, Vi.vc, ring, c.H, c.KV, W.pos, g_blk.slot_ids_d, pts,
                              g_kv_max_pages, B, ns, qk_scale, Ly.rel_proj, c.d_rel, extent, window, W.lg, W.o, gate_p,
                              gate_ld, W.x16, g_s);
        }
        const bool first = l % c.block == 0;
        if (first) CU(cudaMemcpyAsync(blk(nb), W.h, BCb, cudaMemcpyDeviceToDevice, g_s));
        tile_rows(Ly.wo, 0, C, W.x16, B, W.tmp, C);
        k::conv_slots(W.tmp, C, Vi.h_attn, g_blk.slot_ids_d, Ly.sc_attn, nullptr, 0, 0, B, C, first ? nullptr : W.h, C,
                      W.r, C, g_s);
        if (first) ++nb;
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, msg + (size_t) 3 * BC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq,
                                     {Ly.lp_bf[3][0], Ly.lp_bf[3][1], Ly.lp_bf[3][2]}};
                k::loop_gates(&gt, 1, B, C, c.rank, 1e-6f, W.lp_g, g_s);
                k::rms(W.xq, Ly.ffn_norm, B, C, c.eps, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        k::mv_f16_rows(Ly.router16, c.E, C, W.xq, C, B, W.rlog, c.E, g_s);
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route_rows(W.rlog, Ly.probs_b, B, c.E, c.K, c.route_scale, rtop, rw, g_s);
        k::group_route(rtop, rw, S, c.K, Ly.tab_blob, Ly.tab_sc[0], Ly.tab_sc[1], Ly.tab_sc[2], g_blk.blob, g_blk.n,
                       g_blk.tok, g_blk.row, g_blk.sg, g_blk.su, g_blk.wt, g_blk.inv, g_s);
        if (k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, c.F)) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else if (Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0 && C % 32 == 0 &&
                   c.F % 32 == 0) {
            uint16_t* limbs = (uint16_t*) W.gu32;
            k::f16_limbs_rows(W.xq, B, C, limbs, g_s);
            k::experts_block_gu_q8(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, B, Ly.eb[0], C, c.F, limbs, g_blk.sg,
                                   g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_block_down_q8(g_blk.blob, g_blk.n, g_blk.row, S, Ly.eb[0] + Ly.eb[1], C, c.F, W.h16, W.y32, g_s);
        } else {
            k::experts_gate_up_swiglu_g(g_blk.blob, g_blk.n, g_blk.tok, g_blk.row, S, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq,
                                        C, c.F, g_blk.sg, g_blk.su, c.gate_cap, c.up_cap, W.h16, g_s);
            k::experts_down_g(g_blk.blob, g_blk.n, g_blk.row, S, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32,
                              g_s);
        }
        k::moe_combine_f32(W.y32, g_blk.inv, g_blk.wt, B, c.K, C, W.tmp, false, g_s);
        k::conv_slots(W.tmp, C, Vi.h_mlp, g_blk.slot_ids_d, Ly.sc_mlp, nullptr, 0, 0, B, C, W.r, C, W.h, C, g_s);
    }
    if (out_mode == OutMode::kNone) return;
    {
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
        st.st[nb] = W.h;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm, outs.y16[0] = W.x16, outs.y32[0] = W.xq;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, B, C, 1e-6f, c.eps, outs, g_s);
        tile_rows(M.out_w, 0, c.n_rows, W.x16, B, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
        } else if (out_mode == OutMode::kCand) {
            // Also compute exact argmax before softcap so mixed greedy+sampled batches get exact greedy tokens.
            k::argmax_rows(W.logits, c.n_rows, B, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, (size_t) B * 4, cudaMemcpyDeviceToHost, g_s));
            const size_t cs = 2 + 2 * (size_t) kCandCap;
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                k::cand_topk(W.logits + (size_t) b * c.n_rows, c.n_vocab, -c.logit_cap, c.logit_cap, kCandK, kCandCap,
                             W.cand_part, g_blk.cand_d + b * cs, g_s);
            CU(cudaMemcpyAsync(g_blk.cand_h, g_blk.cand_d, (size_t) B * cs * 4, cudaMemcpyDeviceToHost, g_s));
        } else {
            k::softcap(W.logits, (size_t) B * c.n_rows, c.logit_cap, g_s);
            for (int b = 0; b < B; ++b)
                CU(cudaMemcpyAsync(g_blk.logits_h + (size_t) b * c.n_vocab, W.logits + (size_t) b * c.n_rows,
                                   (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        }
    }
}

void fast_slots(Model& M, const int* tok, const int* pos, const int* slot_ids, int B, OutMode out_mode,
                std::vector<float>& logits_out, std::vector<int>* argmax_out) {
    const Config& c = M.c;
    if (B < 1 || B > kMaxParallel) die("fast_slots: batch size out of range");
    if (!g_blk.ready) block_init(M);
    Work& W = dev_work(0);
    const size_t rb = (size_t) c.C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    int max_pos = 0;
    for (int b = 0; b < B; ++b) {
        k::decode_host(M.embd_type, M.embd + (size_t) tok[b] * rb, c.C, g_blk.emb_h + (size_t) b * c.C);
        g_blk.pos_h[b] = pos[b];
        g_blk.slot_ids_h[b] = slot_ids[b];
        if (pos[b] > max_pos) max_pos = pos[b];
    }
    const int tier = max_pos >= 4096 ? 1 : 0;
    if (!g_graph) {
        fast_slots_launches(M, W, B, tier, out_mode);
    } else {
        FastGraph& G = g_mgraph[B][tier][(int) out_mode];
        if (!G.exec) {
            CU(cudaStreamBeginCapture(g_s, cudaStreamCaptureModeGlobal));
            fast_slots_launches(M, W, B, tier, out_mode);
            CU(cudaStreamEndCapture(g_s, &G.graph));
            CU(cudaGraphInstantiate(&G.exec, G.graph, 0));
        }
        CU(cudaGraphLaunch(G.exec, g_s));
    }
    CU(cudaStreamSynchronize(g_s));
    if (out_mode == OutMode::kArgmax && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kCand && argmax_out) {
        argmax_out->assign(W.argmax_h, W.argmax_h + B);
    } else if (out_mode == OutMode::kLogits) {
        logits_out.insert(logits_out.end(), g_blk.logits_h, g_blk.logits_h + (size_t) B * c.n_vocab);
    }
}


// ---- speculative decoding on the resident path: the drafter's tokens verified as one window (fast_block)

void embed_row(Model& M, int t, float* raw, float* out);

struct SampleCfg {   // temp <= 0: greedy
    double temp = 0, top_p = 1;
    int top_k = 0;
    std::mt19937_64* rng = nullptr;
    // (IK2_RNG_POS: the random number of a row the one of its position - row j of a window at pos0 picks
    //  pos0 + 1 + j - from the request's seed, not the next of rng)
    bool pos_rng = false;
    uint64_t seed = 0;
    int pos0 = 0;
    // (a forced request - IK2_FORCE_Q, a measurement: row j "picks" (*forced)[forced_at + j], the cache path's
    //  spec_step only)
    const std::vector<int>* forced = nullptr;
    int forced_at = 0;
};
// the serve loop's sampling distribution over candidates cd (logit, token): softmax(logit / temp) over the top_p
// mass of the min(top_k, kCandK) largest (ties: the lower token first) - pick_top's - as (token, probability)
std::vector<std::pair<int, double>> sample_dist(std::vector<std::pair<float, int>>& cd, const SampleCfg& sc) {
    const int kk = std::min((int) cd.size(), sc.top_k > 0 ? std::min(sc.top_k, kCandK) : kCandK);
    std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> pr(kk);
    double z = 0;
    for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / sc.temp));
    double acc = 0;
    int keep = kk;
    for (int j = 0; j < kk; ++j) {
        acc += pr[j] / z;
        if (acc >= sc.top_p) {
            keep = j + 1;
            break;
        }
    }
    double zk = 0;
    for (int j = 0; j < keep; ++j) zk += pr[j];
    std::vector<std::pair<int, double>> out(keep);
    for (int j = 0; j < keep; ++j) out[j] = {cd[j].second, pr[j] / zk};
    return out;
}
// IK2_RNG_POS=1 (A2): a sampled token's random number comes from the request's seed and the token's position, so
// that the text does not depend on how many numbers a window used, or whether there was one: a row picks the token
// its position's number gives under the model's distribution, and a proposal is kept when it is that token (the
// same distribution as before; a seed's text is another than without it).  [0, 1): splitmix64's 53 high bits.
bool g_rng_pos = false;
double pos_u(uint64_t seed, long long pos) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t) (pos + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return (double) (z >> 11) * 0x1.0p-53;
}
// the token of distribution d (in its order) at u in [0, 1): as sample_from with that number
int sample_at(const std::vector<std::pair<int, double>>& d, double u01) {
    double z = 0;
    for (const auto& e : d) z += e.second;
    double u = u01 * z;
    for (const auto& e : d) {
        u -= e.second;
        if (u <= 0) return e.first;
    }
    return d.back().first;
}
// IK2_SAMPLE_TAIL: a whole row's (logit, token) pairs as sample_dist would take them without its 1000: top_k,
// softmax at the temperature, top_p (ties: the lower token first)
std::vector<std::pair<int, double>> dist_whole(std::vector<std::pair<float, int>>& all, const SampleCfg& sc) {
    const int ka = sc.top_k > 0 ? std::min(sc.top_k, (int) all.size()) : (int) all.size();
    std::partial_sort(all.begin(), all.begin() + ka, all.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    std::vector<double> pa(ka);
    double za = 0;
    for (int j = 0; j < ka; ++j) za += (pa[j] = std::exp((all[j].first - all[0].first) / sc.temp));
    double acc = 0;
    int keep = ka;
    for (int j = 0; j < ka; ++j)
        if ((acc += pa[j] / za) >= sc.top_p) {
            keep = j + 1;
            break;
        }
    double zk = 0;
    for (int j = 0; j < keep; ++j) zk += pa[j];
    std::vector<std::pair<int, double>> out(keep);
    for (int j = 0; j < keep; ++j) out[j] = {all[j].second, pa[j] / zk};
    return out;
}
// IK2_SAMPLE_TAIL: row `row`'s sampling distribution as sample_dist's, but over the whole vocabulary - the 1000
// largest of cd, then token -1 for the rest of the row (its mass from the device), normalised together; or, when
// the nucleus (top_p < 1) is not inside the 1000 or top_k is past them, the whole row's from its logits
std::vector<std::pair<int, double>> sample_dist_tail(std::vector<std::pair<float, int>>& cd, const SampleCfg& sc,
                                                     int row, int n_vocab) {
    ++g_tail_n;
    const int kk = std::min((int) cd.size(), kCandK);
    std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    const double m = g_tail_h[2 * row], inv_t = 1.0 / sc.temp;
    std::vector<double> pr;
    double tail = g_tail_h[2 * row + 1];
    // (one reference for the candidates and the tail: a candidate IK2_HEAD_EXACT rescored above the row's maximum
    //  would overflow against it)
    const double z_top = ik2::tail_weights(cd, kk, m, tail, inv_t, pr);
    const double z = z_top + tail;
    bool whole = sc.top_k > kCandK || ik2::tail_needs_whole(z);   // (nothing to normalise: the whole row's)
    std::vector<std::pair<int, double>> out;
    if (!whole) {
        double acc = 0;
        int keep = -1;
        for (int j = 0; j < kk && keep < 0; ++j)
            if ((acc += pr[j] / z) >= sc.top_p) keep = j + 1;
        if (keep > 0) {   // (the nucleus inside the 1000: the tail is not in it)
            double zk = 0;
            for (int j = 0; j < keep; ++j) zk += pr[j];
            for (int j = 0; j < keep; ++j) out.push_back({cd[j].second, pr[j] / zk});
            return out;
        }
        if (sc.top_p < 1) whole = true;
    }
    if (!whole) {
        for (int j = 0; j < kk; ++j) out.push_back({cd[j].second, pr[j] / z});
        out.push_back({-1, tail / z});
        return out;
    }
    ++g_tail_full;   // (the whole row's: sorted, top_k, softmax, top_p)
    std::vector<float> r;
    rcand_row(row, n_vocab, r);
    std::vector<std::pair<float, int>> all(n_vocab);
    for (int v = 0; v < n_vocab; ++v) all[v] = {r[v], v};
    return dist_whole(all, sc);
}
// IK2_SAMPLE_TAIL: a token of row `row`'s tail (the tokens not in `top`, its 1000 largest) at u01 in [0, 1) of the
// tail's own mass, from the row's logits
int sample_tail(const std::vector<std::pair<int, double>>& top, int row, int n_vocab, double temp, double u01) {
    ++g_tail_hits;
    std::vector<float> r;
    rcand_row(row, n_vocab, r);
    std::vector<char> in(n_vocab, 0);
    for (const auto& e : top)
        if (e.first >= 0) in[e.first] = 1;
    std::vector<std::pair<float, int>> t;
    for (int v = 0; v < n_vocab; ++v)
        if (!in[v]) t.push_back({r[v], v});
    std::sort(t.begin(), t.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    double z = 0;
    std::vector<double> p(t.size());
    for (size_t j = 0; j < t.size(); ++j) z += (p[j] = std::exp((t[j].first - t[0].first) / temp));
    double u = u01 * z;
    for (size_t j = 0; j < t.size(); ++j)
        if ((u -= p[j]) <= 0) return t[j].second;
    return t.back().second;
}
// the token of d at u01 (in its order; d's probabilities sum to 1), the tail's (-1) resolved from row's logits with
// what is left of u01
int pick_dist(const std::vector<std::pair<int, double>>& d, double u01, int row, int n_vocab, double temp) {
    double u = u01;
    for (const auto& e : d) {
        if (u < e.second || &e == &d.back()) {
            if (e.first >= 0) return e.first;
            return sample_tail(d, row, n_vocab, temp, std::clamp(e.second > 0 ? u / e.second : 0.0, 0.0, 1.0));
        }
        u -= e.second;
    }
    return d.back().first;
}
// IK2_SAMPLE_TAIL is to be taken for these sampling settings (a top_k within the 1000 keeps them exactly)
bool tail_wanted(const SampleCfg& sc, int row) {
    return g_sample_tail && sc.temp > 0 && !(sc.top_k > 0 && sc.top_k <= kCandK) && row >= 0 && row < g_tail_rows;
}
int sample_from(const std::vector<std::pair<int, double>>& d, std::mt19937_64& rng, int skip = -1) {
    double z = 0;
    for (const auto& e : d)
        if (e.first != skip) z += e.second;
    if (z <= 0) return d[0].first;
    double u = std::uniform_real_distribution<double>(0, z)(rng);
    for (const auto& e : d) {
        if (e.first == skip) continue;
        u -= e.second;
        if (u <= 0) return e.first;
    }
    for (auto it = d.rbegin(); it != d.rend(); ++it)
        if (it->first != skip) return it->first;
    return d[0].first;
}

// When to draft and how wide, and the mode the model is writing in: ik2_spec_ctl.hpp (host code, tested without
// a GPU).
using ik2::ModeTrack;
using ik2::SpecCtl;
static_assert(kBlockMax == ik2::kSpecBlockMax, "ik2_spec_ctl.hpp: the widest window");

// One speculative step: the anchor (the last chosen token, not run yet) at position P, B - 1 drafts after it, the B
// verified as one window.  next: the tokens chosen after the anchor - the accepted drafts and the target's own next
// token (the last: not run yet, the next step's anchor), cut after a stop token.  The anchor and next but its last
// are then in the cache, the convs' histories taken back to them and the drafter's context written for them.
void forward(Model& M, const int* tok, int T, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
             std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0);
void rollback(Model& M, int n, int slot = 0);
void win_learn(int n);
// IK2_SCHED_OUT=FILE / IK2_SCHED_IN=FILE (a measurement; the server's forced requests - IK2_FORCE_Q - on the cache
// path): the drafting steps of a run recorded - a line a request, a step a word: 1 a plain token, B:d1,...,dB-1 a
// window and the drafter's proposals - and replayed: the controller's width and the drafter's proposals (it still runs,
// for its time) come from the record, so every run does the same forwards on the same tokens, whatever its timing.
struct SchedReplay {
    bool on = false;           // (this step's drafts are the record's)
    std::vector<int> drafts;   // (the record's drafts for this step)
    std::vector<int> got;      // (the step's drafts as used: what IK2_SCHED_OUT writes)
} g_sched;
// (the cache path - not every expert resident: the window through forward() as a verify window (g_rec), the
//  rejected positions taken back by rollback(), each row's logits from the host copy)
void spec_step(Model& M, ik2::draft::Drafter* drafter, int anchor, int P, int B, const SampleCfg& sc,
               const std::vector<int>& stops, std::vector<int>& next, int slot = 0) {
    const Config& c = M.c;
    static float *raw = nullptr, *anchor_h = nullptr;
    if (!raw) raw = dalloc<float>(c.C), anchor_h = dalloc<float>(c.C);
    embed_row(M, anchor, raw, anchor_h);
    int dr[kBlockMax];
    ik2::draft::propose(drafter, anchor, anchor_h, P, nullptr, c.n_rows, c.n_vocab, dr, B - 1);
    if (g_sched.on)   // (IK2_SCHED_IN: the recorded proposals in place of the drafter's)
        for (int j = 0; j < B - 1 && j < (int) g_sched.drafts.size(); ++j) dr[j] = g_sched.drafts[j];
    g_sched.got.assign(dr, dr + std::max(0, B - 1));
    int tk[kBlockMax];
    tk[0] = anchor;
    for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
    next.clear();
    std::vector<float> lo;
    if (!g_fast) {
        static double t_exp = 0;
        std::vector<int> g;
        g_rec = true;
        const bool greedy = sc.temp <= 0 || sc.forced;
        forward(M, tk, B, P, true, greedy ? OutMode::kArgmax : OutMode::kCand, std::string(), lo, &g, t_exp, slot);
        g_rec = false;
        for (int j = 0; j < B; ++j) {
            int pick;
            if (greedy) {
                const int at = sc.forced_at + j;
                pick = sc.forced && at < (int) sc.forced->size() ? (*sc.forced)[at] : g[j];
            } else {
                std::vector<std::pair<float, int>> cd;
                rcand(j, c.n_vocab, cd);
                // (IK2_SAMPLE_TAIL: the whole vocabulary - -1 the tail; a row whose candidates overflowed is whole)
                const bool whole = g_sample_tail && tail_wanted(sc, j) && (int) cd.size() == c.n_vocab;
                const bool tail = tail_wanted(sc, j) && !whole;
                const auto dist = whole  ? dist_whole(cd, sc)
                                  : tail ? sample_dist_tail(cd, sc, j, c.n_vocab)
                                         : sample_dist(cd, sc);
                // (a tail pick resolved from the row's logits, with a number of its own)
                auto resolve = [&](int t) {
                    return t >= 0 ? t
                                  : sample_tail(dist, j, c.n_vocab, sc.temp,
                                                std::uniform_real_distribution<double>(0, 1)(*sc.rng));
                };
                if (sc.pos_rng) {   // (IK2_RNG_POS: the row's own number; a draft kept when it is the token picked)
                    const double u = pos_u(sc.seed, sc.pos0 + j);
                    const int t = tail ? pick_dist(dist, u, j, c.n_vocab, sc.temp) : sample_at(dist, u);
                    next.push_back(t);
                    if (j < B - 1 && t == dr[j]) continue;
                    break;
                }
                if (j == B - 1) {
                    next.push_back(resolve(sample_from(dist, *sc.rng)));
                    break;
                }
                double pd = 0;
                for (const auto& e : dist)
                    if (e.first == dr[j]) pd = e.second;
                if (std::uniform_real_distribution<double>(0, 1)(*sc.rng) < pd) {
                    next.push_back(dr[j]);
                    continue;
                }
                next.push_back(resolve(sample_from(dist, *sc.rng, dr[j])));
                break;
            }
            if (j < B - 1 && pick == dr[j]) {
                next.push_back(dr[j]);
                continue;
            }
            next.push_back(pick);
            break;
        }
    } else if (sc.temp <= 0) {
        std::vector<int> g;
        fast_block(M, tk, B, P, OutMode::kArgmax, lo, &g, slot);
        int n = 0;
        while (n < B - 1 && dr[n] == g[n]) ++n;
        for (int j = 0; j < n; ++j) next.push_back(dr[j]);
        next.push_back(g[n]);
    } else {
        // the drafts are the drafter's argmax (a point mass): accept draft d with the target's probability of it,
        // else sample the target's distribution without d - the target's distribution exactly
        fast_block(M, tk, B, P, OutMode::kCand, lo, nullptr, slot);
        for (int j = 0; j < B; ++j) {
            std::vector<std::pair<float, int>> cd;
            if (!block_cands(M, j, cd)) {   // (more candidates than kept: the row's logits)
                std::vector<float> row((size_t) c.n_vocab);
                CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) j * c.n_rows, (size_t) c.n_vocab * 4,
                              cudaMemcpyDeviceToHost));
                cd.resize(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            }
            const auto dist = sample_dist(cd, sc);
            if (sc.pos_rng) {   // (IK2_RNG_POS, as on the cache path)
                const int t = sample_at(dist, pos_u(sc.seed, sc.pos0 + j));
                next.push_back(t);
                if (j < B - 1 && t == dr[j]) continue;
                break;
            }
            if (j == B - 1) {
                next.push_back(sample_from(dist, *sc.rng));
                break;
            }
            double pd = 0;
            for (const auto& e : dist)
                if (e.first == dr[j]) pd = e.second;
            if (std::uniform_real_distribution<double>(0, 1)(*sc.rng) < pd) {
                next.push_back(dr[j]);
            } else {
                next.push_back(sample_from(dist, *sc.rng, dr[j]));
                break;
            }
        }
    }
    for (size_t j = 0; j + 1 < next.size(); ++j)   // (a stop among the accepted: it is the last)
        if (std::find(stops.begin(), stops.end(), next[j]) != stops.end()) {
            next.resize(j + 1);
            break;
        }
    const int m = (int) next.size();   // (the anchor and next[0 .. m - 2] are kept: m positions)
    if (getenv("IK2_DRAFT_CONF") && !g_fast) {   // (a measurement: the step's width, the drafts kept, their confidences)
        static FILE* cf = std::fopen(getenv("IK2_DRAFT_CONF"), "a");
        if (cf) {
            std::fprintf(cf, "%d %d", B, m - 1);
            for (float pc : ik2::draft::confidences(drafter)) std::fprintf(cf, " %.4f", pc);
            std::fprintf(cf, "\n");
        }
    }
    if (!g_fast) win_learn(m);
    if (m < B) {
        if (g_fast) block_rollback(m, slot);
        else rollback(M, m, slot);
    }
    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, m, P);
    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, m - 1);
}

// IK2_TOK_CHECK=n: a token through the token path and then through run_layer_attn from the same state (every visit's
// four conv histories put back between; its K / V rows the second run writes again), compared: the logits (W.logits,
// whatever the output mode), the final normed hidden, the drafter's taps, and visit by visit the picks, the K / V rows
// at the position and the conv histories after - the first that differs says where (the k / v products and their
// convs, the clips, the attention and its output, the MoE).  A row on each side of the position is a sentinel: a
// kernel that wrote past its own row shows there.  The run goes on from run_layer_attn's state.  Meaningful in the
// deterministic mode only (IK2_CPU=0, no cache policy): with the CPU lane the expert cache moves between the runs.
struct TokCheckSum {
    long tokens = 0, same = 0;
    double kl_max = 0, d_max = 0;
} g_tok_cs;
void tok_check(Model& M, const int* tok, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
               std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp) {
    const Config& c = M.c;
    const int C = c.C, KD = c.KV * c.D, nv = c.n_visit;
    const size_t rowb = (size_t) KD * (g_kv_fp8 ? 1 : 2);
    Work& W = dev_work(0);
    const size_t hist_f = (size_t) 6 * KD + 6 * C;   // a visit's four histories, floats
    static float *save = nullptr, *got[2] = {};
    static uint8_t *kv[2] = {}, *sent[2] = {};
    static float* taps[2] = {};
    if (!save) {
        save = dalloc<float>(nv * hist_f);
        for (int r = 0; r < 2; ++r) {
            got[r] = dalloc<float>(nv * hist_f);
            kv[r] = dalloc<uint8_t>((size_t) nv * 2 * rowb);
            sent[r] = dalloc<uint8_t>((size_t) nv * 4 * rowb);
            if (g_taps) taps[r] = dalloc<float>((size_t) 8 * C);
        }
    }
    auto hists = [&](float* to, bool back) {   // (back: from `to` into the visits')
        for (int v = 0; v < nv; ++v) {
            const Visit& Vi = M.V[v];
            float* d = to + v * hist_f;
            float* h[4] = {Vi.h_k, Vi.h_v, Vi.h_attn, Vi.h_mlp};
            const size_t n[4] = {(size_t) 3 * KD, (size_t) 3 * KD, (size_t) 3 * C, (size_t) 3 * C};
            for (int i = 0; i < 4; ++i, d += n[i - 1])
                CU(cudaMemcpyAsync(back ? h[i] : d, back ? d : h[i], n[i] * 4, cudaMemcpyDeviceToDevice, g_s));
        }
    };
    auto slot_of = [&](const Visit& Vi, int p) { return M.L[Vi.l].sliding ? p % Vi.kv_cap : p; };
    // the sentinels: the rows before and after the position (a full layer's next row only within what is not lent)
    auto rows = [&](uint8_t* to, int what) {   // what 0: the position's K / V rows; 1: the sentinels
        for (int v = 0; v < nv; ++v) {
            const Visit& Vi = M.V[v];
            const uint8_t* kc = g_kv_fp8 ? Vi.kc8 : (const uint8_t*) Vi.kc;
            const uint8_t* vc = g_kv_fp8 ? Vi.vc8 : (const uint8_t*) Vi.vc;
            const bool sl = M.L[Vi.l].sliding;
            const int ps[2] = {pos0 - 1, sl ? pos0 + 1 : pos0 - 2};
            for (int j = 0; j < (what ? 2 : 1); ++j) {
                const int p = what ? ps[j] : pos0;
                uint8_t* d = to + ((size_t) v * (what ? 4 : 2) + 2 * j) * rowb;
                if (p < 0) {
                    CU(cudaMemsetAsync(d, 0, 2 * rowb, g_s));
                    continue;
                }
                const size_t at = (size_t) slot_of(Vi, p) * rowb;
                CU(cudaMemcpyAsync(d, kc + at, rowb, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(d + rowb, vc + at, rowb, cudaMemcpyDeviceToDevice, g_s));
            }
        }
    };
    std::vector<float> lg[2], xq[2];
    std::vector<int> picks[2];
    rows(sent[0], 1);
    hists(save, false);
    const size_t n0 = logits_out.size();
    for (int r = 0; r < 2; ++r) {
        if (r) hists(save, true), logits_out.resize(n0);
        g_tok_force = r ? 2 : 1;
        g_tok_picks.clear(), g_tok_picks_on = true;
        forward(M, tok, 1, pos0, all_logits, out_mode, dump, logits_out, argmax_out, t_exp, 0);
        g_tok_picks_on = false, g_tok_force = 0;
        picks[r] = g_tok_picks;
        hists(got[r], false);
        rows(kv[r], 0);
        if (!r) rows(sent[1], 1);
        if (g_taps)   // (row 0 of each of the drafter's taps: g_final_tap + 1 of them)
            CU(cudaMemcpy2DAsync(taps[r], (size_t) C * 4, g_taps, (size_t) g_taps_ld * C * 4, (size_t) C * 4,
                                 g_final_tap + 1, cudaMemcpyDeviceToDevice, g_s));
        lg[r].resize(c.n_vocab), xq[r].resize(C);
        CU(cudaMemcpyAsync(lg[r].data(), W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaMemcpyAsync(xq[r].data(), W.xq, (size_t) C * 4, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
    }
    auto dev_same = [&](const void* a, const void* b, size_t n) {
        std::vector<uint8_t> x(n), y(n);
        CU(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
        return std::memcmp(x.data(), y.data(), n) == 0;
    };
    // the first visit and the first of its parts that differs
    std::string first = "none";
    for (int v = 0; v < nv && first == "none"; ++v) {
        const size_t pk = (size_t) v * c.K;
        if (picks[0].size() >= pk + c.K && picks[1].size() >= pk + c.K &&
            !std::equal(picks[0].begin() + pk, picks[0].begin() + pk + c.K, picks[1].begin() + pk))
            first = "visit " + std::to_string(v) + " picks";
        const char* part[4] = {"k conv history (k's product)", "v conv history (v's product)",
                               "attention output conv history", "MoE conv history"};
        const size_t off[5] = {0, (size_t) 3 * KD, (size_t) 6 * KD, (size_t) 6 * KD + 3 * C, hist_f};
        for (int i = 0; i < 4 && first == "none"; ++i) {
            if (i == 2 && !dev_same(kv[0] + (size_t) v * 2 * rowb, kv[1] + (size_t) v * 2 * rowb, 2 * rowb))
                first = "visit " + std::to_string(v) + " K / V rows (the clips)";
            else if (!dev_same(got[0] + v * hist_f + off[i], got[1] + v * hist_f + off[i], (off[i + 1] - off[i]) * 4))
                first = "visit " + std::to_string(v) + " " + part[i];
        }
    }
    const bool sent_ok = dev_same(sent[0], sent[1], (size_t) nv * 4 * rowb);
    const bool taps_ok = !g_taps || dev_same(taps[0], taps[1], (size_t) (g_final_tap + 1) * C * 4);
    size_t same = 0;
    double dmax = 0, kl = 0, m0 = -1e30, m1 = -1e30, z0 = 0, z1 = 0;
    int a0 = 0, a1 = 0;
    for (int i = 0; i < c.n_vocab; ++i) {
        same += std::memcmp(&lg[0][i], &lg[1][i], 4) == 0;
        dmax = std::max(dmax, (double) std::fabs(lg[0][i] - lg[1][i]));
        if (lg[0][i] > m0) m0 = lg[0][i], a0 = i;
        if (lg[1][i] > m1) m1 = lg[1][i], a1 = i;
    }
    for (int i = 0; i < c.n_vocab; ++i) z0 += std::exp(lg[0][i] - m0), z1 += std::exp(lg[1][i] - m1);
    for (int i = 0; i < c.n_vocab; ++i) {   // KL(old || new): the reference run_layer_attn's
        const double l1 = lg[1][i] - m1 - std::log(z1), l0 = lg[0][i] - m0 - std::log(z0);
        kl += std::exp(l1) * (l1 - l0);
    }
    const bool hid = std::memcmp(xq[0].data(), xq[1].data(), (size_t) C * 4) == 0;
    ++g_tok_cs.tokens, g_tok_cs.same += same == (size_t) c.n_vocab && hid && first == "none";
    g_tok_cs.kl_max = std::max(g_tok_cs.kl_max, kl), g_tok_cs.d_max = std::max(g_tok_cs.d_max, dmax);
    std::printf("TOKCHECK pos %d: logits the same %zu/%d, max |d| %.3g, KL %.3g, top %d / %d; final hidden %s; first "
                "difference: %s; sentinel rows %s; taps %s%s\n",
                pos0, same, c.n_vocab, dmax, kl, a0, a1, hid ? "the same" : "differs", first.c_str(),
                sent_ok ? "untouched" : "CHANGED", taps_ok ? "the same" : "differ",
                g_pool ? " (the CPU lane is on: not the deterministic mode)" : "");
    std::fflush(stdout);
}

// the token path's counters, IK2_TOK_CHECK's summary and IK2_TL=3's steps (at the end of a run, or of --serve)
void tok_summary() {
    if (g_tok_on)
        std::printf("token path: %llu tokens, %llu visits on run_token_attn (%llu on run_layer_attn), %llu passes' "
                    "messages in one launch, %llu combines with their conv, %llu visits' products with their convs, "
                    "%llu on the tensor cores, %llu with F32 sinks / taps, %llu F32 routers\n",
                    g_tok_n.tokens, g_tok_n.attn, g_tok_n.fallback, g_tok_n.msg_pass, g_tok_n.combine, g_tok_n.conv,
                    g_tok_n.mma, g_tok_n.f32, g_tok_n.router);
    if (g_tok_cs.tokens)
        std::printf("IK2_TOK_CHECK: %ld tokens, %ld the same bit for bit (logits, hidden, every visit's state); KL at "
                    "most %.3g, |d| at most %.3g\n", g_tok_cs.tokens, g_tok_cs.same, g_tok_cs.kl_max, g_tok_cs.d_max);
    g_ttl.print();
    std::fflush(stdout);
}

void forward(Model& M, const int* tok, int T, int pos0, bool all_logits, OutMode out_mode, const std::string& dump,
             std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot) {
    k::enable_grouped_tensor_products(allow_short_batch_products());
    const Config& c = M.c;
    const int C = c.C;
    if (g_fast && T == 1 && dump.empty() && !g_prof && !g_rec && !g_trace && g_pop.empty() && g_img.at(pos0) < 0) {
        fast_token(M, tok[0], pos0, out_mode, logits_out, argmax_out, slot);
        return;
    }
    if (g_tok_check > 0 && g_tok_force == 0 && tok_scope(T, dump) && slot == 0) {   // (IK2_TOK_CHECK)
        --g_tok_check;
        tok_check(M, tok, pos0, all_logits, out_mode, dump, logits_out, argmax_out, t_exp);
        return;
    }
    const bool tok_path = tok_scope(T, dump) && slot == 0;
    if (tok_path) ++g_tok_n.tokens;
    // (kCand: run_head's candidates on this path too - g_cand for one token, rcand() for a window's rows; more than
    //  16 rows: the logits)
    if (out_mode == OutMode::kCand && T > 16) out_mode = OutMode::kLogits, g_cand.n = -1;
    // (a verify window: its own timeline, started here; the next token's "between" leaves the window out)
    Timeline& TL = g_rec && T > 1 ? g_tlw : g_tl;
    g_tl_cur = T == 1 || g_rec ? &TL : nullptr;
    if (&TL == &g_tlw && g_tlw.on) g_tlw.t = now();
    if (T == 1 || g_rec) TL.lap(TL.other);
    use_dev(M.L[0].dev);
    Work* Wp = &dev_work(g_cur);
    ExpertCache* ECp = &dev_cache(g_cur);
    dev_cache(0).kv_rows(pos0 + T);   // (IK2_KV_LEND: the cache slots these K / V rows reach are taken back first)
#define W (*Wp)
#define EC (*ECp)
    const bool win_fixed = g_win_fixed && g_rec && T > 1;
    if (win_fixed) {   // (IK2_WIN_FIXED: what is in VRAM as the window starts; its visits' picks, learnt after)
        g_win_picks.clear(), g_win_k = c.K;
        if (g_x_cache_bias > 0 && g_pool) {
            g_win_has.resize((size_t) c.n_layer * c.E);
            for (int l = 0; l < c.n_layer; ++l)
                for (int e = 0; e < c.E; ++e) g_win_has[(size_t) l * c.E + e] = EC.has(l, e);
        }
    }
    // the embedding rows, normed (pinned host staging, no stream sync needed)
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int t = 0; t < T; ++t)
            k::decode_host(M.embd_type, M.embd + (size_t) tok[t] * rb, C, W.emb_h + (size_t) t * C);
        CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) T * C * 4, cudaMemcpyHostToDevice, g_s));
        k::rms(W.tmp, M.embd_norm, T, C, c.eps, W.h, g_s);
        place_pictures(W.h, T, pos0, C, g_s);
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }
    int nb = 0;
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i) { return W.blocks + (size_t) i * W.blk_ld * C; };
    auto dump_f = [&](const std::string& name, const float* d, size_t n) {
        if (dump.empty()) return;
        std::vector<float> h(n);
        CU(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
        FILE* f = std::fopen((dump + "/" + name + ".f32").c_str(), "wb");
        if (!f) die("cannot write in " + dump);
        std::fwrite(h.data(), 4, n, f);
        std::fclose(f);
    };

    int nb_pre = 0, n_bank = 0;   // (a looped core: the blocks before it, the states of the pass before's bank)
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;   // (the layer: its weights, its experts in the cache; the state is the visit's)
        if ((T == 1 || g_rec) && TL.level >= 2) {   // (IK2_TL=2: "waiting for the GPU" then is this visit's own)
            CU(cudaStreamSynchronize(g_s));
            TL.lap(TL.gpu_prev);
        }
        Layer& Ly = bind_visit(M, vis, slot);
        if (Ly.dev != g_cur) {   // the next GPU's layers: the stream and the block states go along
            const int from = g_cur;
            Work& F = dev_work(from);
            Work& Tn = dev_work(Ly.dev);
            CU(cudaStreamSynchronize(g_dev[from].s));
            CU(cudaMemcpyPeer(Tn.h, Ly.dev, F.h, from, TC * 4));
            for (int i = 0; i < nb; ++i)
                CU(cudaMemcpyPeer(Tn.blocks + (size_t) i * Tn.blk_ld * C, Ly.dev, F.blocks + (size_t) i * F.blk_ld * C,
                                  from, TC * 4));
            CU(cudaMemcpyPeer(Tn.pos, Ly.dev, F.pos, from, (size_t) T * 4));
            use_dev(Ly.dev);
            Wp = &dev_work(g_cur);
            ECp = &dev_cache(g_cur);
        }
        g_pf.start();
        // A looped core.  Its first pass: the stream it is given is kept.  A later pass starts again from that stream
        // and the blocks before the core, and reads the pass before through messages: that pass's bank is the blocks
        // it added after its first (the first is the kept stream) and its final stream.
        const float* msg = nullptr;
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i), TC * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
            }
        }
        const bool tok_attn = tok_path && g_tok_ok[l];
        if (tok_path) g_ttl.begin(vis, (Ly.sliding ? 0 : 1) + (M.V[vis].pass > 0 ? 2 : 0));
        if (M.V[vis].pass > 0 && tok_path && (g_tok_merge & 2)) {
            // (IK2_TOK_MERGE & 2: the pass's messages, every core layer's at once - the bank stays as it is until
            //  the pass ends - as the resident path's; every layer of the pass takes its slice, on either path)
            if (l == c.core0) {
                k::ResStates st{};
                for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * C;
                k::attn_res_jobs(st, n_bank, M.lp_query_all, 2, 2 * (c.core1 - c.core0), C, 1e-6f, W.lp_msg_all, g_s);
                ++g_tok_n.msg_pass;
            }
            msg = W.lp_msg_all + (size_t) (l - c.core0) * 4 * C;   // (q, k | v, MoE)
            g_ttl.mark(TokTl::kMsg);
        } else if (M.V[vis].pass > 0) {   // the layer's messages: q's, k's, v's, the MoE's
            k::ResStates st{};
            for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC;
            // (two queries a launch: the kernel takes at most three)
            k::attn_res(st, n_bank, Ly.lp_query, 2, T, C, 1e-6f, W.lp_msg, g_s);
            k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 2, T, C, 1e-6f, W.lp_msg + 2 * TC, g_s);
            msg = W.lp_msg;
            if (tok_path) g_ttl.mark(TokTl::kMsg);
        }
        // (the drafter's taps: the stream at the start of layers 5, 11, .., 41 - and of a looped model's visits 5, 23
        // and 41, its mtp_config's target_layer_ids)
        if (g_taps) {
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0)
                CU(cudaMemcpyAsync(g_taps + (size_t) tap * g_taps_ld * C, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
        }
        if (tok_attn) {
            run_token_attn(M, Ly, l, pos0, W.h, nb, W.r, W, msg);
        } else {
            run_layer_attn(M, Ly, l, T, pos0, W.h, W.pos, nb, 0, W.r, W, msg);
            if (tok_path) ++g_tok_n.fallback, g_ttl.mark(TokTl::kOut);
        }
        dump_f("blk." + std::to_string(vis) + ".attn_out", W.r, TC);
        if (l % c.block == 0) ++nb;
        // the MoE
        {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i);
            st.st[nb] = W.r;
            if (msg) {   // (its message gates the input before the norm)
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, W.xq, g_s);
                k::LoopGate gt{W.xq, msg + (size_t) 3 * TC, Ly.lp_down[3], Ly.lp_forget[3], Ly.lp_gain[3], W.xq};
                if (tok_path && (g_tok_merge & 16))   // (IK2_TOK_MERGE & 16: the gate's exact 16-bit copies)
                    gt.compact[0] = Ly.lp_bf[3][0], gt.compact[1] = Ly.lp_bf[3][1], gt.compact[2] = Ly.lp_bf[3][2];
                loop_gates_chunk(W, &gt, 1, T, C, c.rank, 1e-6f);
                k::rms_f16(W.xq, Ly.ffn_norm, T, C, c.eps, W.x16, W.xq, g_s);
            } else {
                k::RmsOuts outs{};
                outs.w[0] = Ly.ffn_norm;
                outs.y16[0] = W.x16;
                outs.y32[0] = W.xq;
                k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
            }
        }
        g_pf.lap(g_pf.attn);
        if (tok_path) g_ttl.mark(TokTl::kMoeNorm);
        if (tok_path && g_tok_f32 >= 2) {   // (IK2_TOK_F32=2: the router over the norm's F32 row, as the resident path's)
            k::mv_f16(Ly.router16, c.E, C, W.xq, W.rlog, g_s);
            ++g_tok_n.router;
        } else {
            gemm16(Ly.router16, c.E, C, W.x16, T, W.rlog, c.E);
        }
        if (tok_path) g_ttl.mark(TokTl::kRouter);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        const float* route_bias = Ly.probs_b;
        // (IK2_X_CACHE_BIAS: the experts in VRAM ranked a little higher - a decoded token's routing, and a verify
        //  window's (g_rec), whose tokens are decoded ones; a prompt's is the model's own)
        if (g_x_cache_bias > 0 && (T == 1 || g_rec) && g_pool) {
            if (g_x_bias_h.empty()) g_x_bias_h.resize(c.n_layer);
            if (g_x_bias_h[l].empty()) {
                g_x_bias_h[l].resize(c.E);
                CU(cudaMemcpy(g_x_bias_h[l].data(), Ly.probs_b, (size_t) c.E * 4, cudaMemcpyDeviceToHost));
            }
            if (!g_x_bias_d) g_x_bias_d = dalloc<float>((size_t) 64 * c.E);
            float tmp_b[1024];
            for (int e = 0; e < c.E; ++e) {
                const bool in = win_fixed ? g_win_has[(size_t) l * c.E + e] != 0 : EC.has(l, e);
                tmp_b[e] = g_x_bias_h[l][e] + (in ? g_x_cache_bias : 0.0f);
            }
            float* bd = g_x_bias_d + (size_t) (vis % 64) * c.E;
            CU(cudaMemcpyAsync(bd, tmp_b, (size_t) c.E * 4, cudaMemcpyHostToDevice, g_s));
            route_bias = bd;
        }
        // (IK2_X_WIN_STEER=beta: a verify window's rows routed in order, each leaning by beta towards the experts the
        //  rows before it picked - never towards a later row's)
        //  On by default (0.1) on the cache path only - round 3: faster on every task 1 workload with windows, the
        //  deviation on code and prose within the runs' spread; set, it applies wherever windows run (the resident
        //  path's too); IK2_X_WIN_STEER=0: the plain router as before)
        static const float win_steer_env = getenv("IK2_X_WIN_STEER") ? (float) std::atof(getenv("IK2_X_WIN_STEER")) : -1.0f;
        const float win_steer = win_steer_env >= 0 ? win_steer_env : g_fast ? 0.0f : 0.1f;
        if (win_steer > 0 && g_rec && T > 1 && c.E <= 512) {
            k::route_steer(W.rlog, route_bias, T, c.E, c.K, c.route_scale, win_steer, rtop, rw, g_s);
            if (getenv("IK2_STEER_CHECK")) steer_check(W.rlog, route_bias, T, c.E, c.K, c.route_scale, win_steer, rtop, rw);
        } else
            k::route(W.rlog, route_bias, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        if (g_rec && T > 1 && getenv("IK2_ROUTER_LOG")) {   // (a measurement: a verify window's router scores, for
                                                            //  simulating routing rules off the card - int32 layer, T, E,
                                                            //  then the bias the routing added [E] and the logits [T][E])
            static FILE* rf = std::fopen(getenv("IK2_ROUTER_LOG"), "wb");
            std::vector<float> bh(c.E), lh((size_t) T * c.E);
            CU(cudaMemcpyAsync(bh.data(), route_bias, (size_t) c.E * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaMemcpyAsync(lh.data(), W.rlog, (size_t) T * c.E * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            const int hdr[3] = {l, T, c.E};
            if (rf) std::fwrite(hdr, 4, 3, rf), std::fwrite(bh.data(), 4, c.E, rf), std::fwrite(lh.data(), 4, lh.size(), rf);
        }
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        // (Q8_0 experts too with IK2_CPU_Q8=1: the last layers of unsloth's UD-Q4_K_XL)
        const bool lane_q8 = g_cpu_q8 && Ly.ty[0] == k::kQ8_0 && Ly.ty[1] == k::kQ8_0 && Ly.ty[2] == k::kQ8_0;
        const bool cpu_lane = g_pool && g_overlap && !g_prof && T <= (g_rec ? std::min(16, kTokSlots / c.K) : 8) &&
                              (lane_q8 || (Ly.ty[0] == k::kNVFP4 && Ly.ty[1] == k::kNVFP4 && Ly.ty[2] == k::kNVFP4));
        double& t_cpu = g_t_cpu_f[lane_q8 ? 1 : 0];
        const double t_up = lane_q8 ? g_t_up * (34.0 / 32.0) / (36.0 / 64.0) : g_t_up;   // (the blocks' bytes a value)
        if (cpu_lane) CU(cudaMemcpyAsync(W.x_h, W.xq, TC * 4, cudaMemcpyDeviceToHost, g_s));
        if (tok_path) g_ttl.mark(TokTl::kRoute);
        if (T == 1 || g_rec) TL.lap(TL.launch_attn);
        const double tw0 = g_rec && T > 1 ? now() : 0;
        CU(cudaStreamSynchronize(g_s));
        if (g_rec && T > 1) g_wtl.sync += now() - tw0;
        if (T == 1 || g_rec) TL.lap(TL.sync_wait);
        const int* top = W.route_h;
        const float* w = (const float*) (W.route_h + S);
        if (g_tok_picks_on) g_tok_picks.insert(g_tok_picks.end(), top, top + S);
        pop_count(l, top, S);
        EC.schedule.active = false;   // schedule policy only applies to the one-token CPU/cache path below
        g_pf.lap(g_pf.route);
        if (!dump.empty()) {   // the experts picked, [T][K] int32 (compare with the reference's blk.L.picks)
            FILE* f = std::fopen((dump + "/blk." + std::to_string(vis) + ".picks.i32").c_str(), "wb");
            if (f) std::fwrite(top, 4, (size_t) S, f), std::fclose(f);
        }
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top, 4, S, g_trace);
        }
        if (g_tp && T == 1 && g_overlap && !g_prof) {   // tensor-parallel experts, one token
            const double te0 = now();
            const int F = c.F, Fd = F / 2, Cd = C / 2;
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            const uint8_t* canon[2][16];
            // (1) each GPU: its halves in (hits run first), its half of h for every pick into tp_h (row = the pick)
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int ord[16], nhit = 0, nmis = 0, mis[16];
                for (int i = 0; i < S; ++i) {
                    bool missed = false;
                    canon[d][i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    if (missed) mis[nmis++] = i;
                    else ord[nhit++] = i;
                }
                for (int j = 0; j < nmis; ++j) ord[nhit + j] = mis[j];
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const uint8_t* blob[16];
                int zeros[16] = {}, orow[16];
                float sgv[16], suv[16];
                for (int j = 0; j < S; ++j) {
                    const int i = ord[j], e = top[i];
                    blob[j] = canon[d][i], orow[j] = i;
                    sgv[j] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                    suv[j] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                }
                std::memcpy(pk, blob, S * sizeof(void*));
                std::memcpy(pk + 512, zeros, S * 4);
                std::memcpy(pk + 768, orow, S * 4);
                std::memcpy(pk + 1024, sgv, S * 4);
                std::memcpy(pk + 1280, suv, S * 4);
                std::memcpy(pk + 1536, canon[d], S * sizeof(void*));
                CU(cudaMemcpyAsync(pk_d, pk, 1600, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const int* por = (const int*) (pk_d + 768);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) {
                    CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                    CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                }
                size_t o, b0g;
                tp_part(Ly, d, 0, o, b0g);
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu_rows(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], b0g, Wd.xq, C, Fd,
                                                   psg + p0, psu + p0, c.gate_cap, c.up_cap, Wd.tp_h + (size_t) d * Fd,
                                                   por + p0, F, g_s);
                }
                CU(cudaEventRecord(g_tp_h[d], g_s));
                Wd.tp_pk = pk_d;
            }
            // (2) each GPU: the other's half of h in, its rows of down; GPU 1's rows to GPU 0, combined there
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                const Work& O = dev_work(1 - d);
                CU(cudaStreamWaitEvent(g_s, g_tp_h[1 - d], 0));
                CU(cudaMemcpy2DAsync(Wd.tp_h + (size_t) (1 - d) * Fd, (size_t) F * 2, O.tp_h + (size_t) (1 - d) * Fd,
                                     (size_t) F * 2, (size_t) Fd * 2, S, cudaMemcpyDefault, g_s));
                size_t o, b0g, b1u;
                tp_part(Ly, d, 0, o, b0g);
                tp_part(Ly, d, 1, o, b1u);
                k::experts_down((const uint8_t* const*) (Wd.tp_pk + 1536), S, Ly.ty[2], b0g + b1u, Wd.tp_h, Cd, F,
                                Wd.y32, g_s);
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) S * Cd * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = i;
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1, c.K, Cd, W.tmp,
                                   false, g_s);
                k::moe_combine_f32(W.y32 + (size_t) 8 * C, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), 1,
                                   c.K, Cd, W.tmp + Cd, false, g_s);
            }
            t_exp += now() - te0;
            conv_res_rec(Ly, 3, W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_ep && T == 1 && g_overlap && !g_prof) {
            const double te0 = now();
            const int F = c.F;
            int row_of[16], n_d[2] = {0, 0};
            const uint8_t* blob_d[2][16];
            float sg_d[2][16], su_d[2][16];
            int dev_of[16];
            for (int i = 0; i < S; ++i) dev_of[i] = ep_owner(l, top[i]);
            // GPU 1 first (it has the farther to go): x over, its picks (hits first, then the copied ones), y back
            CU(cudaEventRecord(g_ep_x, g_dev[0].s));
            for (int d = 1; d >= 0; --d) {
                use_dev(d);
                Work& Wd = dev_work(d);
                ExpertCache& Ed = dev_cache(d);
                const uint64_t tick = ++Ed.tick;
                int hit[16], mis[16], nhit = 0, nmis = 0;
                const uint8_t* where[16];
                for (int i = 0; i < S; ++i) {
                    if (dev_of[i] != d) continue;
                    bool missed = false;
                    where[i] = Ed.get(Ly, l, top[i], tick, g_cs, &missed, true, false);
                    (missed ? mis[nmis++] : hit[nhit++]) = i;
                }
                CU(cudaEventRecord(g_ep_cp[d], g_cs));
                int n = 0;
                for (int pass = 0; pass < 2; ++pass)
                    for (int j = 0; j < (pass ? nmis : nhit); ++j) {
                        const int i = pass ? mis[j] : hit[j], e = top[i];
                        blob_d[d][n] = where[i];
                        sg_d[d][n] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                        su_d[d][n] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                        row_of[i] = n++;
                    }
                n_d[d] = n;
                if (d == 1) CU(cudaStreamWaitEvent(g_s, g_ep_x, 0));
                if (!n) continue;
                const int ps = Wd.pack_slot;
                Wd.pack_slot = (Wd.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = Wd.pack_h[ps];
                uint8_t* pk_d = Wd.pack_d[ps];
                const int zeros[16] = {};
                std::memcpy(pk, blob_d[d], n * sizeof(void*));
                std::memcpy(pk + 512, zeros, n * 4);
                std::memcpy(pk + 1024, sg_d[d], n * 4);
                std::memcpy(pk + 1280, su_d[d], n * 4);
                CU(cudaMemcpyAsync(pk_d, pk, 1536, cudaMemcpyHostToDevice, g_s));
                const auto* pb = (const uint8_t* const*) pk_d;
                const int* ptk = (const int*) (pk_d + 512);
                const float* psg = (const float*) (pk_d + 1024);
                const float* psu = (const float*) (pk_d + 1280);
                if (d == 1) CU(cudaMemcpyPeerAsync(Wd.xq, 1, dev_work(0).xq, 0, (size_t) C * 4, g_s));
                for (int part = 0; part < 2; ++part) {
                    const int p0 = part ? nhit : 0, m = part ? nmis : nhit;
                    if (part) CU(cudaStreamWaitEvent(g_s, g_ep_cp[d], 0));
                    if (!m) continue;
                    k::experts_gate_up_swiglu(pb + p0, ptk + p0, m, Ly.ty[0], Ly.ty[1], Ly.eb[0], Wd.xq, C, F, psg + p0,
                                              psu + p0, c.gate_cap, c.up_cap, Wd.h16 + (size_t) p0 * F, g_s);
                    k::experts_down(pb + p0, m, Ly.ty[2], Ly.eb[0] + Ly.eb[1], Wd.h16 + (size_t) p0 * F, C, F,
                                    Wd.y32 + (size_t) p0 * C, g_s);
                }
                if (d == 1) {
                    CU(cudaMemcpyPeerAsync(dev_work(0).y32 + (size_t) 8 * C, 0, Wd.y32, 1, (size_t) n * C * 4, g_s));
                    CU(cudaEventRecord(g_ep_done, g_s));
                }
            }
            // on GPU 0 (current): the combine over both GPUs' rows (GPU 1's from row 8)
            if (n_d[1]) CU(cudaStreamWaitEvent(g_s, g_ep_done, 0));
            {
                const int ps = W.pack_slot;
                W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
                uint8_t* pk = W.pack_h[ps];
                uint8_t* pk_d = W.pack_d[ps];
                int id[16];
                float wt[16];
                for (int i = 0; i < S; ++i) {
                    id[i] = (dev_of[i] ? 8 : 0) + row_of[i];
                    wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][top[i]]);
                }
                std::memcpy(pk + 768, id, S * 4);
                std::memcpy(pk + 1536, wt, S * 4);
                CU(cudaMemcpyAsync(pk_d + 768, pk + 768, 1024, cudaMemcpyHostToDevice, g_s));
                k::moe_combine_f32(W.y32, (const int*) (pk_d + 768), (const float*) (pk_d + 1536), T, c.K, C, W.tmp,
                                   false, g_s);
            }
            t_exp += now() - te0;
            conv_res_rec(Ly, 3, W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        if (g_fast && T > 1 && S <= W.rg_slots && !Ly.tab_h.empty()) {
            // Every expert in VRAM and a prompt of a few tokens (a chat turn): the experts straight over their
            // blocks, an expert's blocks read once for up to kGroupMax of the tokens that picked it.  (The GEMM path
            // below decodes a whole expert to FP16 for the two or three tokens it has: a 47-token prompt took 0.34 s.)
            const double te0 = now();
            const int GM = W.rg_groups;
            const size_t o_n = (size_t) GM * 8, o_tok = o_n + (size_t) GM * 4, o_row = o_tok + (size_t) GM * k::kGroupMax * 4,
                         o_sg = o_row + (size_t) GM * k::kGroupMax * 4, o_su = o_sg + (size_t) W.rg_slots * 4,
                         o_wt = o_su + (size_t) W.rg_slots * 4, o_id = o_wt + (size_t) W.rg_slots * 4;
            auto** gb = (const uint8_t**) W.rg_h;
            int *gn = (int*) (W.rg_h + o_n), *gtok = (int*) (W.rg_h + o_tok), *grow = (int*) (W.rg_h + o_row);
            float *sg = (float*) (W.rg_h + o_sg), *su = (float*) (W.rg_h + o_su), *wt = (float*) (W.rg_h + o_wt);
            int* id = (int*) (W.rg_h + o_id);
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            int G = 0;
            for (int i = 0; i < S; ++i) {   // slot i (token i / K, one of its picks): row i of h16 and y32
                const int e = top[i];
                int g = W.gi_stamp[e] == stp ? W.gi_idx[e] : -1;
                if (g < 0 || gn[g] == k::kGroupMax) {   // the expert's first group, or its next
                    g = G++;
                    W.gi_stamp[e] = stp, W.gi_idx[e] = g;
                    gb[g] = Ly.tab_h[e], gn[g] = 0;
                }
                gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                grow[(size_t) g * k::kGroupMax + gn[g]] = i;
                ++gn[g];
                sg[i] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[i] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                id[i] = i;
            }
            // (the stream was synchronised after the routing: the copy of the last layer's tables is done)
            CU(cudaMemcpyAsync(W.rg_d, W.rg_h, W.rg_bytes, cudaMemcpyHostToDevice, g_s));
            k::experts_gate_up_swiglu_g((const uint8_t* const*)W.rg_d, (const int*)(W.rg_d + o_n),
                                        (const int*)(W.rg_d + o_tok), (const int*)(W.rg_d + o_row), G, Ly.ty[0],
                                        Ly.ty[1], Ly.eb[0], W.xq, C, c.F, (const float*)(W.rg_d + o_sg),
                                        (const float*)(W.rg_d + o_su), c.gate_cap, c.up_cap, W.h16, g_s, W.x16);
            k::experts_down_g((const uint8_t* const*) W.rg_d, (const int*) (W.rg_d + o_n), (const int*) (W.rg_d + o_row),
                              G, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16, C, c.F, W.y32, g_s);
            k::moe_combine_f32(W.y32, (const int*) (W.rg_d + o_id), (const float*) (W.rg_d + o_wt), T, c.K, C, W.tmp,
                               false, g_s);
            g_pf.lap(g_pf.experts);
            t_exp += now() - te0;
            conv_res_rec(Ly, 3, W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h);
            g_pf.lap(g_pf.rest);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        // (a verify window: up to kTokSlots picks - 16 tokens; any other call keeps the 64 of before)
        if (g_mv && S <= (g_rec ? kTokSlots : 64)) {
            const double te0 = now();
            // the token path: each slot (token t's pick i) its expert's blob straight from the cache
            // The slots already in VRAM first, then the ones copied in now: the first group's experts run while the
            // second's blocks are on their way (the copies on a stream of their own).
            const uint8_t* blob[kTokSlots];
            int tk[kTokSlots], id[kTokSlots];
            float sg[kTokSlots], su[kTokSlots], wt[kTokSlots];
            const uint64_t tick = ++EC.tick;
            const cudaStream_t cst = g_overlap && !g_prof ? g_cs : g_s;
            if (T == 1 && cpu_lane) {
                EC.observe_decode(vis, l, top, S, tick, !g_win_defer);
                if (g_win_defer && !g_redo_picks.empty())   // (IK2_SUFFIX_REDO's replay: learnt after the verdict)
                    g_redo_picks.back().push_back({vis, l, std::vector<int>(top, top + S)});
            }
            // (a verify window's tokens are decoded ones: the policy sees each as the single-token path shows it)
            if (T > 1 && g_rec && cpu_lane && g_win_observe) {
                for (int t = 0; t < T; ++t) EC.observe_decode(vis, l, top + t * c.K, c.K, tick, !win_fixed);
                if (win_fixed) g_win_picks.push_back({vis, l, std::vector<int>(top, top + S)});
            }
            const uint8_t* where[kTokSlots];
            char late[kTokSlots] = {};
            int slot_of[kTokSlots];
            if (++W.stamp == 0) {
                std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                W.stamp = 1;
            }
            const uint32_t stp = W.stamp;
            lazy_poll();
            double acc_up = 0, acc_cpu = 0;
            int urgent[kTokSlots], lazy[kTokSlots], fit_cand[kTokSlots];
            int n_urgent = 0, n_lazy = 0, n_fit_cand = 0;
            const bool skip_on = g_x_miss_skip > 0 && T == 1 && cpu_lane;
            float w_sum = 0, w_skipped = 0;
            int n_skip = 0;
            if (skip_on)
                for (int i = 0; i < S; ++i) w_sum += w[i];
            for (int i = 0; i < S; ++i) {
                const int e = top[i];
                if (W.seen_stamp[e] == stp) {   // a second token of this call on an expert missing in it
                    late[i] = W.seen_late[e];
                    where[i] = EC.has(l, e) ? EC.get(Ly, l, e, tick, cst, nullptr, false, false) : nullptr;
                    slot_of[i] = where[i] ? EC.last_handle : -1;
                    continue;
                }
                if (EC.has(l, e)) {
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    if (EC.slot_sseq(EC.last_handle) > g_seq_done) {   // still arriving from a lazy copy
                        // (IK2_LAZY_CPU=1: the CPU computes it from host memory instead of the GPU waiting)
                        if (cpu_lane && g_lazy_cpu) late[i] = 2, acc_cpu += t_cpu;
                        else late[i] = 1;
                    }
                    continue;
                }
                if (skip_on && w[i] < g_x_miss_skip * w_sum) {   // (IK2_X_MISS_SKIP: a light pick that is not in VRAM)
                    late[i] = 3, where[i] = nullptr, slot_of[i] = -1;
                    w_skipped += w[i], ++n_skip;
                    continue;
                }
                // a miss: the CPU's or the link's, whichever is free first
                if (cpu_lane && acc_cpu + t_cpu <= acc_up + t_up) {
                    late[i] = 2, acc_cpu += t_cpu;
                    // (IK2_LAZY_MAX / IK2_LAZY_PER: at most that many lazy batches in flight and copies a call, so
                    //  a narrow link is not queued up with them; past either the expert is only computed)
                    const bool admission_ok = EC.worth_admitting(l, e, tick);
                    if (!admission_ok) ++EC.admission_skips;
                    const bool lazy_ok = admission_ok && g_lazy_fit <= 0 && !g_lazy_pick && g_cpu_lazy &&
                                         (g_lazy_max <= 0 || (int) (g_seq_next - 1 - g_seq_done) < g_lazy_max) &&
                                         (g_lazy_per <= 0 || n_lazy < g_lazy_per);
                    if (admission_ok && (g_lazy_fit > 0 || g_lazy_pick)) {   // (decided below, once the visit's CPU experts are counted)
                        where[i] = nullptr, slot_of[i] = -1;
                        fit_cand[n_fit_cand++] = i;
                    } else if (lazy_ok) {   // a slot for its blocks, copied in afterwards
                        where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                        slot_of[i] = EC.last_handle;
                        lazy[n_lazy++] = i;
                    } else {            // no slot taken: nothing in VRAM is evicted for it
                        ++EC.misses;
                        where[i] = nullptr, slot_of[i] = -1;
                    }
                } else {
                    late[i] = 1, acc_up += t_up;
                    where[i] = EC.get(Ly, l, e, tick, cst, nullptr, false, false);
                    slot_of[i] = EC.last_handle;
                    urgent[n_urgent++] = i;
                }
                W.seen_stamp[e] = stp;
                W.seen_late[e] = late[i];
            }
            if (g_x_cpu_take && T == 1 && cpu_lane) {   // (IK2_X_CPU_TAKE: no CPU work here - the lightest hit goes there)
                int any = 0, j = -1;
                for (int i = 0; i < S; ++i) any += late[i] != 0;
                for (int i = 0; i < S && !any; ++i)
                    if (late[i] == 0 && (j < 0 || w[i] < w[j])) j = i;
                if (!any && j >= 0) late[j] = 2, ++g_x_taken;
            }
            int nh = 0, nw = 0;
            for (int i = 0; i < S; ++i) nh += late[i] == 0, nw += late[i] == 1;
            if (n_fit_cand > 0 && g_lazy_pick && g_lazy_fit <= 0) {   // (IK2_LAZY_PICK: the most wanted first)
                std::vector<std::pair<double, int>> sc;
                for (int j = 0; j < n_fit_cand; ++j) {
                    const int e = top[fit_cand[j]];
                    int n_tok = 0;
                    for (int i = 0; i < S; ++i) n_tok += top[i] == e;
                    // (the schedule's pick probability only breaks ties among equal counts; without IK2_CACHE_POLICY=schedule its
                    //  table is empty: 0, the counts and the pick order alone)
                    sc.push_back({n_tok + std::min(0.999, (double) EC.schedule.probability_or_0(l * c.E + e)), fit_cand[j]});
                }
                std::stable_sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int j = 0; j < n_fit_cand; ++j) fit_cand[j] = sc[j].second;
            }
            if (n_fit_cand > 0) {
                int budget = !g_cpu_lazy ? 0 : g_lazy_fit > 0 ? (int) ((S - nh - nw) * t_cpu / g_lazy_fit) : n_fit_cand;
                if (g_lazy_per > 0) budget = std::min(budget, g_lazy_per);
                if (g_lazy_max > 0) budget = std::min(budget, g_lazy_max - (int) (g_seq_next - 1 - g_seq_done));
                for (int j = 0; j < n_fit_cand; ++j) {
                    const int i = fit_cand[j];
                    if (j < budget && EC.worth_admitting(l, top[i], tick)) {
                        where[i] = EC.get(Ly, l, top[i], tick, cst, nullptr, false, false);
                        slot_of[i] = EC.last_handle;
                        lazy[n_lazy++] = i;
                    } else {
                        ++EC.misses;
                    }
                }
            }
            g_n_lazy_copies += n_lazy;
            uint64_t lazy_seq = 0;
            for (int ui = 0; ui < n_urgent; ++ui) {
                const int i = urgent[ui];
                EC.copy_in(Ly, top[i], (uint8_t*) where[i], cst);
            }
            if (nw && cst != g_s) CU(cudaEventRecord(g_ev, g_cs));
            if (n_lazy > 0) {
                const uint64_t seq = g_seq_next++;
                if (seq > g_seq_done + kRing - 1) {   // the ring's entry is still an unfinished batch's
                    CU(cudaStreamSynchronize(g_cs));
                    if (g_ls) CU(cudaStreamSynchronize(g_ls));
                    g_seq_done = seq - 1;
                }
                const cudaStream_t lst = g_ls ? g_ls : g_cs;   // (IK2_LAZY_STREAM=1: a stream of their own)
                lazy_seq = seq;
                for (int li = 0; li < n_lazy; ++li) {
                    const int i = lazy[li];
                    if (!g_lazy_after) EC.copy_in(Ly, top[i], (uint8_t*) where[i], lst);
                    EC.slot_sseq(slot_of[i]) = seq;
                }
                if (!g_lazy_after) CU(cudaEventRecord(g_ring[seq % kRing], lst));
            }
            const int ps = W.pack_slot;
            W.pack_slot = (W.pack_slot + 1) % Work::kPackRing;
            uint8_t* pk = W.pack_h[ps];
            uint8_t* pk_d = W.pack_d[ps];
            float* yh = W.y_h[ps];
            int ph = 0, pm = nh, pc = nh + nw;
            ik2::cpu::ExpertJob jobs[kTokSlots];
            const int n_jobs = S - nh - nw - n_skip;
            // (IK2_CPU_GROUP, T > 1: the tokens of this call that picked the same CPU expert share one job - its
            //  blocks are read from host memory once; each pick's row is the single-input kernels' bit for bit)
            const bool cpu_group = g_cpu_group && T > 1 && n_jobs > 1;
            int job_e[kTokSlots], n_post = 0;
            g_n_miss_skip += n_skip;
            const float w_keep = n_skip ? w_sum / std::max(1e-20f, w_sum - w_skipped) : 1.0f;
            if (T == 1 || g_rec) TL.lap(TL.decide);
            const double tc0 = now();
            for (int i = 0; i < S; ++i) {
                if (late[i] == 3) {   // (left out: a row that exists, weight 0)
                    id[i] = 0, wt[i] = 0.0f;
                    continue;
                }
                const int e = top[i], p = late[i] == 2 ? pc++ : late[i] ? pm++ : ph++;
                blob[p] = where[i];
                tk[p] = i / c.K;
                id[i] = p;
                sg[p] = Ly.scale[0].empty() ? 1.0f : Ly.scale[0][e];
                su[p] = Ly.scale[1].empty() ? 1.0f : Ly.scale[1][e];
                wt[i] = w[i] * w_keep * (Ly.scale[2].empty() ? 1.0f : Ly.scale[2][e]);
                if (late[i] == 2) {
                    const float* jx = W.x_h + (size_t) (i / c.K) * C;
                    float* jy = yh + (size_t) (p - nh - nw) * C;   // (the pick's own row, grouped or not)
                    if (cpu_group) {   // a later token of this call on an expert that has a job: one more input of it
                        int g = -1;
                        for (int q = 0; q < n_post && g < 0; ++q)
                            if (job_e[q] == e && jobs[q].n_in < ik2::cpu::ExpertJob::kMaxIn) g = q;
                        if (g < 0) {
                            g = n_post++;
                            job_e[g] = e;
                            auto& J = jobs[g];
                            J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
                            J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
                            J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
                            J.sg = sg[p], J.su = su[p];
                            J.q8 = lane_q8;
                            J.n_in = 0;
                        }
                        auto& J = jobs[g];
                        J.xs[J.n_in] = jx, J.ys[J.n_in] = jy;
                        if (J.n_in++ == 0) J.x = jx, J.y = jy;
                        continue;
                    }
                    auto& J = jobs[p - nh - nw];
                    J.gate = Ly.host[0] + (size_t) e * Ly.stride[0];
                    J.up = Ly.host[1] + (size_t) e * Ly.stride[1];
                    J.down = Ly.host[2] + (size_t) e * Ly.stride[2];
                    J.x = jx;
                    J.sg = sg[p], J.su = su[p];
                    J.q8 = lane_q8;
                    J.y = jy;
                    ik2::cpu::post_expert(*g_pool, &J, C, c.F, c.gate_cap, c.up_cap);
                }
            }
            if (cpu_group) {   // (posted once each is whole: the workers start on a job as it is posted)
                for (int q = 0; q < n_post; ++q) ik2::cpu::post_expert(*g_pool, &jobs[q], C, c.F, c.gate_cap, c.up_cap);
                g_n_cpu_grouped += n_jobs - n_post;
            }
            g_n_cpu += n_jobs, g_n_wait += nw;
            // the groups: a part's (0: in VRAM, 1: waited for) slots by expert, each expert's blocks read once
            int ng[2] = {0, 0};
            const uint8_t* gb[kTokSlots];
            int gn[kTokSlots];
            int gtok[kTokSlots * k::kGroupMax];
            int grow[kTokSlots * k::kGroupMax];
            int G = 0;
            for (int part = 0; part < 2; ++part) {
                if (++W.stamp == 0) {
                    std::fill(W.seen_stamp.begin(), W.seen_stamp.end(), 0);
                    std::fill(W.gi_stamp.begin(), W.gi_stamp.end(), 0);
                    W.stamp = 1;
                }
                const uint32_t gstp = W.stamp;
                for (int i = 0; i < S; ++i) {
                    if (late[i] != part) continue;
                    const int e = top[i];
                    int g;
                    if (W.gi_stamp[e] != gstp || gn[W.gi_idx[e]] == k::kGroupMax) {   // (its first group, or its next)
                        W.gi_stamp[e] = gstp;
                        g = G++;
                        W.gi_idx[e] = g;
                        gb[g] = where[i];
                        gn[g] = 0;
                        ++ng[part];
                    } else {
                        g = W.gi_idx[e];
                    }
                    gtok[(size_t) g * k::kGroupMax + gn[g]] = i / c.K;
                    grow[(size_t) g * k::kGroupMax + gn[g]] = id[i];
                    ++gn[g];
                }
            }
            // (IK2_CPU_SUM: the CPU lane's rows are one row, their weights the host's - see g_cpu_sum)
            const bool cpu_sum = g_cpu_sum && T == 1 && n_jobs > 1;
            // (IK2_CPU_SUM=2, a window: a row a token, its picks' job rows and weights in order)
            const bool cpu_sum_w = g_cpu_sum >= 2 && T > 1 && n_jobs > 1;
            int sum_rows = 0, sum_jr[kTokSlots], sum_tok[kTokSlots], n_sum = 0;
            float wt_cpu[kTokSlots];
            if (cpu_sum_w) {
                int tok_row[kTokSlots / 2];
                std::fill(tok_row, tok_row + T, -1);
                for (int i = 0; i < S; ++i) {
                    if (late[i] != 2) continue;
                    const int t = i / c.K;
                    const bool first = tok_row[t] < 0;
                    if (first) tok_row[t] = sum_rows++;
                    sum_jr[n_sum] = id[i] - nh - nw, sum_tok[n_sum] = tok_row[t], wt_cpu[n_sum++] = wt[i];
                    id[i] = nh + nw + tok_row[t];
                    wt[i] = first ? 1.0f : 0.0f;
                }
            }
            if (cpu_sum) {
                bool first = true;
                for (int i = 0; i < S; ++i) {
                    if (late[i] != 2) continue;
                    wt_cpu[id[i] - nh - nw] = wt[i];
                    id[i] = nh + nw;
                    wt[i] = first ? 1.0f : 0.0f;
                    first = false;
                }
            }
            g_pf.lap(g_pf.upload);
            // one copy of the tables from pinned memory: [pn] pointers, then tok, inv, sg, su, wt [pn] each, and the
            // groups: [pn] pointers, n [pn], tok [pn][8], row [pn][8].  pn: 64 (6656 bytes, as before) unless the
            // call has more picks (a verify window of 9 .. 16 tokens: kTokSlots, 13312 bytes).
            const size_t pn = S <= 64 ? 64 : kTokSlots;
            const size_t o_tk = pn * 8, o_id = o_tk + pn * 4, o_sg = o_id + pn * 4, o_su = o_sg + pn * 4,
                         o_wt = o_su + pn * 4, o_gb = o_wt + pn * 4, o_gn = o_gb + pn * 8, o_gt = o_gn + pn * 4,
                         o_gr = o_gt + pn * k::kGroupMax * 4, o_end = o_gr + pn * k::kGroupMax * 4;
            std::memcpy(pk, blob, S * sizeof(void*));
            std::memcpy(pk + o_tk, tk, S * 4);
            std::memcpy(pk + o_id, id, S * 4);
            std::memcpy(pk + o_sg, sg, S * 4);
            std::memcpy(pk + o_su, su, S * 4);
            std::memcpy(pk + o_wt, wt, S * 4);
            std::memcpy(pk + o_gb, gb, G * sizeof(void*));
            std::memcpy(pk + o_gn, gn, G * 4);
            std::memcpy(pk + o_gt, gtok, (size_t) G * k::kGroupMax * 4);
            std::memcpy(pk + o_gr, grow, (size_t) G * k::kGroupMax * 4);
            CU(cudaMemcpyAsync(pk_d, pk, o_end, cudaMemcpyHostToDevice, g_s));
            const auto* pgb = (const uint8_t* const*) (pk_d + o_gb);
            const int* pgn = (const int*) (pk_d + o_gn);
            const int* pgt = (const int*) (pk_d + o_gt);
            const int* pgr = (const int*) (pk_d + o_gr);
            const auto* pb = (const uint8_t* const*) pk_d;
            const int* ptk = (const int*) (pk_d + o_tk);
            const int* pid = (const int*) (pk_d + o_id);
            const float* psg = (const float*) (pk_d + o_sg);
            const float* psu = (const float*) (pk_d + o_su);
            const float* pwt = (const float*) (pk_d + o_wt);
            const int F = c.F;
            // (one token: its NVFP4 experts on the tensor cores, as the resident path runs them; IK2_EXPERT_MMA=0: no)
            static const int exp_mma_c = getenv("IK2_EXPERT_MMA") ? atoi(getenv("IK2_EXPERT_MMA")) : 1;
            const bool tc = exp_mma_c && T == 1 && nh + nw > 0 && k::experts_mma_fits(Ly.ty[0], Ly.ty[1], Ly.ty[2], C, F);
            if (tc) k::to_f16_limbs(W.xq, C, (uint16_t*) W.gu32, g_s);
            for (int part = 0; part < 2; ++part) {
                const int p0 = part ? nh : 0, n = part ? nw : nh;
                if (part && cst != g_s) CU(cudaStreamWaitEvent(g_s, g_ev, 0));
                if (!n) continue;
                if (tc) {
                    k::experts_gate_up_swiglu_mma(pb + p0, n, Ly.eb[0], (const uint16_t*) W.gu32, C, F, psg + p0,
                                                  psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                    k::experts_down_mma(pb + p0, n, Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                        W.y32 + (size_t) p0 * C, g_s);
                    continue;
                }
                if (g_group && g_group_exp && T > 1) {
                    const int g0 = part ? ng[0] : 0, gc = ng[part];
                    // (W.x16: the router's FP16 rows - with IK2_GROUP_MMA the groups run on the tensor cores, as
                    //  the resident path's verify windows do)
                    k::experts_gate_up_swiglu_g(pgb + g0, pgn + g0, pgt + (size_t) g0 * k::kGroupMax,
                                                pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[0], Ly.ty[1], Ly.eb[0],
                                                W.xq, C, F, psg, psu, c.gate_cap, c.up_cap, W.h16, g_s, W.x16);
                    k::experts_down_g(pgb + g0, pgn + g0, pgr + (size_t) g0 * k::kGroupMax, gc, Ly.ty[2],
                                      Ly.eb[0] + Ly.eb[1], W.h16, C, F, W.y32, g_s);
                    continue;
                }
                k::experts_gate_up_swiglu(pb + p0, ptk + p0, n, Ly.ty[0], Ly.ty[1], Ly.eb[0], W.xq, C, F, psg + p0,
                                          psu + p0, c.gate_cap, c.up_cap, W.h16 + (size_t) p0 * F, g_s);
                k::experts_down(pb + p0, n, Ly.ty[2], Ly.eb[0] + Ly.eb[1], W.h16 + (size_t) p0 * F, C, F,
                                W.y32 + (size_t) p0 * C, g_s);
            }
            if (T == 1 || g_rec) TL.lap(TL.launch_hits);
            if ((T == 1 || g_rec) && TL.level >= 2) {   // (IK2_TL=2: how long the GPU's own experts of this visit take)
                CU(cudaStreamSynchronize(g_s));
                TL.lap(TL.gpu_hits);
            }
            if (g_rec && T > 1)
                g_wtl.hit += nh, g_wtl.waited += nw, g_wtl.cpu += n_jobs, g_wtl.lazy += n_lazy,
                    g_wtl.cpu_jobs += cpu_group ? n_post : n_jobs;
            if (n_jobs > 0) {
                const double tw1 = g_rec && T > 1 ? now() : 0;
                g_pool->wait();
                if (g_rec && T > 1) g_wtl.pool += now() - tw1;
                if (T == 1 || g_rec) TL.lap(TL.pool_wait);
                g_cpu_busy += now() - tc0, ++g_cpu_batches;
                // (a grouped batch's time a pick is not a single token's: the lane's estimate keeps the latter)
                if (!cpu_group || n_post == n_jobs) t_cpu = 0.9 * t_cpu + 0.1 * (now() - tc0) / n_jobs;
                if (cpu_sum) {
                    for (int c2 = 0; c2 < C; ++c2) yh[c2] *= wt_cpu[0];
                    for (int j = 1; j < n_jobs; ++j) {
                        const float* yj = yh + (size_t) j * C;
                        const float wj = wt_cpu[j];
                        for (int c2 = 0; c2 < C; ++c2) yh[c2] += wj * yj[c2];
                    }
                }
                // (a window's: token r's sum into row r, which is its first pick's row or one an earlier token's
                //  sum has read already - the picks come in token order, a token's after the ones before it)
                for (int q = 0; cpu_sum_w && q < n_sum; ++q) {
                    float* yr = yh + (size_t) sum_tok[q] * C;
                    const float* yj = yh + (size_t) sum_jr[q] * C;
                    const float wj = wt_cpu[q];
                    if (q == 0 || sum_tok[q] != sum_tok[q - 1])
                        for (int c2 = 0; c2 < C; ++c2) yr[c2] = yj[c2] * wj;
                    else
                        for (int c2 = 0; c2 < C; ++c2) yr[c2] += wj * yj[c2];
                }
                const int up_rows = cpu_sum ? 1 : cpu_sum_w ? sum_rows : n_jobs;
                CU(cudaMemcpyAsync(W.y32 + (size_t) (nh + nw) * C, yh, (size_t) up_rows * C * 4,
                                   cudaMemcpyHostToDevice, g_s));
            }
            if (g_lazy_after && n_lazy > 0) {   // (the CPU lane is done with the host memory: the copy has it alone)
                const cudaStream_t lst = g_ls ? g_ls : g_cs;
                for (int li = 0; li < n_lazy; ++li)
                    EC.copy_in(Ly, top[lazy[li]], (uint8_t*) where[lazy[li]], lst);
                CU(cudaEventRecord(g_ring[lazy_seq % kRing], lst));
            }
            if (tok_path) g_ttl.mark(TokTl::kExperts);
            if (tok_path && (g_tok_merge & 4)) {   // (IK2_TOK_MERGE & 4: the combine and its conv one launch)
                k::moe_combine_conv(W.y32, pid, pwt, c.K, C, Ly.h_mlp, Ly.sc_mlp, W.r, W.h, g_s);
                ++g_tok_n.combine;
                g_pf.lap(g_pf.experts);
                t_exp += now() - te0;
            } else {
                k::moe_combine_f32(W.y32, pid, pwt, T, c.K, C, W.tmp, false, g_s);
                g_pf.lap(g_pf.experts);
                t_exp += now() - te0;
                conv_res_rec(Ly, 3, W.tmp, Ly.h_mlp, Ly.sc_mlp, nullptr, 0, T, C, W.r, W.h);
            }
            if (tok_path) g_ttl.mark(TokTl::kCombine);
            g_pf.lap(g_pf.rest);
            if (T == 1 || g_rec) TL.lap(TL.tail);
            dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
            continue;
        }
        run_prefill_moe(M, Ly, l, T, W.x16, top, w, W.r, W.h, W, EC, t_exp);
        g_pf.lap(g_pf.rest);
        dump_f("blk." + std::to_string(vis) + ".out", W.h, TC);
    }
    run_head(M, T, all_logits, out_mode, nb, W.h, W, logits_out, argmax_out);
    if (tok_path) g_ttl.end_token();
    if (T == 1 || g_rec) TL.lap(TL.head), ++TL.tokens, TL.inputs += T;
    if (&TL == &g_tlw && g_tl.on) g_tl.t = now();
#undef W
#undef EC
}

// Layer-major super-chunk prefill (single GPU, no dump; the drafter's taps carved with the rest):
// A long prompt in fewer passes: the prefill scratch for a pass of T tokens (~256 KB a token) is lent by the expert
// cache (ExpertCache::lend), which a long prefill streams through anyway, and given back afterwards - so the passes
// can be as long as the cache allows without the decode's cache being smaller (IK2_BORROW=0: off).
struct BigScratch {
    int pool = -1, T_sup = 0;
    size_t blk_ld = 0;
    float *h = nullptr, *r = nullptr, *tmp = nullptr, *blocks = nullptr, *gu32 = nullptr, *qkv = nullptr,
          *y32 = nullptr, *sg = nullptr, *su = nullptr, *wt = nullptr, *wtr = nullptr, *rlog = nullptr;
    uint16_t *xq16_sup = nullptr, *ex16 = nullptr, *h16 = nullptr;
    int *pos = nullptr, *route_d = nullptr, *gidx = nullptr, *inv = nullptr;
    float* lg = nullptr;
    uint16_t* lg16 = nullptr;
    size_t lg_cap = 0;
    float *lp_pre = nullptr, *lp_bank = nullptr;   // (a looped core's, Work's)
    float* taps = nullptr;                         // (the drafter's: g_taps, g_taps_ld)
    int taps_ld = 0;
};
// the scratch of a T-token pass, carved from base (or only its size, base null); keep: with IK2_W16_KEEP's room for
// a visit's decoded matrices (never part of the pass's sizing: it does not change the pass length)
size_t big_carve(const Config& c, int T, size_t gu32_have, size_t lg_want, size_t lg_have, Work* W, uint8_t* base,
                 bool keep = false) {
    const size_t C = c.C, F = c.F, S = (size_t) T * c.K, nblk = c.n_layer / c.block + 1;
    const size_t Tr = std::max<size_t>(64, T);
    size_t off = 0;
    auto take = [&](size_t bytes) {
        uint8_t* p = base ? base + off : nullptr;
        off += (bytes + 255) / 256 * 256;
        return p;
    };
    float* h = (float*) take(T * C * 4);
    float* r = (float*) take(T * C * 4);
    float* tmp = (float*) take(T * C * 4);
    float* blocks = (float*) take(nblk * T * C * 4);
    uint16_t* xq = (uint16_t*) take(T * C * 2);
    int* pos = (int*) take((size_t) T * 4);
    float* rlog = (float*) take((size_t) T * c.E * 4);
    int* route = (int*) take(S * 8);
    uint16_t* ex16 = (uint16_t*) take(T * C * 2);
    uint16_t* h16 = (uint16_t*) take(Tr * F * 2);
    const bool new_gu = (size_t) T * 2 * F * 4 > gu32_have;
    float* gu32 = new_gu ? (float*) take((size_t) T * 2 * F * 4) : nullptr;
    float* y32 = (float*) take(Tr * C * 4);
    float* sg = (float*) take(S * 4);
    float* su = (float*) take(S * 4);
    float* wt = (float*) take(S * 4);
    float* wtr = (float*) take(S * 4);
    int* gidx = (int*) take(S * 4);
    int* inv = (int*) take(S * 4);
    // the attention's logits and probabilities, room for kAttnRows queries at the prompt's end (lg_want of each)
    const bool new_lg = lg_want > lg_have;
    float* lg = new_lg ? (float*) take(lg_want * 4) : nullptr;
    uint16_t* lg16 = new_lg ? (uint16_t*) take(lg_want * 2) : nullptr;
    // a looped core: the stream its first pass is given, and the bank a later pass reads (the pass before's blocks
    // after its first, and its final stream)
    const size_t n_bank = c.n_pass > 1 ? (size_t) (c.core1 - c.core0) / c.block : 0;
    float* lp_pre = n_bank ? (float*) take(T * C * 4) : nullptr;
    float* lp_bank = n_bank ? (float*) take(n_bank * T * C * 4) : nullptr;
    // a visit's dense matrices decoded once (IK2_W16_KEEP)
    uint16_t* w16k = keep && g_w16k_on && g_w16k_vals ? (uint16_t*) take(g_w16k_vals * 2) : nullptr;
    // the drafter's taps of the pass's rows (IK2_TAPS16: in FP16)
    float* taps = g_taps ? (float*) take((size_t) (g_final_tap + 1) * T * C * (g_taps16_on ? 2 : 4)) : nullptr;
    if (W && base) {
        W->h = h, W->r = r, W->tmp = tmp, W->blocks = blocks, W->xq16_sup = xq, W->pos = pos, W->rlog = rlog;
        W->route_d = route, W->ex16 = ex16, W->h16 = h16, W->y32 = y32;
        W->sg = sg, W->su = su, W->wt = wt, W->wtr = wtr, W->gidx = gidx, W->inv = inv;
        if (new_gu) W->gu32 = gu32, W->qkv = gu32, W->lg16 = (uint16_t*) gu32, W->gu32_cap = (size_t) T * 2 * F * 4;
        if (new_lg) W->lg = lg, W->lg16 = lg16, W->lg_cap = lg_want;
        if (n_bank) W->lp_pre = lp_pre, W->lp_bank = lp_bank;
        if (w16k) g_w16k = w16k, g_w16k_used = 0, g_w16k_tab.clear();
        if (taps) g_taps_ld = T, (g_taps16_on ? (void) (g_taps16 = (uint16_t*) taps) : (void) (g_taps = taps));
        W->blk_ld = (size_t) T;
        W->T_sup = T;
    }
    return off;
}
// Tokens a pass for a prompt of n new tokens: W.T_sup, or more with a lent scratch (then big_end gives it back).
int big_begin(const Model& M, Work& W, ExpertCache& EC, int n, int ctx_end, BigScratch& bs) {
    bs.pool = -1;
    g_lent_owners.clear();   // (IK2_REFILL=2: this prompt's lending only - a cancelled one's refill never ran)
    if (g_refill == 1 && !g_refill_carry) g_refill_rank = g_refill_rank0;   // (IK2_REFILL=1: this prompt's ranking)
    for (auto& pend : g_refill_pend) pend.clear();   // (IK2_REFILL_ORDER: a cancelled pass's visits are not this one's)
    if (W.T_sup <= 0 || dual() || (getenv("IK2_BORROW") && !std::atoi(getenv("IK2_BORROW")))) return W.T_sup;
    const Config& c = M.c;
    // the attention's scratch for 256 queries against the whole context: few, large GEMMs (the default ~400 MB left
    // room for only ~20 queries a step at 100k tokens) - also lent for a short prompt at the end of a long context
    // (the split and flash kernels - FP8 or FP16 KV - take W.lg's partials, which do not grow with the context)
    size_t lg_want = g_attn_flash_only ? 0 : (size_t) c.H * 256 * (size_t) ctx_end;
    bool long_ctx = lg_want > W.lg_cap;
    if (n <= W.T_sup && !long_ctx) return W.T_sup;
    // The pool that can lend the most.  prefetch_layer still needs two layers' slots live in it through the prompt:
    // its own ones that are left and, with IK2_KV_LEND, the K / V arrays' ends the prompt's last rows leave free
    // (only its own slots are lent: the arrays' ends come and go with the context).
    int p = -1, k_max = 0;
    for (size_t i = 0; i < EC.pools.size(); ++i) {
        const auto& Q = EC.pools[i];
        const int ext = EC.kv.pool == (int) i ? std::min(EC.kv.on, EC.kv_levels_for(ctx_end, 0)) * EC.kv.n_arr : 0;
        const int k = std::min(Q.n_active, Q.n_active + ext - ((g_sup_room ? 1 : 2) * c.E + 80));
        if (k > 0 && (p < 0 || (size_t) k * Q.slot_bytes > (size_t) k_max * EC.pools[p].slot_bytes)) p = (int) i, k_max = k;
    }
    if (p < 0) return W.T_sup;
    const auto& P = EC.pools[p];
    // How much to lend: every expert of the pool's layers not in the cache streams in again each pass, and the
    // slots lent come back empty (refilled at the end).  With few experts cached (a small card) lending all that can
    // be lent - the fewest passes - is also the fewest copies; with most of them cached (a large card) a long pass
    // would evict experts that each later pass then copies.  So the lending (all, 3/4, 1/2, 1/4 of it, or none) with the fewest
    // copies: passes x (the pool's experts not cached once the slots are lent) + the slots refilled.  The ties to the
    // most.  (The attention's scratch, taken out of it when lg_want is not 0, keeps the old rule: all.)
    // IK2_SUP_LEND=max: always all, as before.
    int k_use = k_max;
    static const bool lend_max = getenv("IK2_SUP_LEND") && std::string(getenv("IK2_SUP_LEND")) == "max";
    int lend_ext = 0;
    if (EC.kv.pool == p) lend_ext = std::min(EC.kv.on, EC.kv_levels_for(ctx_end, 0)) * EC.kv.n_arr;
    if (!lend_max && lg_want == 0 && n > W.T_sup) {
        const size_t per_tok = big_carve(c, 1 << 14, W.gu32_bytes, 0, 0, nullptr, nullptr) >> 14;
        const long pool_e = (long) P.n_layers * c.E, cached = std::min(pool_e, (long) P.n_active + lend_ext);
        double best = -1;
        for (int f = 4; f >= 0; --f) {   // (f 0: lend nothing - a warm cache that holds the layers already)
            const int kk = (int) ((long) k_max * f / 4);
            if (kk <= 0 && f > 0) continue;
            const long t = std::min<long>(W.T_host, (long) ((size_t) kk * P.slot_bytes / (per_tok + 1)));
            const long T_f = std::max<long>(W.T_sup, t);
            const long passes = (n + T_f - 1) / T_f;
            const double cost = (double) passes * (double) (pool_e - std::max(0L, cached - kk)) + kk;
            if (best < 0 || cost < best) best = cost, k_use = kk;
        }
    }
    const size_t avail = (size_t) k_use * P.slot_bytes;
    // (the attention's scratch takes at most a quarter of it: a small card has no room for 256 queries a step against
    //  a long context, and longer passes save more copies than its fewer, larger GEMMs save time)
    auto lg_bytes_of = [](size_t f) { return (f * 4 + 255) / 256 * 256 + f * 2 + 256; };
    if (long_ctx && lg_bytes_of(lg_want) > avail / 4) {
        lg_want = avail / 4 / 6;
        long_ctx = lg_want > W.lg_cap;
        if (!long_ctx) lg_want = 0;
    }
    const size_t lg_bytes = long_ctx ? lg_bytes_of(lg_want) : 0;
    if (lg_bytes >= avail) return W.T_sup;
    int T = W.T_sup;
    if (n > W.T_sup) {
        const size_t per_tok = big_carve(c, 1 << 14, W.gu32_bytes, 0, 0, nullptr, nullptr) >> 14;
        const int T_cap = (int) std::min<size_t>((size_t) W.T_host, (avail - lg_bytes) / (per_tok + 1));
        if (T_cap > W.T_sup) {
            const int passes = (n + T_cap - 1) / T_cap;
            T = (n + passes - 1) / passes;
            while (T > W.T_sup && big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr) > avail) T -= 256;
            if (T < W.T_sup) T = W.T_sup;
        }
    }
    if (T == W.T_sup && !long_ctx) return W.T_sup;
    // (IK2_W16_KEEP: the decoded matrices' room only when it fits next to the pass sized without it - the passes are
    //  the same with the switch on or off)
    const bool keep = T > W.T_sup && g_w16k_on && g_w16k_vals &&
                      big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr, true) <= avail;
    if (getenv("IK2_SUP_DEBUG")) {   // (a measurement: the pass length and, for comparison, the one the decoded
                                     //  matrices' room would give if it took part in the sizing as before)
        int T_old = T;
        if (g_w16k_on && g_w16k_vals)
            while (T_old > W.T_sup && big_carve(c, T_old, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr, true) > avail)
                T_old -= 256;
        std::fprintf(stderr, "sup plan: %d tokens, pool %d lends %zu bytes (%d of %d slots that can be), pass %d (keep %d), "
                     "sized with the kept room %d\n",
                     n, p, avail, k_use, k_max, T, (int) keep, std::max(T_old, W.T_sup));
    }
    const size_t bytes = T > W.T_sup ? big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, nullptr, nullptr, keep) : lg_bytes;
    const int k = (int) ((bytes + P.slot_bytes - 1) / P.slot_bytes);
    CU(cudaStreamSynchronize(g_cs));
    if (g_ls) CU(cudaStreamSynchronize(g_ls));
    CU(cudaStreamSynchronize(g_s));
    g_seq_done = g_seq_next - 1;
    uint8_t* base = EC.lend(p, k);
    if (!base) return W.T_sup;
    bs.h = W.h, bs.r = W.r, bs.tmp = W.tmp, bs.blocks = W.blocks, bs.gu32 = W.gu32, bs.qkv = W.qkv, bs.y32 = W.y32;
    bs.sg = W.sg, bs.su = W.su, bs.wt = W.wt, bs.wtr = W.wtr, bs.rlog = W.rlog, bs.xq16_sup = W.xq16_sup;
    bs.ex16 = W.ex16, bs.h16 = W.h16, bs.pos = W.pos, bs.route_d = W.route_d, bs.gidx = W.gidx, bs.inv = W.inv;
    bs.blk_ld = W.blk_ld, bs.T_sup = W.T_sup;
    bs.lg = W.lg, bs.lg16 = W.lg16, bs.lg_cap = W.lg_cap;
    bs.lp_pre = W.lp_pre, bs.lp_bank = W.lp_bank, bs.taps = g_taps, bs.taps_ld = g_taps_ld;
    if (T > W.T_sup) {
        big_carve(c, T, W.gu32_bytes, lg_want, W.lg_cap, &W, base, keep);
    } else {   // only the attention's scratch
        W.lg = (float*) base;
        W.lg16 = (uint16_t*) (base + (lg_want * 4 + 255) / 256 * 256);
        W.lg_cap = lg_want;
    }
    bs.pool = p;
    return T;
}
void big_end(Work& W, ExpertCache& EC, BigScratch& bs) {
    if (bs.pool < 0) return;
    CU(cudaStreamSynchronize(g_cs));
    CU(cudaStreamSynchronize(g_s));
    W.h = bs.h, W.r = bs.r, W.tmp = bs.tmp, W.blocks = bs.blocks, W.gu32 = bs.gu32, W.qkv = bs.qkv, W.y32 = bs.y32;
    W.gu32_cap = W.gu32_bytes;
    W.sg = bs.sg, W.su = bs.su, W.wt = bs.wt, W.wtr = bs.wtr, W.rlog = bs.rlog, W.xq16_sup = bs.xq16_sup;
    W.ex16 = bs.ex16, W.h16 = bs.h16, W.pos = bs.pos, W.route_d = bs.route_d, W.gidx = bs.gidx, W.inv = bs.inv;
    W.blk_ld = bs.blk_ld, W.T_sup = bs.T_sup;
    W.lg = bs.lg, W.lg16 = bs.lg16, W.lg_cap = bs.lg_cap;
    W.lp_pre = bs.lp_pre, W.lp_bank = bs.lp_bank, g_taps = bs.taps, g_taps_ld = bs.taps_ld, g_taps16 = nullptr;
    g_w16k = nullptr, g_w16k_tab.clear();
    EC.give_back(bs.pool);
    bs.pool = -1;
}

// IK2_REFILL=1's ranking, set up for the model's visits (at the cache's setup, or when a resident attempt fell back)
void refill_setup(const Model& M, float alpha) {
    const Config& c = M.c;
    std::vector<int> visits;
    for (const auto& v : M.V) visits.push_back(v.l);
    g_refill_rank.init(visits, c.n_layer, c.E, c.K);
    g_refill_rank.alpha = alpha;
    g_refill_rank.enabled = true;
    g_refill_rank0 = g_refill_rank;
    g_refill_carry = getenv("IK2_REFILL_CARRY") && std::atoi(getenv("IK2_REFILL_CARRY"));
    g_refill_order = getenv("IK2_REFILL_ORDER") ? std::atoi(getenv("IK2_REFILL_ORDER")) : 0;
    g_refill_nvis.assign(c.n_layer, 0);
    for (int l : visits) ++g_refill_nvis[l];
    g_refill_pend.assign(c.n_layer, {});
}

// Sweeps each layer once across up to W.T_sup tokens (sub-chunked attention for KV/attention scratch, then one combined MoE pass).
// IK2_REFILL: the cache's free slots (the ones a prompt's scratch was lent, given back empty) filled in one go - with
// the experts not in VRAM that the prompt's last pass picked most (1: the policy's rate ranks them, so the prompt's
// end counts most; a looped layer's visits each count), or with the slots' experts from before the prompt (2); the
// ones that rank lowest go in first, so the oldest the evictions take are those
void refill(Model& M, ExpertCache& EC) {
    if (!g_refill) return;
    const Config& c = M.c;
    const double t0 = now();
    const uint64_t b0 = EC.bytes_up;
    int n = 0;
    for (size_t p = 0; p < EC.pools.size(); ++p) {
        auto& P = EC.pools[p];
        int n_free = 0;
        for (int s = P.free_head; s >= 0; s = P.next[s]) ++n_free;
        if (!n_free) continue;
        std::vector<int> idx;
        std::vector<float> score;
        if (g_refill == 1) {
            for (int l = 0; l < c.n_layer; ++l)
                if (EC.layer_pool[l] == (int) p)
                    for (int e = 0; e < c.E; ++e)
                        if (!EC.has(l, e)) idx.push_back(l * c.E + e);
            // (a pick's chance a visit times the layer's visits a token: a looped layer's expert serves each pass)
            std::vector<int> n_vis(c.n_layer, 0);
            for (const auto& v : M.V) ++n_vis[v.l];
            score.resize((size_t) c.n_layer * c.E);
            for (int i : idx) score[i] = g_refill_rank.probability(i) * n_vis[i / c.E];
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
        } else {
            for (int i : g_lent_owners)
                if (EC.layer_pool[i / c.E] == (int) p && !EC.has(i / c.E, i % c.E)) idx.push_back(i);
        }
        const int k = std::min((int) idx.size(), n_free);
        static FILE* rlog = getenv("IK2_REFILL_LOG") ? std::fopen(getenv("IK2_REFILL_LOG"), "a") : nullptr;
        for (int i = k - 1; i >= 0; --i) {
            const int l = idx[i] / c.E, e = idx[i] % c.E;
            EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
            if (rlog) std::fprintf(rlog, "%d %d\n", l, e);   // (a measurement: the experts refilled, a line each)
            ++n;
        }
        if (rlog) std::fprintf(rlog, "-\n"), std::fflush(rlog);
    }
    CU(cudaStreamSynchronize(g_cs));
    ++EC.tick;
    g_lent_owners.clear();
    std::fprintf(stderr, "refill: %d experts (%.2f GiB) copied in %.3f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                 now() - t0);
}

// A looped core (Inkling-2-Mini) as forward() runs it, its per-token steps sub_chunk rows at a time (their scratch -
// W.lp_msg, lp_in, lp_g, xq - is the chunk's); the pass's own state (lp_pre, lp_bank) is the pass's rows.
void forward_prefill_sup(Model& M, const int* tok, int T, int pos0, int sub_chunk, OutMode out_mode,
                         std::vector<float>& logits_out, std::vector<int>* argmax_out, double& t_exp, int slot = 0) {
    const Config& c = M.c;
    const int C = c.C;
    k::enable_grouped_tensor_products(allow_short_batch_products());   // (as forward() does)
    use_dev(M.L[0].dev);
    Work& W = dev_work(g_cur);
    ExpertCache& EC = dev_cache(g_cur);
    dev_cache(0).kv_rows(pos0 + T);

    // Embed and norm all T tokens in sub-chunks of <= W.Tm
    {
        const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
        for (int off = 0; off < T; off += W.Tm) {
            const int ts = std::min(W.Tm, T - off);
            for (int t = 0; t < ts; ++t)
                k::decode_host(M.embd_type, M.embd + (size_t) tok[off + t] * rb, C, W.emb_h + (size_t) t * C);
            CU(cudaMemcpyAsync(W.tmp, W.emb_h, (size_t) ts * C * 4, cudaMemcpyHostToDevice, g_s));
            k::rms(W.tmp, M.embd_norm, ts, C, c.eps, W.h + (size_t) off * C, g_s);
            place_pictures(W.h + (size_t) off * C, ts, pos0 + off, C, g_s);
            if (off + ts < T) CU(cudaStreamSynchronize(g_s));   // (W.emb_h reused on next iteration)
        }
        for (int t = 0; t < T; ++t) W.pos_h[t] = pos0 + t;
        CU(cudaMemcpyAsync(W.pos, W.pos_h, (size_t) T * 4, cudaMemcpyHostToDevice, g_s));
    }

    // (enough tokens that a layer uses most of its experts; below, the misses copied after the routing cost less than
    // prefetching experts that turn out unused - a 119-token turn took 3.4 s with 2E, 1.9 s without)
    const bool pf = (size_t) T * c.K >= (size_t) 8 * c.E;
    EC.scan = pf && !(getenv("IK2_SCAN") && !std::atoi(getenv("IK2_SCAN")));
    if (dual()) dev_cache(1).scan = EC.scan;
    // (under EP each GPU prefetches the experts it owns, by GPU 0's picks so far)
    // One layer ahead: two or three layers in flight cost more than they hide - their slots squeeze the cache (2x RTX
    // PRO 6000, a 21.8k prompt: copies 244 -> 328 GiB, 8.05 -> 9.73 s); the next layer's prefetch issued before this
    // layer's routing round trip instead of after its experts are queued was slower too
    const int depth = 1;
    auto prefetch = [&](int ll, int ahead) {
        if (!dual()) {
            prefetch_layer(M, ll, W, EC, T, nullptr, -1, ahead);
            return;
        }
        use_dev(1);
        prefetch_layer(M, ll, dev_work(1), dev_cache(1), T, &W, g_tp ? -1 : 1, ahead);
        use_dev(0);
        prefetch_layer(M, ll, W, EC, T, nullptr, g_tp ? -1 : 0, ahead);
    };
    // (the layer of the visit ahead: a looped core's last layer is followed by its first again)
    if (pf)
        for (int vv = 0; vv < depth && vv < c.n_visit; ++vv) prefetch(M.V[vv].l, vv + 1);
    const size_t TC = (size_t) T * C;
    auto blk = [&](int i, int off) { return W.blocks + ((size_t) i * W.blk_ld + off) * C; };
    // a later pass's messages for rows [off, off + ts): q's, k's, v's, the MoE's, into W.lp_msg [4][ts][C]
    auto messages = [&](Layer& Ly, int n_bank, int off, int ts) {
        k::ResStates st{};
        for (int i = 0; i < n_bank; ++i) st.st[i] = W.lp_bank + (size_t) i * TC + (size_t) off * C;
        k::attn_res(st, n_bank, Ly.lp_query, 2, ts, C, 1e-6f, W.lp_msg, g_s);
        k::attn_res(st, n_bank, Ly.lp_query + (size_t) 2 * C, 2, ts, C, 1e-6f, W.lp_msg + (size_t) 2 * ts * C, g_s);
    };
    int nb = 0, nb_pre = 0, n_bank = 0;   // (a looped core: the blocks before it, the states of the pass before's bank)
    for (int vis = 0; vis < c.n_visit; ++vis) {
        const int l = M.V[vis].l;
        Layer& Ly = bind_visit(M, vis, slot);
        g_pf.start();
        g_w16k_used = 0, g_w16k_tab.clear();   // (IK2_W16_KEEP: this visit's matrices)
        // A looped core's first pass keeps the stream it is given; a later one starts again from it and the blocks
        // before the core, and reads the pass before through messages (as forward()).
        if (c.n_pass > 1 && l == c.core0) {
            if (M.V[vis].pass == 0) {
                nb_pre = nb;
                CU(cudaMemcpyAsync(W.lp_pre, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
            } else {
                n_bank = 0;
                for (int i = nb_pre + 1; i < nb; ++i, ++n_bank)
                    CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, blk(i, 0), TC * 4, cudaMemcpyDeviceToDevice, g_s));
                CU(cudaMemcpyAsync(W.lp_bank + (size_t) n_bank * TC, W.h, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                ++n_bank;
                CU(cudaMemcpyAsync(W.h, W.lp_pre, TC * 4, cudaMemcpyDeviceToDevice, g_s));
                nb = nb_pre;
            }
        }
        const bool looped = M.V[vis].pass > 0;
        if (g_taps) {   // (the drafter's taps: the stream at the start of its visits)
            const int tap = draft_tap(c, l, vis);
            if (tap >= 0) tap_store(tap, 0, W.h, T, C, g_s);
        }
        for (int off = 0; off < T; off += sub_chunk) {
            const int ts = std::min(sub_chunk, T - off);
            if (looped) messages(Ly, n_bank, off, ts);
            run_layer_attn(M, Ly, l, ts, pos0 + off, W.h + (size_t) off * C, W.pos + off, nb, off,
                           W.r + (size_t) off * C, W, looped ? W.lp_msg : nullptr);
        }
        if (l % c.block == 0) ++nb;
        if (looped) {   // (its message gates the MoE's input before the norm)
            for (int off = 0; off < T; off += sub_chunk) {
                const int ts = std::min(sub_chunk, T - off);
                messages(Ly, n_bank, off, ts);
                k::ResStates st{};
                for (int i = 0; i < nb; ++i) st.st[i] = blk(i, off);
                st.st[nb] = W.r + (size_t) off * C;
                k::attn_res(st, nb + 1, Ly.ffn_res_score, 1, ts, C, 1e-6f, W.xq, g_s);
                const k::LoopGate gt{W.xq, W.lp_msg + (size_t) 3 * ts * C, Ly.lp_down[3], Ly.lp_forget[3],
                                     Ly.lp_gain[3], W.xq};
                loop_gates_chunk(W, &gt, 1, ts, C, c.rank, 1e-6f);
                k::rms_f16(W.xq, Ly.ffn_norm, ts, C, c.eps, W.xq16_sup + (size_t) off * C, W.xq, g_s);
            }
        } else {
            k::ResStates st{};
            for (int i = 0; i < nb; ++i) st.st[i] = blk(i, 0);
            st.st[nb] = W.r;
            k::RmsOuts outs{};
            outs.w[0] = Ly.ffn_norm;
            outs.y16[0] = W.xq16_sup;
            k::attn_res_rms_f16(st, nb + 1, Ly.ffn_res_score, 1, T, C, 1e-6f, c.eps, outs, g_s);
        }
        g_pf.lap(g_pf.attn);
        gemm16(Ly.router16, c.E, C, W.xq16_sup, T, W.rlog, c.E);
        const int S = T * c.K;
        int* rtop = W.route_d;
        float* rw = (float*) (W.route_d + S);
        k::route(W.rlog, Ly.probs_b, T, c.E, c.K, c.route_scale, rtop, rw, g_s);
        CU(cudaMemcpyAsync(W.route_h, W.route_d, (size_t) S * 8, cudaMemcpyDeviceToHost, g_s));
        CU(cudaStreamSynchronize(g_s));
        const int* top_h = W.route_h;
        const float* w_h = (const float*) (W.route_h + S);
        pop_count(l, top_h, S);
        // (IK2_REFILL=1: the slots given back are filled by the prompt's picks, its end weighing most - every pass's,
        //  so that a short last pass does not rank alone - and the policy learns the last pass's, see refill)
        if (g_refill == 1 && g_refill_order && g_refill_nvis[l] > 1) {   // (IK2_REFILL_ORDER: the layer's visits together)
            auto& pend = g_refill_pend[l];
            pend.emplace_back(top_h, top_h + S);
            if ((int) pend.size() == g_refill_nvis[l]) {
                std::vector<const int*> pv;
                for (const auto& v : pend) pv.push_back(v.data());
                if (g_sup_last || !g_refill_carry) g_refill_rank.observe_runs(l, pv, T, c.K);
                if (g_sup_last && EC.schedule.enabled) EC.schedule.observe_runs(l, pv, T, c.K);
                pend.clear();
            }
        } else {
            if (g_refill == 1 && (g_sup_last || !g_refill_carry)) g_refill_rank.observe_run(l, top_h, T, c.K);
            if (g_refill == 1 && g_sup_last && EC.schedule.enabled) EC.schedule.observe_run(l, top_h, T, c.K);
        }
        g_pf.lap(g_pf.route);
        if (g_trace) {
            const int hdr[3] = {l, T, c.K};
            std::fwrite(hdr, 4, 3, g_trace);
            std::fwrite(top_h, 4, S, g_trace);
        }
        run_prefill_moe(M, Ly, l, T, W.xq16_sup, top_h, w_h, W.r, W.h, W, EC, t_exp);
        if (pf && vis + depth < c.n_visit) prefetch(M.V[vis + depth].l, depth);
        g_pf.lap(g_pf.rest);
    }
    EC.scan = false;
    if (dual()) dev_cache(1).scan = false;

    if (g_taps) {   // the drafter's final tap: every row's normed final stream (run_head's, a chunk of rows)
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = blk(i, 0);
        st.st[nb] = W.h;
        k::attn_res(st, nb + 1, M.out_res_score, 1, T, C, 1e-6f, W.tmp, g_s);
        if (g_taps16) {
            k::rms(W.tmp, M.out_norm, T, C, c.eps, W.tmp, g_s);
            tap_store(g_final_tap, 0, W.tmp, T, C, g_s);
        } else {
            k::rms(W.tmp, M.out_norm, T, C, c.eps, g_taps + (size_t) g_final_tap * g_taps_ld * C, g_s);
        }
    }
    if (out_mode != OutMode::kNone) {
        g_pf.start();
        const int last = T - 1;
        k::ResStates st{};
        for (int i = 0; i < nb; ++i) st.st[i] = W.blocks + ((size_t) i * W.blk_ld + last) * C;
        st.st[nb] = W.h + (size_t) last * C;
        k::RmsOuts outs{};
        outs.w[0] = M.out_norm;
        outs.y16[0] = W.x16;
        outs.y32[0] = g_dense_q8 ? W.xq : nullptr;
        k::attn_res_rms_f16(st, nb + 1, M.out_res_score, 1, 1, C, 1e-6f, c.eps, outs, g_s);
        matmul(M.out_w, W.xq, W.x16, 1, W.logits, c.n_rows);
        if (out_mode == OutMode::kArgmax) {
            argmax_out->resize(1);
            k::argmax_sum(W.logits, nullptr, nullptr, c.n_vocab, W.argmax_d, g_s);
            CU(cudaMemcpyAsync(W.argmax_h, W.argmax_d, 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            (*argmax_out)[0] = W.argmax_h[0];
        } else {
            k::softcap(W.logits, (size_t) c.n_rows, c.logit_cap, g_s);
            const size_t at = logits_out.size();
            logits_out.resize(at + (size_t) c.n_vocab);
            CU(cudaMemcpyAsync(logits_out.data() + at, W.logits, (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost, g_s));
            if (g_head_exact) CU(cudaMemcpyAsync(g_head_x, W.xq, (size_t) C * 4, cudaMemcpyDeviceToHost, g_s));
            CU(cudaStreamSynchronize(g_s));
            // (IK2_HEAD_EXACT: the prompt's last row - the first token's - as run_head's rows)
            if (g_head_exact) head_exact_top(logits_out.data() + at, nullptr, c.n_vocab, g_head_x, C, c.logit_cap);
        }
        g_pf.lap(g_pf.rest);
    } else {
        CU(cudaStreamSynchronize(g_s));
    }
}

// every short conv's history as after the first n of the verify window's tokens: one launch over a slot's table of
// every visit's four records (rollback_block, as the resident path's) when the layers are on one GPU
void rollback(Model& M, int n, int slot) {
    const int C = M.c.C, KD = M.c.KV * M.c.D;
    static std::vector<k::ConvRec*> tabs;
    static int n_recs = 0;
    static const bool one_dev = std::all_of(M.L.begin(), M.L.end(), [&](const Layer& L) { return L.dev == M.L[0].dev; });
    if (g_rec_fused && one_dev) {
        if ((int) tabs.size() <= slot) tabs.resize(slot + 1, nullptr);
        if (!tabs[slot]) {   // (the records' arrays are set at load; the histories are the slot's)
            std::vector<k::ConvRec> recs;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis, slot);
                float* hist[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                const int cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) recs.push_back({Ly.rec_old[i], Ly.rec_x[i], hist[i], cc[i]});
            }
            n_recs = (int) recs.size();
            tabs[slot] = dalloc<k::ConvRec>(recs.size());
            CU(cudaMemcpy(tabs[slot], recs.data(), recs.size() * sizeof(k::ConvRec), cudaMemcpyHostToDevice));
        }
        k::rollback_block(tabs[slot], n_recs, n, g_s);
        return;
    }
    for (int vis = 0; vis < (int) M.V.size(); ++vis) {
        Layer& Ly = bind_visit(M, vis, slot);
        float* hist[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
        const int cc[4] = {KD, KD, C, C};
        for (int i = 0; i < 4; ++i) k::conv_hist_after(Ly.rec_old[i], Ly.rec_x[i], n, cc[i], hist[i], g_s);
    }
}

// Cold prefill sweeps all experts. Keep its physical GPU allocation until an
// actual deep decode needs the room, then change the backing of the pools. The
// GPU pointer tables themselves are stable, including inside captured graphs.
constexpr int kPlacementInterval = 8192;
int tier_depth = 0;
std::map<uint8_t*, bool> tier_host_groups;

void replace_expert_pools(Model& M, bool managed) {
    ExpertCache& ec = dev_cache(0);
    CU(cudaStreamSynchronize(g_s));
    CU(cudaStreamSynchronize(g_cs));
    if (!managed) {
        // Give back the global pages first so regular cudaMalloc has room.
        const size_t row_bytes = (size_t)M.c.KV * M.c.D * (g_kv_fp8 ? 1 : 2);
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(tier_depth, v.kv_cap) * row_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, cudaCpuDeviceId, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, cudaCpuDeviceId, g_s));
        }
        CU(cudaStreamSynchronize(g_s));
    }
    for (auto& pool : ec.pools) {
        const size_t bytes = (size_t)pool.n_slots * pool.slot_bytes;
        CU(cudaFree(pool.data));
        if (managed)
            CU(cudaMallocManaged(&pool.data, bytes));
        else
            pool.data = dalloc<uint8_t>(bytes);
        for (int i = 0; i < pool.n_slots; ++i) {
            const int owner = pool.owner[i];
            if (owner < 0) continue;
            const int l = owner / M.c.E, e = owner % M.c.E;
            const Layer& ly = M.L[l];
            auto* dst = pool.data + (size_t)i * pool.slot_bytes;
            if (managed) {
                // First touch on the CPU. Copy only the serialized tensor bytes.
                for (int part = 0; part < 3; ++part) {
                    std::memcpy(dst, ly.host[part] + (size_t)e * ly.stride[part], ly.eb[part]);
                    dst += ly.eb[part];
                }
            } else
                ec.copy_in(ly, e, dst, g_cs);
        }
        if (managed) CU(cudaMemAdvise(pool.data, bytes, cudaMemAdviseSetAccessedBy, 0));
    }
    CU(cudaStreamSynchronize(g_cs));
    for (int l = 0; l < M.c.n_layer; ++l) {
        Layer& ly = M.L[l];
        const auto& pool = ec.pools[ec.layer_pool[l]];
        for (int e = 0; e < M.c.E; ++e) {
            const int slot = ec.loc[(size_t)l * M.c.E + e];
            ly.tab_h[e] = pool.data + (size_t)slot * pool.slot_bytes;
        }
        CU(cudaMemcpy(ly.tab_blob, ly.tab_h.data(), ly.tab_h.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }
    if (!managed) place_tails(false);
    tier_host_groups.clear();
    tier_active = managed;
}

// For deep decode, eight full K/V visits can be many times larger than the
// routed weights read in one step. Keep the live K/V on the GPU and move the
// least used expert ranges to host memory. The graph keeps the same pointers.
void place_decode(Model& M, int depth) {
    if (!g_managed_experts || !g_fast) return;
    Work& W = dev_work(0);
    ExpertCache& ec = dev_cache(0);
    const int elements = M.c.KV * M.c.D;
    const int token_bytes = elements * (g_kv_fp8 ? 1 : 2);
    size_t live = 0;
    for (const auto& v : M.V) {
        if (!M.L[v.l].sliding) live += (size_t)2 * std::min(v.kv_cap, depth + kPlacementInterval) * token_bytes;
    }
    if (live > g_kv_room + parked_bytes && parked_bytes) place_tails(true);
    const size_t room = g_kv_room + (tails_parked ? parked_bytes : 0);
    const size_t need = live > room ? live - room : 0;
    struct Group {
        uint8_t* ptr;
        size_t bytes;
        double score;
    };
    prepare_host_experts(M, need, depth);
    if (!need) {
        if (tier_active) replace_expert_pools(M, false);
        return;
    }
    const bool just_converted = !tier_active;
    if (just_converted) replace_expert_pools(M, true);
    tier_depth = depth;
    std::vector<Group> groups;
    for (auto& pool : ec.pools) {
        // These slot sizes end on half an OS page. Two slots have disjoint
        // page ranges, and preserve more of the routing profile than large groups.
        const int span = pool.slot_bytes % 4096 == 0 ? 1 : 4096 / std::gcd(pool.slot_bytes, size_t(4096));
        for (int i = 0; i < pool.n_slots; i += span) {
            const int n = std::min(span, pool.n_slots - i);
            uint64_t score = 0;
            for (int j = 0; j < n; ++j) {
                const int idx = pool.owner[i + j];
                if (idx < 0) continue;
                const int l = idx / M.c.E;
                if (!host_plan.active.empty() && host_plan.active[l]) continue;
                if (!host_plan.active.empty()) ++score;
                score += W.use.empty() ? ((l >= M.c.core0 && l < M.c.core1) ? M.c.n_pass : 1) : W.use[idx];
            }
            groups.push_back({pool.data + i * pool.slot_bytes, n * pool.slot_bytes, (double)score / n});
        }
    }
    std::stable_sort(groups.begin(), groups.end(), [](const Group& a, const Group& b) { return a.score < b.score; });
    size_t cold = 0;
    for (auto& group : groups) {
        const bool host = cold < need;
        if (host) cold += group.bytes;
        if (!just_converted && (tier_host_groups.count(group.ptr) != 0) == host) continue;
        const int loc = host ? cudaCpuDeviceId : 0;
        CU(cudaMemAdvise(group.ptr, group.bytes, cudaMemAdviseSetPreferredLocation, loc));
        CU(cudaMemPrefetchAsync(group.ptr, group.bytes, loc, g_s));
        if (host)
            tier_host_groups[group.ptr] = true;
        else
            tier_host_groups.erase(group.ptr);
    }
    if (stage_cold) {
        std::vector<uint8_t> flags(M.c.E);
        for (int l = 0; l < M.c.n_layer; ++l) {
            auto& ly = M.L[l];
            auto& pool = ec.pools[ec.layer_pool[l]];
            const size_t span = 4096 / std::gcd(pool.slot_bytes, size_t(4096));
            for (int e = 0; e < M.c.E; ++e) {
                const size_t slot = ec.loc[(size_t)l * M.c.E + e];
                flags[e] = tier_host_groups.count(pool.data + (slot / span) * span * pool.slot_bytes) != 0;
            }
            CU(cudaMemcpy(ly.tier_cold, flags.data(), flags.size(), cudaMemcpyHostToDevice));
        }
    }
    if (cold) {
        for (auto& v : M.V) {
            if (M.L[v.l].sliding) continue;
            const size_t bytes = (size_t)std::min(depth, v.kv_cap) * token_bytes;
            if (!bytes) continue;
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.kc8 : (void*)v.kc, bytes, 0, g_s));
            CU(cudaMemPrefetchAsync(g_kv_fp8 ? (void*)v.vc8 : (void*)v.vc, bytes, 0, g_s));
        }
    }
    CU(cudaStreamSynchronize(g_s));
    std::fprintf(stderr, "decode placement: depth %d, %.2f GiB of expert weights on host\n", depth,
                 cold / 1073741824.0);
}

// IK2_WIN_FIXED: the cache policy learns the verify window's picks of its first n inputs - the ones kept - a token
// at a time over its visits, as the single-token path shows them
void win_learn(int n) {
    if (!g_win_fixed) return;
    auto& sch = dev_cache(0).schedule;
    for (int t = 0; t < n; ++t)
        for (const auto& w : g_win_picks)
            if ((t + 1) * g_win_k <= (int) w.top.size()) sch.observe(w.vis, w.l, w.top.data() + (size_t) t * g_win_k, g_win_k);
    g_win_picks.clear();
    for (int t = 0; t < n && t < (int) g_redo_picks.size(); ++t)   // (IK2_SUFFIX_REDO's replayed tokens kept)
        for (const auto& w : g_redo_picks[t]) sch.observe(w.vis, w.l, w.top.data(), (int) w.top.size());
    g_redo_picks.clear();
}

// A repeated suffix proposes tokens already present earlier in this request. Every proposed
// token is checked against the full target; the first mismatch supplies the next anchor.
// On the cache path (the experts do not all fit in VRAM: g_fast off) a window is at most 16 inputs - the token
// path's kTokSlots picks a call - and may be as short as suffix_min; the tokens of a window that picked the same
// CPU expert share its read (IK2_CPU_GROUP).
int suffix_window = 0;
int suffix_match = 12;   // IK2_SUFFIX_MATCH: the tokens before the anchor a proposal's source has to repeat
int suffix_min = 12;     // IK2_SUFFIX_MIN: the shortest window worth a forward (the cache path: 2 unless set)
int suffix_back = 16;    // IK2_SUFFIX_BACK: after a window with a rejected proposal, the tokens without one
// IK2_SUFFIX_CAP=S0: a window at most `cap` inputs - S0 at a request's start and after a window with a rejected
// proposal, doubled (up to the window) after one with every proposal accepted; IK2_SUFFIX_BACK is then 0 unless set
// (sim3.py on the recorded session: S0 = 8 with a 16-input window the best of the simple rules)
int suffix_cap0 = 0;
struct SuffixStats {
    int forwards = 0;
    int inputs = 0;
    int offered = 0;
    int accepted = 0;
    int cap = 0;          // (IK2_SUFFIX_CAP: this request's)
    int alt_forwards = 0, alt_accepted = 0;   // (the windows from the second source, IK2_SUFFIX_ALT)
};
// IK2_SUFFIX_ALT=1: a request may give a second source of proposals (GEN's copy_src=ids, segments apart by -1): the
// server's other spelling of what the conversation holds - its tool results JSON-escaped as the model writes them in
// a call, its calls' strings as a tool result shows them.  Looked in when the request's own tokens have no match.
bool g_suffix_alt = false;
// the token picked from a window's row j of logits (row j: what follows the window's input j); the row is null when
// the window gave its rows' candidates instead (cand_rows: rcand(j), run_head's kCand)
using RowSampler = std::function<int(const float*, int)>;
// (IK2_WIN_FIXED: the caller commits the window's learning - win_learn - once it knows how many inputs it keeps)
int verify_suffix(Model& M, const std::vector<int>& hist, int anchor, int remaining, const std::vector<int>& stops,
                  std::vector<int>& next, double& t_exp, SuffixStats& stats, const RowSampler& sample = {},
                  bool cand_rows = false, const std::vector<int>* alt = nullptr) {
    const int match = suffix_match;
    const int end = (int)hist.size();
    if (!suffix_window || remaining < suffix_min || end < 2 * match) return 0;
    int src = end - match;
    const int floor = std::max(match - 1, end - 65536);
    for (; src >= floor; --src) {
        if (hist[src] == anchor &&
            std::equal(hist.begin() + src - match + 1, hist.begin() + src, hist.end() - match + 1))
            break;
    }
    // the proposal's source: the request's own tokens, else the second one (alt: its segment's end bounds it)
    const int* sp = hist.data();
    int sp_end = end;
    if (src < floor) {
        if (!alt || alt->empty()) return 0;
        const std::vector<int>& A = *alt;
        int s2 = (int) A.size() - 2;   // (a source token with one after it)
        int s2_end = 0;                // (its segment's end)
        for (; s2 >= match - 1; --s2) {
            if (A[s2] != anchor || !std::equal(A.begin() + s2 - match + 1, A.begin() + s2, hist.end() - match + 1))
                continue;
            s2_end = s2 + 1;
            while (s2_end < (int) A.size() && A[s2_end] >= 0) ++s2_end;
            if (s2_end - s2 >= suffix_min) break;   // (one that ends its segment too soon: an earlier one may not)
        }
        if (s2 < match - 1) return 0;
        src = s2, sp = A.data(), sp_end = s2_end;
    }
    int matched = match;
    // (both ends bound it: a second source's match can sit further in than the request has tokens)
    while (matched < suffix_window && src >= matched && matched < end && sp[src - matched] == hist[end - matched])
        ++matched;
    int n = std::min({suffix_window, remaining, sp_end - src, std::max(suffix_min, 2 * matched - 8)});
    if (suffix_cap0) n = std::min(n, stats.cap ? stats.cap : suffix_cap0);
    if (n < suffix_min) return 0;
    std::vector<float> logits;
    std::vector<int> predicted;
    ++stats.forwards;
    stats.offered += n - 1;
    const bool from_alt = sp != hist.data();
    stats.alt_forwards += from_alt;
    // (sampling from the rows' candidates: run_head finds them on the device for up to 16 rows, the 1000 largest
    //  logits the whole row's sampling looks at, so only those come to the host)
    const bool cand = sample && cand_rows && n <= 16;
    g_rec = true;
    const double tw = now();
    forward(M, sp + src, n, end, true, !sample ? OutMode::kArgmax : cand ? OutMode::kCand : OutMode::kLogits,
            std::string(), logits, &predicted, t_exp);
    g_rec = false;
    g_wtl.total += now() - tw, ++g_wtl.calls, g_wtl.tokens += n;
    // Sample from the target once per committed next token. No random numbers
    // are consumed for positions beyond a rejected proposal.
    const double tp = now();
    for (int i = 0; i < n; ++i) {
        const int picked = !sample ? predicted[i] : sample(cand ? nullptr : logits.data() + (size_t)i * M.c.n_vocab, i);
        next.push_back(picked);
        if (i + 1 == n || picked != sp[src + i + 1]) break;
        ++stats.accepted, stats.alt_accepted += from_alt;
        if (std::find(stops.begin(), stops.end(), picked) != stops.end()) break;
    }
    const int used = (int)next.size();
    g_wtl.pick += now() - tp;
    stats.inputs += used;
    static const bool log_win = getenv("IK2_SUFFIX_LOG") != nullptr;   // (a measurement switch: each window)
    if (log_win) std::fprintf(stderr, "SFXWIN %d %d %d\n", end, n, used);
    if (suffix_cap0) stats.cap = used == n ? std::min(suffix_window, 2 * (stats.cap ? stats.cap : suffix_cap0)) : suffix_cap0;
    // IK2_SUFFIX_REDO=1 (a check of rollback): the window taken back whole and its kept inputs run again one at a
    // time - with an exact rollback every row after the window is the plain path's bit for bit
    static const bool redo = getenv("IK2_SUFFIX_REDO") && atoi(getenv("IK2_SUFFIX_REDO"));
    if (redo) {
        rollback(M, 0);
        g_win_picks.clear();   // (IK2_WIN_FIXED: the replay's tokens learn as plain ones do, not the window too)
        // (... once the caller's verdict says how many are kept: win_learn - a cancellation keeps the anchor only)
        g_win_defer = g_win_fixed;
        g_redo_picks.clear();
        std::vector<float> lo;
        std::vector<int> ag;
        for (int j = 0; j < used; ++j) {
            if (g_win_defer) g_redo_picks.emplace_back();
            forward(M, sp + src + j, 1, end + j, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
        }
        g_win_defer = false;
    } else if (used < n)
        rollback(M, used);
    return used;
}

void print_window_timeline() {
    if (!g_wtl.calls || g_fast) return;
    const double n = (double) g_wtl.calls;
    std::fprintf(stderr,
                 "suffix windows: %llu, %.2f inputs each, %.1f ms each (waiting for the GPU before the routing %.1f, "
                 "for the CPU lane %.1f); picks a window: %.0f in VRAM, %.0f waited for, %.0f on the CPU in %.0f jobs, "
                 "%.1f lazy copies; the rows' sampling after it %.2f ms\n",
                 g_wtl.calls, g_wtl.tokens / n, g_wtl.total * 1e3 / n, g_wtl.sync * 1e3 / n, g_wtl.pool * 1e3 / n,
                 g_wtl.hit / n, g_wtl.waited / n, g_wtl.cpu / n, g_wtl.cpu_jobs / n, g_wtl.lazy / n, g_wtl.pick * 1e3 / n);
    g_wtl = WinTl{};
}

// the embedding row of token t, normed as the model's input, into out (device [C])
void embed_row(Model& M, int t, float* raw, float* out) {
    const int C = M.c.C;
    float* e = dev_work(M.L[0].dev).emb_h;
    const size_t rb = (size_t) C / k::block_values(M.embd_type) * k::block_bytes(M.embd_type);
    k::decode_host(M.embd_type, M.embd + (size_t) t * rb, C, e);
    CU(cudaMemcpyAsync(raw, e, (size_t) C * 4, cudaMemcpyHostToDevice, g_s));
    k::rms(raw, M.embd_norm, 1, C, M.c.eps, out, g_s);
}

}  // namespace

// ---- measurement only (bench-2026-11-24/astra): counters over a span of a serve request's decode
struct MeasSnap {
    double t = 0, wall = 0;
    uint64_t hits = 0, misses = 0, cpu = 0, lazy = 0, wait = 0, skips = 0, mskip = 0;
    double tl[8] = {};
};
static MeasSnap meas_take() {
    MeasSnap m;
    ExpertCache& e = dev_cache(0);
    m.wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    m.t = now(), m.hits = e.hits, m.misses = e.misses, m.cpu = g_n_cpu, m.lazy = g_n_lazy_copies, m.wait = g_n_wait;
    m.skips = e.admission_skips, m.mskip = g_n_miss_skip;
    const double v[8] = {g_tl.launch_attn, g_tl.sync_wait, g_tl.decide, g_tl.launch_hits,
                         g_tl.pool_wait,   g_tl.tail,      g_tl.head,   g_tl.other};
    for (int i = 0; i < 8; ++i) m.tl[i] = v[i];
    return m;
}
static void meas_print(const char* tag, const MeasSnap& a, const MeasSnap& b, int fw, int pos) {
    const double n = std::max(1, fw);
    std::printf("%s t0=%.3f t1=%.3f pos=%d fw=%d ms=%.1f tok_s=%.2f hits=%.1f miss=%.1f cpu=%.1f lazy=%.2f wait=%.2f skip=%.2f mskip=%.2f slots=%d tl:", tag,
                a.wall, b.wall, pos, fw, (b.t - a.t) * 1e3, fw / std::max(1e-9, b.t - a.t), (b.hits - a.hits) / n,
                (b.misses - a.misses) / n, (b.cpu - a.cpu) / n, (b.lazy - a.lazy) / n, (b.wait - a.wait) / n,
                (b.skips - a.skips) / n, (b.mskip - a.mskip) / n, [] {
                    int v = 0;
                    for (const auto& P : dev_cache(0).pools) v += P.live();
                    return v;
                }());
    for (int i = 0; i < 8; ++i) std::printf(" %.2f", (b.tl[i] - a.tl[i]) * 1e3 / n);
    std::printf("\n");
}
static void meas_occ(int n_layer, int E) {   // IK2_OCC=1: the slots each layer's experts hold
    ExpertCache& e = dev_cache(0);
    std::printf("OCC");
    for (int l = 0; l < n_layer; ++l) {
        int n = 0;
        for (int x = 0; x < E; ++x) n += e.loc[(size_t) l * E + x] >= 0;
        std::printf(" %d", n);
    }
    std::printf("\n");
}

int main(int argc, char** argv) {
    std::string model, toks, dump, draft_path;
    int gen = 16, chunk = 2048, ctx = 262144, threads = 8, n_gpu = 1;
    bool threads_set = false;   // (no --threads: the main thread and a CPU-lane worker a physical core)
    bool serve = false, serve_maya = true;   // (--serve: Maya's engine protocol; --serve-ik2: the @-line one)
    std::vector<int> eos_ids;                 // --eos a,b: the tokens a request ends at (Maya's protocol)
    double cache_gb = 60;
    int image_token = 200054;   // --image-token: Inkling 2's <|unused_200054|>, the template's placeholder of a picture
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) die("missing value of " + a);
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") {   // (--tokens @FILE: the ids from a file - a long prompt passes a shell's limit)
            toks = next();
            if (!toks.empty() && toks[0] == '@') {
                std::ifstream in(toks.substr(1));
                toks.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
                while (!toks.empty() && std::isspace((unsigned char) toks.back())) toks.pop_back();
            }
        }
        else if (a == "--gen") gen = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--ctx" || a == "--max-context") ctx = std::atoi(next().c_str());   // (--max-context: serve/server.py's name)
        else if (a == "--cache-gb") cache_gb = std::atof(next().c_str());
        else if (a == "--threads") threads = std::atoi(next().c_str()), threads_set = true;
        else if (a == "--gpus") n_gpu = std::atoi(next().c_str());
        else if (a == "--parallel") {
            g_parallel = std::atoi(next().c_str());
            if (g_parallel < 1 || g_parallel > kMaxParallel)
                die("--parallel must be between 1 and " + std::to_string(kMaxParallel));
        }
        else if (a == "--draft") draft_path = next();
        else if (a == "--serve") serve = true;
        else if (a == "--serve-ik2") serve = true, serve_maya = false;
        else if (a == "--eos") {
            const std::string v = next();
            for (const char* p = v.c_str(); *p;) {
                eos_ids.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else if (a == "--image-token") image_token = std::atoi(next().c_str());
        else if (a == "--dump") dump = next();
        else die("unknown argument " + a);
    }
    g_prof = getenv("IK2_PROF") && std::atoi(getenv("IK2_PROF"));
    g_tl.on = getenv("IK2_TL") && std::atoi(getenv("IK2_TL"));
    g_tl.level = getenv("IK2_TL") ? std::atoi(getenv("IK2_TL")) : 0;
    g_tlw.on = g_tl.on, g_tlw.level = g_tl.level;
    {   // (the token path, K1: run_token_attn)
        auto num = [](const char* n) { return getenv(n) ? std::atoi(getenv(n)) : 0; };
        g_tok_merge = num("IK2_TOK_MERGE"), g_tok_mma = num("IK2_TOK_MMA"), g_tok_f32 = num("IK2_TOK_F32");
        g_tok_merge_set = getenv("IK2_TOK_MERGE") != nullptr, g_tok_mma_set = getenv("IK2_TOK_MMA") != nullptr;
        g_tok_check = num("IK2_TOK_CHECK");
        if (g_tok_merge < 0 || g_tok_merge > 31 || g_tok_mma < 0 || g_tok_mma > 2 || g_tok_f32 < 0 || g_tok_f32 > 2)
            die("IK2_TOK_MERGE takes 0 .. 31, IK2_TOK_MMA and IK2_TOK_F32 0 .. 2");
        g_tok_on = g_tok_merge || g_tok_mma || g_tok_f32;   // (IK2_TOK_CHECK's test: after the defaults, at load)
    }
    g_flash = !(getenv("IK2_FLASH") && !std::atoi(getenv("IK2_FLASH")));
    g_mv = !getenv("IK2_MV") || std::atoi(getenv("IK2_MV"));
    g_group = !getenv("IK2_GROUP") || std::atoi(getenv("IK2_GROUP"));
    if (getenv("IK2_GROUP")) {
        const int v = std::atoi(getenv("IK2_GROUP"));
        g_group_exp = v == 1 || v >= 3, g_group_attn = v >= 2;
    }
    if (getenv("IK2_ATTN_MULTI")) g_attn_multi_max = std::clamp(std::atoi(getenv("IK2_ATTN_MULTI")), 1, 16);
    g_dense_q8 = getenv("IK2_DENSE") && std::string(getenv("IK2_DENSE")) == "q8";
    if (const char* d4 = getenv("IK2_DENSE4")) {
        const std::string v = d4;
        g_dense4 = v == "head" ? 1 : v == "attn" ? 2 : v == "all" ? 3 : v == "" || v == "0" ? 0 : -1;
        if (g_dense4 < 0) die("IK2_DENSE4 must be head, attn or all");
        if (g_dense4 && !g_dense_q8) die("IK2_DENSE4 needs IK2_DENSE=q8");
    }
    if (const char* f = getenv("IK2_DENSE4_FILE")) {
        if (!(g_dense4 & 2)) die("IK2_DENSE4_FILE needs IK2_DENSE4=attn or all");
        g_d4_path = f;
        d4_file_read(g_d4_path);
    }
    if (getenv("IK2_KV")) {
        const std::string kv = getenv("IK2_KV");
        if (kv == "f16" || kv == "fp16") g_kv_fp8 = false;
        else if (kv == "fp8" || kv == "e4m3") g_kv_fp8 = true;
        else die("unknown IK2_KV=" + kv + " (expected fp8 or f16)");
    }
    if (getenv("IK2_TRACE") && *getenv("IK2_TRACE")) {
        g_trace = std::fopen(getenv("IK2_TRACE"), "wb");
        if (!g_trace) die(std::string("cannot write ") + getenv("IK2_TRACE"));
    }
    g_serve_note = serve && serve_maya;
    if (model.empty() || (toks.empty() && !serve))
        die("usage: maya-ik2 --model FIRST.gguf (--tokens 1,2,3 [--gen N] | --serve) [--chunk 2048] [--ctx N] ...");
    std::vector<int> prompt;
    for (const char* p = toks.c_str(); *p;) {
        prompt.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    const double t_start = now();
    Shards S(model);
    Model M;
    Config& c = M.c;
    const std::string a = "inkling2.";
    // a key under PR #32187's name, else under llama.cpp master's; a value master writes a visit (an array of equal
    // values) read as one
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const auto* v = S.get(a + k1);
        if (!v && k2) v = S.get(a + k2);
        if (!v) die(std::string("no key ") + a + k1);
        return v->items.empty() ? v->num() : v->items[0].num();
    };
    c.n_visit = (int) key("block_count");
    c.C = (int) key("embedding_length");
    c.H = (int) key("attention.head_count");
    c.KV = (int) key("attention.head_count_kv");
    c.D = (int) key("attention.key_length");
    c.E = (int) key("expert_count");
    c.K = (int) key("expert_used_count");
    if (getenv("IK2_X_K")) c.K = std::clamp(std::atoi(getenv("IK2_X_K")), 1, c.K);
    c.F = (int) key("expert_feed_forward_length");
    c.window = (int) key("attention.sliding_window");
    c.d_rel = (int) key("d_rel", "attention.relative_length");
    c.extent = (int) key("rel_extent", "attention.relative_extent");
    c.extent_swa = S.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;   // (master: the window)
    c.block = (int) key("attn_res.block_size");
    c.n_vocab = (int) key("unpadded_vocab_size", "vocab_size_unpadded");
    c.eps = (float) key("attention.layer_norm_rms_epsilon");
    c.route_scale = (float) key("expert_weights_scale");
    c.qk_clip = (float) key("qk_clip_threshold", "attention.qk_clip");
    c.rel_clip = (float) key("rel_clip_threshold", "attention.relative_clip");
    c.alpha = (float) key("log_scaling_alpha", "attention.log_scale_alpha");
    c.n_floor = (float) key("log_scaling_n_floor", "attention.log_scale_floor");
    c.gate_cap = (float) key("mlp_gate_softcap", "activation.situ_beta");
    c.up_cap = (float) key("mlp_up_softcap", "activation.situ_linear_beta");
    c.logit_cap = (float) key("final_logit_softcapping");
    // the loop (Inkling-2-Mini): block_count counts the layer visits, the core's layers once a pass
    if (S.get(a + "num_loops")) c.n_pass = (int) key("num_loops");
    if (c.n_pass > 1) {
        c.core0 = (int) key("loop.core_start"), c.core1 = (int) key("loop.core_end"), c.rank = (int) key("loop.gate_rank");
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0)
            die("the looped core must start after the first block and span whole blocks");
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the pattern is a visit's; a layer's is its first visit's (the same in every pass)
        const auto* sp = S.get(a + "attention.sliding_window_pattern");
        if (!sp || (int) sp->items.size() != c.n_visit) die("sliding_window_pattern");
        for (int l = 0; l < c.n_layer; ++l)
            c.sliding.push_back(sp->items[l < c.core1 ? l : l + (c.n_pass - 1) * n_core].u != 0);
    }
    if (getenv("IK2_X_LOOPS") && c.n_pass > 1) {   // (after the file's pattern is read with the file's passes)
        c.n_pass = std::clamp(std::atoi(getenv("IK2_X_LOOPS")), 2, c.n_pass);
        c.n_visit = c.n_layer + (c.n_pass - 1) * n_core;
    }
    // (a row of an expert is whole blocks of its type: checked per tensor below; 64 covers NVFP4 and Q8_0)
    if (c.D != 128 || c.H % c.KV || c.C % 64 || c.F % 64) die("unexpected shapes");
    const int n_sliding = (int) std::count(c.sliding.begin(), c.sliding.end(), true);
    std::printf("maya-ik2: %d layers (%d sliding), %d experts (%d a token), width %d, vocab %d; %zu shards\n",
                c.n_layer, n_sliding, c.E, c.K, c.C, c.n_vocab, S.files.size());
    if (c.n_pass > 1) {
        std::printf("looped: layers %d .. %d run %d times - %d layer visits a token; message gates of rank %d\n", c.core0,
                    c.core1 - 1, c.n_pass, c.n_visit, c.rank);
        // if (n_gpu != 1) die("a looped model: one GPU so far (--gpus 1)");
        if (!draft_path.empty() && (c.C != 2304 || c.n_visit != 48)) die("--draft: a looped model other than Inkling-2-Mini");
    }
    if (getenv("IK2_POP_OUT")) g_pop.assign((size_t) c.n_layer * c.E, 0), g_pop_E = c.E;
    g_tp_F = c.F, g_tp_C = c.C;
    if (n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"))) {
        const double share = getenv("IK2_EP_SPLIT") ? std::atof(getenv("IK2_EP_SPLIT")) : 0.5;
        g_pop_E_ep = c.E;
        g_ep_own.assign((size_t) c.n_layer * c.E, 0);
        std::vector<uint64_t> cnt;
        if (const char* wf = getenv("IK2_WARM"); wf && *wf) {
            FILE* in = std::fopen(wf, "rb");
            int32_t hdr[2] = {0, 0};
            if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
                cnt.resize((size_t) c.n_layer * c.E);
                if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
            }
            if (in) std::fclose(in);
        }
        for (int l = 0; l < c.n_layer; ++l) {
            if (cnt.empty()) {
                for (int e = 0; e < c.E; ++e)
                    g_ep_own[(size_t) l * c.E + e] = ((uint32_t) (e * 2654435761u + l * 40503u) >> 8) % 10000 < share * 10000;
                continue;
            }
            std::vector<int> ord(c.E);
            for (int e = 0; e < c.E; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return cnt[(size_t) l * c.E + a] > cnt[(size_t) l * c.E + b]; });
            double got[2] = {0, 0};
            const double want[2] = {1.0 - share, share};
            for (int e : ord) {   // (the GPU furthest below its share takes the next most picked)
                const double v = (double) cnt[(size_t) l * c.E + e] + 1.0;
                const int d = got[0] / want[0] <= got[1] / want[1] ? 0 : 1;
                g_ep_own[(size_t) l * c.E + e] = (uint8_t) d;
                got[d] += v;
            }
        }
    }

    {
        int nd = 0;
        CU(cudaGetDeviceCount(&nd));
        if (n_gpu < 1 || n_gpu > nd) die("--gpus " + std::to_string(n_gpu) + ": " + std::to_string(nd) + " visible");
    }
    g_dev.resize(n_gpu);
    for (int d = 0; d < n_gpu; ++d) {
        CU(cudaSetDevice(d));
        CU(cudaStreamCreate(&g_dev[d].s));
        CU(cudaStreamCreate(&g_dev[d].cs));
        CU(cudaEventCreateWithFlags(&g_dev[d].ev, cudaEventDisableTiming));
        CB(cublasCreate(&g_dev[d].blas));
        CB(cublasSetStream(g_dev[d].blas, g_dev[d].s));
        CB(cublasSetMathMode(g_dev[d].blas, CUBLAS_DEFAULT_MATH));
    }
    g_ep = n_gpu == 2 && getenv("IK2_EP") && std::atoi(getenv("IK2_EP"));
    g_tp = n_gpu == 2 && !g_ep && getenv("IK2_TP") && std::atoi(getenv("IK2_TP"));
    if (dual()) {
        int p01 = 0, p10 = 0;
        CU(cudaDeviceCanAccessPeer(&p01, 0, 1));
        CU(cudaDeviceCanAccessPeer(&p10, 1, 0));
        if (p01 && p10) {
            CU(cudaSetDevice(0));
            CU(cudaDeviceEnablePeerAccess(1, 0));
            CU(cudaSetDevice(1));
            CU(cudaDeviceEnablePeerAccess(0, 0));
        }
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_ep_x, cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_cp[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_ep_cp[1], cudaEventDisableTiming));
        CU(cudaEventCreateWithFlags(&g_ep_done, cudaEventDisableTiming));
        CU(cudaSetDevice(0));
        CU(cudaEventCreateWithFlags(&g_tp_h[0], cudaEventDisableTiming));
        CU(cudaSetDevice(1));
        CU(cudaEventCreateWithFlags(&g_tp_h[1], cudaEventDisableTiming));
        std::printf("%s over 2 GPUs (peer access %s)\n", g_tp ? "experts tensor-parallel" : "expert parallel",
                    p01 && p10 ? "on" : "off: copies through the host");
    }
    use_dev(0);
    g_overlap = !getenv("IK2_OVERLAP") || std::atoi(getenv("IK2_OVERLAP"));
    for (auto& e : g_ring) CU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    // (off by default: on an RTX PRO 6000 node's Xeon 6737P an NVFP4 expert takes 0.73 ms on 7 threads against 0.33 ms
    //  over PCIe, and the lane measured 16.4 against 16.8 tok/s - IK2_CPU=1 to try it)
    if (!threads_set) {   // (the CPU lane's workers one a physical core, and the thread that drives the GPU: on a 6-core
                          //  i5-12500 the 7 measured best; a core's second hardware thread only shares its memory port)
        const int pc = physical_cores();
        if (pc > 0) threads = pc + 1;
        std::printf("threads: %d (%d physical cores + the main thread; --threads N sets them)\n", threads, pc);
    }
    if (getenv("IK2_CPU") && std::atoi(getenv("IK2_CPU")) && ik2::cpu::available() && threads > 1 && n_gpu == 1)
        g_pool = new ik2::cpu::Pool(threads - 1);
    if (getenv("IK2_CPU_Q8")) g_cpu_q8 = std::atoi(getenv("IK2_CPU_Q8")) != 0;
    g_x_cpu_take = getenv("IK2_X_CPU_TAKE") && std::atoi(getenv("IK2_X_CPU_TAKE"));
    g_x_skip_l0 = getenv("IK2_X_SKIP_L0") && std::atoi(getenv("IK2_X_SKIP_L0"));
    if (getenv("IK2_UP_MS")) {
        g_up_auto = std::string(getenv("IK2_UP_MS")) == "auto";
        if (!g_up_auto) g_t_up = std::atof(getenv("IK2_UP_MS")) * 1e-3;
    } else
        g_up_auto = true;   // (unset: timed at load, with the CPU lane - 0.36 ms was an RTX 4060's PCIe 4.0 x8)
    g_cpu_lazy = !getenv("IK2_CPU_LAZY") || std::atoi(getenv("IK2_CPU_LAZY"));
    g_lazy_cpu = getenv("IK2_LAZY_CPU") && std::atoi(getenv("IK2_LAZY_CPU"));
    g_lazy_max = getenv("IK2_LAZY_MAX") ? std::atoi(getenv("IK2_LAZY_MAX")) : 0;
    g_lazy_per = getenv("IK2_LAZY_PER") ? std::atoi(getenv("IK2_LAZY_PER")) : 0;
    g_lazy_fit = getenv("IK2_LAZY_FIT_MS") ? std::atof(getenv("IK2_LAZY_FIT_MS")) * 1e-3 : 0;
    // (IK2_LAZY_PICK: on unless set - round 3: faster on every task 1 workload, the deviation on code at the run-to-run level)
    g_lazy_pick = getenv("IK2_LAZY_PICK") ? std::atoi(getenv("IK2_LAZY_PICK")) != 0 : true;
    g_cpu_sum = getenv("IK2_CPU_SUM") ? std::clamp(std::atoi(getenv("IK2_CPU_SUM")), 0, 2) : 1;
    g_cpu_group = !getenv("IK2_CPU_GROUP") || std::atoi(getenv("IK2_CPU_GROUP"));
    g_win_observe = !getenv("IK2_WIN_OBSERVE") || std::atoi(getenv("IK2_WIN_OBSERVE"));
    g_rec_fused = !getenv("IK2_REC_FUSED") || std::atoi(getenv("IK2_REC_FUSED"));
    g_win_fixed = getenv("IK2_WIN_FIXED") && std::atoi(getenv("IK2_WIN_FIXED"));
    g_suffix_alt = getenv("IK2_SUFFIX_ALT") && std::atoi(getenv("IK2_SUFFIX_ALT"));
    g_x_cache_bias = getenv("IK2_X_CACHE_BIAS") ? (float) std::atof(getenv("IK2_X_CACHE_BIAS")) : 0.0f;
    g_lazy_after = getenv("IK2_LAZY_AFTER") && std::atoi(getenv("IK2_LAZY_AFTER"));
    g_x_miss_skip = getenv("IK2_X_MISS_SKIP") ? std::clamp((float) std::atof(getenv("IK2_X_MISS_SKIP")), 0.0f, 0.12f) : 0.0f;
    if (getenv("IK2_LAZY_STREAM") && std::atoi(getenv("IK2_LAZY_STREAM")) && n_gpu == 1) {
        int lo = 0, hi = 0;
        CU(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CU(cudaStreamCreateWithPriority(&g_ls, cudaStreamNonBlocking, lo));
    }
    if (n_gpu > 1 && getenv("IK2_DENSE")) die("IK2_DENSE with --gpus > 1");

    // Do the experts all fit in VRAM beside the dense weights and the K / V cache (Inkling-2-Mini's 14.7 GiB on a 24 GB
    // card)?  Then they all stay there: the dense weights are kept as the GGUF's blocks unless IK2_DENSE says otherwise
    // (half an FP16 copy's bytes, a token's products straight over them) and tokens take the resident path
    // (IK2_FAST=0: off; IK2_GRAPH=0: its launches one by one instead of a CUDA graph a token).
    g_graph = !(getenv("IK2_GRAPH") && !std::atoi(getenv("IK2_GRAPH")));
    g_block = !(getenv("IK2_BLOCK") && !std::atoi(getenv("IK2_BLOCK")));
    g_attn_mma = c.D == 128 && c.H / c.KV <= 8 ? (getenv("IK2_ATTN_MMA") ? std::atoi(getenv("IK2_ATTN_MMA")) : 1) : 0;
    g_mma_split = k::attn_decode_mma_blocks(c.KV);
    if (g_parallel > 1 && n_gpu > 1) die("--parallel > 1 requires --gpus 1");
    if (n_gpu == 1 && getenv("IK2_KV_MANAGED") && atoi(getenv("IK2_KV_MANAGED"))) {
        if (g_parallel > 1) die("--parallel > 1 is not supported with IK2_KV_MANAGED");
        int concurrent = 0;
        CU(cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, 0));
        if (!concurrent) die("IK2_KV_MANAGED requires concurrent managed memory");
        g_kv_managed = true;
        std::printf("global KV: on-demand managed pages, sliding KV in VRAM\n");
    }
    if (n_gpu == 1 && !g_pool) {
        size_t exp_b = 0, dense_b = 0, kv_b = 0;
        for (const auto& kv : S.by_name) {
            const auto& t = *kv.second.second;
            if (!k::block_values((int) t.type)) continue;
            if (t.name.find("_exps.weight") != std::string::npos) exp_b += tensor_bytes(t);
            else if (t.name != "token_embd.weight") dense_b += tensor_bytes(t);
        }
        const size_t global_cap = g_parallel > 1
            ? (size_t) ((ctx + k::kKvPageSize - 1) / k::kKvPageSize) * k::kKvPageSize
            : (size_t) ctx;
        for (int l = 0; l < c.n_layer; ++l) {
            const size_t cap = c.sliding[l] ? (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock)) : global_cap;
            const size_t mult = c.sliding[l] ? (size_t) g_parallel : 1;
            if (!g_kv_managed || c.sliding[l])
                kv_b += mult * (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * cap * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
        }
        size_t fr0 = 0, tot0 = 0;
        CU(cudaMemGetInfo(&fr0, &tot0));
        const size_t reserve = (size_t) 3 << 29;   // (the work buffers and a quarter of a GiB of room: 1.5 GiB)
        // the drafter (--draft, loaded before the expert cache): its weights as FP16 (the file's BF16 bytes), its
        // global layer's FP16 K / V for IK2_DRAFT_CTX positions (default the context), its windowed layers' F32 rings
        // and its work buffers - left out, a context that fit without it pushed experts out of VRAM with it
        size_t draft_b = 0, draft_tok = 0;
        if (!draft_path.empty()) {
            if (FILE* df = std::fopen(draft_path.c_str(), "rb")) {
                std::fseek(df, 0, SEEK_END);
                draft_b = (size_t) std::max<long>(0, std::ftell(df));
                std::fclose(df);
            }
            const int want = getenv("IK2_DRAFT_CTX") ? std::atoi(getenv("IK2_DRAFT_CTX")) : 0;
            // (a position of the global layer: K and V in FP16, or FP8 with IK2_DRAFT_KV=fp8)
            const bool d8 = getenv("IK2_DRAFT_KV") && std::string(getenv("IK2_DRAFT_KV")) == "fp8";
            const size_t per = (size_t) c.KV * c.D * 2 * (d8 ? 1 : 2);
            if (want > 0) draft_b += (size_t) std::min(ctx, std::max(want, 2048)) * per;
            else draft_tok = per;                             // (the whole context: grows with it)
            draft_b += (size_t) 2 * std::min(ctx, 2048) * c.KV * c.D * 8 + ((size_t) 256 << 20);
        }
        size_t kv_tok = 0, kv_fixed = 0;   // (the K / V bytes a context position costs, and those that do not grow)
        for (int l = 0; l < c.n_layer; ++l) {
            if (g_kv_managed && !c.sliding[l]) continue;
            const size_t visit = (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
            if (c.sliding[l])
                kv_fixed += (size_t) g_parallel * visit * (size_t) std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock));
            else kv_tok += visit;
        }
        size_t par_fixed = 0;   // (--parallel > 1: extra slots' conv histories and multi-slot CUDA graphs)
        if (g_parallel > 1) {
            const size_t conv_slot = (size_t) c.n_visit * 3 * (2 * (size_t) c.KV * c.D + 2 * (size_t) c.C) * 4;
            par_fixed = (size_t) (g_parallel - 1) * (conv_slot + (g_graph ? (48ULL << 20) : 0));
        }
        const bool fits = exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve <= fr0 &&
                          exp_b <= (size_t) (cache_gb * 1073741824.0);
        if (fits && !getenv("IK2_DENSE")) g_dense_q8 = true;
        g_fast_want = fits && g_dense_q8 && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")));
        stage_cold = getenv("IK2_STAGE_COLD") && atoi(getenv("IK2_STAGE_COLD"));
        g_managed_experts = g_fast_want && g_kv_managed && getenv("IK2_TIER") && atoi(getenv("IK2_TIER"));
        std::printf("experts %.1f GiB, dense weights %.1f GiB as blocks, K / V cache %.1f GiB%s, %.1f GiB free: %s\n",
                    exp_b / 1073741824.0, dense_b / 1073741824.0, kv_b / 1073741824.0,
                    draft_path.empty() ? "" : (", the drafter " + fmt_gib(draft_b + (size_t) ctx * draft_tok)).c_str(),
                    fr0 / 1073741824.0, fits ? "every expert stays in VRAM" : "the experts in host memory, a cache of them in VRAM");
        if (!fits && exp_b <= (size_t) (cache_gb * 1073741824.0) && !(getenv("IK2_FAST") && !std::atoi(getenv("IK2_FAST")))) {
            // the largest context (a multiple of 4096) that would keep every expert in VRAM, if any
            // (half a GiB more than the estimate: what the dense weights, the work buffers and the drafter take in the
            //  end ran up to a quarter of a GiB past it on a 3090 with another process holding 1 GB of it)
            const size_t fixed = exp_b + dense_b + kv_fixed + par_fixed + draft_b + reserve + ((size_t) 1 << 29), per = kv_tok + draft_tok;
            const long fit_ctx = fr0 > fixed && per ? (long) ((fr0 - fixed) / per) / 4096 * 4096 : 0;
            char m[400];
            if (fit_ctx >= 4096)
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free, %.1f GiB needed: the experts stay in host memory and "
                              "decode runs at about half speed. --max-context %ld or lower keeps them all in VRAM",
                              fr0 / 1073741824.0, (exp_b + dense_b + kv_b + par_fixed + draft_b + (size_t) ctx * draft_tok + reserve) /
                              1073741824.0, fit_ctx);
            else
                std::snprintf(m, sizeof m, "%.1f GiB of VRAM free: too little to keep every expert in VRAM at any "
                              "context; the experts stay in host memory and decode runs at about half speed",
                              fr0 / 1073741824.0);
            note(m);
            g_fit_hint = m;
        }
    }

    // (the cache path's defaults - g_fast_want known: the resident path keeps its own)
    if (!getenv("IK2_SUFFIX_ALT")) g_suffix_alt = !g_fast_want;   // (IK2_SUFFIX_ALT: on unless set)
    if (!g_tok_merge_set && !g_fast_want && g_dense_q8) g_tok_merge = 31, g_tok_on = true;   // (IK2_TOK_MERGE)
    // (IK2_TOK_MMA: 1 unless set - and unless IK2_TOK_MERGE=0 is: that is the way back to run_layer_attn as before)
    if (!g_tok_mma_set && !g_fast_want && g_dense_q8 && !(g_tok_merge_set && g_tok_merge == 0)) g_tok_mma = 1, g_tok_on = true;
    // the dense weights
    const double t_dense = now();
    const size_t C = c.C, HD = (size_t) c.H * c.D, KD = (size_t) c.KV * c.D;
    M.L.resize(c.n_layer);
    // two layouts: llama.cpp PR #32187's (ref/inkling2.py's: the short convs folded, gate and up apart) and unsloth's
    // "GGUF_shard_rewrite" one that llama.cpp's master reads (names of its own, the convs' residual and scale outside
    // their weights, gate and up fused - gate's rows first - with one scale): the second's folded here as it loads
    const bool rw = S.info("blk.0.ffn_gate_up_exps.weight") != nullptr;
    auto nm = [&](const std::string& b, const char* old_name) -> std::string {
        static const std::map<std::string, std::string> m = {
            {"attn_r.weight", "attn_rel.weight"}, {"attn_r_clip.weight", "attn_rel_clip.weight"},
            {"attn_rel_proj.weight", "attn_rel_bias.weight"}, {"attn_res_score.weight", "attn_res_query.weight"},
            {"ffn_res_score.weight", "ffn_res_query.weight"}, {"output_res_score.weight", "output_res_query.weight"},
            {"attn_q_in_norm.weight", "attn_q_inp_norm.weight"}, {"attn_k_in_norm.weight", "attn_k_inp_norm.weight"},
            {"attn_v_in_norm.weight", "attn_v_inp_norm.weight"}, {"shortconv_k.weight", "attn_k_conv.weight"},
            {"shortconv_v.weight", "attn_v_conv.weight"}, {"shortconv_attn.weight", "attn_post_conv.weight"},
            {"shortconv_mlp.weight", "ffn_post_conv.weight"}, {"shortconv_k_dyn.weight", "attn_k_conv_proj.weight"},
            {"shortconv_v_dyn.weight", "attn_v_conv_proj.weight"}};
        auto it = m.find(old_name);
        return b + (rw && it != m.end() ? it->second : std::string(old_name));
    };
    // a conv's weights [C'][4] with the residual (tap 3: the current token) and the output scale folded in
    auto conv_w = [&](const std::string& b, const char* n, size_t Cc, bool dynamic) -> float* {
        auto w = host_f32(S, nm(b, n), Cc * 4);
        if (rw) {
            const float sc = 1.0f / std::sqrt((float) ((dynamic ? 2 : 1) * 4 + 1));
            for (size_t i = 0; i < Cc; ++i) {
                for (int j = 0; j < 4; ++j) w[i * 4 + j] *= sc;
                w[i * 4 + 3] += sc;
            }
        }
        return dev_f32(w);
    };
    auto dyn_host = [&](const std::string& b, const char* n) -> std::vector<float> {
        auto w = host_f32(S, nm(b, n), (size_t) c.KV * 4 * C);
        if (rw)
            for (auto& x : w) x *= 1.0f / std::sqrt(9.0f);
        return w;
    };
    std::printf("layout: %s\n", rw ? "unsloth's GGUF_shard_rewrite (llama.cpp master)" : "llama.cpp PR #32187");
    struct ExpJob {
        int l;
        std::string name;   // a tensor read whole into pinned memory
        std::vector<int> roles;
    };
    std::vector<ExpJob> exp_jobs;
    size_t host_total = 0;
    M.embd_norm = load_f32(S, "token_embd_norm.weight", C);   // (on GPU 0, where the embedding rows go)
    std::vector<float> lp_q, lp_kv;   // a looped core's message queries, [2 n_core][C] each
    std::vector<float> lp_all;
    if (c.n_pass > 1) {
        lp_q = host_f32(S, "loop_res_query.weight", (size_t) 2 * n_core * C);
        lp_kv = host_f32(S, "loop_kv_res_query.weight", (size_t) 2 * n_core * C);
    }
    for (int l = 0; l < c.n_layer; ++l) {
        Layer& Ly = M.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Ly.dev = dual() ? 0 : l * n_gpu / c.n_layer;
        use_dev(Ly.dev);
        Ly.sliding = c.sliding[l];
        // (IK2_DENSE4=attn|all: this layer's attention matrices as NVFP4 - every layer, or IK2_DENSE4_LAYERS's, e.g.
        //  "0-4,18-23": a layer's error and bytes are not alike - the looped ones run three times a token)
        const bool a4 = (g_dense4 & 2) && d4_layer(l);
        auto sink_v = host_f32(S, b + "attn_sink_proj.weight", (size_t) c.H * C);
        if (Ly.sliding) {
            std::vector<MatPart> qkv_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {b + "attn_k.weight", (int) KD, {}},
                {b + "attn_v.weight", (int) KD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            if (!g_dense_q8) {
                qkv_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqkvrg = load_fused_f16(S, qkv_parts, (int) C);
            } else {
                if (!try_load_fused_raw(S, qkv_parts, (int) C, Ly.wqkvrg, a4)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C);
                    Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.sink16 = dev_f16(sink_v);
            }
        } else {
            std::vector<MatPart> qrg_parts = {
                {b + "attn_q.weight", (int) HD, {}},
                {nm(b, "attn_r.weight"), c.H * c.d_rel, {}},
                {b + "attn_gate.weight", (int) HD, {}},
            };
            auto kd_v = dyn_host(b, "shortconv_k_dyn.weight");
            auto vd_v = dyn_host(b, "shortconv_v_dyn.weight");
            if (!g_dense_q8) {
                qrg_parts.push_back({"", c.H, std::move(sink_v)});
                Ly.wqrg = load_fused_f16(S, qrg_parts, (int) C);
                Ly.wk_dyn = load_fused_f16(S, {{b + "attn_k.weight", (int) KD, {}}, {"", c.KV * 4, std::move(kd_v)}},
                                           (int) C);
                Ly.wv_dyn = load_fused_f16(S, {{b + "attn_v.weight", (int) KD, {}}, {"", c.KV * 4, std::move(vd_v)}},
                                           (int) C);
            } else {
                if (!try_load_fused_raw(S, qrg_parts, (int) C, Ly.wqrg, a4)) {
                    Ly.wq = load_mat(S, b + "attn_q.weight", (int) HD, (int) C);
                    Ly.wr = load_mat(S, nm(b, "attn_r.weight"), c.H * c.d_rel, (int) C);
                    Ly.wgate = load_mat(S, b + "attn_gate.weight", (int) HD, (int) C);
                }
                Ly.wk = load_mat(S, b + "attn_k.weight", (int) KD, (int) C, a4);
                Ly.wv = load_mat(S, b + "attn_v.weight", (int) KD, (int) C, a4);
                Ly.sink16 = dev_f16(sink_v);
                Ly.sc_k_dyn16 = dev_f16(kd_v);
                Ly.sc_v_dyn16 = dev_f16(vd_v);
            }
        }
        // (IK2_DENSE4_KEEP_O=1: attn_output stays the file's Q8_0 - the largest share of the NVFP4 error, a quarter of
        //  the attention's bytes)
        static const bool keep_o = getenv("IK2_DENSE4_KEEP_O") && atoi(getenv("IK2_DENSE4_KEEP_O"));
        Ly.wo = load_mat(S, b + "attn_output.weight", (int) C, (int) HD, a4 && !keep_o);
        Ly.router16 = load_f16(S, b + "ffn_gate_inp.weight", (size_t) c.E * C);
        Ly.probs_b = load_f32(S, b + "exp_probs_b.bias", c.E);
        Ly.ffn_norm = load_f32(S, b + "ffn_norm.weight", C);
        if (Ly.sliding) {
            Ly.attn_norm = load_f32(S, b + "attn_norm.weight", C);
        } else {
            Ly.q_in_norm = load_f32(S, nm(b, "attn_q_in_norm.weight"), C);
            Ly.k_in_norm = load_f32(S, nm(b, "attn_k_in_norm.weight"), C);
            Ly.v_in_norm = load_f32(S, nm(b, "attn_v_in_norm.weight"), C);
        }
        Ly.q_clip = load_f32(S, b + "attn_q_clip.weight", HD);
        Ly.r_clip = load_f32(S, nm(b, "attn_r_clip.weight"), (size_t) c.H * c.d_rel);
        {   // [extent][d_rel]: PR #32187's attn_rel_proj is [d_rel][extent], the rewrite's attn_rel_bias already this
            const int ext = Ly.sliding ? c.extent_swa : c.extent;
            const auto v = host_f32(S, nm(b, "attn_rel_proj.weight"), (size_t) ext * c.d_rel);
            std::vector<float> t(v.size());
            if (rw) {
                t = v;
            } else {
                for (int r = 0; r < c.d_rel; ++r)
                    for (int e = 0; e < ext; ++e) t[(size_t) e * c.d_rel + r] = v[(size_t) r * ext + e];
            }
            Ly.rel_proj = dev_f32(t);
        }
        if (l > 0) {
            const std::string rn = nm(b, "attn_res_score.weight");
            const auto* ti = S.info(rn);
            if (!ti) die(rn);
            Ly.n_res_q = (int) (ti->elements() / C);
            Ly.res_score = load_f32(S, rn, (size_t) Ly.n_res_q * C);
        }
        Ly.ffn_res_score = load_f32(S, nm(b, "ffn_res_score.weight"), C);
        Ly.sc_k = conv_w(b, "shortconv_k.weight", KD, !Ly.sliding);
        Ly.sc_v = conv_w(b, "shortconv_v.weight", KD, !Ly.sliding);
        Ly.sc_attn = conv_w(b, "shortconv_attn.weight", C, false);
        Ly.sc_mlp = conv_w(b, "shortconv_mlp.weight", C, false);
        // the experts: (role tensor, its roles); a fused gate_up is gate's F rows then up's, an expert's 2 F rows
        std::vector<std::pair<std::string, std::vector<int>>> parts;
        if (rw) parts = {{"gate_up", {0, 1}}, {"down", {2}}};
        else parts = {{"gate", {0}}, {"up", {1}}, {"down", {2}}};
        for (const auto& pr : parts) {
            const std::string n = b + "ffn_" + pr.first + "_exps.weight";
            const auto* ti = S.info(n);
            if (!ti) die("no " + n);
            const int nr = (int) pr.second.size();
            if (ti->elements() != (uint64_t) c.E * c.F * C * nr) die(n + ": shape");
            if (!k::block_values((int) ti->type)) die(n + ": type " + ti->type_name() + " not decoded here");
            if (C % k::block_values((int) ti->type) || c.F % k::block_values((int) ti->type))
                die(n + ": a row is not whole " + ti->type_name() + " blocks");
            const size_t per = tensor_bytes(*ti) / c.E;
            std::vector<float> sc;
            const std::string sn = b + "ffn_" + pr.first + "_exps.scale";
            if (S.info(sn)) sc = host_f32(S, sn, c.E);
            else if (ti->type == k::kNVFP4) die(n + ": NVFP4 without its .scale");
            for (int i = 0; i < nr; ++i) {
                const int r = pr.second[i];
                Ly.ty[r] = (int) ti->type;
                Ly.eb[r] = per / nr;
                Ly.stride[r] = per;
                Ly.scale[r] = sc;
            }
            host_total += tensor_bytes(*ti);
            exp_jobs.push_back({l, n, pr.second});
        }
        if (c.n_pass > 1 && l >= c.core0 && l < c.core1) {   // the core: its later passes' message gates and queries
            static const char* mod[4] = {"attn", "k", "v", "mlp"};
            for (int m = 0; m < 4; ++m) {
                const std::string p = b + "loop_" + mod[m] + "_";
                // (the cache path's token path too, IK2_TOK_MERGE & 16)
                const bool compact =
                    (g_fast_want && getenv("IK2_GATE_BF16") && atoi(getenv("IK2_GATE_BF16"))) || (g_tok_merge & 16);
                const auto down = host_f32(S, p + "down.weight", (size_t)c.rank * 2 * C);
                Ly.lp_down[m] = dev_f32(down);
                if (compact) Ly.lp_bf[m][0] = exact_bf16(down);
                for (int fg = 0; fg < 2; ++fg) {   // (the file's [C][rank] by rank, [rank][C]: k::loop_gate's layout)
                    const auto w = host_f32(S, p + (fg ? "gain.weight" : "forget.weight"), C * c.rank);
                    std::vector<float> t(w.size());
                    for (size_t ch = 0; ch < C; ++ch)
                        for (int r = 0; r < c.rank; ++r) t[(size_t) r * C + ch] = w[ch * c.rank + r];
                    (fg ? Ly.lp_gain[m] : Ly.lp_forget[m]) = dev_f32(t);
                    if (compact) Ly.lp_bf[m][fg + 1] = exact_bf16(t);
                }
            }
            // loop_res_query: rows 2 i (q's) and 2 i + 1 (the MoE's) of core layer i; loop_kv_res_query: k's and v's
            const size_t i = (size_t) (l - c.core0);
            std::vector<float> q(4 * C);
            std::memcpy(q.data(), lp_q.data() + 2 * i * C, C * 4);
            std::memcpy(q.data() + C, lp_kv.data() + 2 * i * C, C * 4);
            std::memcpy(q.data() + 2 * C, lp_kv.data() + (2 * i + 1) * C, C * 4);
            std::memcpy(q.data() + 3 * C, lp_q.data() + (2 * i + 1) * C, C * 4);
            Ly.lp_query = dev_f32(q);
            lp_all.insert(lp_all.end(), q.begin(), q.end());
            if (l == c.core1 - 1) M.lp_query_all = dev_f32(lp_all);
        }
    }
    // the visits of a token and their state (FP8 E4M3 or FP16 KV; sliding layers ring-buffered in both CLI and --serve)
    if (g_parallel > 1) {
        use_dev(0);
        g_kv_max_pages = (ctx + k::kKvPageSize - 1) / k::kKvPageSize;
        g_kv_total_pages = g_kv_max_pages;
        g_kv_pt_d = dalloc<int>((size_t) g_parallel * g_kv_max_pages);
        CU(cudaMemset(g_kv_pt_d, 0, (size_t) g_parallel * g_kv_max_pages * sizeof(int)));
    }
    M.V.resize(c.n_visit);
    for (int v = 0; v < c.n_visit; ++v) {
        Visit& Vi = M.V[v];
        if (c.n_pass == 1 || v < c.core0) Vi.l = v;
        else if (v < c.core0 + c.n_pass * n_core) Vi.l = c.core0 + (v - c.core0) % n_core, Vi.pass = (v - c.core0) / n_core;
        else Vi.l = v - (c.n_pass - 1) * n_core;
        const Layer& Ly = M.L[Vi.l];
        use_dev(Ly.dev);
        Vi.kv_cap = Ly.sliding ? std::min(ctx, c.window + std::max(chunk, ik2::draft::kBlock))
                               : (g_parallel > 1 ? g_kv_total_pages * k::kKvPageSize : ctx);
        const size_t kv_rows = Ly.sliding ? (size_t) g_parallel * Vi.kv_cap : (size_t) Vi.kv_cap;
        if (g_kv_fp8) {
            Vi.kc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
            Vi.vc8 = kv_alloc<uint8_t>(kv_rows * KD, Ly.sliding);
        } else {
            Vi.kc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
            Vi.vc = kv_alloc<uint16_t>(kv_rows * KD, Ly.sliding);
        }
        Vi.h_k = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_v = dalloc<float>((size_t) g_parallel * 3 * KD);
        Vi.h_attn = dalloc<float>((size_t) g_parallel * 3 * C);
        Vi.h_mlp = dalloc<float>((size_t) g_parallel * 3 * C);
    }
    c.n_rows = (int) (S.info("output.weight")->elements() / C);
    M.out_w = load_mat(S, "output.weight", c.n_rows, (int) C, g_dense4 & 1);
    if (getenv("IK2_HEAD_EXACT") && std::atoi(getenv("IK2_HEAD_EXACT")) > 0) {
        const auto* t = S.info("output.weight");
        if (!t || t->type != 8 || C % 32) die("IK2_HEAD_EXACT: the head is not Q8_0 in the file");
        if (!g_dense_q8) die("IK2_HEAD_EXACT needs IK2_DENSE=q8 (the head's FP32 input rows)");
        // (the candidates are its N largest and the kCandK after them: at most kCandCap in all, with room for the
        //  bins' overshoot - past it a row comes as its logits)
        g_head_exact = std::atoi(getenv("IK2_HEAD_EXACT"));
        if (g_head_exact > kCandCap - 2 * kCandK) {
            note("IK2_HEAD_EXACT=" + std::to_string(g_head_exact) + " is more than the candidates hold: " +
                 std::to_string(kCandCap - 2 * kCandK));
            g_head_exact = kCandCap - 2 * kCandK;
        }
        g_head_q8 = S.data("output.weight");
        CU(cudaHostAlloc(&g_head_x, (size_t) 16 * C * 4, cudaHostAllocPortable));
        std::printf("IK2_HEAD_EXACT: a row's %d largest logits from the file's Q8_0 head on the CPU\n", g_head_exact);
    }
    if (!g_dense4_note.empty()) std::printf("%s\n", g_dense4_note.c_str());
    if (g_dense_q8) {   // (a layer's largest; the head's logits go a token at a time over its blocks)
        g_w16_n = (2 * HD + 2 * KD + (size_t) c.H * c.d_rel) * C;
        g_w16 = dalloc<uint16_t>(g_w16_n);
    }
    M.out_norm = load_f32(S, "output_norm.weight", C);
    M.out_res_score = load_f32(S, rw ? "output_res_query.weight" : "output_res_score.weight", C);
    M.embd = S.data("token_embd.weight");
    M.embd_type = (int) S.info("token_embd.weight")->type;
    if (!k::block_values(M.embd_type)) die("token_embd's type");
    if (g_stage) cudaFree(g_stage), g_stage = nullptr, g_stage_bytes = 0;
    {
        size_t kv_bytes = 0;
        for (const auto& Vi : M.V) {
            const size_t mult = M.L[Vi.l].sliding ? (size_t) g_parallel : 1;
            kv_bytes += mult * (size_t) Vi.kv_cap * KD * (g_kv_fp8 ? 1 : 2) * 2;
        }
        if (g_parallel > 1)
            std::printf("kv cache: %s (%.2f GiB across %d layer%s, parallel=%d, paged global pool=%d pages x %d)\n",
                        g_kv_fp8 ? "FP8 E4M3" : "FP16", kv_bytes / 1073741824.0, c.n_visit,
                        c.n_pass > 1 ? " visits" : "s", g_parallel, g_kv_total_pages, k::kKvPageSize);
        else
            std::printf("kv cache: %s (%.2f GiB across %d layer%s)\n", g_kv_fp8 ? "FP8 E4M3" : "FP16",
                        kv_bytes / 1073741824.0, c.n_visit, c.n_pass > 1 ? " visits" : "s");
        std::fflush(stdout);
    }
    size_t fr = 0, tot = 0;
    for (int d = 0; d < n_gpu; ++d) {
        use_dev(d);
        CU(cudaMemGetInfo(&fr, &tot));
        std::printf("dense weights in VRAM: %.1f s; GPU %d: %.1f GiB of %.1f free\n", now() - t_dense, d,
                    fr / 1073741824.0, tot / 1073741824.0);
        std::fflush(stdout);
    }

    // the experts into pinned host memory: the allocations, then the reads, several files at once.  IK2_HOST=mmap:
    // read where the files are mapped instead (pageable: slower copies, no 323 GiB of host memory - for several
    // GPUs whose caches hold most of the experts)
    const double t_host = now();
    Pinned pin;
    double t_alloc = 0;
    // (the resident path keeps every expert in VRAM, so no pinned host copy is needed: the experts go from where the
    //  files are mapped straight to their slots, and stay in the page cache for the next load - IK2_HOST=pinned: as
    //  for the other models)
    const bool host_mmap = getenv("IK2_HOST") ? std::string(getenv("IK2_HOST")) == "mmap" : g_fast_want;
    if (host_mmap) {
        if (g_pool) die("IK2_HOST=mmap with the CPU lane");
        for (const auto& J : exp_jobs) {
            Layer& Ly = M.L[J.l];
            const uint8_t* p = S.data(J.name);
            for (size_t i = 0; i < J.roles.size(); ++i) Ly.host[J.roles[i]] = p + i * Ly.eb[J.roles[i]];
            {   // (read ahead: a cold file otherwise comes in a page fault at a time)
                const size_t pg = 4096, a0 = (size_t) p & ~(pg - 1);
                const size_t len = (size_t) p - a0 + tensor_bytes(*S.info(J.name));
#ifdef _WIN32
                WIN32_MEMORY_RANGE_ENTRY entry{(void*) a0, len};
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#else
                ::madvise((void*) a0, len, MADV_WILLNEED);
#endif
            }
        }
        std::printf("experts: read where the files are mapped (IK2_HOST=mmap)\n");
        std::fflush(stdout);
    } else {
        // Pinned host memory: anonymous mappings read into and then registered with CUDA, a layer as soon as its
        // reads are done (323 GiB in ~60 s from VAST); IK2_ALLOC=hostalloc: cudaHostAlloc instead, which pins at
        // ~3 GiB/s (the driver serializes it; 110-190 s)
        bool use_mmap_reg = !(getenv("IK2_ALLOC") && std::string(getenv("IK2_ALLOC")) == "hostalloc");
        if (use_mmap_reg) {
            const size_t probe_bytes = 2ULL << 20;
            void* mp = ik2_anon_alloc(probe_bytes);
            if (!mp) {
                use_mmap_reg = false;
            } else {
                *((volatile uint8_t*) mp) = 0;
                if (cudaHostRegister(mp, probe_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                    cudaGetLastError();
                    use_mmap_reg = false;
                } else {
                    CU(cudaHostUnregister(mp));
                }
                ik2_anon_free(mp, probe_bytes);
            }
        }
        pin.blocks.resize(c.n_layer);
        if (use_mmap_reg) {
            for (int l = 0; l < c.n_layer; ++l) {
                const Layer& Ly = M.L[l];
                const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
                const size_t layer_bytes = (size_t) c.E * slot_bytes;
                void* p = ik2_anon_alloc(layer_bytes);
                if (!p) {
                    for (int k = 0; k < l; ++k) ik2_anon_free(pin.blocks[k].ptr, pin.blocks[k].bytes);
                    pin.blocks.assign(c.n_layer, {});
                    use_mmap_reg = false;
                    break;
                }
                pin.blocks[l] = {p, layer_bytes, true, false};
            }
        }
        // (pinned: the allocations and the reads overlap - a layer's reads start as soon as its buffer exists;
        // IK2_ALLOC_THREADS threads allocate, default 1)
        std::vector<std::atomic<int>> ready(c.n_layer);
        for (auto& r : ready) r.store(use_mmap_reg ? 1 : 0);
        for (int l = 0; l < c.n_layer; ++l) {
            Layer& Ly = M.L[l];
            const size_t slot_bytes = Ly.eb[0] + Ly.eb[1] + Ly.eb[2];
            Ly.host_contig = true;
            Ly.slot_bytes = slot_bytes;
            Ly.stride[0] = Ly.stride[1] = Ly.stride[2] = slot_bytes;
        }
        std::vector<std::thread> alloc_th;
        std::atomic<int> next_alloc{0};
        double t_alloc_end = 0;
        std::atomic<int> alloc_left{use_mmap_reg ? 0 : c.n_layer};
        if (!use_mmap_reg) {
            const int na = std::max(1, getenv("IK2_ALLOC_THREADS") ? std::atoi(getenv("IK2_ALLOC_THREADS")) : 1);
            for (int t = 0; t < na; ++t)
                alloc_th.emplace_back([&]() {
                    for (;;) {
                        const int l = next_alloc++;
                        if (l >= c.n_layer) return;
                        const size_t layer_bytes = (size_t) c.E * M.L[l].slot_bytes;
                        void* p = nullptr;
                        CU(cudaHostAlloc(&p, layer_bytes, cudaHostAllocPortable));
                        pin.blocks[l] = {p, layer_bytes, false, false};
                        ready[l].store(1, std::memory_order_release);
                        if (--alloc_left == 0) t_alloc_end = now();
                    }
                });
        }
        auto wait_layer = [&](int l) {
            while (!ready[l].load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            Layer& Ly = M.L[l];
            uint8_t* buf = (uint8_t*) pin.blocks[l].ptr;
            Ly.host[0] = buf;
            Ly.host[1] = buf + Ly.eb[0];
            Ly.host[2] = buf + Ly.eb[0] + Ly.eb[1];
        };
        std::vector<std::atomic<int>> jobs_left(c.n_layer);
        for (auto& v : jobs_left) v.store(0);
        for (const auto& J : exp_jobs) ++jobs_left[J.l];
        std::mutex reg_m;
        std::condition_variable reg_cv;
        std::deque<int> reg_q;
        int reg_fail = 0;
        std::thread reg_th;
        if (use_mmap_reg)
            reg_th = std::thread([&]() {   // registers each layer once its reads are done, while the others are read
                for (int done = 0; done < c.n_layer; ++done) {
                    int l;
                    {
                        std::unique_lock<std::mutex> lk(reg_m);
                        reg_cv.wait(lk, [&] { return !reg_q.empty(); });
                        l = reg_q.front();
                        reg_q.pop_front();
                    }
                    if (cudaHostRegister(pin.blocks[l].ptr, pin.blocks[l].bytes, cudaHostRegisterPortable) == cudaSuccess)
                        pin.blocks[l].registered = true;
                    else
                        cudaGetLastError(), ++reg_fail;
                }
            });
        auto layer_read = [&](int l) {
            if (!use_mmap_reg) return;
            {
                std::lock_guard<std::mutex> lk(reg_m);
                reg_q.push_back(l);
            }
            reg_cv.notify_one();
        };
        for (int l = 0; l < c.n_layer; ++l)
            if (jobs_left[l].load() == 0) layer_read(l);
        std::vector<std::thread> th;
        std::atomic<int> next{0};
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&]() {
                for (;;) {
                    const int j = next++;
                    if (j >= (int) exp_jobs.size()) return;
                    const auto& J = exp_jobs[j];
                    wait_layer(J.l);
                    const Layer& Ly = M.L[J.l];
                    const size_t role_off = J.roles[0] == 0 ? 0 : (J.roles[0] == 1 ? Ly.eb[0] : Ly.eb[0] + Ly.eb[1]);
                    const size_t exp_bytes = tensor_bytes(*S.info(J.name)) / c.E;
                    uint8_t* dst = (uint8_t*) pin.blocks[J.l].ptr + role_off;
                    read_into_strided(S.paths[S.file_of(J.name)], S.file_offset(J.name), c.E, exp_bytes,
                                      Ly.slot_bytes, dst);
                    if (--jobs_left[J.l] == 0) layer_read(J.l);
                }
            });
        for (auto& t : alloc_th) t.join();
        for (auto& t : th) t.join();
        for (int l = 0; l < c.n_layer; ++l) wait_layer(l);   // (host[] of layers no job read)
        t_alloc = (use_mmap_reg ? 0.0 : t_alloc_end - t_host);
        const double t_read = now() - t_host - t_alloc;   // (the reads left after the last allocation)
        double t_pin = 0;
        if (use_mmap_reg) {
            const double tp0 = now();
            reg_th.join();   // (the layers read last are still registering)
            t_pin = now() - tp0;
            if (reg_fail > 0)
                std::fprintf(stderr, "maya-ik2: warning: cudaHostRegister failed on %d layers (running pageable)\n",
                             reg_fail);
        }
        if (use_mmap_reg) {
            std::printf("experts in pinned (mmap+register) memory: %.1f GiB; allocating %.1f s, reading %.1f s "
                        "(%.2f GiB/s), pinning %.1f s\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read, t_pin);
        } else {
            std::printf("experts in pinned memory: %.1f GiB; allocating %.1f s, reading %.1f s (%.2f GiB/s)\n",
                        host_total / 1073741824.0, t_alloc, t_read, host_total / 1073741824.0 / t_read);
        }
        std::fflush(stdout);
    }

    // the drafter (before the expert cache takes what VRAM is left)
    ik2::draft::Drafter* drafter = nullptr;
    uint16_t* draft_head = M.out_w.f16;
    if (!draft_path.empty()) {
        if (n_gpu != 1) die("--draft: one GPU only so far");
        if (!draft_head && M.out_w.q8) {   // (a Q8_0 head: an FP16 copy for the drafter's base logits and its fold)
            const size_t n = (size_t) c.n_rows * c.C;
            draft_head = dalloc<uint16_t>(n);
            k::decode_q8p_f16(M.out_w.q8, M.out_w.q8d, n, draft_head, g_s);
        }
        const bool head_nv = !draft_head && M.out_w.type == k::kNVFP4 && M.out_w.raw;
        if (head_nv) {   // (IK2_DENSE4=head: the fold's FP16 head from the file's own blocks, freed after the fold)
            const auto* t = S.info("output.weight");
            if (!t) die("--draft: no output.weight");
            const size_t n = (size_t) c.n_rows * c.C, nb = tensor_bytes(*t);
            ensure_stage(nb);
            CU(cudaMemcpy(g_stage, S.data("output.weight"), nb, cudaMemcpyHostToDevice));
            draft_head = dalloc<uint16_t>(n);
            k::decode_f16((int) t->type, g_stage, n, draft_head, g_s);
            CU(cudaStreamSynchronize(g_s));
        }
        if (!draft_head) die("--draft: the output head is neither FP16, planar Q8_0 nor NVFP4");
        g_final_tap = c.n_pass == 1 ? 7 : 3;
        const double t0 = now();
        try {
            drafter = ik2::draft::load(draft_path, c.C, ctx, g_blas, g_s);
            ik2::draft::fold(drafter, draft_head, c.n_rows);
        } catch (const std::exception& e) {
            die(e.what());
        }
        if (head_nv) {   // (the base logits through the NVFP4 head; the FP16 copy and the stage were the fold's)
            ik2::draft::set_head_nvfp4(drafter, M.out_w.raw, M.out_w.scale);
            CU(cudaStreamSynchronize(g_s));
            CU(cudaFree(draft_head));
            draft_head = nullptr;
            CU(cudaFree(g_stage));
            g_stage = nullptr, g_stage_bytes = 0;
        }
        if (M.out_w.q8 && draft_head != M.out_w.f16) {   // (the FP16 copy was the fold's: the base logits from the blocks)
            ik2::draft::set_head_q8(drafter, M.out_w.q8, M.out_w.q8d);
            CU(cudaStreamSynchronize(g_s));
            CU(cudaFree(draft_head));
            draft_head = nullptr;
        }
        g_taps_ld = std::max(chunk, ik2::draft::kBlock);
        g_taps = dalloc<float>((size_t) (g_final_tap + 1) * g_taps_ld * c.C);
        for (auto& Vi : M.V) {
            const size_t cc[4] = {KD, KD, C, C};
            for (int i = 0; i < 4; ++i) {
                Vi.rec_old[i] = dalloc<float>(3 * cc[i]);
                Vi.rec_x[i] = dalloc<float>((size_t) ik2::draft::kBlock * cc[i]);
            }
        }
        std::printf("drafter: %s, %.2f GiB of VRAM, %.1f s\n", draft_path.c_str(),
                    ik2::draft::bytes(drafter) / 1073741824.0, now() - t0);
    }

    if (getenv("IK2_SUFFIX") && n_gpu == 1 && g_fast_want && !drafter)
        suffix_window = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, 128});
    // (the cache path: the CPU lane takes 8 tokens a call, and a window may be short - see verify_suffix)
    // (with --draft too: a window copies when the request repeats itself, the drafter fills in elsewhere)
    const bool suffix_cache = getenv("IK2_SUFFIX") && n_gpu == 1 && !g_fast_want && g_parallel <= 1;
    if (suffix_cache) {
        suffix_window = std::min({std::max(0, atoi(getenv("IK2_SUFFIX"))), chunk, std::min(16, kTokSlots / c.K)});
        suffix_min = 2;
    }
    if (getenv("IK2_SUFFIX_MIN")) suffix_min = std::max(2, atoi(getenv("IK2_SUFFIX_MIN")));
    if (getenv("IK2_SUFFIX_MATCH")) suffix_match = std::max(2, atoi(getenv("IK2_SUFFIX_MATCH")));
    if (const char* d = getenv("IK2_COV_OUT")) {   // (the GPTQ calibration's second moments, see cov_add)
        g_cov.dir = d, g_cov.l0 = 0, g_cov.l1 = c.n_layer - 1;
        if (const char* r = getenv("IK2_COV_LAYERS")) std::sscanf(r, "%d-%d", &g_cov.l0, &g_cov.l1);
        g_cov.h.assign(c.n_layer, {}), g_cov.n.assign(c.n_layer, {}), g_cov.k.assign(c.n_layer, {});
    }
    // (the cache path with a window over 8: S0 = 8 unless set - the recorded session 48.13 tok/s against 47.55 with
    //  a fixed 8 and 47.45 with a fixed 16)
    if (suffix_cache && suffix_window > 8) suffix_cap0 = 8;
    if (getenv("IK2_SUFFIX_CAP")) suffix_cap0 = std::max(0, atoi(getenv("IK2_SUFFIX_CAP")));
    if (suffix_cap0) suffix_back = 0;
    if (getenv("IK2_SUFFIX_BACK")) suffix_back = std::max(0, atoi(getenv("IK2_SUFFIX_BACK")));
    if (suffix_window >= (suffix_cache ? 2 : 8)) {
        for (auto& v : M.V) {
            const size_t cc[] = {KD, KD, C, C};
            for (int j = 0; j < 4; ++j) {   // (beside the drafter: room for its windows too)
                if (v.rec_old[j]) CU(cudaFree(v.rec_old[j]));
                if (v.rec_x[j]) CU(cudaFree(v.rec_x[j]));
                v.rec_old[j] = dalloc<float>(3 * cc[j]);
                v.rec_x[j] = dalloc<float>((size_t) std::max(suffix_window, drafter ? ik2::draft::kBlock : 0) * cc[j]);
            }
        }
        std::printf("suffix verification: up to %d inputs per target forward\n", suffix_window);
    } else
        suffix_window = 0;

    // the work buffers and the expert cache, a set a GPU
    for (int d = 0; d < n_gpu; ++d) {
    use_dev(d);
    CU(cudaMemGetInfo(&fr, &tot));
    Work& W = g_dev[d].W;
    W.Tm = std::max(chunk, 1);
    W.ctx = ctx;
    W.nk_max = std::min(ctx, ctx);
    // Tokens a layer-major prefill pass (every expert not in VRAM streams in once a pass): 16384 when there is room
    // (a pass's scratch is ~280 KB a token: 4.6 GB, taken from the expert cache), else 4096.
    // (not the resident path's models: a pass borrows cache slots, which would evict experts)
    W.T_sup = ((n_gpu == 1 || dual()) && draft_path.empty() && c.n_pass == 1 && !g_fast_want && fr >= (20ULL << 30)) ? (fr >= (60ULL << 30) ? 16384 : 4096) : 0;
    // A small card, a looped model or a drafter on one GPU: passes of the chunk, and longer ones in a scratch the
    // expert cache lends while the prompt runs (big_begin) - on 8 GB a 512-token chunk copied each layer's experts in
    // again for every chunk, nearly all of a prompt's time.
    if (W.T_sup == 0 && n_gpu == 1 && !g_fast_want) W.T_sup = W.Tm;
    // (IK2_SUP_ROOM: on unless set on the cache path - round 3: with round 2's defaults (the compact gates' VRAM) a
    //  125k prompt with the drafter on 8 GB kept two layers' reserve (336 slots) out of a 334-slot pool and lent
    //  nothing, 675 s against round 2's 573 s; with one layer kept 162 s, the results as accurate. 0: the old reserve)
    g_sup_room = getenv("IK2_SUP_ROOM") ? std::atoi(getenv("IK2_SUP_ROOM")) != 0 : !g_fast_want;
    g_taps16_on = getenv("IK2_TAPS16") && std::atoi(getenv("IK2_TAPS16"));
    // (IK2_RNG_POS: on unless set on the cache path's one-request server - round 3: the same speed and acceptance with
    //  real sampling; a seed's text no longer depends on the windows. The resident path keeps the old numbers unless set)
    g_rng_pos = getenv("IK2_RNG_POS") ? std::atoi(getenv("IK2_RNG_POS")) != 0 : !g_fast_want;
    g_sample_tail = getenv("IK2_SAMPLE_TAIL") && std::atoi(getenv("IK2_SAMPLE_TAIL"));
    g_w16k_on = getenv("IK2_W16_KEEP") ? std::atoi(getenv("IK2_W16_KEEP")) != 0 : !g_fast_want;   // (on unless set)
    if (g_dense_q8)   // (the largest layer's planar matrices: what a visit's sub-chunks decode)
        for (const Layer& Ly : M.L) {
            size_t v = 0;
            for (const Mat* m : {&Ly.wqkvrg, &Ly.wqrg, &Ly.wk_dyn, &Ly.wv_dyn, &Ly.wq, &Ly.wk, &Ly.wv, &Ly.wr, &Ly.wgate,
                                 &Ly.wo})
                if (m->q8) v += ((size_t) m->N * m->K + 127) / 128 * 128;
            g_w16k_vals = std::max(g_w16k_vals, v);
        }
    // IK2_SUP=N: tokens a layer-major prefill pass (each pass streams every expert not in the cache once); 0: none,
    // the prompt a chunk at a time through forward()
    if (getenv("IK2_SUP")) {
        const int v = std::atoi(getenv("IK2_SUP"));
        W.T_sup = v <= 0 ? 0 : W.T_sup > 0 ? std::max(W.Tm, v) : 0;
    }
    // (the drafter's taps hold g_taps_ld rows: a longer pass takes its taps from a lent scratch, big_carve)
    if (g_taps) W.T_sup = std::min(W.T_sup, g_taps_ld);
    const size_t Tm = W.Tm, S8 = Tm * c.K;
    const size_t T_buf = std::max(Tm, (size_t) W.T_sup), S_buf = T_buf * c.K;
    W.blk_ld = T_buf;
    for (float** p : {&W.h, &W.r, &W.tmp})
        *p = work_alloc<float>(T_buf * C);
    for (float** p : {&W.res, &W.a, &W.xq, &W.xk, &W.xv})
        *p = work_alloc<float>(Tm * C);
    W.q = work_alloc<float>(Tm * HD), W.gate = work_alloc<float>(Tm * HD), W.o = work_alloc<float>(Tm * HD);
    W.kk = work_alloc<float>(Tm * KD), W.vv = work_alloc<float>(Tm * KD), W.kconv = work_alloc<float>(Tm * KD);
    W.vconv = work_alloc<float>(Tm * KD);
    W.rr = work_alloc<float>(Tm * c.H * c.d_rel), W.sink = work_alloc<float>(Tm * c.H);
    W.dyn =
        work_alloc<float>(2 * Tm * c.KV * 4); // (a full layer's dynamic taps: k's, and on the resident path v's beside)
    W.lg_cap = std::max((size_t) 8 * c.H * (size_t) ctx + (size_t) 16 * c.H * 128 * 130, (size_t) 64 << 20);
    const bool flash_only = g_flash && c.D == 128 && (!getenv("IK2_RELB") || atoi(getenv("IK2_RELB")));
    g_attn_flash_only = flash_only;
    // The cache path with the flash kernels only: W.lg as large as their partials get (the most splits the SM count
    // asks for, of the GPUs' largest), no FP16 KV, and gu32 without the score matrix's FP16 copy - the rest of the
    // VRAM is the expert cache's.  (IK2_WORK_FIT=0: the sizes of the path through logits in memory, for comparison)
    const bool fit = flash_only && !g_fast_want && !(getenv("IK2_WORK_FIT") && !atoi(getenv("IK2_WORK_FIT")));
    if (flash_only && g_fast_want) W.lg_cap = std::max((size_t)64 << 20, (size_t)8 * c.H * 128 * 130);
    if (fit) {
        int n_sm = 0;
        for (int g = 0; g < n_gpu; ++g) {
            int n = 0;
            CU(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, g));
            n_sm = std::max(n_sm, n);
        }
        W.lg_cap = attn_scratch_most(c, ctx, n_sm);
    }
    if (g_tok_mma)   // (IK2_TOK_MMA: the token path's tensor-core partials, as many splits as fill the device once)
        W.lg_cap = std::max(W.lg_cap, k::attn_decode_mma_scratch(c.H, g_mma_split));
    W.lg = work_alloc<float>(W.lg_cap, 72ULL << 20);
    W.blocks = work_alloc<float>((size_t)(c.n_layer / c.block + 1) * T_buf * C);
    W.x16 = work_alloc<uint16_t>(Tm * std::max(C, HD)), W.xk16 = work_alloc<uint16_t>(Tm * C),
    W.xv16 = work_alloc<uint16_t>(Tm * C);
    if (W.T_sup > 0 || dual()) W.xq16_sup = work_alloc<uint16_t>(T_buf * C);
    if (!getenv("IK2_RELB") || std::atoi(getenv("IK2_RELB"))) {
        W.relb_ext = std::max(c.extent, c.extent_swa);
        W.relb = work_alloc<float>((size_t)Work::kRelbRows * c.H * W.relb_ext);
    }
    if (g_kv_fp8 && !(flash_only && (g_fast_want || fit))) {
        W.kv_tmp_cap = std::min(ctx, 32768);
        W.kv_k16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
        W.kv_v16 = work_alloc<uint16_t>((size_t)W.kv_tmp_cap * KD);
    }
    W.pos = work_alloc<int>(T_buf);
    W.rlog = work_alloc<float>(T_buf * c.E), W.route_d = work_alloc<int>(S_buf * 2);
    W.ex16 = work_alloc<uint16_t>(T_buf * C),
    W.w16 = work_alloc<uint16_t>((size_t)2 * c.F * C); // (one expert's tokens)
    W.h16 = work_alloc<uint16_t>(std::max<size_t>(kTokSlots, T_buf) * c.F);   // (the token path: kTokSlots picks)
    // (the fitted cache path: a chunk's projections or a pass's gate / up rows of one expert; the S8 rows are the
    //  resident path's batched prompt experts, the lg_cap / 2 the FP16 probabilities of the attention through logits)
    W.gu32_bytes = fit ? 4 * std::max(Tm * qkv_floats(c), T_buf * 2 * (size_t) c.F)
                       : 4 * std::max({S8 * 2 * (size_t) c.F, Tm * qkv_floats(c), T_buf * 2 * (size_t) c.F,
                                       (W.lg_cap + 1) / 2});
    W.gu32 = work_alloc<float>(W.gu32_bytes / 4);
    W.gu32_cap = W.gu32_bytes;
    if (fit)
        std::printf("work areas fitted to the flash kernels: attention scratch %.1f MiB, gu32 %.1f MiB, no FP16 KV copy\n",
                    W.lg_cap * 4 / 1048576.0, W.gu32_bytes / 1048576.0);
    W.qkv = W.gu32;
    W.lg16 = (uint16_t*) W.gu32;
    W.y32 = work_alloc<float>(std::max<size_t>(kTokSlots, T_buf) * C);
    if (g_tp)
        W.tp_h = work_alloc<uint16_t>(std::max<size_t>(64, S_buf) *
                                      c.F); // (one expert's tokens; the token path's <= 64 rows)
    W.wtr = work_alloc<float>(S_buf);
    W.sg = work_alloc<float>(S_buf), W.su = work_alloc<float>(S_buf), W.wt = work_alloc<float>(S_buf);
    W.gidx = work_alloc<int>(S_buf), W.inv = work_alloc<int>(S_buf);
    W.blob = work_alloc<const uint8_t*>(S8), W.tok = work_alloc<int>(S8);
    for (int i = 0; i < Work::kPackRing; ++i) {
        CU(cudaHostAlloc(&W.pack_h[i], 16384, cudaHostAllocPortable));
        W.pack_d[i] = work_alloc<uint8_t>(16384);
        if (g_pool) CU(cudaHostAlloc(&W.y_h[i], (size_t) kTokSlots * C * 4, cudaHostAllocPortable));
    }
    W.T_host = (int) std::max<size_t>(T_buf, W.T_sup > 0 ? (size_t) ctx : 0);   // (a lent scratch can take up to ctx)
    const size_t S_host = (size_t) W.T_host * c.K;
    for (int i = 0; i < 2; ++i) {
        CU(cudaHostAlloc(&W.gidx_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.inv_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.sg_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.su_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wt_h[i], S_host * 4, cudaHostAllocPortable));
        CU(cudaHostAlloc(&W.wtr_h[i], S_host * 4, cudaHostAllocPortable));
    }
    CU(cudaHostAlloc(&W.x_h, (size_t) 16 * C * 4, cudaHostAllocPortable));   // (a verify window's 16 tokens)
    CU(cudaHostAlloc(&W.emb_h, Tm * C * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.pos_h, (size_t) W.T_host * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.route_h, S_host * 8, cudaHostAllocPortable));
    W.argmax_d = work_alloc<int>(Tm);
    CU(cudaHostAlloc(&W.argmax_h, Tm * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.logits_h, (size_t) c.n_rows * 4, cudaHostAllocPortable));
    CU(cudaHostAlloc(&W.cand_h, (size_t) (2 + 2 * kCandCap) * 4, cudaHostAllocPortable));
    {   // (IK2_RG_SLOTS: the slots - tokens x picks - up to which a prompt's experts go by groups; 0: never)
        // (96 tokens by default: past ~128 the FP16 GEMMs are the faster way)
        const int want = getenv("IK2_RG_SLOTS") ? std::atoi(getenv("IK2_RG_SLOTS")) : 96 * c.K;
        W.rg_slots = std::max(0, std::min(want, (int) std::max<size_t>(64, T_buf)));
        W.rg_groups = c.E + W.rg_slots / k::kGroupMax;
        W.rg_bytes = (size_t) W.rg_groups * (8 + 4 + 8 * k::kGroupMax) + (size_t) W.rg_slots * 16;
        CU(cudaHostAlloc(&W.rg_h, W.rg_bytes, cudaHostAllocPortable));
        W.rg_d = work_alloc<uint8_t>(W.rg_bytes);
    }
    W.cand_d = work_alloc<int>(2 + 2 * kCandCap);
    W.cand_part = work_alloc<int>(k::cand_scratch(c.n_vocab));
    const int n_ev = (c.E + Work::kMissBatch - 1) / Work::kMissBatch;
    W.miss_ev.resize(n_ev);
    for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.miss_ev[i], cudaEventDisableTiming));
    for (int r = 0; r < Work::kPfRing; ++r) {
        W.pf_evs[r].resize(n_ev);
        for (int i = 0; i < n_ev; ++i) CU(cudaEventCreateWithFlags(&W.pf_evs[r][i], cudaEventDisableTiming));
    }
    W.cnt.assign(c.E + 1, 0);
    W.start.assign(c.E + 1, 0);
    W.fill.assign(c.E + 1, 0);
    W.hit_exps.reserve(c.E);
    W.miss_exps.reserve(c.E);
    W.slot_ptrs.assign(c.E, nullptr);
    W.seen_stamp.assign(c.E, 0);
    W.gi_stamp.assign(c.E, 0);
    W.seen_late.assign(c.E, 0);
    W.gi_idx.assign(c.E, 0);
    W.logits = dalloc<float>((size_t) 16 * c.n_rows);
    if (c.n_pass > 1) {
        W.lp_pre = work_alloc<float>(T_buf * C);   // (T_buf: a layer-major pass's rows, forward_prefill_sup)
        W.lp_bank = work_alloc<float>((size_t)(n_core / c.block) * T_buf *
                                      C); // (the pass's blocks after its first, its final stream)
        W.lp_msg = work_alloc<float>(4 * Tm * C);
        W.lp_msg_all = dalloc<float>((size_t) n_core * 4 * C);
        W.lp_in = work_alloc<float>(3 * Tm * C);
        W.lp_g = work_alloc<float>(3 * Tm * (2 * (size_t)c.rank + 2));
        W.lp_a = work_alloc<float>(3 * Tm * (size_t)c.rank);
        W.lp_f = work_alloc<float>(2 * Tm * C);
    }
    for (auto& Vi : M.V) {   // the conv histories start at zero
        if (M.L[Vi.l].dev != d) continue;
        CU(cudaMemset(Vi.h_k, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_v, 0, (size_t) g_parallel * 3 * KD * 4));
        CU(cudaMemset(Vi.h_attn, 0, (size_t) g_parallel * 3 * C * 4));
        CU(cudaMemset(Vi.h_mlp, 0, (size_t) g_parallel * 3 * C * 4));
    }
    ExpertCache& EC = g_dev[d].EC;
    CU(cudaMemGetInfo(&fr, &tot));
    // (what is left free: 2 GiB beside a cache that streams experts in and out; a quarter of one when every expert
    //  stays in VRAM - nothing more is allocated but a token's graph)
    // (IK2_ROOM_MIB overrides the streaming reserve: an 8 GB card has no 2 GiB to spare beside the cache)
    const size_t room = getenv("IK2_ROOM_MIB") ? (size_t) std::max(0, atoi(getenv("IK2_ROOM_MIB"))) << 20
                        : g_fast_want         ? (size_t) 256 << 20
                                              : (size_t) 2 << 30;
    const size_t budget = std::min((size_t) (cache_gb * 1073741824.0), fr > room ? fr - room : (size_t) 0);
    EC.tp = g_tp ? d : -1;
    EC.init(M.L, dual() ? -1 : d, c.n_layer, c.E, budget);
    if (const char* policy = getenv("IK2_CACHE_POLICY")) {
        if (std::strcmp(policy, "schedule") == 0) {
            if (!g_pool || n_gpu != 1 || !g_overlap || g_prof || !g_mv)
                die("IK2_CACHE_POLICY=schedule requires the single-GPU CPU lane, overlap and MV, without IK2_PROF");
            std::vector<int> visits;
            for (const auto& v : M.V) visits.push_back(v.l);
            EC.schedule.init(visits, c.n_layer, c.E, c.K);
            EC.schedule.enabled = true;
            if (getenv("IK2_SCHED_MODE")) EC.schedule.mode = std::atoi(getenv("IK2_SCHED_MODE"));
            if (getenv("IK2_SCHED_ALPHA")) EC.schedule.alpha = (float) std::atof(getenv("IK2_SCHED_ALPHA"));
            EC.schedule.admit_always = getenv("IK2_SCHED_ADMIT") && std::atoi(getenv("IK2_SCHED_ADMIT"));
            std::printf("expert cache policy: schedule (past routing frequency / visits until next use)\n");
        } else if (std::strcmp(policy, "fifo") != 0) {
            die("IK2_CACHE_POLICY must be fifo or schedule");
        }
    }
    if (d == 0) {   // (the slots a prompt's scratch was lent; IK2_REFILL=1 unless set, on the cache path)
        const char* rf = getenv("IK2_REFILL");
        g_refill = rf ? std::clamp(std::atoi(rf), 0, 2) : g_fast_want ? 0 : 1;
        if (g_refill == 1) refill_setup(M, EC.schedule.alpha);
    }
    if (d == 0 && g_up_auto && g_pool && !EC.pools.empty()) {   // (IK2_UP_MS=auto: layer 0's experts copied into its pool's first
                                                       //  slot - none is in use yet - and timed; the median of 8)
        const auto& P0 = EC.pools[EC.layer_pool[0]];
        cudaEvent_t e0, e1;
        CU(cudaEventCreate(&e0));
        CU(cudaEventCreate(&e1));
        std::vector<float> ms;
        const uint64_t b0 = EC.bytes_up;
        for (int i = 0; i < 9; ++i) {
            CU(cudaEventRecord(e0, g_cs));
            EC.copy_in(M.L[0], i % c.E, P0.data, g_cs);
            CU(cudaEventRecord(e1, g_cs));
            CU(cudaEventSynchronize(e1));
            float t = 0;
            CU(cudaEventElapsedTime(&t, e0, e1));
            if (i) ms.push_back(t);   // (the first warms the link)
        }
        EC.bytes_up = b0;
        CU(cudaEventDestroy(e0));
        CU(cudaEventDestroy(e1));
        std::sort(ms.begin(), ms.end());
        g_t_up = ms[ms.size() / 2] * 1e-3;
        std::printf("IK2_UP_MS=auto: an expert's copy %.3f ms on this link (%.1f MiB, %.1f GiB/s)\n", g_t_up * 1e3,
                    P0.slot_bytes / 1048576.0, P0.slot_bytes / g_t_up / 1073741824.0);
    }
    std::printf("expert cache, GPU %d: %d slots across %zu pools (%.1f GiB); load %.1f s in all\n", d, EC.total_slots(),
                EC.pools.size(), EC.total_bytes() / 1073741824.0, now() - t_start);
    for (size_t p = 0; p < EC.pools.size(); ++p)
        std::printf("  pool %zu: %d slots of %.1f MiB (%.1f GiB, %d layers)\n", p, EC.pools[p].n_slots,
                    EC.pools[p].slot_bytes / 1048576.0,
                    (double) EC.pools[p].n_slots * EC.pools[p].slot_bytes / 1073741824.0, EC.pools[p].n_layers);
    if (getenv("IK2_KV_LEND") && std::atoi(getenv("IK2_KV_LEND")) && d == 0) {
        if (n_gpu != 1 || g_parallel > 1 || g_kv_managed || g_fast_want || g_tp || g_ep)
            die("IK2_KV_LEND needs one GPU with the expert cache (not the resident path), one slot");
        std::vector<uint8_t*> arrs;
        size_t arr_bytes = 0;
        const size_t row_bytes = KD * (g_kv_fp8 ? 1 : 2);
        for (const auto& Vi : M.V) {
            if (M.L[Vi.l].sliding) continue;
            arrs.push_back(g_kv_fp8 ? Vi.kc8 : (uint8_t*) Vi.kc);
            arrs.push_back(g_kv_fp8 ? Vi.vc8 : (uint8_t*) Vi.vc);
            arr_bytes = (size_t) Vi.kv_cap * row_bytes;
        }
        // (the drafter's own K / V when they are the same arrays - FP8, a row a position, the whole context:
        //  IK2_DRAFT_KV=fp8 - fill from the front with the same positions, so their ends are lent too)
        if (drafter && !arrs.empty()) {
            uint8_t *dk = nullptr, *dv = nullptr;
            size_t d_rows = 0, d_row = 0;
            if (ik2::draft::kv_arrays(drafter, &dk, &dv, &d_rows, &d_row) && d_row == row_bytes &&
                d_rows * d_row == arr_bytes)
                arrs.push_back(dk), arrs.push_back(dv);
        }
        int p = -1;   // (the pool of the most layers: the others' slots are larger)
        for (size_t i = 0; i < EC.pools.size(); ++i)
            if (p < 0 || EC.pools[i].n_layers > EC.pools[p].n_layers) p = (int) i;
        if (p >= 0 && !arrs.empty()) EC.kv_lend_init(p, arrs, arr_bytes, row_bytes, 256);
        EC.kv_rows(0);
        std::printf("  IK2_KV_LEND: up to %d more slots in pool %d, in the unused ends of %zu K / V arrays of %.0f MiB "
                    "(%d fewer every %zu tokens of context)\n", EC.kv.levels * EC.kv.n_arr, p, arrs.size(),
                    arr_bytes / 1048576.0, EC.kv.n_arr, EC.kv.pool >= 0 ? EC.pools[p].slot_bytes / row_bytes : (size_t) 0);
    }
    const char* wf = getenv("IK2_WARM");
    if ((wf && *wf) || g_ep) {   // the cache filled with the most picked experts (IK2_POP_OUT's file or all owned for EP)
        FILE* in = (wf && *wf) ? std::fopen(wf, "rb") : nullptr;
        int32_t hdr[2] = {0, 0};
        std::vector<uint64_t> cnt;
        if (in && std::fread(hdr, 4, 2, in) == 2 && hdr[0] == c.n_layer && hdr[1] == c.E) {
            cnt.resize((size_t) c.n_layer * c.E);
            if (std::fread(cnt.data(), 8, cnt.size(), in) != cnt.size()) cnt.clear();
        }
        if (in) std::fclose(in);
        if (cnt.empty() && g_ep) cnt.assign((size_t) c.n_layer * c.E, 1);
        if (cnt.empty()) {
            std::printf("warm: the cache starts empty\n");
        } else {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (size_t p = 0; p < EC.pools.size(); ++p) {
                std::vector<int> idx;
                for (int l = 0; l < c.n_layer; ++l)
                    if (EC.layer_pool[l] == (int) p)
                        for (int e = 0; e < c.E; ++e)
                            if (!g_ep || ep_owner(l, e) == d) idx.push_back(l * c.E + e);
                // the most picked first; the chosen ones then go in least picked first, so that the evictions that
                // start from the oldest take the least picked
                std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                const int k = std::min((int) idx.size(), EC.pools[p].n_active);
                for (int i = k - 1; i >= 0; --i) {
                    const int l = idx[i] / c.E, e = idx[i] % c.E;
                    EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true);
                    ++n;
                }
            }
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;   // (taken in the tick the first prefetch uses, they would all count as in use: none evictable)
            // the profile also seeds the prefetch's picture of which experts a pass uses (W.use, as 100k picks a
            // layer): without it the first long-enough request prefetches all 18k experts
            W.use.assign((size_t) c.n_layer * c.E, 0), W.use_tot.assign(c.n_layer, 0);
            for (int l = 0; l < c.n_layer; ++l) {
                long double sum = 0;
                for (int e = 0; e < c.E; ++e) sum += cnt[(size_t) l * c.E + e];
                if (sum <= 0) continue;
                for (int e = 0; e < c.E; ++e) {
                    W.use[(size_t) l * c.E + e] = (uint64_t) (100000.0L * cnt[(size_t) l * c.E + e] / sum + 0.5L);
                    W.use_tot[l] += W.use[(size_t) l * c.E + e];
                }
            }
            std::printf("warm: %d experts (%.1f GiB) copied in %.1f s\n", n, (EC.bytes_up - b0) / 1073741824.0,
                        now() - tw);
            EC.misses = m0, EC.bytes_up = b0;
        }
    }
    if (g_fast_want && d == 0) {   // the resident path: every expert in now, and where each is on the device
        auto blocks = [](const Mat& m) { return m.raw || m.q8; };   // (kept as the GGUF's blocks, whole or planar)
        bool all = !EC.pools.empty(), raw = blocks(M.out_w);
        for (const auto& P : EC.pools) all = all && P.n_active >= P.n_layers * c.E;
        for (const auto& Ly : M.L)
            raw = raw && blocks(Ly.wo) && (Ly.sliding ? blocks(Ly.wqkvrg) : (blocks(Ly.wqrg) && blocks(Ly.wk) && blocks(Ly.wv)));
        if (all && raw) {
            const double tw = now();
            const uint64_t m0 = EC.misses, b0 = EC.bytes_up;
            int n = 0;
            for (int l = 0; l < c.n_layer; ++l)
                for (int e = 0; e < c.E; ++e)
                    if (!EC.has(l, e)) EC.get(M.L[l], l, e, EC.tick, g_cs, nullptr, true, true), ++n;
            CU(cudaStreamSynchronize(g_cs));
            ++EC.tick;
            for (int l = 0; l < c.n_layer; ++l) {
                Layer& Ly = M.L[l];
                const auto& P = EC.pools[EC.layer_pool[l]];
                std::vector<const uint8_t*> tab(c.E);
                for (int e = 0; e < c.E; ++e) tab[e] = P.data + (size_t) EC.loc[(size_t) l * c.E + e] * P.slot_bytes;
                if (stage_cold)
                    Ly.tier_cold = dalloc<uint8_t>(c.E);
                Ly.tab_blob = dalloc<const uint8_t*>(c.E);
                CU(cudaMemcpy(Ly.tab_blob, tab.data(), (size_t) c.E * sizeof(void*), cudaMemcpyHostToDevice));
                Ly.tab_h = tab;
                for (int r = 0; r < 3; ++r)
                    if (!Ly.scale[r].empty()) Ly.tab_sc[r] = dev_f32(Ly.scale[r]);
            }
            EC.misses = m0, EC.bytes_up = b0;
            g_fast = true;
            std::printf("resident: every expert in VRAM (%d copied in %.1f s); tokens take the resident path%s\n", n,
                        now() - tw, g_graph ? ", a CUDA graph each" : "");
        } else {
            if (!all) {   // (the estimate said yes, the VRAM left after the dense weights and the drafter said no)
                size_t short_b = 0;
                int have = 0, want = 0;
                for (const auto& P : EC.pools) {
                    have += P.n_active, want += P.n_layers * c.E;
                    if (P.n_active < P.n_layers * c.E) short_b += (size_t) (P.n_layers * c.E - P.n_active) * P.slot_bytes;
                }
                size_t per = 0;   // (the K / V bytes of a context position)
                for (int l = 0; l < c.n_layer; ++l)
                    if (!c.sliding[l] && !g_kv_managed)
                        per += (size_t) (l >= c.core0 && l < c.core1 ? c.n_pass : 1) * c.KV * c.D * (g_kv_fp8 ? 1 : 2) * 2;
                const long less = per ? (long) ((short_b + ((size_t) 256 << 20)) / per + 4095) / 4096 * 4096 : 0;
                char m[400];
                std::snprintf(m, sizeof m, "resident path off: the expert cache holds %d of %d experts (%.2f GiB short)%s;"
                              " decode runs at about half speed%s. --max-context %ld or lower keeps them all in VRAM",
                              have, want, short_b / 1073741824.0, drafter ? " beside the drafter" : "",
                              drafter ? " and the drafter is off" : "", std::max(4096L, (long) ctx - less));
                note(m);
            } else {
                std::printf("resident path off: a dense matrix is not kept as blocks\n");
            }
        }
    }
    std::fflush(stdout);
    }
    if (g_managed_experts) {
        CU(cudaStreamSynchronize(g_s));
        size_t remaining = 0, total = 0;
        CU(cudaMemGetInfo(&remaining, &total));
        // An image encoder can start on demand after the engine comes up.
        const size_t reserve =
            (size_t)(getenv("IK2_HEADROOM_MIB") ? std::max(0, atoi(getenv("IK2_HEADROOM_MIB"))) : 1536) << 20;
        g_kv_room = remaining > reserve ? remaining - reserve : 0;
    }
    // (the resident path asked for, the cache path running - the VRAM left after the dense weights said no: the
    //  defaults chosen at load from the request, g_fast_want, are the resident path's; the switches not set take the
    //  cache path's now)
    if (g_fast_want && !g_fast) {
        std::string set;
        if (!getenv("IK2_SUFFIX_ALT")) g_suffix_alt = true, set += " IK2_SUFFIX_ALT=1";
        if (g_dense_q8 && !g_tok_merge_set) g_tok_merge = 31, g_tok_on = true, set += " IK2_TOK_MERGE=31";
        // (the tensor-core attention's partials live in W.lg, sized at load: only where they fit)
        if (g_dense_q8 && !g_tok_mma_set && !(g_tok_merge_set && g_tok_merge == 0) &&
            dev_work(0).lg_cap >= k::attn_decode_mma_scratch(c.H, g_mma_split))
            g_tok_mma = 1, g_tok_on = true, set += " IK2_TOK_MMA=1";
        if (!getenv("IK2_W16_KEEP")) g_w16k_on = true, set += " IK2_W16_KEEP=1";
        if (!getenv("IK2_RNG_POS")) g_rng_pos = true, set += " IK2_RNG_POS=1";
        // (IK2_SUP_ROOM too, for the passes' reserve - but the work areas were sized for the resident path, with no
        //  layer-major prompt passes (W.T_sup 0): the prompts run in chunks here whatever it says; a known limit)
        if (!getenv("IK2_SUP_ROOM")) g_sup_room = true, set += " IK2_SUP_ROOM=1";
        if (!getenv("IK2_REFILL") && g_refill == 0)
            g_refill = 1, refill_setup(M, dev_cache(0).schedule.alpha), set += " IK2_REFILL=1";
        if (!set.empty()) note("the cache path after all: its defaults" + set);
    }
    if (g_tok_on) {   // (the token path: the layers that qualify, from their shapes; any other runs run_layer_attn)
        g_tok_ok.assign(c.n_layer, 0);
        const bool one = n_gpu == 1 && g_parallel == 1 && !g_kv_managed && !g_tp && !g_ep && !g_fast && g_dense_q8;
        bool rings = true;
        for (const auto& Vi : M.V)
            if (M.L[Vi.l].sliding && Vi.kv_cap < 16) rings = false;
        g_tok_mma_ok = c.D == 128 && c.H % c.KV == 0 && c.H / c.KV <= 8 && rings;
        int n_ok = 0;
        for (int l = 0; l < c.n_layer && one; ++l) {
            const Layer& Ly = M.L[l];
            const bool mats = Ly.sliding ? Ly.wqkvrg.q8 != nullptr
                                         : Ly.wqrg.q8 && Ly.wk.q8 && Ly.wv.q8 && Ly.sc_k_dyn16 && Ly.sc_v_dyn16;
            g_tok_ok[l] = mats && Ly.wo.q8 && Ly.sink16 && Ly.router16 && Ly.dev == 0 && C % 128 == 0;
            n_ok += g_tok_ok[l];
        }
        if (g_tok_mma && !g_tok_mma_ok) note("IK2_TOK_MMA: not this model's shape (D 128, H / KV <= 8): the scalar kernels");
        std::printf("token path (IK2_TOK_MERGE=%d IK2_TOK_MMA=%d, %d splits, IK2_TOK_F32=%d): %d of %d layers%s\n",
                    g_tok_merge, g_tok_mma, g_mma_split, g_tok_f32, n_ok, c.n_layer, one ? "" : " (not this setup: one GPU, one slot, IK2_DENSE=q8, the cache path)");
        if (g_tl.level >= 3) g_ttl.init(c.n_visit);
        // (one eligibility for every part of it - the merged messages, combine and gates and the F32 router as well
        //  as run_token_attn: a setup that does not qualify runs none of them, whatever the switches say)
        if (!one) g_tok_on = false;
    }
    // (IK2_TOK_CHECK: with the switches' defaults and the setup's eligibility resolved)
    if (g_tok_check && !g_tok_on)
        die("IK2_TOK_CHECK needs the token path: IK2_TOK_MERGE, IK2_TOK_MMA or IK2_TOK_F32 on this setup (one GPU, one "
            "slot, IK2_DENSE=q8, the cache path)");
    // the caches' counters, summed over the GPUs
    auto ec_sum = [&](auto f) {
        double v = 0;
        for (auto& D : g_dev) v += (double) f(D.EC);
        return v;
    };

    if (serve && serve_maya && g_parallel > 1) {
        // Multi-slot continuous batching server (--serve --parallel N): speaks Maya's multi protocol
        // ("READY <ctx> stop multi=<N>", GEN/GENI with rid=<id>, PP/T/DONE/ERR with <rid>, STOP <rid>, STOP, QUIT).
        // Global visits share a paged KV pool (g_kv_total_pages x 256 positions); sliding visits and conv histories
        // live per slot [0 .. g_parallel - 1].
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);
        }
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
#endif
#ifdef SIGUSR1   // (Windows has no SIGUSR1: the single-request path guards it the same way)
        std::signal(SIGUSR1, on_usr1);
#endif

        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };

        struct Snap {
            int pos = -1;
            std::vector<std::vector<float>> h;
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
        };
        struct Slot {
            bool busy = false;
            uint64_t last_used = 0;
            std::vector<int> pages;
            std::vector<int> hist;
            std::vector<uint64_t> hist_sig;
            std::vector<float> last_logits;
            std::vector<Snap> snaps;
            int snap_next = 0;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        const int snaps_per_slot = 4;
        std::vector<Slot> slots((size_t) g_parallel);
        for (int s = 0; s < g_parallel; ++s) {
            slots[s].snaps.resize((size_t) snaps_per_slot);
            for (auto& sn : slots[s].snaps) {
                sn.kv_k.resize(M.V.size());
                sn.kv_v.resize(M.V.size());
                sn.h.reserve(M.V.size() * 4);
                for (size_t l = 0; l < M.V.size(); ++l) {
                    auto& Ly = bind_visit(M, (int) l, s);
                    const size_t cc[4] = {KD, KD, C, C};
                    for (int i = 0; i < 4; ++i) sn.h.emplace_back(3 * cc[i], 0.0f);
                    if (Ly.sliding && Ly.kv_cap < ctx) {
                        const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                        sn.kv_k[l].resize(bytes);
                        sn.kv_v[l].resize(bytes);
                    }
                }
            }
        }
        std::vector<int> free_pages;
        free_pages.reserve((size_t) g_kv_total_pages);
        for (int p = g_kv_total_pages - 1; p >= 0; --p) free_pages.push_back(p);

        int draft_slot = -1, draft_pos = 0;
        uint64_t lru_clock = 0;
        double t_exp = 0;

        auto sync_slot_pt = [&](int s) {
            if (!g_kv_pt_d || slots[s].pages.empty()) return;
            use_dev(0);
            CU(cudaMemcpyAsync(g_kv_pt_d + (size_t) s * g_kv_max_pages, slots[s].pages.data(),
                               slots[s].pages.size() * sizeof(int), cudaMemcpyHostToDevice, g_s));
        };
        auto trim_slot_pages = [&](int s, int keep_tokens) {
            const int keep_pages = keep_tokens > 0 ? (keep_tokens + k::kKvPageSize - 1) / k::kKvPageSize : 0;
            bool changed = false;
            while ((int) slots[s].pages.size() > keep_pages) {
                free_pages.push_back(slots[s].pages.back());
                slots[s].pages.pop_back();
                changed = true;
            }
            if (changed) sync_slot_pt(s);
        };
        auto snap_copy = [&](int s, Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {
                Layer& Ly = bind_visit(M, (int) l, s);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i].data();
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, kv_dir, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto reset_slot = [&](int s) {
            for (auto& sn : slots[s].snaps) sn.pos = -1;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis, s);
                use_dev(Ly.dev);
                CU(cudaMemsetAsync(Ly.h_k, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_v, 0, 3 * KD * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_attn, 0, 3 * C * 4, g_s));
                CU(cudaMemsetAsync(Ly.h_mlp, 0, 3 * C * 4, g_s));
            }
            slots[s].hist.clear();
            slots[s].hist_sig.clear();
            slots[s].last_logits.clear();
            trim_slot_pages(s, 0);
            if (draft_slot == s) draft_slot = -1;
        };
        auto evict_idle_slot = [&](int exclude_slot) -> bool {
            int victim = -1;
            for (int s = 0; s < g_parallel; ++s) {
                if (s == exclude_slot || slots[s].busy || slots[s].pages.empty()) continue;
                if (victim < 0 || slots[s].last_used < slots[victim].last_used) victim = s;
            }
            if (victim < 0) return false;
            reset_slot(victim);
            return true;
        };
        auto ensure_slot_pages = [&](int s, int max_pos_inclusive) -> bool {
            if (max_pos_inclusive < 0) return true;
            const int need = (max_pos_inclusive >> k::kKvPageShift) + 1;
            if (need > g_kv_max_pages) return false;
            bool added = false;
            while ((int) slots[s].pages.size() < need) {
                if (free_pages.empty() && !evict_idle_slot(s)) return false;
                slots[s].pages.push_back(free_pages.back());
                free_pages.pop_back();
                added = true;
            }
            if (added) sync_slot_pt(s);
            return true;
        };

        std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d parallel=%d\n",
                    g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0, g_parallel);
        for (int s = 0; s < g_parallel; ++s) reset_slot(s);
        CU(cudaStreamSynchronize(g_s));
        std::printf("READY %d stop multi=%d\n", ctx, g_parallel);
        std::fflush(stdout);
        std::fprintf(stderr, "maya-ik2 serve_multi: parallel=%d, paged global KV=%d pages x %d tokens\n",
                     g_parallel, g_kv_total_pages, k::kKvPageSize);

        static std::mutex m_in;
        static std::condition_variable cv_in;
        static std::deque<std::string> q_in;
        static std::unordered_set<int> stop_rids;
        static std::atomic<bool> stop_all{false};
        static bool eof_in = false;
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP") {
                    stop_all.store(true);
                    cv_in.notify_one();
                    continue;
                }
                if (l.rfind("STOP ", 0) == 0) {
                    const int rid = std::atoi(l.c_str() + 5);
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        stop_rids.insert(rid);
                    }
                    cv_in.notify_one();
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(m_in);
                    q_in.push_back(std::move(l));
                }
                cv_in.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(m_in);
                eof_in = true;
            }
            cv_in.notify_one();
        }).detach();

        struct Req {
            int rid = -1;
            int slot = -1;
            int max_new = 0, top_k = 0;
            double temp = 0, top_p = 1;
            long long seed = -1;
            std::string emb_path;
            std::vector<int> ids;
            std::vector<uint64_t> sig;
            Pictures pics;
            std::mt19937_64 rng;
            bool prefilling = true;
            int prefill_pos = 0;
            int cached = 0;
            int n_out = 0;
            int pending_tok = -1;
            bool emitted = false;
            bool done = false;
            double t0 = 0, t1 = 0;
            const char* reason = "length";
        };
        std::deque<std::unique_ptr<Req>> waiting;
        std::vector<std::unique_ptr<Req>> active;
        bool quit_req = false;

        auto is_stopped = [&](int rid) -> bool {
            if (stop_all.load() || g_cancel) return true;
            std::lock_guard<std::mutex> lk(m_in);
            return stop_rids.count(rid) > 0;
        };
        auto clear_stopped = [&](int rid) {
            std::lock_guard<std::mutex> lk(m_in);
            stop_rids.erase(rid);
        };

        auto pick_top_r = [&](std::vector<std::pair<float, int>>& cd, Req& r) -> int {
            const int kk = std::min((int) cd.size(), r.top_k > 0 ? std::min(r.top_k, kCandK) : kCandK);
            std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                              [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                  return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                              });
            std::vector<double> pr(kk);
            double z = 0;
            for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / r.temp));
            double acc = 0;
            int keep = kk;
            for (int j = 0; j < kk; ++j) {
                acc += pr[j] / z;
                if (acc >= r.top_p) {
                    keep = j + 1;
                    break;
                }
            }
            double zk = 0;
            for (int j = 0; j < keep; ++j) zk += pr[j];
            double u = std::uniform_real_distribution<double>(0, zk)(r.rng);
            for (int j = 0; j < keep; ++j) {
                u -= pr[j];
                if (u <= 0) return cd[j].second;
            }
            return cd[keep - 1].second;
        };
        auto pick_row = [&](const float* row, Req& r) -> int {
            if (r.temp <= 0) return (int) (std::max_element(row, row + c.n_vocab) - row);
            std::vector<std::pair<float, int>> cd(c.n_vocab);
            for (int v = 0; v < c.n_vocab; ++v) cd[v] = {row[v], v};
            return pick_top_r(cd, r);
        };

        auto finish_req = [&](Req& r, const char* why) {
            if (r.done) return;
            r.reason = why;
            r.done = true;
            const double t2 = now();
            const double p_ms = r.prefilling ? (t2 - r.t0) * 1e3 : (r.t1 - r.t0) * 1e3;
            const double d_ms = r.prefilling ? 0.0 : (t2 - r.t1) * 1e3;
            std::printf("DONE %d %d %zu %.1f %.1f %s 0 0 %d\n", r.rid, r.n_out, r.ids.size(), p_ms, d_ms, r.reason,
                        r.cached);
            std::fflush(stdout);
            if (r.slot >= 0) {
                if (r.prefilling) reset_slot(r.slot);
                slots[r.slot].busy = false;
                slots[r.slot].last_used = ++lru_clock;
            }
            clear_stopped(r.rid);
        };

        auto parse_line = [&](const std::string& line) {
            std::istringstream in(line);
            std::string cmd, ids_s, emb_path;
            in >> cmd;
            if (cmd.empty()) return;
            if (cmd == "QUIT") {
                quit_req = true;
                return;
            }
            const bool geni = (cmd == "GENI");
            if (cmd != "GEN" && !geni) return;
            auto rq = std::make_unique<Req>();
            in >> rq->max_new;
            if (rq->max_new < 0) rq->max_new = 0;
            std::string w;
            while (in >> w) {
                const size_t eq = w.find('=');
                if (eq == std::string::npos) {
                    if (geni && emb_path.empty() && ids_s.empty() &&
                        w.find_first_not_of("0123456789,-") != std::string::npos)
                        emb_path = w;
                    else
                        ids_s = w;
                    continue;
                }
                const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                if (k == "temperature") rq->temp = std::atof(v.c_str());
                else if (k == "top_p") rq->top_p = std::atof(v.c_str());
                else if (k == "top_k") rq->top_k = std::atoi(v.c_str());
                else if (k == "seed") rq->seed = std::atoll(v.c_str());
                else if (k == "rid") rq->rid = std::atoi(v.c_str());
            }
            rq->emb_path = emb_path;
            rq->ids = parse_ints(ids_s);
            if (rq->ids.empty() || (int) rq->ids.size() + rq->max_new > ctx) {
                std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid,
                            rq->ids.empty() ? "an empty prompt"
                                            : ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                            rq->rid, rq->ids.size());
                std::fflush(stdout);
                return;
            }
            rq->sig.assign(rq->ids.size(), 0);
            if (!rq->emb_path.empty()) {
                const std::string err = load_pictures(rq->emb_path, rq->ids, image_token, c.C, rq->pics, rq->sig);
                if (!err.empty()) {
                    std::printf("ERR %d %s\nDONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, err.c_str(), rq->rid,
                                rq->ids.size());
                    std::fflush(stdout);
                    return;
                }
            }
            rq->rng.seed(rq->seed >= 0 ? (uint64_t) rq->seed
                                       : (1234ULL ^ ((uint64_t) rq->rid * 0x9e3779b97f4a7c15ULL)));
            waiting.push_back(std::move(rq));
        };

        auto drain_stdin = [&](bool block_if_empty) {
            std::deque<std::string> batch;
            {
                std::unique_lock<std::mutex> lk(m_in);
                if (block_if_empty) {
                    cv_in.wait(lk, [&] { return !q_in.empty() || eof_in || stop_all.load() || !stop_rids.empty(); });
                }
                batch.swap(q_in);
                if (eof_in && batch.empty()) quit_req = true;
            }
            while (!batch.empty()) {
                parse_line(batch.front());
                batch.pop_front();
            }
        };

        // Compute reusable prefix length and matching snapshot index (-2 = exact match, -1 = reset, >=0 = snap idx)
        auto match_slot = [&](int s, const Req& r, int& snap_idx) -> int {
            const Slot& sl = slots[s];
            size_t L = 0;
            auto hsig = [&](size_t i) { return i < sl.hist_sig.size() ? sl.hist_sig[i] : (uint64_t) 0; };
            while (L < sl.hist.size() && L < r.ids.size() && sl.hist[L] == r.ids[L] && hsig(L) == r.sig[L]) ++L;
            if (L > 0 && L == sl.hist.size() && L < r.ids.size()) {
                snap_idx = -3;   // pure append on top of current slot state
                return (int) L;
            }
            if (L > 0 && L == sl.hist.size() && L == r.ids.size() && !sl.last_logits.empty()) {
                snap_idx = -2;   // exact prompt hit with cached logits
                return (int) L;
            }
            int best = -1;
            for (int i = 0; i < (int) sl.snaps.size(); ++i) {
                if (sl.snaps[i].pos >= 0 && sl.snaps[i].pos <= (int) L && sl.snaps[i].pos < (int) r.ids.size() &&
                    (best < 0 || sl.snaps[i].pos > sl.snaps[best].pos))
                    best = i;
            }
            snap_idx = best;
            return best >= 0 ? sl.snaps[best].pos : 0;
        };

        auto try_admit = [&]() {
            while (!waiting.empty()) {
                if (is_stopped(waiting.front()->rid)) {
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    clear_stopped(rq->rid);
                    continue;
                }
                const Req& cand = *waiting.front();
                int best_s = -1, best_reuse = -1, best_snap = -1;
                for (int s = 0; s < g_parallel; ++s) {
                    if (slots[s].busy) continue;
                    int sn = -1;
                    const int reuse = match_slot(s, cand, sn);
                    if (best_s < 0 || reuse > best_reuse ||
                        (reuse == best_reuse && slots[s].last_used < slots[best_s].last_used)) {
                        best_s = s, best_reuse = reuse, best_snap = sn;
                    }
                }
                if (best_s < 0) break;   // all slots busy

                // Backpressure check: ensure enough pages exist (free + reclaimable idle) for prompt + 1 decode page.
                const int prompt_pages = ((int) cand.ids.size() + k::kKvPageSize - 1) / k::kKvPageSize;
                const int need_pages = active.empty() ? prompt_pages : std::min(g_kv_max_pages, prompt_pages + 1);
                const int reuse_pages = best_reuse > 0 ? (best_reuse + k::kKvPageSize - 1) / k::kKvPageSize : 0;
                int avail = (int) free_pages.size() + std::max(0, (int) slots[best_s].pages.size() - reuse_pages);
                for (int s = 0; s < g_parallel; ++s) {
                    if (s != best_s && !slots[s].busy) avail += (int) slots[s].pages.size();
                }
                if (avail < std::max(0, need_pages - reuse_pages)) {
                    if (!active.empty()) break;   // wait for an active request to free pages
                    auto rq = std::move(waiting.front());
                    waiting.pop_front();
                    std::printf("ERR %d prompt exceeds paged KV capacity\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                rq->rid, rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    continue;
                }

                auto rq = std::move(waiting.front());
                waiting.pop_front();
                rq->slot = best_s;
                rq->t0 = now();
                Slot& sl = slots[best_s];
                sl.busy = true;

                int L = best_reuse;
                if (best_snap == -2) {
                    // Exact prompt cache hit with valid last_logits
                } else if (best_snap == -3) {
                    // Pure append on top of sl.hist (L == sl.hist.size() < rq->ids.size())
                    sl.last_logits.clear();
                } else if (best_snap >= 0) {
                    const int sp = sl.snaps[best_snap].pos;
                    snap_copy(best_s, sl.snaps[best_snap], false);
                    for (auto& sn : sl.snaps)
                        if (sn.pos > sp) sn.pos = -1;
                    sl.hist.resize((size_t) sp);
                    if (sl.hist_sig.size() > (size_t) sp) sl.hist_sig.resize((size_t) sp);
                    sl.last_logits.clear();
                    trim_slot_pages(best_s, sp);
                    L = sp;
                } else {
                    reset_slot(best_s);
                    L = 0;
                }

                rq->cached = L;
                rq->prefill_pos = L;
                if (drafter) {
                    if (L == 0 && active.empty()) {
                        draft_slot = best_s;
                        draft_pos = 0;
                    } else if (draft_slot == best_s && L > 0 && draft_pos >= L && (draft_pos - L) <= 1024 &&
                               L < (int) rq->ids.size()) {
                        draft_pos = L;
                    } else if (draft_slot == best_s) {
                        draft_slot = -1;
                    }
                }
                if (!ensure_slot_pages(best_s, (int) rq->ids.size() - 1)) {
                    reset_slot(best_s);
                    sl.busy = false;
                    std::printf("ERR %d failed to allocate KV pages\nDONE %d 0 %zu 0 0 cancel 0 0 0\n",
                                rq->rid, rq->rid, rq->ids.size());
                    std::fflush(stdout);
                    continue;
                }

                if (L == (int) rq->ids.size()) {
                    rq->prefilling = false;
                    rq->t1 = rq->t0;
                    if (rq->max_new == 0) {
                        finish_req(*rq, "length");
                        continue;
                    }
                    rq->pending_tok = pick_row(sl.last_logits.data(), *rq);
                    rq->emitted = false;
                } else {
                    rq->prefilling = true;
                }
                active.push_back(std::move(rq));
            }
        };

        const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
        const int slots_check = getenv("IK2_SLOTS_CHECK") ? std::atoi(getenv("IK2_SLOTS_CHECK")) : 0;
        int slots_checked = 0;
        SpecCtl sctl;
        const bool spec_on = drafter && g_fast && g_block;
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : 5;
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        int pf_rr = 0;

        while (true) {
            drain_stdin(active.empty() && waiting.empty() && !quit_req);

            // Cancel any active requests that received STOP
            for (auto& rp : active) {
                if (!rp->done && is_stopped(rp->rid)) finish_req(*rp, "cancel");
            }
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());

            // Cancel any queued requests that received STOP (even behind a page-blocked head)
            for (auto it = waiting.begin(); it != waiting.end();) {
                if (is_stopped((*it)->rid)) {
                    std::printf("DONE %d 0 %zu 0 0 cancel 0 0 0\n", (*it)->rid, (*it)->ids.size());
                    std::fflush(stdout);
                    clear_stopped((*it)->rid);
                    it = waiting.erase(it);
                } else {
                    ++it;
                }
            }

            try_admit();

            if (active.empty()) {
                if (waiting.empty()) {
                    stop_all.store(false);
                    g_cancel = 0;
                    {
                        std::lock_guard<std::mutex> lk(m_in);
                        if (q_in.empty()) stop_rids.clear();
                    }
                    if (quit_req) {
                        pop_dump();
                        break;
                    }
                }
                continue;
            }

            // 1) Interleaved chunked prefill: run one chunk for one prefilling request per step
            {
                Req* pf_req = nullptr;
                for (size_t off = 0; off < active.size(); ++off) {
                    Req& r = *active[(pf_rr + off) % active.size()];
                    if (!r.done && r.prefilling) {
                        pf_req = &r;
                        pf_rr = (int) ((pf_rr + off + 1) % active.size());
                        break;
                    }
                }
                if (pf_req) {
                    Req& r = *pf_req;
                    const int p0 = r.prefill_pos;
                    const int n = std::min(chunk, (int) r.ids.size() - p0);
                    const bool last_c = (p0 + n == (int) r.ids.size());
                    std::vector<float> lo;
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    forward(M, r.ids.data() + p0, n, p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                            std::string(), lo, nullptr, t_exp, r.slot);
                    if (!r.emb_path.empty()) std::swap(g_img, r.pics);
                    if (drafter && draft_slot == r.slot) {
                        if (draft_pos == p0) {
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0);
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                            draft_pos = p0 + n;
                        } else {
                            draft_slot = -1;
                        }
                    }
                    r.prefill_pos = p0 + n;
                    if ((int) r.ids.size() - r.cached > chunk) {
                        const double ms = (now() - r.t0) * 1e3;
                        std::printf("PP %d %d %zu %.0f %.1f %d\n", r.rid, r.prefill_pos, r.ids.size(), ms,
                                    (r.prefill_pos - r.cached) / std::max(1e-3, ms / 1e3), r.cached);
                        std::fflush(stdout);
                    }
                    if (last_c) {
                        Slot& sl = slots[r.slot];
                        sl.hist = r.ids;
                        sl.hist_sig = r.sig;
                        sl.last_logits = lo;
                        Snap& sn = sl.snaps[sl.snap_next];
                        sl.snap_next = (sl.snap_next + 1) % (int) sl.snaps.size();
                        sn.pos = (int) sl.hist.size();
                        snap_copy(r.slot, sn, true);
                        r.t1 = now();
                        r.prefilling = false;
                        if (r.max_new == 0) {
                            finish_req(r, "length");
                        } else {
                            r.pending_tok = pick_row(lo.data(), r);
                            r.emitted = false;
                        }
                    }
                }
            }

            // 2) Emit any newly produced tokens for decoding requests, and finish stopped/maxed ones
            std::vector<Req*> dec;
            bool flushed = false;
            for (auto& rp : active) {
                Req& r = *rp;
                if (r.done || r.prefilling) continue;
                if (!r.emitted) {
                    if (is_stopped(r.rid)) {
                        finish_req(r, "cancel");
                        continue;
                    }
                    std::printf("T %d %d\n", r.rid, r.pending_tok);
                    flushed = true;
                    ++r.n_out;
                    r.emitted = true;
                    if (std::find(eos_ids.begin(), eos_ids.end(), r.pending_tok) != eos_ids.end()) {
                        finish_req(r, "stop");
                        continue;
                    }
                    if (r.n_out >= r.max_new || (int) slots[r.slot].hist.size() >= ctx) {
                        finish_req(r, "length");
                        continue;
                    }
                }
                dec.push_back(&r);
            }
            if (flushed) std::fflush(stdout);

            // 3) Advance decoding requests (solo path with optional DSpark, or CUDA-graphed batched fast_slots)
            if (!dec.empty()) {
                // Ensure KV pages for all decoding requests
                std::vector<Req*> dec_ok;
                dec_ok.reserve(dec.size());
                for (Req* rp : dec) {
                    const int P = (int) slots[rp->slot].hist.size();
                    if (!ensure_slot_pages(rp->slot, P)) {
                        std::printf("NOTE maya-ik2: rid %d stopped early: paged KV pool full (%d pages)\n",
                                    rp->rid, g_kv_total_pages);
                        std::fflush(stdout);
                        finish_req(*rp, "length");
                        continue;
                    }
                    dec_ok.push_back(rp);
                }
                if (dec_ok.size() == 1) {
                    Req& r = *dec_ok[0];
                    const int sl = r.slot;
                    const int P = (int) slots[sl].hist.size();
                    slots[sl].last_logits.clear();
                    const bool can_spec = spec_on && draft_slot == sl && draft_pos == P;
                    int B = can_spec ? sctl.choose(std::min(r.max_new - r.n_out, ctx - P)) : 1;
                    if (B >= 2 && !ensure_slot_pages(sl, P + B - 1)) B = 1;
                    if (B >= 2) {
                        SampleCfg sc;
                        sc.temp = r.temp, sc.top_p = r.top_p, sc.top_k = r.top_k, sc.rng = &r.rng;
                        std::vector<int> next;
                        const double ts = now();
                        spec_step(M, drafter, r.pending_tok, P, B, sc, eos_ids, next, sl);
                        CU(cudaStreamSynchronize(g_s));
                        sctl.took_spec(B, (int) next.size() - 1, now() - ts);
                        slots[sl].hist.push_back(r.pending_tok);
                        for (size_t j = 0; j + 1 < next.size(); ++j) {
                            std::printf("T %d %d\n", r.rid, next[j]);
                            slots[sl].hist.push_back(next[j]);
                            ++r.n_out;
                        }
                        if (next.size() > 1) std::fflush(stdout);
                        draft_pos = (int) slots[sl].hist.size();
                        r.pending_tok = next.back();
                        r.emitted = false;
                    } else {
                        const double ts = now();
                        const OutMode om = r.temp <= 0 ? OutMode::kArgmax : (use_cand ? OutMode::kCand : OutMode::kLogits);
                        std::vector<float> lo;
                        std::vector<int> ag;
                        g_cand.n = -1;
                        forward(M, &r.pending_tok, 1, P, false, om, std::string(), lo, &ag, t_exp, sl);
                        slots[sl].hist.push_back(r.pending_tok);
                        if (drafter && draft_slot == sl && draft_pos == P) {
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                            draft_pos = P + 1;
                        } else if (draft_slot == sl) {
                            draft_slot = -1;
                        }
                        if (can_spec) sctl.took_plain(now() - ts);
                        if (r.temp <= 0) {
                            r.pending_tok = ag[0];
                        } else if (g_cand.n >= 0) {
                            std::vector<std::pair<float, int>> cd(g_cand.n);
                            for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                            r.pending_tok = pick_top_r(cd, r);
                        } else {
                            r.pending_tok = pick_row(lo.data(), r);
                        }
                        r.emitted = false;
                    }
                } else if (dec_ok.size() >= 2) {
                    const int B = (int) dec_ok.size();
                    std::vector<int> toks(B), poss(B), sids(B);
                    bool any_sample = false;
                    for (int b = 0; b < B; ++b) {
                        Req& r = *dec_ok[b];
                        toks[b] = r.pending_tok;
                        poss[b] = (int) slots[r.slot].hist.size();
                        sids[b] = r.slot;
                        slots[r.slot].last_logits.clear();
                        if (r.temp > 0) any_sample = true;
                        if (draft_slot == r.slot) draft_slot = -1;
                    }
                    if (g_fast) {
                        if (slots_checked < slots_check) {
                            // (IK2_SLOTS_CHECK=n: compare fast_slots logits against solo forward() on identical state)
                            const size_t cc[4] = {KD, KD, C, C};
                            std::vector<std::vector<std::vector<float>>> saved_h((size_t) B);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                saved_h[b].reserve(M.V.size() * 4);
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        saved_h[b].emplace_back(3 * cc[i]);
                                        CU(cudaMemcpy(saved_h[b].back().data(), hs[i], 3 * cc[i] * 4,
                                                      cudaMemcpyDeviceToHost));
                                    }
                                }
                            }
                            std::vector<float> lb;
                            fast_slots(M, toks.data(), poss.data(), sids.data(), B, OutMode::kLogits, lb, nullptr);
                            CU(cudaStreamSynchronize(g_s));
                            for (int b = 0; b < B; ++b) {
                                for (size_t l = 0; l < M.V.size(); ++l) {
                                    Layer& Ly = bind_visit(M, (int) l, sids[b]);
                                    float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                                    for (int i = 0; i < 4; ++i) {
                                        CU(cudaMemcpy(hs[i], saved_h[b][l * 4 + i].data(), 3 * cc[i] * 4,
                                                      cudaMemcpyHostToDevice));
                                    }
                                }
                            }
                            double mx = 0, kl = 0;
                            int dis = 0;
                            for (int b = 0; b < B; ++b) {
                                std::vector<float> ref_row;
                                forward(M, &toks[b], 1, poss[b], false, OutMode::kLogits, std::string(), ref_row,
                                        nullptr, t_exp, sids[b]);
                                const float* a = ref_row.data();
                                const float* br = lb.data() + (size_t) b * c.n_vocab;
                                double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                                for (int v = 0; v < c.n_vocab; ++v)
                                    ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) br[v]);
                                for (int v = 0; v < c.n_vocab; ++v)
                                    sa += std::exp(a[v] - ma), sb += std::exp(br[v] - mb);
                                for (int v = 0; v < c.n_vocab; ++v) {
                                    mx = std::max(mx, (double) std::fabs(a[v] - br[v]));
                                    const double pa = std::exp(a[v] - ma) / sa;
                                    if (pa > 0)
                                        kl += pa * ((a[v] - ma - std::log(sa)) - (br[v] - mb - std::log(sb)));
                                }
                                const int aa = (int) (std::max_element(a, a + c.n_vocab) - a);
                                const int ab = (int) (std::max_element(br, br + c.n_vocab) - br);
                                dis += aa != ab;
                                Req& r = *dec_ok[b];
                                slots[r.slot].hist.push_back(r.pending_tok);
                                r.pending_tok = pick_row(a, r);
                                r.emitted = false;
                            }
                            std::fprintf(stderr,
                                         "slots check, step %d (B=%d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                                         slots_checked, B, mx, kl / B, dis);
                            std::fflush(stderr);
                            ++slots_checked;
                        } else {
                        const OutMode om = any_sample ? (use_cand ? OutMode::kCand : OutMode::kLogits) : OutMode::kArgmax;
                        std::vector<float> lo;
                        std::vector<int> ag;
                        fast_slots(M, toks.data(), poss.data(), sids.data(), B, om, lo, &ag);
                        for (int b = 0; b < B; ++b) {
                            Req& r = *dec_ok[b];
                            slots[r.slot].hist.push_back(r.pending_tok);
                            if (r.temp <= 0) {
                                r.pending_tok = (om == OutMode::kLogits)
                                                    ? pick_row(lo.data() + (size_t) b * c.n_vocab, r)
                                                    : ag[b];
                            } else if (om == OutMode::kCand) {
                                std::vector<std::pair<float, int>> cd;
                                if (block_cands(M, b, cd)) {
                                    r.pending_tok = pick_top_r(cd, r);
                                } else {
                                    std::vector<float> row((size_t) c.n_vocab);
                                    CU(cudaMemcpy(row.data(), dev_work(0).logits + (size_t) b * c.n_rows,
                                                  (size_t) c.n_vocab * 4, cudaMemcpyDeviceToHost));
                                    r.pending_tok = pick_row(row.data(), r);
                                }
                            } else {
                                r.pending_tok = pick_row(lo.data() + (size_t) b * c.n_vocab, r);
                            }
                            r.emitted = false;
                        }
                        }
                    } else {
                        for (int b = 0; b < B; ++b) {
                            Req& r = *dec_ok[b];
                            const OutMode om = r.temp <= 0 ? OutMode::kArgmax : OutMode::kLogits;
                            std::vector<float> lo;
                            std::vector<int> ag;
                            forward(M, &toks[b], 1, poss[b], false, om, std::string(), lo, &ag, t_exp, sids[b]);
                            slots[r.slot].hist.push_back(r.pending_tok);
                            r.pending_tok = r.temp <= 0 ? ag[0] : pick_row(lo.data(), r);
                            r.emitted = false;
                        }
                    }
                }
            }

            // Sweep finished requests
            active.erase(std::remove_if(active.begin(), active.end(), [](const std::unique_ptr<Req>& p) { return p->done; }),
                         active.end());
            if (active.empty() && waiting.empty()) {
                stop_all.store(false);
                g_cancel = 0;
            }
        }
        return 0;
    }

    if (serve) {
        // --serve: requests on stdin, a line each - "GEN max_new temperature top_p seed stop,stop ids,ids,..." - and
        // the answer on stdout as "@TOK id" lines then "@END reason prompt_tokens cached_tokens prompt_s gen_s".  The
        // tokens whose state the model holds are kept: a request that starts with them runs only what follows.
        std::vector<int> hist;
        std::vector<uint64_t> hist_sig;   // a picture row's hash at its position (shorter than hist: the rest are tokens)
        std::vector<float> last;
        double t_exp = 0;
        // Snapshots of every short conv's history (plus sliding-layer KV windows in host RAM) at the end of a
        // request's prompt (before its generation): an agent's next turn usually agrees with the last one up to
        // there and no further (the model's own reply comes back re-rendered, its thinking dropped), so the state
        // goes back to that point instead of the start. Full-layer KV needs nothing: positions rewrite cleanly.
        struct Snap {
            int pos = -1;
            std::vector<float*> h;   // [layer * 4 + conv]
            std::vector<std::vector<uint8_t>> kv_k, kv_v;
        };
        const size_t kv_elem_b = g_kv_fp8 ? 1 : 2;
        std::vector<Snap> snaps(8);
        for (auto& sn : snaps) {
            sn.kv_k.resize(M.V.size());
            sn.kv_v.resize(M.V.size());
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                auto& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                const size_t cc[4] = {KD, KD, C, C};
                for (int i = 0; i < 4; ++i) sn.h.push_back(dalloc<float>(3 * cc[i]));
                if (Ly.sliding && Ly.kv_cap < ctx) {
                    const size_t bytes = (size_t) c.window * KD * kv_elem_b;
                    sn.kv_k[l].resize(bytes);
                    sn.kv_v[l].resize(bytes);
                }
            }
        }
        int snap_next = 0;
        auto snap_copy = [&](Snap& sn, bool save) {
            const size_t cc[4] = {KD, KD, C, C};
            const cudaMemcpyKind kv_dir = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            const size_t row_b = (size_t) KD * kv_elem_b;
            for (size_t l = 0; l < M.V.size(); ++l) {   // (l: a visit)
                Layer& Ly = bind_visit(M, (int) l);
                use_dev(Ly.dev);
                float* hs[4] = {Ly.h_k, Ly.h_v, Ly.h_attn, Ly.h_mlp};
                for (int i = 0; i < 4; ++i) {
                    float* sv = sn.h[l * 4 + i];
                    CU(cudaMemcpyAsync(save ? sv : hs[i], save ? hs[i] : sv, 3 * cc[i] * 4, cudaMemcpyDeviceToDevice, g_s));
                }
                if (sn.pos > 0 && Ly.sliding && Ly.kv_cap < ctx) {
                    const int w = std::min(sn.pos, c.window);
                    const int k_start = sn.pos - w;
                    const int s0 = k_start % Ly.kv_cap;
                    const int n1 = std::min(w, Ly.kv_cap - s0);
                    const int n2 = w - n1;
                    uint8_t* dk = g_kv_fp8 ? Ly.kc8 : (uint8_t*) Ly.kc;
                    uint8_t* dv = g_kv_fp8 ? Ly.vc8 : (uint8_t*) Ly.vc;
                    uint8_t* hk = sn.kv_k[l].data();
                    uint8_t* hv = sn.kv_v[l].data();
                    CU(cudaMemcpyAsync(save ? hk : dk + (size_t) s0 * row_b, save ? dk + (size_t) s0 * row_b : hk,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    CU(cudaMemcpyAsync(save ? hv : dv + (size_t) s0 * row_b, save ? dv + (size_t) s0 * row_b : hv,
                                       (size_t) n1 * row_b, kv_dir, g_s));
                    if (n2 > 0) {
                        CU(cudaMemcpyAsync(save ? hk + (size_t) n1 * row_b : dk,
                                           save ? dk : hk + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                        CU(cudaMemcpyAsync(save ? hv + (size_t) n1 * row_b : dv,
                                           save ? dv : hv + (size_t) n1 * row_b, (size_t) n2 * row_b, kv_dir, g_s));
                    }
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
        };
        auto reset = [&]() {
            for (auto& sn : snaps) sn.pos = -1;
            for (int vis = 0; vis < (int) M.V.size(); ++vis) {
                Layer& Ly = bind_visit(M, vis);
                use_dev(Ly.dev);
                CU(cudaMemset(Ly.h_k, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_v, 0, 3 * KD * 4));
                CU(cudaMemset(Ly.h_attn, 0, 3 * C * 4));
                CU(cudaMemset(Ly.h_mlp, 0, 3 * C * 4));
            }
            hist.clear();
            hist_sig.clear();
            last.clear();
        };
        // IK2_SLOT_KEEP (8; 0: off): conversations kept in host RAM.  The state above is one conversation's; a request
        // from another (an agent's side call: a summary, a sub-task, a picture's description) threw it away, and the
        // next turn of the first read its whole prompt again (10-20 s at 100k tokens).  Now the conversation held is
        // parked first, at its latest snapshot (the full layers' KV rows before it, the snapshot's conv histories and
        // sliding windows, the drafter's context), and a request that continues a parked one gets it back in a copy
        // instead of a read.  The parked take at most half of the RAM free now over a 4 GiB reserve, counting what
        // they hold (IK2_SLOT_RAM_GB: at most that), and at most IK2_SLOT_KEEP; the least recently used is given up first.
        struct Park {
            std::vector<int> ids;                               // the tokens before its point
            std::vector<uint64_t> sig;                          // their pictures' hashes (as hist_sig: may be shorter)
            std::vector<std::vector<uint8_t>> h, kv_k, kv_v;    // conv histories [visit * 4 + conv]; K / V [visit]
            std::vector<uint8_t> draft;                         // the drafter's context caches
            size_t bytes = 0;
            uint64_t tick = 0;
        };
        std::vector<std::unique_ptr<Park>> parks;
        const size_t kParkMax = getenv("IK2_SLOT_KEEP") ? (size_t) std::clamp(atoi(getenv("IK2_SLOT_KEEP")), 0, 64) : 8;
        const bool park_on = kParkMax > 0;
        const double park_cap_gib = getenv("IK2_SLOT_RAM_GB") ? std::atof(getenv("IK2_SLOT_RAM_GB")) : 0.0;
        constexpr int kParkLeast = 2048;   // a shorter conversation is read again in about a second
        constexpr int kParkGain = 1024;    // a parked one comes back when it gives a request this many more tokens
        uint64_t park_tick = 0;
        double park_trimmed = -1e9;   // (when the working set was last handed back: see park_live)
        auto ram_free_now = []() -> double {   // bytes the OS can give now (Windows: RAM and commit both), 0: unknown
#ifdef _WIN32
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof(ms);
            return GlobalMemoryStatusEx(&ms) ? (double) std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0.0;
#else
            double kb = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f))
                    if (std::sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
                std::fclose(f);
            }
            return kb * 1024;
#endif
        };
        // a's tokens and pictures are where b starts
        auto starts = [](const std::vector<int>& a, const std::vector<uint64_t>& as, const std::vector<int>& b,
                         const std::vector<uint64_t>& bs) {
            if (a.size() > b.size()) return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i] != b[i] || (i < as.size() ? as[i] : 0) != (i < bs.size() ? bs[i] : 0)) return false;
            return true;
        };
        auto ring = [&](int v) { return M.L[M.V[v].l].sliding && M.V[v].kv_cap < ctx; };
        auto park_live = [&](const Snap& sn, const Park* keep) {
            const double t0 = now(), G = 1073741824.0;
            const int pos = sn.pos;
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            size_t need = drafter ? ik2::draft::context_bytes(drafter, pos) : 0;
            for (int v = 0; v < (int) M.V.size(); ++v)
                need += (size_t) 3 * (2 * KD + 2 * C) * 4 + 2 * (size_t) (ring(v) ? std::min(pos, c.window) : pos) * row_b;
            // (the same conversation parked at an earlier point: this one replaces it)
            for (size_t i = 0; i < parks.size();)
                if (parks[i].get() != keep && starts(parks[i]->ids, parks[i]->sig, hist, hist_sig) &&
                    parks[i]->ids.size() <= (size_t) pos)
                    parks.erase(parks.begin() + (long) i);
                else
                    ++i;
            size_t held = 0;
            for (auto& p : parks) held += p->bytes;
            double free_b = ram_free_now();
#ifdef _WIN32
            // The model file's pages stay in the engine's working set after the load, though the weights are in
            // VRAM, and Windows counts them as taken.  Handed back to its standby list (a page used again comes
            // back from there) they are free for this - about the model's size.
            if ((double) need > ((double) held + free_b - 4 * G) / 2 - (double) held && now() - park_trimmed > 60) {
                park_trimmed = now();
                SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
                free_b = ram_free_now();
            }
#endif
            double room = ((double) held + free_b - 4 * G) / 2;
            if (park_cap_gib > 0) room = std::min(room, park_cap_gib * G);
            while (!parks.empty() && ((double) (held + need) > room || parks.size() >= kParkMax)) {
                int lru = -1;
                for (int i = 0; i < (int) parks.size(); ++i)
                    if (parks[i].get() != keep && (lru < 0 || parks[i]->tick < parks[lru]->tick)) lru = i;
                if (lru < 0) break;
                held -= parks[lru]->bytes;
                parks.erase(parks.begin() + lru);
            }
            if ((double) (held + need) > room || parks.size() >= kParkMax) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (%.2f GiB; room for %.2f GiB)\n", pos,
                             need / G, std::max(0.0, room - held) / G);
                return;
            }
            auto p = std::make_unique<Park>();
            try {
                p->ids.assign(hist.begin(), hist.begin() + pos);
                p->sig.assign(hist_sig.begin(), hist_sig.begin() + (long) std::min(hist_sig.size(), (size_t) pos));
                p->h.resize(M.V.size() * 4);
                p->kv_k.resize(M.V.size());
                p->kv_v.resize(M.V.size());
                for (int v = 0; v < (int) M.V.size(); ++v) {
                    Layer& Ly = bind_visit(M, v);
                    use_dev(Ly.dev);
                    for (int i = 0; i < 4; ++i) {
                        p->h[v * 4 + i].resize(3 * cc[i] * 4);
                        CU(cudaMemcpyAsync(p->h[v * 4 + i].data(), sn.h[v * 4 + i], 3 * cc[i] * 4, cudaMemcpyDeviceToHost, g_s));
                    }
                    if (ring(v)) {   // (the snapshot's window, in host RAM already)
                        const size_t n = (size_t) std::min(pos, c.window) * row_b;
                        p->kv_k[v].assign(sn.kv_k[v].begin(), sn.kv_k[v].begin() + (long) n);
                        p->kv_v[v].assign(sn.kv_v[v].begin(), sn.kv_v[v].begin() + (long) n);
                    } else {         // (the rows of positions 0 .. pos - 1)
                        const size_t n = (size_t) pos * row_b;
                        p->kv_k[v].resize(n);
                        p->kv_v[v].resize(n);
                        CU(cudaMemcpyAsync(p->kv_k[v].data(), g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, n, cudaMemcpyDefault, g_s));
                        CU(cudaMemcpyAsync(p->kv_v[v].data(), g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, n, cudaMemcpyDefault, g_s));
                    }
                }
                for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
                if (drafter) {
                    p->draft.resize(ik2::draft::context_bytes(drafter, pos));
                    ik2::draft::save_context(drafter, pos, p->draft.data());
                }
            } catch (const std::bad_alloc&) {
                std::fprintf(stderr, "ik2 slots: a conversation of %d tokens not kept (no RAM for %.2f GiB)\n", pos, need / G);
                return;
            }
            p->bytes = need;
            p->tick = ++park_tick;
            parks.push_back(std::move(p));
            std::fprintf(stderr, "ik2 slots: kept a conversation of %d tokens (%.2f GiB) in %.0f ms; %zu kept, %.2f GiB\n",
                         pos, need / G, (now() - t0) * 1e3, parks.size(), (held + need) / G);
        };
        auto park_restore = [&](Park& p) {
            const double t0 = now();
            const int pos = (int) p.ids.size();
            const size_t row_b = (size_t) KD * kv_elem_b, cc[4] = {KD, KD, C, C};
            dev_cache(0).kv_rows(pos);   // (IK2_KV_LEND: the rows copied back below)
            for (auto& sn : snaps) sn.pos = -1;   // (they were the other conversation's)
            Snap& sn = snaps[snap_next];
            snap_next = (snap_next + 1) % (int) snaps.size();
            for (int v = 0; v < (int) M.V.size(); ++v) {
                Layer& Ly = bind_visit(M, v);
                use_dev(Ly.dev);
                for (int i = 0; i < 4; ++i)
                    CU(cudaMemcpyAsync(sn.h[v * 4 + i], p.h[v * 4 + i].data(), 3 * cc[i] * 4, cudaMemcpyHostToDevice, g_s));
                if (ring(v)) {
                    std::copy(p.kv_k[v].begin(), p.kv_k[v].end(), sn.kv_k[v].begin());
                    std::copy(p.kv_v[v].begin(), p.kv_v[v].end(), sn.kv_v[v].begin());
                } else {
                    const size_t n = (size_t) pos * row_b;
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.kc8 : (void*) Ly.kc, p.kv_k[v].data(), n, cudaMemcpyDefault, g_s));
                    CU(cudaMemcpyAsync(g_kv_fp8 ? (void*) Ly.vc8 : (void*) Ly.vc, p.kv_v[v].data(), n, cudaMemcpyDefault, g_s));
                }
            }
            for (auto& D : g_dev) CU(cudaStreamSynchronize(D.s));
            sn.pos = pos;
            snap_copy(sn, false);   // (the conv histories and sliding windows into the visits; the snapshot stays)
            if (drafter && !p.draft.empty()) ik2::draft::load_context(drafter, pos, p.draft.data());
            hist = p.ids;
            hist_sig = p.sig;
            last.clear();
            p.tick = ++park_tick;
            std::fprintf(stderr, "ik2 slots: back to a conversation of %d tokens in %.0f ms\n", pos, (now() - t0) * 1e3);
        };
        auto parse_ints = [](const std::string& t) {
            std::vector<int> v;
            for (const char* p = t.c_str(); *p;) {
                if (*p == '-' && p[1] == 0) break;
                v.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
            return v;
        };
#ifdef SIGUSR1
        std::signal(SIGUSR1, on_usr1);
#endif
        // Maya's protocol (serve/server.py's StrataEngine): "GEN <max_new> [key=value ...] <ids>" in; "PP ..." per
        // prompt pass, "T <id>" per token and "DONE <generated> <prompt> <prompt_ms> <decode_ms> <stop|length|cancel>
        // 0 0 <reused>" out; "STOP" mid-request ends it at the next token (or between the prompt's passes), "QUIT"
        // ends the engine.  The tokens a request ends at: --eos, else the GGUF's eos and <|endoftext|>.
        if (eos_ids.empty()) {
            if (const auto* e = S.get("tokenizer.ggml.eos_token_id")) eos_ids.push_back((int) e->u);
            eos_ids.push_back(199999);   // (Inkling 2's <|endoftext|>)
        }
        if (serve_maya) {
            std::printf("INFO engine=ik2 engine_kind=ik2 model=Inkling-2 kv=%s ctx=%d gpus=%d resident=%d%s\n", g_kv_fp8 ? "fp8" : "f16", ctx, n_gpu, g_fast ? 1 : 0,
                        g_suffix_alt && suffix_window ? " copy_src=1" : "");   // (the server then sends copy_src)
            std::printf("READY %d stop\n", ctx);
        } else {
            std::printf("@READY ctx %d\n", ctx);
        }
        std::fflush(stdout);
        // stdin on a thread: a STOP while a request runs is seen at once (the request loop looks at g_cancel)
        // (static: the reader thread is detached and may outlive this scope at QUIT)
        static std::mutex in_m;
        static std::condition_variable in_cv;
        static std::deque<std::string> in_q;
        static bool in_eof = false;
        static std::atomic<bool> busy{false};
        std::thread([]() {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    if (busy) g_cancel = 1;
                    continue;
                }
                std::lock_guard<std::mutex> lk(in_m);
                in_q.push_back(l);
                in_cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(in_m);
            in_eof = true;
            in_cv.notify_one();
        }).detach();
        auto next_line = [&](std::string& l) {
            std::unique_lock<std::mutex> lk(in_m);
            in_cv.wait(lk, [&] { return !in_q.empty() || in_eof; });
            if (in_q.empty()) return false;
            l = std::move(in_q.front());
            in_q.pop_front();
            return true;
        };
        std::string line;
        std::mt19937_64 rng(1234);
        // speculative decoding (--draft, the resident path): the controller decides each step; IK2_DRAFT_WIDTH the
        // widest window, IK2_DRAFT_ADAPT=0 always that wide
        SpecCtl sctl;
        ModeTrack mtrack;   // (what the model is writing, off its own tokens: the controller's mode)
        // (the cache path too: spec_step's window through forward(); a copy window goes first when the request
        //  repeats itself)
        const bool spec_on = drafter && (g_fast ? g_block : true);
        sctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : g_fast ? 5 : 8;
        // IK2_DRAFT_LEARN=1 (the cache path): no priors - the plain token's and each width's cost measured as the
        // steps run (SpecCtl::learn), for a machine the priors below were not measured on
        // (on by default on the cache path: measured on the machine the priors came from, the same speed or better -
        //  round 3, the coding session's replay +1.5%; IK2_DRAFT_LEARN=0 takes the RTX 4060's priors)
        sctl.learn = !g_fast && (getenv("IK2_DRAFT_LEARN") ? std::atoi(getenv("IK2_DRAFT_LEARN")) != 0 : true);
        if (!g_fast && !sctl.learn) {   // (the controller's priors: measured on the cache path, RTX 4060 8 GB, 131072
                                        //  context - a plain token 24.4 ms, a window of b inputs, the drafting's 8.5
                                        //  ms with it)
            const double win[kBlockMax + 1] = {0, 0, 36.7, 41.3, 45.8, 49.7, 53.6, 57.2, 60.8};
            sctl.c_plain = 24.4e-3;
            for (int b = 2; b <= kBlockMax; ++b) sctl.c[b] = (win[b] + 8.5) * 1e-3;
        }
        sctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        while (next_line(line)) {
            std::istringstream in(line);
            std::string cmd, stops_s, ids_s, emb_path;
            int max_new = 0, top_k = 0;
            double temp = 0, top_p = 1;
            long long seed = -1;
            in >> cmd;
            if (cmd == "QUIT") {
                pop_dump();
                tok_summary();
                if (g_tail_n)
                    std::fprintf(stderr,
                                 "IK2_SAMPLE_TAIL: %llu rows sampled over the whole vocabulary, %llu tokens from past "
                                 "the 1000 largest, %llu rows whose logits came whole\n",
                                 (unsigned long long) g_tail_n, (unsigned long long) g_tail_hits,
                                 (unsigned long long) g_tail_full);
                break;
            }
            // GENI: GEN with the request's pictures - "GENI <max_new> [key=value ...] <pictures file> <ids>", the file
            // the image encoder's rows (SVE1 records back to back), one row an image token of the ids in order
            const bool geni = cmd == "GENI";
            if (cmd != "GEN" && !geni) {   // (Maya's PAUSE / WRAP and the like: not offered in READY, so not sent)
                if (!serve_maya) {
                    std::printf("@END error unknown_command 0 0 0 0\n");
                    std::fflush(stdout);
                }
                continue;
            }
            std::vector<int> stops, copy_src;   // (copy_src: IK2_SUFFIX_ALT's second source of proposals)
            if (serve_maya) {
                in >> max_new;
                std::string w;
                while (in >> w) {
                    const size_t eq = w.find('=');
                    if (eq == std::string::npos) {
                        if (geni && emb_path.empty() && ids_s.empty() && w.find_first_not_of("0123456789,-") != std::string::npos)
                            emb_path = w;   // (the pictures' file comes before the ids)
                        else
                            ids_s = w;
                        continue;
                    }
                    const std::string k = w.substr(0, eq), v = w.substr(eq + 1);
                    if (k == "temperature") temp = std::atof(v.c_str());
                    else if (k == "top_p") top_p = std::atof(v.c_str());
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "seed") seed = std::atoll(v.c_str());
                    else if (k == "copy_src" && g_suffix_alt) copy_src = parse_ints(v);   // (IK2_SUFFIX_ALT)
                }
                stops = eos_ids;
            } else {
                in >> max_new >> temp >> top_p >> seed >> stops_s >> ids_s;
                stops = parse_ints(stops_s);
            }
            const std::vector<int> ids = parse_ints(ids_s);
            std::vector<int> forced;   // (measurement: IK2_FORCE_Q=FILE, a line of ids a request - the tokens it "generates")
            {
                static std::ifstream fq;
                static bool fq_open = false;
                if (!fq_open && getenv("IK2_FORCE_Q")) fq.open(getenv("IK2_FORCE_Q")), fq_open = true;
                std::string fl;
                if (fq_open && std::getline(fq, fl)) forced = parse_ints(fl);
                if (!forced.empty()) max_new = (int) forced.size();
            }
            // (IK2_SCHED_IN / IK2_SCHED_OUT: a forced request's drafting steps replayed / recorded, a line a request)
            std::vector<std::vector<int>> sched;   // (a step: its width, then its drafts)
            size_t sched_at = 0, sched_past = 0;
            std::string sched_rec;
            const bool sched_in = getenv("IK2_SCHED_IN") && !forced.empty() && !g_fast;
            const bool sched_out = getenv("IK2_SCHED_OUT") && !forced.empty() && !g_fast;
            if (sched_in) {
                static std::ifstream sf(getenv("IK2_SCHED_IN"));
                std::string sl;
                if (!std::getline(sf, sl)) die("IK2_SCHED_IN: no line for this request");
                std::istringstream ss(sl);
                for (std::string w; ss >> w;) {
                    const size_t colon = w.find(':');
                    std::vector<int> st{std::atoi(w.c_str())};
                    if (colon != std::string::npos)
                        for (int d : parse_ints(w.substr(colon + 1))) st.push_back(d);
                    sched.push_back(std::move(st));
                }
            }
            if (ids.empty() || (int) ids.size() + max_new > ctx) {
                if (serve_maya)
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n",
                                ids.empty() ? "an empty prompt" :
                                    ("the prompt and max_tokens pass the context (" + std::to_string(ctx) + ")").c_str(),
                                ids.size());
                else
                    std::printf("@END error %s %zu 0 0 0\n", ids.empty() ? "empty_prompt" : "context_length", ids.size());
                std::fflush(stdout);
                continue;
            }
            g_img.clear();
            std::vector<uint64_t> sig(ids.size(), 0);
            if (!emb_path.empty()) {
                const std::string err = load_pictures(emb_path, ids, image_token, c.C, g_img, sig);
                if (!err.empty()) {
                    g_img.clear();
                    std::printf("ERR %s\nDONE 0 %zu 0 0 cancel 0 0 0\n", err.c_str(), ids.size());
                    std::fflush(stdout);
                    continue;
                }
            }
            busy = true;
            if (seed >= 0) rng.seed((uint64_t) seed);
            // (IK2_RNG_POS: the numbers come from the seed and the positions; without a seed one from rng)
            const uint64_t pos_seed = g_rng_pos ? (seed >= 0 ? (uint64_t) seed : rng()) : 0;
            g_tail_inv_t = g_sample_tail && temp > 0 ? (float) (1.0 / temp) : 0.0f;   // (IK2_SAMPLE_TAIL)
            long long pick_pos = 0;   // (IK2_RNG_POS: the position the next pick_top is for)
            g_cancel = 0;
            size_t L = 0;   // (a picture's position is the same only with the same rows: its hash beside its token)
            auto hsig = [&](size_t i) { return i < hist_sig.size() ? hist_sig[i] : (uint64_t) 0; };
            while (L < hist.size() && L < ids.size() && hist[L] == ids[L] && hsig(L) == sig[L]) ++L;
            if (park_on && (hist.size() >= (size_t) kParkLeast || !parks.empty())) {
                int live = 0;   // what the state held gives this request (as below: L, or a snapshot at or before it)
                if (L == hist.size() && (L < ids.size() || !last.empty())) live = (int) L;
                else
                    for (auto& sn : snaps)
                        if (sn.pos >= 0 && sn.pos <= (int) L && sn.pos < (int) ids.size()) live = std::max(live, sn.pos);
                int top = -1;   // the held conversation's latest snapshot: what parking it keeps
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (snaps[i].pos >= 0 && (top < 0 || snaps[i].pos > snaps[top].pos)) top = i;
                Park* back = nullptr;   // the parked conversation this request goes on from the furthest
                for (auto& p : parks)
                    if (p->ids.size() < ids.size() && (int) p->ids.size() > live + kParkGain &&
                        (!back || p->ids.size() > back->ids.size()) && starts(p->ids, p->sig, ids, sig))
                        back = p.get();
                if (top >= 0 && snaps[top].pos >= kParkLeast && snaps[top].pos > live + kParkGain)
                    park_live(snaps[top], back);
                if (back) {
                    park_restore(*back);
                    L = hist.size();
                }
            }
            if (L < hist.size() || L == ids.size()) {
                // back to the latest snapshot at or before L that leaves a token to run (one past it is dropped:
                // its position's state follows from a prefix the request does not share)
                int best = -1;
                for (int i = 0; i < (int) snaps.size(); ++i)
                    if (snaps[i].pos >= 0 && snaps[i].pos <= (int) L && snaps[i].pos < (int) ids.size() &&
                        (best < 0 || snaps[i].pos > snaps[best].pos))
                        best = i;
                if (L == hist.size() && L == ids.size() && !last.empty()) {
                    // (the same tokens again: the last logits answer)
                } else if (best >= 0) {
                    const int sp = snaps[best].pos;
                    snap_copy(snaps[best], false);
                    for (auto& sn : snaps)
                        if (sn.pos > sp) sn.pos = -1;
                    hist.resize(sp);
                    if (hist_sig.size() > (size_t) sp) hist_sig.resize(sp);
                    last.clear();
                    L = sp;
                } else {
                    reset(), L = 0;
                }
            }
            const int cached = (int) L;
            const double t0 = now();
            const uint64_t miss0 = dev_cache(0).misses, bytes0 = dev_cache(0).bytes_up;
            for (auto& v : g_cnt_hist) v = 0;
            for (auto& v : g_src_hist) v = 0;
            bool cancelled = false;
            if (tier_active && ids.size() - L >= (size_t)2 * chunk) replace_expert_pools(M, false);
            if (L < ids.size()) {
                const int T_sup = g_dev[0].W.T_sup;
                const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
                if (T_sup > 0 && (n_gpu == 1 || dual()) && (int) (ids.size() - L) > 64) {
                    BigScratch bs;
                    const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) (ids.size() - L), (int) ids.size(), bs);
                    for (size_t p0 = L; p0 < ids.size(); p0 += T_pass) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(T_pass, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        g_sup_last = last_c;
                        forward_prefill_sup(M, ids.data() + p0, n, (int) p0, sub_chunk,
                                            last_c ? OutMode::kLogits : OutMode::kNone, lo, nullptr, t_exp);
                        g_sup_last = false;
                        if (last_c) last = std::move(lo);
                        if (drafter) draft_pass(drafter, n, (int) p0, last_c);   // (its context, from the taps)
                        if (serve_maya) {   // (read, total, ms, tok/s, reused)
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), (int) L);
                            std::fflush(stdout);
                        }
                    }
                    big_end(g_dev[0].W, dev_cache(0), bs);
                    if (!cancelled) refill(M, dev_cache(0));
                    else g_lent_owners.clear();
                } else {
                    for (size_t p0 = L; p0 < ids.size(); p0 += chunk) {
                        if (g_cancel) {   // (a prompt half run: nothing of it is kept)
                            cancelled = true;
                            break;
                        }
                        const int n = (int) std::min<size_t>(chunk, ids.size() - p0);
                        const bool last_c = p0 + n == ids.size();
                        std::vector<float> lo;
                        forward(M, ids.data() + p0, n, (int) p0, false, last_c ? OutMode::kLogits : OutMode::kNone,
                                std::string(), lo, nullptr, t_exp);
                        if (last_c) last = std::move(lo);
                        if (drafter) {   // (the drafter's context for these positions, from their taps)
                            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, (int) p0);
                            if (last_c) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                        }
                        if (serve_maya && ids.size() - L > (size_t)chunk) {
                            const double ms = (now() - t0) * 1e3;
                            std::printf("PP %zu %zu %.0f %.1f %d\n", p0 + n, ids.size(), ms,
                                        (p0 + n - L) / std::max(1e-3, ms / 1e3), cached);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            if (cancelled) {
                reset();
                if (serve_maya) std::printf("DONE 0 %zu %.1f 0 cancel 0 0 %d\n", ids.size(), (now() - t0) * 1e3, cached);
                else std::printf("@END cancelled %zu %d %.3f %.3f\n", ids.size(), cached, now() - t0, 0.0);
                std::fflush(stdout);
                busy = false;
                continue;
            }
            if (L < ids.size()) {
                hist = ids;
                hist_sig = sig;
                Snap& sn = snaps[snap_next];
                snap_next = (snap_next + 1) % (int) snaps.size();
                sn.pos = (int) hist.size();
                snap_copy(sn, true);
            }
            place_decode(M, (int)ids.size());
            const double t1 = now();
            if (getenv("IK2_STATS"))
                std::printf("prefill stats: %zu tokens run, %llu expert copies (%.1f GiB) in %.2f s; experts that ran 1 / 2 / 3-7 / 8+ "
                            "tokens: %llu / %llu / %llu / %llu\n",
                            ids.size() - (size_t) cached, (unsigned long long) (dev_cache(0).misses - miss0),
                            (dev_cache(0).bytes_up - bytes0) / 1073741824.0, t1 - t0,
                            (unsigned long long) g_cnt_hist[0], (unsigned long long) g_cnt_hist[1],
                            (unsigned long long) g_cnt_hist[2], (unsigned long long) g_cnt_hist[3]);
            if (getenv("IK2_STATS"))
                std::printf("prefill sources: used and cached %llu, used and prefetched %llu, used and copied after the "
                            "routing %llu, prefetched and unused %llu\n",
                            (unsigned long long) g_src_hist[0], (unsigned long long) g_src_hist[1],
                            (unsigned long long) g_src_hist[2], (unsigned long long) g_src_hist[3]);
            // softmax(logits / T) over the top_p mass of the 1000 largest of the (logit, token) pairs given (the
            // whole vocabulary, or the candidates the resident token path found on the device: every logit of the
            // highest bins that hold 1000 - the same 1000 either way; ties: the lower token first)
            int tail_row = -1;   // (IK2_SAMPLE_TAIL: the kCand row pick_top's candidates are; -2 a whole row given)
            auto pick_top = [&](std::vector<std::pair<float, int>>& cd) -> int {
                SampleCfg tc;
                tc.temp = temp, tc.top_p = top_p, tc.top_k = top_k;
                if (g_sample_tail && temp > 0 && !(top_k > 0 && top_k <= kCandK) &&
                    (tail_row == -2 || tail_wanted(tc, tail_row))) {
                    const auto dist =
                        tail_row == -2 ? dist_whole(cd, tc) : sample_dist_tail(cd, tc, tail_row, c.n_vocab);
                    const double u01 = g_rng_pos ? pos_u(pos_seed, pick_pos)
                                                 : std::uniform_real_distribution<double>(0, 1)(rng);
                    return pick_dist(dist, u01, tail_row, c.n_vocab, temp);
                }
                const int kk = std::min((int) cd.size(), top_k > 0 ? std::min(top_k, kCandK) : kCandK);
                std::partial_sort(cd.begin(), cd.begin() + kk, cd.end(),
                                  [](const std::pair<float, int>& a2, const std::pair<float, int>& b2) {
                                      return a2.first > b2.first || (a2.first == b2.first && a2.second < b2.second);
                                  });
                std::vector<double> pr(kk);
                double z = 0;
                for (int j = 0; j < kk; ++j) z += (pr[j] = std::exp((cd[j].first - cd[0].first) / temp));
                double acc = 0;
                int keep = kk;
                for (int j = 0; j < kk; ++j) {
                    acc += pr[j] / z;
                    if (acc >= top_p) {
                        keep = j + 1;
                        break;
                    }
                }
                double zk = 0;
                for (int j = 0; j < keep; ++j) zk += pr[j];
                double u = g_rng_pos ? pos_u(pos_seed, pick_pos) * zk
                                     : std::uniform_real_distribution<double>(0, zk)(rng);
                for (int j = 0; j < keep; ++j) {
                    u -= pr[j];
                    if (u <= 0) return cd[j].second;
                }
                return cd[keep - 1].second;
            };
            auto pick = [&](const float* r) -> int {
                if (temp <= 0) return (int) (std::max_element(r, r + c.n_vocab) - r);
                std::vector<std::pair<float, int>> cd(c.n_vocab);
                for (int v = 0; v < c.n_vocab; ++v) cd[v] = {r[v], v};
                tail_row = -2;
                return pick_top(cd);
            };
            auto pick_cand = [&]() -> int {
                std::vector<std::pair<float, int>> cd(g_cand.n);
                for (int i = 0; i < g_cand.n; ++i) cd[i] = {g_cand.val[i], g_cand.idx[i]};
                tail_row = 0;
                return pick_top(cd);
            };
            // IK2_CAND=0: sampling takes the whole vocabulary's logits from the device every token
            const bool use_cand = !(getenv("IK2_CAND") && !std::atoi(getenv("IK2_CAND")));
            bool cand = false;   // the last token's logits came as candidates (g_cand), not in `last`
            const char* reason = "length";
            int n_out = 0;
            int greedy_tok = temp <= 0 && !last.empty() ? pick(last.data()) : -1;
            int pending_sample = -1;
            // (a forced request - IK2_FORCE_Q - "picks" its own tokens: a window's proposals are checked against them)
            int suffix_base = 0;   // the request's token a window's row 0 picks
            // (a window's row j: its logits r, or with r null its candidates - rcand; the same pick either way)
            auto pick_row = [&](const float* r, int j) -> int {
                if (r) return pick(r);
                std::vector<std::pair<float, int>> cd;
                rcand(j, c.n_vocab, cd);
                tail_row = (int) cd.size() == c.n_vocab ? -2 : j;   // (overflowed: its whole row)
                if (temp > 0) return pick_top(cd);
                auto best = cd.begin();
                for (auto it = cd.begin(); it != cd.end(); ++it)
                    if (it->first > best->first || (it->first == best->first && it->second < best->second)) best = it;
                return best->second;
            };
            long long win_pos = 0;   // (a window's row 0's position: IK2_RNG_POS)
            const RowSampler suffix_sample =
                !forced.empty() ? RowSampler([&](const float* r, int j) {
                    const int at = suffix_base + j;
                    pick_pos = win_pos + j;
                    return at < (int) forced.size() ? forced[at] : pick_row(r, j);
                })
                : temp > 0 ? RowSampler([&](const float* r, int j) { return pick_pos = win_pos + j, pick_row(r, j); })
                           : RowSampler{};
            int suffix_at = 0;
            SuffixStats suffix_stats;
            size_t next_placement = hist.size() + kPlacementInterval;
            static const int meas_win = getenv("IK2_WIN") ? std::atoi(getenv("IK2_WIN")) : 0;
            const bool meas_on = getenv("IK2_MEAS") != nullptr;
            const MeasSnap meas0 = meas_take();
            MeasSnap meas_w = meas0;
            int meas_fw = 0, meas_fw_w = 0;
            if (spec_on) mtrack.begin(ids);
            for (int i = 0; i < max_new; ++i) {
                if (meas_on && meas_win && meas_fw - meas_fw_w >= meas_win) {
                    const MeasSnap mn = meas_take();
                    meas_print("WIN", meas_w, mn, meas_fw - meas_fw_w, (int) hist.size());
                    meas_w = mn, meas_fw_w = meas_fw;
                }
                if (g_managed_experts && hist.size() >= next_placement) {
                    place_decode(M, (int)hist.size());
                    next_placement = hist.size() + kPlacementInterval;
                }
                if (g_cancel) {
                    reason = "cancelled";
                    break;
                }
                pick_pos = (long long) hist.size();   // (the token picked here goes there)
                const int tok = i < (int) forced.size() ? forced[i]
                                : temp <= 0           ? greedy_tok
                                : pending_sample >= 0 ? pending_sample
                                : cand                ? pick_cand()
                                                      : pick(last.data());
                pending_sample = -1;
                ++n_out;
                std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", tok);
                std::fflush(stdout);
                if (spec_on) mtrack.see(tok);
                if (forced.empty() && std::find(stops.begin(), stops.end(), tok) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (i + 1 == max_new) break;
                ++meas_fw;
                if (suffix_window && i >= suffix_at) {
                    std::vector<int> next;
                    suffix_base = i + 1;
                    win_pos = (long long) hist.size() + 1;
                    const int n =
                        verify_suffix(M, hist, tok, max_new - i - 1, stops, next, t_exp, suffix_stats, suffix_sample,
                                      use_cand, copy_src.empty() ? nullptr : &copy_src);
                    if (n && spec_on) {   // (the drafter's context for the kept positions: their taps)
                        ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, (int) hist.size());
                        ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
                    }
                    if (n) {
                        hist.push_back(tok);
                        if (g_cancel) {
                            if (n > 1) rollback(M, 1);
                            win_learn(1);   // (the anchor alone is kept)
                            last.clear();
                            reason = "cancelled";
                            break;
                        }
                        win_learn(n);
                        for (int j = 0; j < n - 1; ++j) {
                            std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                            hist.push_back(next[j]);
                            if (spec_on) mtrack.see(next[j]);
                        }
                        std::fflush(stdout);
                        n_out += n - 1;
                        i += n - 1;
                        if (temp <= 0)
                            greedy_tok = next.back();
                        else
                            pending_sample = next.back();
                        last.clear();
                        cand = false;
                        if (n < std::min(8, suffix_window)) suffix_at = i + suffix_back;
                        continue;
                    }
                }
                if (spec_on) sctl.mode = mtrack.mode(), sctl.allow = mtrack.drafts(), sctl.eager = mtrack.fixed();
                int B = spec_on ? sctl.choose(std::min(max_new - i - 1, ctx - (int) hist.size())) : 1;
                if (spec_on && sched_in) {   // (IK2_SCHED_IN: the record's width and drafts)
                    if (sched_at < sched.size()) {
                        const std::vector<int>& st = sched[sched_at];
                        B = std::clamp(st[0], 1, std::min(max_new - i - 1, ctx - (int) hist.size()));
                        g_sched.drafts.assign(st.begin() + 1, st.end());
                        g_sched.on = B >= 2;
                        if (B < 2) sctl.look = false;
                    } else
                        ++sched_past;
                    ++sched_at;
                }
                if (B >= 2) {
                    SampleCfg sc;
                    sc.temp = temp, sc.top_p = top_p, sc.top_k = top_k, sc.rng = &rng;
                    sc.pos_rng = g_rng_pos, sc.seed = pos_seed, sc.pos0 = (int) hist.size() + 1;
                    if (!forced.empty() && !g_fast) sc.forced = &forced, sc.forced_at = i + 1;
                    std::vector<int> next;
                    const double ts = now();
                    spec_step(M, drafter, tok, (int) hist.size(), B, sc, stops, next);
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_spec(B, (int) next.size() - 1, now() - ts);
                    g_sched.on = false;
                    if (sched_out) {
                        sched_rec += (sched_rec.empty() ? "" : " ") + std::to_string(B) + ":";
                        for (size_t j = 0; j < g_sched.got.size(); ++j)
                            sched_rec += (j ? "," : "") + std::to_string(g_sched.got[j]);
                    }
                    hist.push_back(tok);
                    for (size_t j = 0; j + 1 < next.size(); ++j) {
                        std::printf(serve_maya ? "T %d\n" : "@TOK %d\n", next[j]);
                        hist.push_back(next[j]);
                        mtrack.see(next[j]);
                    }
                    std::fflush(stdout);
                    n_out += (int) next.size() - 1;
                    i += (int) next.size() - 1;
                    if (temp <= 0) greedy_tok = next.back();
                    else pending_sample = next.back();
                    last.clear();
                    cand = false;
                    if (g_cancel) {
                        reason = "cancelled";
                        break;
                    }
                    continue;
                }
                const double tp0 = now();
                if (sched_out && spec_on) sched_rec += sched_rec.empty() ? "1" : " 1";
                if (temp <= 0) {
                    std::vector<float> lo;
                    std::vector<int> ag;
                    forward(M, &tok, 1, (int) hist.size(), false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                    greedy_tok = ag[0];
                    last.clear();
                } else {
                    std::vector<float> lo;
                    forward(M, &tok, 1, (int) hist.size(), false, use_cand ? OutMode::kCand : OutMode::kLogits,
                            std::string(), lo, nullptr, t_exp);
                    cand = use_cand && g_cand.n >= 0;
                    last = std::move(lo);
                }
                if (spec_on) {   // (the drafter's context for the token: its taps, row 0)
                    ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, (int) hist.size());
                    ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                    CU(cudaStreamSynchronize(g_s));
                    sctl.took_plain(now() - tp0);
                }
                hist.push_back(tok);
            }
            if (suffix_stats.forwards)
                std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals; from the "
                             "second source (%zu tokens) %d forwards, %d accepted\n",
                             suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered,
                             copy_src.size(), suffix_stats.alt_forwards, suffix_stats.alt_accepted);
            if (getenv("IK2_STATS")) print_window_timeline();
            if (spec_on && getenv("IK2_STATS")) {
                std::fprintf(stderr, "speculative: %llu windows, %llu of %llu drafts accepted, %llu plain tokens\n",
                             (unsigned long long) sctl.steps, (unsigned long long) sctl.accepted,
                             (unsigned long long) sctl.drafted, (unsigned long long) sctl.plain);
                // (the server's whole run so far, a mode a line: its header's tokens and marker, + an open fence)
                for (size_t m = 0; mtrack.on() && m < mtrack.slot_toks.size(); ++m) {
                    const SpecCtl::Mode& md = sctl.modes[m];
                    if (!md.steps && !md.plain) continue;
                    std::string name;
                    for (int t : mtrack.slot_toks[m]) name += (name.empty() ? "" : " ") + std::to_string(t);
                    std::fprintf(stderr,
                                 "  mode %zu [%s%s]: %llu windows, %llu of %llu drafts accepted, %llu plain tokens, "
                                 "%llu looks, the next after %d plain\n",
                                 m, name.empty() ? "-" : name.c_str(), mtrack.slot_fence[m] ? " +fence" : "",
                                 (unsigned long long) md.steps, (unsigned long long) md.accepted,
                                 (unsigned long long) md.drafted, (unsigned long long) md.plain,
                                 (unsigned long long) md.looks, md.probe_iv);
                }
            }
            if (sched_out) {
                static std::ofstream so(getenv("IK2_SCHED_OUT"));
                so << sched_rec << '\n' << std::flush;
            }
            if (sched_in)
                std::fprintf(stderr, "schedule: %zu of the record's %zu steps replayed, %zu steps past its end\n",
                             std::min(sched_at, sched.size()), sched.size(), sched_past);
            if (meas_on) {
                CU(cudaStreamSynchronize(g_s));
                meas_print("STAT", meas0, meas_take(), meas_fw, (int) hist.size());
                if (getenv("IK2_OCC")) meas_occ(c.n_layer, c.E);
            }
            if (serve_maya)
                std::printf("DONE %d %zu %.1f %.1f %s %d %d %d\n", n_out, ids.size(), (t1 - t0) * 1e3,
                            (now() - t1) * 1e3, std::strcmp(reason, "cancelled") == 0 ? "cancel" : reason,
                            suffix_stats.accepted, suffix_stats.offered, cached);
            else
                std::printf("@END %s %zu %d %.3f %.3f\n", reason, ids.size(), cached, t1 - t0, now() - t1);
            std::fflush(stdout);
            busy = false;
        }
        return 0;
    }
    if ((int) prompt.size() + gen > ctx) die("prompt + gen past --ctx");
    // the prompt
    std::vector<float> logits;
    double t_exp = 0;
    const double tp = now();
    const bool all = !dump.empty();
    int first_best = -1;
    const int T_sup = g_dev[0].W.T_sup;
    const int sub_chunk = std::min(g_dev[0].W.Tm, 512);
    if (T_sup > 0 && (n_gpu == 1 || dual()) && !all && (int) prompt.size() > 64) {
        BigScratch bs;
        const int T_pass = big_begin(M, g_dev[0].W, dev_cache(0), (int) prompt.size(), (int) prompt.size(), bs);
        if (T_pass != T_sup)
            std::printf("prefill passes of %d tokens (scratch lent by the expert cache%s)\n", T_pass,
                        g_w16k_on && g_w16k_vals ? (g_w16k ? "; decoded matrices kept" : "; decoded matrices not kept")
                                                 : "");
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += T_pass) {
            const int n = std::min(T_pass, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = (last && (gen > 0 || drafter)) ? OutMode::kArgmax : OutMode::kNone;
            std::vector<float> lo;
            std::vector<int> ag;
            g_sup_last = last;
            forward_prefill_sup(M, prompt.data() + p0, n, p0, sub_chunk, om, lo, &ag, t_exp);
            g_sup_last = false;
            if (last && !ag.empty()) first_best = ag[0];
            if (drafter) draft_pass(drafter, n, p0, last);
        }
        big_end(g_dev[0].W, dev_cache(0), bs);
        refill(M, dev_cache(0));
    } else {
        for (int p0 = 0; p0 < (int) prompt.size(); p0 += chunk) {
            const int n = std::min(chunk, (int) prompt.size() - p0);
            const bool last = p0 + n == (int) prompt.size();
            const OutMode om = all ? OutMode::kLogits : (!last ? OutMode::kNone : ((gen > 0 || drafter) ? OutMode::kArgmax : OutMode::kNone));
            std::vector<float> lo;
            std::vector<int> ag;
            forward(M, prompt.data() + p0, n, p0, all, om, all ? dump : std::string(), lo, &ag, t_exp);
            if (all) logits.insert(logits.end(), lo.begin(), lo.end());
            else if (last && !ag.empty()) first_best = ag[0];
            if (drafter) {
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n, p0);
                if (last) ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n - 1);
            }
        }
    }
    const double prompt_s = now() - tp;
    std::printf("prompt: %zu tokens in %.2f s (%.1f tok/s); experts %.2f s of it, uploads %.2f s; cache %llu hits, "
                "%llu misses, %.1f GiB copied\n",
                prompt.size(), prompt_s, prompt.size() / prompt_s, t_exp, ec_sum([](ExpertCache& e) { return e.t_up; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.hits; }),
                (unsigned long long) ec_sum([](ExpertCache& e) { return e.misses; }),
                ec_sum([](ExpertCache& e) { return e.bytes_up; }) / 1073741824.0);
    std::fflush(stdout);
    if (all) {
        // log-probabilities of every prompt position
        std::vector<float> lp(logits.size());
        for (size_t t = 0; t < prompt.size(); ++t) {
            const float* r = logits.data() + t * c.n_vocab;
            double m = -1e30, s = 0;
            for (int v = 0; v < c.n_vocab; ++v) m = std::max(m, (double) r[v]);
            for (int v = 0; v < c.n_vocab; ++v) s += std::exp(r[v] - m);
            const double ls = m + std::log(s);
            for (int v = 0; v < c.n_vocab; ++v) lp[t * c.n_vocab + v] = (float) (r[v] - ls);
        }
        FILE* f = std::fopen((dump + "/logprobs.f32").c_str(), "wb");
        std::fwrite(lp.data(), 4, lp.size(), f);
        std::fclose(f);
        const float* r_last = logits.data() + (prompt.size() - 1) * c.n_vocab;
        first_best = (int) (std::max_element(r_last, r_last + c.n_vocab) - r_last);
        logits.clear();
    }
    if (gen) place_decode(M, (int)prompt.size());
    // greedy generation
    g_pf = Prof{};
    std::vector<int> out;
    const double tg = now();
    const uint64_t h0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.hits; }),
                   m0 = (uint64_t) ec_sum([](ExpertCache& e) { return e.misses; });
    int n_steps = 0;
    const int verify_check = getenv("IK2_VERIFY_CHECK") ? std::atoi(getenv("IK2_VERIFY_CHECK")) : 0;
    const int block_check = getenv("IK2_BLOCK_CHECK") ? std::atoi(getenv("IK2_BLOCK_CHECK")) : 0;
    double t_draft = 0, t_verify = 0;
    std::vector<int> acc_hist(ik2::draft::kBlock, 0);
    // IK2_FORCE=FILE (comma-separated ids): the tokens fed are these instead of the model's own picks, and how often
    // its pick agrees with the next one is counted - two builds then run the same tokens (a fair speed comparison)
    // and the agreement measures their numerics on real text
    std::vector<int> force;
    int agree = 0;
    if (getenv("IK2_FORCE")) {
        FILE* ff = std::fopen(getenv("IK2_FORCE"), "r");
        if (!ff) die("IK2_FORCE: cannot read the file");
        int v;
        while (std::fscanf(ff, "%d,", &v) == 1) force.push_back(v);
        std::fclose(ff);
    }
    // IK2_LOGITS_OUT=FILE: every generated token's logits [n_vocab] F32 appended there (with IK2_FORCE: two builds'
    // logits over the same tokens, to compare)
    FILE* lo = getenv("IK2_LOGITS_OUT") ? std::fopen(getenv("IK2_LOGITS_OUT"), "wb") : nullptr;
    // (with IK2_FORCE / IK2_LOGITS_OUT a window's rows are sampled here: the forced token, the row written)
    const bool use_suffix = suffix_window && !drafter && ((!lo && force.empty()) || !g_fast);
    std::vector<int> suffix_hist;
    if (use_suffix) suffix_hist = prompt;
    int suffix_at = 0;
    SuffixStats suffix_stats;
    int suffix_base = 0;
    bool best_counted = false;   // the agreement of `best` with the forced token is already in `agree`
    const RowSampler cli_sample = (lo || !force.empty()) ? RowSampler([&](const float* r, int j) {
        const int at = suffix_base + j;
        const int am = (int) (std::max_element(r, r + c.n_vocab) - r);
        if (lo) std::fwrite(r, sizeof(float), (size_t) c.n_vocab, lo);
        if (at < (int) force.size()) {
            agree += am == force[at];
            return force[at];
        }
        return am;
    }) : RowSampler{};
    int next_placement = kPlacementInterval;
    for (int i = 0, best = first_best; i < gen && !drafter; ++i) {
        if (g_managed_experts && i >= next_placement) {
            place_decode(M, (int)prompt.size() + i);
            next_placement = i + kPlacementInterval;
        }
        const int tok = i < (int) force.size() ? force[i] : best;
        if (i < (int) force.size() && !best_counted) agree += best == force[i];
        best_counted = false;
        out.push_back(tok);
        std::printf("%d%s", tok, i + 1 < gen ? "," : "\n");
        std::fflush(stdout);
        if (i + 1 == gen) break;
        if (use_suffix) {
            std::vector<int> next;
            suffix_base = i + 1;
            const int n = i < suffix_at ? 0
                                        : verify_suffix(M, suffix_hist, tok, gen - i - 1, {}, next, t_exp, suffix_stats,
                                                        cli_sample);
            win_learn(n);
            suffix_hist.push_back(tok);
            if (n) {
                for (int j = 0; j < n - 1; ++j) {
                    out.push_back(next[j]);
                    suffix_hist.push_back(next[j]);
                    std::printf("%d,", next[j]);
                }
                i += n - 1;
                best = next.back();
                best_counted = (bool) cli_sample;
                if (n < std::min(8, suffix_window)) suffix_at = i + suffix_back;
                continue;
            }
        }
        std::vector<int> ag;
        if (lo) logits.clear();
        forward(M, &tok, 1, (int) prompt.size() + i, false, lo ? OutMode::kLogits : OutMode::kArgmax, std::string(),
                logits, &ag, t_exp);
        if (lo) {
            std::fwrite(logits.data(), sizeof(float), (size_t) c.n_vocab, lo);
            best = (int) (std::max_element(logits.begin(), logits.begin() + c.n_vocab) - logits.begin());
        } else {
            best = ag[0];
        }
    }
    if (lo) std::fclose(lo);
    const auto print_forced = [&] {
        std::printf("forced: %d tokens fed, the model's pick agreed with the next one %d times (%.2f%%)\n",
                    (int) std::min<size_t>(force.size(), out.size()), agree,
                    100.0 * agree / std::max<size_t>(1, std::min<size_t>(force.size(), out.size())));
    };
    if (!force.empty() && !drafter) print_forced();

    if (suffix_stats.forwards)
        std::fprintf(stderr, "suffix: %d target forwards verified %d inputs, accepted %d/%d proposals\n",
                     suffix_stats.forwards, suffix_stats.inputs, suffix_stats.accepted, suffix_stats.offered);
    if (getenv("IK2_STATS")) print_window_timeline();
    SpecCtl ctl;
    if (drafter && g_fast && g_block) {
        // (the resident path: the controller picks plain tokens or a window; greedy, as the CLI's generation is)
        ctl.wmax = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, kBlockMax) : 5;
        ctl.adapt = !(getenv("IK2_DRAFT_ADAPT") && !atoi(getenv("IK2_DRAFT_ADAPT")));
        int anchor = first_best, P = (int) prompt.size();
        out.push_back(anchor);
        const SampleCfg sc;
        std::vector<int> next;
        while ((int) out.size() < gen && P < ctx) {
            const int room = std::min(gen - (int) out.size(), ctx - P);
            const int B = ctl.choose(room);
            const double ts = now();
            if (B < 2) {
                std::vector<float> lo;
                std::vector<int> ag;
                forward(M, &anchor, 1, P, false, OutMode::kArgmax, std::string(), lo, &ag, t_exp);
                ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, 1, P);
                ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, 0);
                CU(cudaStreamSynchronize(g_s));
                ctl.took_plain(now() - ts);
                anchor = ag[0], P += 1;
                out.push_back(anchor);
                continue;
            }
            spec_step(M, drafter, anchor, P, B, sc, std::vector<int>{}, next);
            CU(cudaStreamSynchronize(g_s));
            ctl.took_spec(B, (int) next.size() - 1, now() - ts);
            for (int j = 0; j < (int) next.size() && (int) out.size() < gen; ++j) out.push_back(next[j]);
            P += (int) next.size();
            anchor = next.back();
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
    } else if (drafter) {
        // draft 7 after the anchor, verify the 8 in one call, keep the agreeing prefix and the target's next token
        float *raw = dalloc<float>(c.C), *anchor_h = dalloc<float>(c.C);
        auto argmax_row = [&](const float* r) { return (int) (std::max_element(r, r + c.n_vocab) - r); };
        int anchor = force.empty() ? first_best : force[0], P = (int) prompt.size();
        if (!force.empty()) agree += first_best == force[0];
        out.push_back(anchor);
        // IK2_DRAFT_WIDTH: the tokens a step verifies, the anchor and width - 1 drafts (2 .. 8)
        const int width = getenv("IK2_DRAFT_WIDTH") ? std::clamp(atoi(getenv("IK2_DRAFT_WIDTH")), 2, ik2::draft::kBlock)
                                                    : ik2::draft::kBlock;
        const bool margin_check = getenv("IK2_MARGIN") != nullptr;
        // IK2_DRAFT_PROBS=1 (a measurement switch): the target's probability of each draft at temperature 1 (its
        // softmax over the row), and the tokens a step would give with sampling - 1 + p0 + p0 p1 + ... along the
        // drafts (a draft that is a point mass is kept with the target's probability of it)
        const bool draft_probs = getenv("IK2_DRAFT_PROBS") != nullptr;
        double dp_exp = 0, dp_sum = 0, dp_w[ik2::draft::kBlock + 1] = {};   // (dp_w[w]: a step of w, summed)
        long dp_n = 0, dp_steps = 0;
        while ((int) out.size() < gen && P < ctx) {
            const int B = std::min(width, ctx - P);
            const double t0 = now();
            embed_row(M, anchor, raw, anchor_h);
            int dr[ik2::draft::kBlock - 1];
            if (B > 1) ik2::draft::propose(drafter, anchor, anchor_h, P, draft_head, c.n_rows, c.n_vocab, dr, B - 1);
            const double t1 = now();
            int tk[ik2::draft::kBlock];
            tk[0] = anchor;
            for (int j = 1; j < B; ++j) tk[j] = dr[j - 1];
            g_rec = true;
            logits.clear();
            std::vector<int> ag;
            const bool need_logits = n_steps < verify_check || margin_check || draft_probs;
            const bool use_block = g_fast && g_block && !need_logits;
            if (use_block && n_steps < block_check) {
                // (IK2_BLOCK_CHECK=n: the first n windows through both paths, their logits compared; forward()'s
                //  then taken)
                std::vector<float> lb;
                fast_block(M, tk, B, P, OutMode::kLogits, lb, nullptr);
                block_rollback(0);
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
                double mx = 0, kl = 0;
                int dis = 0;
                for (int j = 0; j < B; ++j) {
                    const float* a = logits.data() + (size_t) j * c.n_vocab;
                    const float* b = lb.data() + (size_t) j * c.n_vocab;
                    double ma = -1e30, mb = -1e30, sa = 0, sb = 0;
                    for (int v = 0; v < c.n_vocab; ++v) ma = std::max(ma, (double) a[v]), mb = std::max(mb, (double) b[v]);
                    for (int v = 0; v < c.n_vocab; ++v) sa += std::exp(a[v] - ma), sb += std::exp(b[v] - mb);
                    for (int v = 0; v < c.n_vocab; ++v) {
                        mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        const double pa = std::exp(a[v] - ma) / sa;
                        if (pa > 0) kl += pa * ((a[v] - ma - std::log(sa)) - (b[v] - mb - std::log(sb)));
                    }
                    dis += argmax_row(a) != argmax_row(b);
                }
                std::printf("block check, step %d (%d tokens at %d): max |dlogit| %.4f, KL %.2e a row, argmax differs in %d\n",
                            n_steps, B, P, mx, kl / B, dis);
                ag.clear();
                for (int j = 0; j < B; ++j) ag.push_back(argmax_row(logits.data() + (size_t) j * c.n_vocab));
            } else if (use_block)
                fast_block(M, tk, B, P, OutMode::kArgmax, logits, &ag);
            else
                forward(M, tk, B, P, true, need_logits ? OutMode::kLogits : OutMode::kArgmax, std::string(), logits,
                        &ag, t_exp);
            if (n_steps < verify_check) {
                // the same window again through each other path (the convs' history taken back first): the
                // logits' largest difference and the argmax disagreements against the grouped run
                const bool ge = g_group_exp, ga = g_group_attn;
                const int modes[3][2] = {{0, 0}, {1, 0}, {0, 1}};
                const char* names[3] = {"neither grouped", "experts grouped only", "attention grouped only"};
                for (int m = 0; m < 3; ++m) {
                    rollback(M, 0);
                    g_group_exp = modes[m][0], g_group_attn = modes[m][1];
                    std::vector<float> lb;
                    forward(M, tk, B, P, true, OutMode::kLogits, std::string(), lb, nullptr, t_exp);
                    double mx = 0;
                    int dis = 0;
                    for (int j = 0; j < B; ++j) {
                        const float* a = logits.data() + (size_t) j * c.n_vocab;
                        const float* b = lb.data() + (size_t) j * c.n_vocab;
                        for (int v = 0; v < c.n_vocab; ++v) mx = std::max(mx, (double) std::fabs(a[v] - b[v]));
                        dis += argmax_row(a) != argmax_row(b);
                    }
                    std::printf("verify check, step %d, grouped vs %s: max |dlogit| %.4f, argmax differs in %d of %d rows\n",
                                n_steps, names[m], mx, dis, B);
                }
                g_group_exp = ge, g_group_attn = ga;
                rollback(M, 0);
                logits.clear();
                forward(M, tk, B, P, true, OutMode::kLogits, std::string(), logits, nullptr, t_exp);
            }
            g_rec = false;
            int g[ik2::draft::kBlock];
            if (need_logits) {
                for (int j = 0; j < B; ++j) g[j] = argmax_row(logits.data() + (size_t) j * c.n_vocab);
            } else {
                for (int j = 0; j < B; ++j) g[j] = ag[j];
            }
            // (IK2_FORCE: the forced tokens stand for the target's picks - two drafters then see the same text, and
            //  their acceptance compares them directly)
            int gm[ik2::draft::kBlock];   // (the target's own picks: counted where its inputs were the forced text)
            for (int j = 0; j < B; ++j) {
                gm[j] = g[j];
                if (out.size() + j < force.size()) g[j] = force[out.size() + j];
            }
            if (margin_check) {   // the target's top-2 margin at each verified position (near ties flip)
                for (int j = 0; j < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    float b1 = -1e30f, b2 = -1e30f;
                    int i1 = -1, i2 = -1;
                    for (int v = 0; v < c.n_vocab; ++v) {
                        if (r[v] > b1) b2 = b1, i2 = i1, b1 = r[v], i1 = v;
                        else if (r[v] > b2) b2 = r[v], i2 = v;
                    }
                    if (b1 - b2 < 0.05f)
                        std::printf("near tie at position %d: %d %.4f, %d %.4f\n", P + j, i1, b1, i2, b2);
                }
            }
            if (draft_probs) {
                double run = 1, e = 1;
                for (int j = 0; j + 1 < B; ++j) {
                    const float* r = logits.data() + (size_t) j * c.n_vocab;
                    const float mx = *std::max_element(r, r + c.n_vocab);
                    double z = 0;
                    for (int v = 0; v < c.n_vocab; ++v) z += std::exp((double) r[v] - mx);
                    const double pj = std::exp((double) r[dr[j]] - mx) / z;
                    dp_sum += pj, ++dp_n;
                    run *= pj, e += run;
                    dp_w[j + 2] += e;
                }
                dp_exp += e, ++dp_steps;
            }
            int n = 0;
            while (n < B - 1 && dr[n] == g[n]) ++n;
            for (int j = 0; j <= n; ++j)
                if (out.size() + j < force.size()) agree += gm[j] == g[j];
            if (n + 1 < B) {
                if (use_block && n_steps >= block_check) block_rollback(n + 1);
                else rollback(M, n + 1);
            }
            // (IK2_WIN_FIXED: the policy learns the window's kept inputs, as spec_step's and the server's callers do -
            //  without it this loop's windows, nearly every step, taught the cache policy nothing)
            if (!g_fast) win_learn(n + 1);
            ik2::draft::write_context(drafter, g_taps, g_taps_ld, 0, n + 1, P);
            ik2::draft::set_f_rnn(drafter, g_taps, g_taps_ld, n);
            for (int j = 0; j < n && (int) out.size() < gen; ++j) out.push_back(dr[j]);
            if ((int) out.size() < gen) out.push_back(g[n]);
            anchor = g[n];
            P += n + 1;
            ++n_steps;
            ++acc_hist[n];
            t_draft += t1 - t0;
            t_verify += now() - t1;
        }
        for (size_t j = 0; j < out.size(); ++j) std::printf("%d%s", out[j], j + 1 < out.size() ? "," : "\n");
        if (!force.empty()) print_forced();
        if (draft_probs && dp_steps)
            std::printf("draft probabilities: %ld drafts, the target's mean probability of a draft %.3f; a step of %d "
                        "would give %.2f tokens with sampling at temperature 1 (greedy: %.2f)\n",
                        dp_n, dp_sum / dp_n, width, dp_exp / dp_steps, (double) (out.size() - 1) / std::max(1, n_steps));
        if (draft_probs && dp_steps) {
            std::printf("draft probabilities: tokens a step with sampling by width:");
            for (int w = 2; w <= width; ++w) std::printf(" %d: %.2f", w, dp_w[w] / dp_steps);
            std::printf("\n");
        }
    }
    const double gen_s = now() - tg;
    if (drafter && (ctl.steps || ctl.plain)) {
        std::printf("speculative: %llu windows (%llu drafts, %llu accepted: %.2f tokens a window; accepted drafts:",
                    (unsigned long long) ctl.steps, (unsigned long long) ctl.drafted, (unsigned long long) ctl.accepted,
                    ctl.steps ? 1.0 + (double) ctl.accepted / ctl.steps : 0.0);
        for (int j = 0; j < kBlockMax; ++j) std::printf(" %llu", (unsigned long long) ctl.hist[j]);
        std::printf("), %llu plain tokens; a window %.1f ms (widths 2 .. 6:", (unsigned long long) ctl.plain,
                    ctl.c[std::min(ctl.wmax, kBlockMax)] * 1e3);
        for (int b = 2; b <= 6; ++b) std::printf(" %.1f", ctl.c[b] * 1e3);
        std::printf("), a plain token %.1f ms\n", ctl.c_plain * 1e3);
    }
    if (drafter && n_steps) {
        std::printf("speculative: %d steps, %.2f tokens a step (accepted drafts: ", n_steps,
                    (double) (out.size() - 1) / n_steps);
        for (int j = 0; j < ik2::draft::kBlock; ++j) std::printf("%d%s", acc_hist[j], j + 1 < ik2::draft::kBlock ? " " : "");
        std::printf("); drafting %.1f ms a step, verifying %.1f ms\n", t_draft * 1e3 / n_steps, t_verify * 1e3 / n_steps);
    }
    cov_write();
    if (g_pool) {
        if (g_x_cpu_take) std::printf("IK2_X_CPU_TAKE: %llu experts taken from the GPU\n", g_x_taken);
        ik2::cpu::gstat_print();
        std::printf("CPU lane: %d threads, %llu experts computed on the CPU (%.2f ms each at the end), %llu waited for\n",
                    g_pool->size(), (unsigned long long) g_n_cpu, g_t_cpu * 1e3, (unsigned long long) g_n_wait);
    }
    if (g_pool && g_cpu_batches)
        std::printf("CPU lane batches: %ld, %.1f us each, Q8_0 %.2f ms a job; %llu lazy copies; %llu misses left out, %llu "
                    "admissions refused\n", g_cpu_batches, g_cpu_busy / g_cpu_batches * 1e6, g_t_cpu_f[1] * 1e3,
                    (unsigned long long) g_n_lazy_copies, (unsigned long long) g_n_miss_skip,
                    (unsigned long long) dev_cache(0).admission_skips);
    if (dev_cache(0).kv.pool >= 0) {
        const auto& kv = dev_cache(0).kv;
        std::printf("IK2_KV_LEND: %d borrowed slots in use at the end; %llu taken back, %llu given\n", kv.on * kv.n_arr,
                    (unsigned long long) kv.taken, (unsigned long long) kv.given);
    }
    tok_summary();
    if (g_tl.on && g_tl.tokens)
        std::printf("timeline, ms a token over %ld tokens: launching attention %.2f, waiting for the GPU %.2f, cache "
                    "decisions and copies %.2f, launching the hits %.2f, waiting for the CPU lane %.2f, tail %.2f, "
                    "head %.2f, between tokens %.2f, the GPU's experts (IK2_TL=2) %.2f, the previous visit's GPU work %.2f; "
                    "the head's wait %.2f, product %.2f, copy %.2f\n",
                    g_tl.tokens, g_tl.launch_attn * 1e3 / g_tl.tokens, g_tl.sync_wait * 1e3 / g_tl.tokens,
                    g_tl.decide * 1e3 / g_tl.tokens, g_tl.launch_hits * 1e3 / g_tl.tokens,
                    g_tl.pool_wait * 1e3 / g_tl.tokens, g_tl.tail * 1e3 / g_tl.tokens, g_tl.head * 1e3 / g_tl.tokens,
                    g_tl.other * 1e3 / g_tl.tokens, g_tl.gpu_hits * 1e3 / g_tl.tokens, g_tl.gpu_prev * 1e3 / g_tl.tokens,
                    g_tl.head_wait * 1e3 / g_tl.tokens, g_tl.head_mm * 1e3 / g_tl.tokens, g_tl.head_copy * 1e3 / g_tl.tokens);
    if (g_tlw.on && g_tlw.tokens)
        std::printf("timeline, ms a verify window over %ld windows of %.2f inputs: launching attention %.2f, waiting "
                    "for the GPU %.2f, cache decisions and copies %.2f, launching the hits %.2f, waiting for the CPU "
                    "lane %.2f, tail %.2f, head %.2f, the GPU's experts (IK2_TL=2) %.2f, the previous visit's GPU work %.2f; "
                    "the head's wait %.2f, product %.2f, copy %.2f\n",
                    g_tlw.tokens, (double) g_tlw.inputs / g_tlw.tokens, g_tlw.launch_attn * 1e3 / g_tlw.tokens,
                    g_tlw.sync_wait * 1e3 / g_tlw.tokens, g_tlw.decide * 1e3 / g_tlw.tokens,
                    g_tlw.launch_hits * 1e3 / g_tlw.tokens, g_tlw.pool_wait * 1e3 / g_tlw.tokens,
                    g_tlw.tail * 1e3 / g_tlw.tokens, g_tlw.head * 1e3 / g_tlw.tokens, g_tlw.gpu_hits * 1e3 / g_tlw.tokens,
                    g_tlw.gpu_prev * 1e3 / g_tlw.tokens, g_tlw.head_wait * 1e3 / g_tlw.tokens,
                    g_tlw.head_mm * 1e3 / g_tlw.tokens, g_tlw.head_copy * 1e3 / g_tlw.tokens);
    if (g_prof)
        std::printf("profile (all calls): attention %.2f s, router %.2f s, uploads %.2f s, experts %.2f s, rest %.2f s\n",
                    g_pf.attn, g_pf.route, g_pf.upload, g_pf.experts, g_pf.rest);
    if (out.size() > 1)
        std::printf("generation: %d tokens in %.2f s (%.2f tok/s); cache %llu hits, %llu misses in it\n",
                    (int) out.size() - 1, gen_s, (out.size() - 1) / gen_s, (unsigned long long) (ec_sum([](ExpertCache& e) { return e.hits; }) - h0),
                    (unsigned long long) (ec_sum([](ExpertCache& e) { return e.misses; }) - m0));
    std::printf("generated:");
    for (int t : out) std::printf(" %d", t);
    std::printf("\n");
    std::fflush(stdout);
    if (g_trace) std::fclose(g_trace);
    pop_dump();
    return 0;
}
