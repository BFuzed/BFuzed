// encoder_cpu.cpp - see encoder_cpu.hpp. Every float operation below is rounded on its own (contraction is off); the fused
// multiply-adds are the explicit ones of det_math.hpp and the intrinsics.
#pragma fp_contract(off)

#include "encoder_cpu.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

#include "cpu_parallel.hpp"
#include "cpu_simd.hpp"
#include "det_math.hpp"
#include "gemm_cpu.hpp"
#include "tower.hpp"
#include "weights.hpp"

namespace bfuzed::vision {
namespace {
constexpr int E = kEmbd;            // 1152
constexpr int HD = 72;              // head width
constexpr int OUTW = 2048;
constexpr int KEY_BLOCK = 64;
constexpr int ROW_CHUNK = 8;

// ---- LayerNorm of one row: 32 lane sums (lane l takes l, l + 32, ...), butterfly over xor 16, 8, 4, 2, 1, bf16 output -----------

float butterfly32(float* s) {
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < 32; ++l)
            if (!(l & o)) {
                const float v = s[l] + s[l | o];
                s[l] = v;
                s[l | o] = v;
            }
    return s[0];
}

void layer_norm_row(const float* xr, const float* w, const float* b, float* out) {
    constexpr int V = E / 32;
    float s[32];
    for (int l = 0; l < 32; ++l) s[l] = 0.0f;
    for (int i = 0; i < V; ++i)
        for (int l = 0; l < 32; ++l) s[l] = s[l] + xr[i * 32 + l];
    const float mean = butterfly32(s) / 1152.0f;
    float q[32];
    for (int l = 0; l < 32; ++l) q[l] = 0.0f;
    for (int i = 0; i < V; ++i)
        for (int l = 0; l < 32; ++l) {
            const float d = xr[i * 32 + l] - mean;
            const float dd = d * d;
            q[l] = q[l] + dd;
        }
    const float var = butterfly32(q) / 1152.0f;
    const float inv = 1.0f / std::sqrt(var + kEps);
    for (int i = 0; i < E; ++i) {
        const float t = (xr[i] - mean) * inv;
        const float t2 = t * w[i];
        const float r = t2 + b[i];
        out[i] = fv_round_bf16(r);
    }
}

template <class Fn>
void for_row_chunks(int threads, int n, Fn&& fn) {
    const int chunks = (n + ROW_CHUNK - 1) / ROW_CHUNK;
    parallel_items(threads, chunks, [&](long long c) {
        const int r0 = (int) c * ROW_CHUNK;
        fn(r0, std::min(n, r0 + ROW_CHUNK));
    });
}

void layer_norm_rows(int threads, const float* x, const float* w, const float* b, float* out, int n) {
    for_row_chunks(threads, n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) layer_norm_row(x + (size_t) r * E, w, b, out + (size_t) r * E);
    });
}

// y[r][c] = bf16(act(g[r][c] + bias[c])) in place, for the rows of width `width`.
template <class Act>
void bias_act_bf16(int threads, float* g, const float* bias, int n, int width, Act&& act) {
    for_row_chunks(threads, n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float* row = g + (size_t) r * width;
            for (int c = 0; c < width; ++c) row[c] = fv_round_bf16(act(row[c] + bias[c]));
        }
    });
}

// x[r][c] = x[r][c] + (g[r][c] + bias[c])
void add_residual(int threads, float* x, const float* g, const float* bias, int n) {
    for_row_chunks(threads, n, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            float* xr = x + (size_t) r * E;
            const float* gr = g + (size_t) r * E;
            for (int c = 0; c < E; ++c) {
                const float add = gr[c] + bias[c];
                xr[c] = xr[c] + add;
            }
        }
    });
}

// ---- the three attention inputs of every block ---------------------------------------------------------------------------------

// g: [n][3456] product output. q, k: [16][n][72] rotated (float, not rounded); v: [16][n][72]. The rotation table of the row index
// serves the first 18 pairs of a patch, that of the column index the other 18.
void qkv_epilogue(int threads, const float* g, const float* bqkv, const float* rope_y, const float* rope_x, int n, int gx, float* q, float* k, float* v) {
    for_row_chunks(threads, n, [&](int r0, int r1) {
        for (int t = r0; t < r1; ++t) {
            int py, px;
            fv_patch_pos(t, gx, py, px);
            const float* gr = g + (size_t) t * (3 * E);
            for (int part = 0; part < 2; ++part) {
                float* dst = part == 0 ? q : k;
                for (int hd = 0; hd < 16; ++hd) {
                    const int base = part * E + hd * HD;
                    float* o = dst + ((size_t) hd * n + t) * HD;
                    for (int j = 0; j < 36; ++j) {
                        const float a = gr[base + j] + bqkv[base + j];
                        const float b = gr[base + j + 36] + bqkv[base + j + 36];
                        float cs0, cs1;
                        if (j < 18) {
                            cs0 = rope_y[((size_t) py * 18 + j) * 2];
                            cs1 = rope_y[((size_t) py * 18 + j) * 2 + 1];
                        } else {
                            cs0 = rope_x[((size_t) px * 18 + (j - 18)) * 2];
                            cs1 = rope_x[((size_t) px * 18 + (j - 18)) * 2 + 1];
                        }
                        const float a0 = a * cs0, b1 = b * cs1;
                        o[j] = a0 - b1;
                        const float a1 = a * cs1, b0 = b * cs0;
                        o[j + 36] = a1 + b0;
                    }
                }
            }
            for (int hd = 0; hd < 16; ++hd) {
                float* o = v + ((size_t) hd * n + t) * HD;
                for (int d = 0; d < HD; ++d) o[d] = gr[2 * E + hd * HD + d] + bqkv[2 * E + hd * HD + d];
            }
        }
    });
}

// ---- attention: all keys, no mask; scores in float, online softmax over blocks of 64 keys ---------------------------------------

void attention(int threads, const float* q, const float* k, const float* v, int n, float* att /* [n][1152], bf16 values */) {
    const float kq = 1.0f / std::sqrt(72.0f);
    constexpr int QCHUNK = 8;
    const int qchunks = (n + QCHUNK - 1) / QCHUNK;
    parallel_items(threads, (long long) 16 * qchunks, [&](long long item) {
        const int hd = (int) (item / qchunks), c = (int) (item % qchunks);
        const float* K = k + (size_t) hd * n * HD;
        const float* V = v + (size_t) hd * n * HD;
        for (int t = c * QCHUNK; t < std::min(n, (c + 1) * QCHUNK); ++t) {
            const float* qr = q + ((size_t) hd * n + t) * HD;
            __m256 qv[9];
            for (int i = 0; i < 9; ++i) qv[i] = _mm256_loadu_ps(qr + 8 * i);
            float m = -std::numeric_limits<float>::infinity(), l = 0.0f;
            __m256 o[9];
            for (int i = 0; i < 9; ++i) o[i] = _mm256_setzero_ps();
            float s[KEY_BLOCK];
            for (int kb = 0; kb < n; kb += KEY_BLOCK) {
                const int cnt = std::min(KEY_BLOCK, n - kb);
                float mx = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < cnt; ++j) {
                    const float* kr = K + (size_t) (kb + j) * HD;
                    __m256 acc = _mm256_setzero_ps();
                    for (int i = 0; i < 9; ++i) acc = _mm256_fmadd_ps(qv[i], _mm256_loadu_ps(kr + 8 * i), acc);
                    s[j] = lane_tree8(acc) * kq;
                    mx = mx < s[j] ? s[j] : mx;
                }
                const float mn = m < mx ? mx : m;
                const float alpha = fv_exp(m - mn);
                float sum = 0.0f;
                for (int j = 0; j < cnt; ++j) {
                    s[j] = fv_exp(s[j] - mn);
                    sum = sum + s[j];
                }
                const float lal = l * alpha;
                l = lal + sum;
                m = mn;
                const __m256 av = _mm256_set1_ps(alpha);
                for (int i = 0; i < 9; ++i) o[i] = _mm256_mul_ps(o[i], av);
                for (int j = 0; j < cnt; ++j) {
                    const __m256 pv = _mm256_set1_ps(s[j]);
                    const float* vr = V + (size_t) (kb + j) * HD;
                    for (int i = 0; i < 9; ++i) o[i] = _mm256_fmadd_ps(pv, _mm256_loadu_ps(vr + 8 * i), o[i]);
                }
            }
            const float inv = 1.0f / l;
            const __m256 iv = _mm256_set1_ps(inv);
            float* dst = att + (size_t) t * E + (size_t) hd * HD;
            for (int i = 0; i < 9; ++i) _mm256_storeu_ps(dst + 8 * i, round_bf16_ps(_mm256_mul_ps(o[i], iv)));
        }
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------

bool CpuEncoder::init(const WeightImage& w, int threads, std::string& err) {
    if (!cpu_gemm_supported()) {
        err = "this CPU has no AVX2 and FMA, which the CPU vision encoder needs";
        return false;
    }
    if (w.data() == nullptr) {
        err = "the vision weights are not loaded";
        return false;
    }
    w_ = &w;
    if (threads <= 0) threads = (int) std::max(1u, std::thread::hardware_concurrency());
    threads_ = threads;
    return true;
}

bool CpuEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    if (!w_) return false;
    if (canvas.w <= 0 || canvas.h <= 0 || canvas.w % 32 != 0 || canvas.h % 32 != 0) return false;
    const int gx = canvas.w / 16, gy = canvas.h / 16;
    if ((int64_t) gx * gy > INT_MAX / 4) return false;
    const int n = gx * gy;
    const bool pair = patches.size() == (size_t) n * 1536;
    if (!pair && patches.size() != (size_t) n * 768) return false;
    const int m = n / 4;
    const WeightLayout& L = weight_layout();
    const WeightImage& W = *w_;
    const int T = threads_;

    std::vector<float> x((size_t) n * E), act((size_t) n * E), g((size_t) n * kFfn), qb((size_t) n * E), kb((size_t) n * E), vb((size_t) n * E);
    std::vector<float> rope_y, rope_x;
    rope_axis_table(gy, rope_y);
    rope_axis_table(gx, rope_x);

    // step 1: patch + position embedding
    if (pair) gemm_f32w(patches.data(), W.at<float>(L.wpatch2), x.data(), n, E, 1536, T);
    else gemm_f32w(patches.data(), W.at<float>(L.wpatch), x.data(), n, E, 768, T);
    {
        const float* bpatch = W.at<float>(L.bpatch);
        const float* pos = W.at<float>(L.pos);
        for_row_chunks(T, n, [&](int r0, int r1) {
            for (int t = r0; t < r1; ++t) {
                int py, px, x0, x1, y0, y1;
                float dx, dy;
                fv_patch_pos(t, gx, py, px);
                fv_axis_taps(gx, px, x0, x1, dx);
                fv_axis_taps(gy, py, y0, y1, dy);
                const float* p00 = pos + ((size_t) y0 * kPosEdge + x0) * E;
                const float* p01 = pos + ((size_t) y0 * kPosEdge + x1) * E;
                const float* p10 = pos + ((size_t) y1 * kPosEdge + x0) * E;
                const float* p11 = pos + ((size_t) y1 * kPosEdge + x1) * E;
                float* xr = x.data() + (size_t) t * E;
                for (int c = 0; c < E; ++c) {
                    const float pe = fv_pos_mix(p00[c], p01[c], p10[c], p11[c], dx, dy);
                    const float add = bpatch[c] + pe;
                    xr[c] = xr[c] + add;
                }
            }
        });
    }
    if (tap) tap("embed", x.data(), x.size());

    // step 2: the blocks
    for (int l = 0; l < kLayers; ++l) {
        const LayerOffsets& Y = L.layer[l];
        layer_norm_rows(T, x.data(), W.at<float>(Y.ln1w), W.at<float>(Y.ln1b), act.data(), n);
        // the products' inputs below are bf16 values already, so their own rounding step would change nothing
        gemm_bf16w(act.data(), W.at<uint16_t>(Y.wqkv), g.data(), n, 3 * E, E, T, false);
        qkv_epilogue(T, g.data(), W.at<float>(Y.bqkv), rope_y.data(), rope_x.data(), n, gx, qb.data(), kb.data(), vb.data());
        attention(T, qb.data(), kb.data(), vb.data(), n, act.data());
        gemm_bf16w(act.data(), W.at<uint16_t>(Y.wo), g.data(), n, E, E, T, false);
        add_residual(T, x.data(), g.data(), W.at<float>(Y.bo), n);
        layer_norm_rows(T, x.data(), W.at<float>(Y.ln2w), W.at<float>(Y.ln2b), act.data(), n);
        gemm_bf16w(act.data(), W.at<uint16_t>(Y.wup), g.data(), n, kFfn, E, T, false);
        bias_act_bf16(T, g.data(), W.at<float>(Y.bup), n, kFfn, [](float v) { return fv_gelu_tanh(v); });
        gemm_bf16w(g.data(), W.at<uint16_t>(Y.wdown), qb.data(), n, E, kFfn, T, false);
        add_residual(T, x.data(), qb.data(), W.at<float>(Y.bdown), n);
        if (tap) tap("layer_out." + std::to_string(l), x.data(), x.size());
    }

    // step 3: the merger
    layer_norm_rows(T, x.data(), W.at<float>(L.postw), W.at<float>(L.postb), act.data(), n);
    if (tap) tap("post_ln", act.data(), act.size());
    std::vector<float> mid((size_t) m * 4 * E);
    gemm_bf16w(act.data(), W.at<uint16_t>(L.wm0), mid.data(), m, 4 * E, 4 * E, T, false);
    bias_act_bf16(T, mid.data(), W.at<float>(L.bm0), m, 4 * E, [](float v) { return fv_gelu_erf(v); });
    out.resize((size_t) m * OUTW);
    gemm_bf16w(mid.data(), W.at<uint16_t>(L.wm2), out.data(), m, OUTW, 4 * E, T, false);
    {
        const float* bm2 = W.at<float>(L.bm2);
        for (int r = 0; r < m; ++r) {
            float* row = out.data() + (size_t) r * OUTW;
            for (int c = 0; c < OUTW; ++c) row[c] = row[c] + bm2[c];
        }
    }
    if (tap) tap("out", out.data(), out.size());
    return true;
}

}  // namespace bfuzed::vision
