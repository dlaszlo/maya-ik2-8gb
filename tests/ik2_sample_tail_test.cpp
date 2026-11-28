// tests/ik2_sample_tail_test.cpp - IK2_SAMPLE_TAIL's weights (src/ik2/ik2_sample_tail.hpp), no GPU:
//   g++ -std=c++20 -O2 -I src/ik2 tests/ik2_sample_tail_test.cpp && ./a.out
// The case of the round-2 review (ASTRA-REVIEW-R2.md, finding 3): IK2_HEAD_EXACT rescored a candidate above the
// device's row maximum, at a low temperature - the weights must stay finite and the rescored maximum take the mass.
#include "ik2_sample_tail.hpp"

#include <cmath>
#include <cstdio>

namespace {
int g_fail = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);     \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

// a row of n_vocab logits: one at `top`, n_half at 0.5, the rest 0; the device's maximum and tail at temperature t
// (the candidates: the largest n_cand), then the first candidate rescored to `rescored`
void row(int n_vocab, int n_half, int n_cand, float top, float rescored, double t, std::vector<std::pair<float, int>>& cd,
         double& m, double& tail) {
    std::vector<float> x(n_vocab, 0.0f);
    x[0] = top;
    for (int i = 1; i <= n_half; ++i) x[i] = 0.5f;
    m = top;
    tail = 0;
    for (int v = n_cand; v < n_vocab; ++v) tail += std::exp((x[v] - m) / t);
    cd.clear();
    for (int v = 0; v < n_cand; ++v) cd.push_back({x[v], v});
    cd[0].first = rescored;
}
}  // namespace

int main() {
    {   // the review's case: temperature 0.001, the top logit 1 rescored to 2
        std::vector<std::pair<float, int>> cd;
        double m, tail;
        row(200058, 1100, 1100, 1.0f, 2.0f, 0.001, cd, m, tail);
        std::vector<double> pr;
        const double z_top = ik2::tail_weights(cd, 1000, m, tail, 1.0 / 0.001, pr);
        const double z = z_top + tail;
        CHECK(std::isfinite(z) && z > 0);
        CHECK(std::isfinite(pr[0] / z) && std::fabs(pr[0] / z - 1.0) < 1e-12);   // (the rescored maximum: all of it)
        CHECK(tail / z < 1e-12);
        // (before: against m, exp((2 - 1) / 0.001) = inf, and inf / inf the leading probability)
        CHECK(std::isinf(std::exp((2.0 - m) * 1000.0)));
        std::printf("rescored above the maximum, T 0.001: p0 %.6f, tail %.3g\n", pr[0] / z, tail / z);
    }
    {   // no candidate above the maximum: the arithmetic of before, bit for bit
        std::vector<std::pair<float, int>> cd;
        double m, tail;
        row(5000, 1500, 1200, 1.0f, 1.0f, 0.7, cd, m, tail);
        const double tail0 = tail, inv_t = 1.0 / 0.7;
        std::vector<double> pr;
        const double z_top = ik2::tail_weights(cd, 1000, m, tail, inv_t, pr);
        double z_old = 0, tail_old = tail0;
        bool same = true;
        for (int j = 0; j < 1000; ++j) {
            const double p = std::exp((cd[j].first - m) * inv_t);
            z_old += p;
            same = same && p == pr[j];
        }
        for (size_t j = 1000; j < cd.size(); ++j) tail_old += std::exp((cd[j].first - m) * inv_t);
        CHECK(same && z_old == z_top && tail_old == tail);
        std::printf("no rescoring above the maximum: the same weights bit for bit: %s\n", same ? "yes" : "no");
    }
    {   // a rescored candidate a little above, a usual temperature: the distribution is the one against any reference
        std::vector<std::pair<float, int>> cd;
        double m, tail;
        row(3000, 500, 1100, 1.0f, 1.3f, 1.0, cd, m, tail);
        std::vector<double> pr;
        const double tail_m = tail;
        const double z_top = ik2::tail_weights(cd, 1000, m, tail, 1.0, pr);
        double zr = 0, tr = tail_m;   // (against m, where nothing overflows at T 1)
        for (int j = 0; j < 1000; ++j) zr += std::exp(cd[j].first - m);
        for (size_t j = 1000; j < cd.size(); ++j) tr += std::exp(cd[j].first - m);
        CHECK(std::fabs(pr[0] / (z_top + tail) - std::exp(cd[0].first - m) / (zr + tr)) < 1e-12);
        CHECK(std::fabs(tail / (z_top + tail) - tr / (zr + tr)) < 1e-12);
    }
    {   // the review of round 3: the maximum 1.0 rescored down to 0.999, the rest at most 0.9985, temperature 1e-6 -
        // against the device's maximum every weight underflows: the whole row's distribution instead
        std::vector<float> x(200058, 0.0f);
        for (int v = 1; v < 1100; ++v) x[v] = 0.9985f - 1e-6f * v;
        const double m = 1.0, inv_t = 1.0 / 1e-6;
        double tail = 0;
        for (size_t v = 1000; v < x.size(); ++v) tail += std::exp((x[v] - m) * inv_t);
        std::vector<std::pair<float, int>> cd;
        for (int v = 0; v < 1100; ++v) cd.push_back({v == 0 ? 0.999f : x[v], v});
        std::vector<double> pr;
        const double z = ik2::tail_weights(cd, 1000, m, tail, inv_t, pr) + tail;
        CHECK(z == 0.0 && ik2::tail_needs_whole(z));   // (0 / 0 before: NaN probabilities)
        CHECK(!ik2::tail_needs_whole(1.0) && ik2::tail_needs_whole(std::nan("")) && ik2::tail_needs_whole(INFINITY));
        // (the whole row against its own maximum: the rescored 0.999 takes all of it)
        double zw = 0;
        x[0] = 0.999f;
        const float mx = *std::max_element(x.begin(), x.end());
        for (float v : x) zw += std::exp((v - mx) * inv_t);
        CHECK(mx == 0.999f && std::fabs(1.0 / zw - 1.0) < 1e-12);
        std::printf("rescored below the maximum, T 1e-6: the sum %.3g, the whole row's p0 %.6f\n", z, 1.0 / zw);
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
