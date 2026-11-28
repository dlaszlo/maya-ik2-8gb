// src/ik2/ik2_sample_tail.hpp - IK2_SAMPLE_TAIL's weights (host code only, so tests/ik2_sample_tail_test.cpp can
// run it without a GPU).
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace ik2 {

// A row's candidates cd (logit, token; the first kk the largest, sorted) and the rest of the row's mass: weights
// against one reference, the larger of the device's row maximum m (the tail's own reference: tail = the sum of
// exp((x - m) / T) over the tokens outside the candidates) and the largest candidate - IK2_HEAD_EXACT can rescore a
// candidate above m, and exp((x - m) / T) of it would overflow at a low temperature.  pr[j] = exp((cd[j] - ref) / T)
// for the kk largest; the return value z_top (their sum); tail is moved to the same reference, and the candidates past
// kk added to it.  With no candidate above m the arithmetic is the one of before (ref = m).
inline double tail_weights(const std::vector<std::pair<float, int>>& cd, int kk, double m, double& tail, double inv_t,
                           std::vector<double>& pr) {
    const double ref = kk > 0 ? std::max(m, (double) cd[0].first) : m;
    if (ref > m) tail *= std::exp((m - ref) * inv_t);
    pr.assign(kk, 0.0);
    double z_top = 0;
    for (int j = 0; j < kk; ++j) z_top += (pr[j] = std::exp((cd[j].first - ref) * inv_t));
    for (size_t j = kk; j < cd.size(); ++j) tail += std::exp((cd[j].first - ref) * inv_t);   // (candidates past kk)
    return z_top;
}

// The candidates' and the tail's weights cannot be normalised when their sum underflowed or is not finite: at a very
// low temperature IK2_HEAD_EXACT can rescore the row's maximum down, and against the device's (higher) maximum every
// weight - the tail's too, summed on the device - is 0.  Then the whole row's distribution (its corrected logits).
inline bool tail_needs_whole(double z) { return !(z > 0) || !std::isfinite(z); }

}  // namespace ik2
