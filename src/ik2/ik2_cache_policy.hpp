// Decode-only cache priorities. Learns from past/current routing, never future picks.
// (measurement copy, bench-2026-11-24/astra: mode and alpha are settable - IK2_SCHED_MODE, IK2_SCHED_ALPHA)
//   mode 0: the original - pick probability / visits until the layer's next visit
//   mode 1: pick probability x the layer's visits a token (how often the slot is used; no timetable)
//   mode 2: 1 / expected visits until the expert's next use = 1 / (d + period x (1 - p) / p)
#pragma once
#include <algorithm>
#include <vector>

namespace ik2::cache {
class Schedule {
public:
    bool enabled = false, active = false;
    int mode = 0;
    float alpha = 0.05f;
    bool admit_always = false;   // IK2_SCHED_ADMIT=1: no admission test (every allowed lazy copy is made)
    void init(const std::vector<int>& visits, int layers, int experts, int picks) {
        experts_ = experts;
        layers_ = layers;
        visits_ = (int) visits.size();
        probability_.assign(layers * experts, float(picks) / experts);
        inverse_distance_.assign(visits_ * layers, 0.0f);
        for (int v = 0; v < visits_; ++v)
            for (int d = 1; d <= visits_; ++d) {
                float& r = inverse_distance_[v * layers + visits[(v + d) % visits_]];
                if (r == 0.0f) r = 1.0f / d;
            }
        std::vector<int> n(layers, 0);
        for (int l : visits) ++n[l];
        period_.assign(layers, (float) visits_);
        for (int l = 0; l < layers; ++l)
            if (n[l]) period_[l] = (float) visits_ / n[l];
    }
    void observe(int visit, int layer, const int* picks, int count) {
        active = enabled;
        if (!active) return;
        visit_ = visit % visits_;
        // EWMA per visit of this layer, rather than per token: loop passes are observations too.
        const int start = layer * experts_;
        for (int e = 0; e < experts_; ++e) probability_[start + e] *= 1.0f - alpha;
        for (int i = 0; i < count; ++i) probability_[start + picks[i]] += alpha;
    }
    // a visit's priorities without learning from its picks (a verify window's, learnt after its verdict: observe)
    void at(int visit) {
        active = enabled;
        if (active) visit_ = visit % visits_;
    }
    // a visit's picks of T tokens in a row ([T][count]) learnt in one go, as observe would one token at a time
    void observe_run(int layer, const int* picks, int T, int count) {
        const int start = layer * experts_;
        float keep = 1.0f;
        for (int t = 0; t < T; ++t) keep *= 1.0f - alpha;   // ((1 - alpha)^T: the visit's probabilities before them)
        for (int e = 0; e < experts_; ++e) probability_[start + e] *= keep;
        float w = alpha;   // (token t's pick: alpha (1 - alpha)^(T - 1 - t), the latest alpha)
        for (int t = T - 1; t >= 0; --t, w *= 1.0f - alpha)
            for (int i = 0; i < count; ++i) probability_[start + picks[(size_t) t * count + i]] += w;
    }
    // a looped layer's visits of one pass ([P] visits, each [T][count]) learnt as observe would see them token by token
    // - token t's visit 0, 1, .., P - 1, then token t + 1's - not visit by visit (visit-major, observe_run P times,
    // leaves the earlier visits' picks (1 - alpha)^T of their weight: the last visit ranks almost alone)
    void observe_runs(int layer, const std::vector<const int*>& picks, int T, int count) {
        const int start = layer * experts_, P = (int) picks.size();
        float keep = 1.0f;
        for (int i = 0; i < T * P; ++i) keep *= 1.0f - alpha;
        for (int e = 0; e < experts_; ++e) probability_[start + e] *= keep;
        float w = alpha;   // (observation t * P + v: alpha (1 - alpha)^(T P - 1 - (t P + v)))
        for (int t = T - 1; t >= 0; --t)
            for (int v = P - 1; v >= 0; --v, w *= 1.0f - alpha)
                for (int i = 0; i < count; ++i) probability_[start + picks[v][(size_t) t * count + i]] += w;
    }
    float probability(int expert_index) const { return probability_[expert_index]; }
    // (0 when the table was never set up - the policy not in use - or the index is past it)
    float probability_or_0(int expert_index) const {
        return expert_index >= 0 && (size_t) expert_index < probability_.size() ? probability_[expert_index] : 0.0f;
    }
    float value(int expert_index) const {
        const int l = expert_index / experts_;
        const float p = probability_[expert_index];
        if (mode == 1) return p / period_[l];
        const float inv_d = inverse_distance_[visit_ * layers_ + l];
        if (mode == 2) return 1.0f / (1.0f / inv_d + period_[l] * (1.0f - std::min(p, 1.0f)) / std::max(p, 1e-6f));
        return p * inv_d;
    }
private:
    int experts_ = 0, layers_ = 0, visits_ = 0, visit_ = 0;
    std::vector<float> probability_, inverse_distance_, period_;
};
}  // namespace ik2::cache
