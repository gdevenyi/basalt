// src/program/serve/readout.hpp - exact full-vocab log-softmax readout for an explicit candidate token set.
//
// A request with `readout=<id1,id2,...>` (and `max_new=0`) computes logits at the last prompt position only, evaluates
// exact FP64 log-sum-exp over the full vocabulary, and emits one `R` line ahead of `DONE`:
//   R <argmax_id> <argmax_lp> <lse> <id1>:<lp1> [<id2>:<lp2> ...]
// Every log probability is natural log under raw head logits (before sampling, penalties, or temperature), preserving
// exact label_mass and argmax_is_label even when candidate tokens fall outside top-20/top-64.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// Maximum candidate token IDs per readout call (covers A..Z, 2-level A0..Z9, and 255-way choices).
inline constexpr int kMaxReadoutIds = 260;

struct ReadoutResult {
    int32_t argmax_id = -1;
    float argmax_lp = -std::numeric_limits<float>::infinity();
    float lse = -std::numeric_limits<float>::infinity();
    std::vector<float> lps;
};

/// Parse `id1,id2,...` into `out`; validates 1..kMaxReadoutIds entries, each in [0, n_vocab).
inline bool parse_readout_ids(const char* text, int64_t n_vocab, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (text == nullptr || *text == '\0') {
        err = "readout: expected at least one token id";
        return false;
    }
    const char* p = text;
    while (*p != '\0') {
        if (static_cast<int>(out.size()) >= kMaxReadoutIds) {
            err = "readout: at most " + std::to_string(kMaxReadoutIds) + " candidate token ids";
            return false;
        }
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p || (*end != '\0' && *end != ',')) {
            err = "readout: expected comma-separated integers";
            return false;
        }
        if (v < 0 || v >= n_vocab) {
            err = "readout: token id " + std::to_string(v) + " outside vocabulary [0, " + std::to_string(n_vocab) + ")";
            return false;
        }
        out.push_back(static_cast<int32_t>(v));
        p = (*end == ',') ? (end + 1) : end;
        if (*end == ',' && *p == '\0') {
            err = "readout: trailing comma";
            return false;
        }
    }
    if (out.empty()) {
        err = "readout: expected at least one token id";
        return false;
    }
    return true;
}

/// Exact FP64 full-vocab log-softmax readout at a single logit row. Ties in argmax go to the lower token id.
inline bool compute_readout(const float* logits, int64_t n_vocab, const std::vector<int32_t>& ids, ReadoutResult& out) {
    out = ReadoutResult{};
    if (logits == nullptr || n_vocab <= 0) return false;

    float mx = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) continue;
        if (best_id < 0 || v > mx) {
            mx = v;
            best_id = static_cast<int32_t>(i);
        }
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    double lse = -std::numeric_limits<double>::infinity();
    double inf_lp = -std::numeric_limits<double>::infinity();
    if (best_id >= 0 && std::isfinite(mx)) {
        double sum = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (!std::isnan(v)) sum += std::exp(static_cast<double>(v) - static_cast<double>(mx));
        }
        lse = static_cast<double>(mx) + std::log(sum);
    } else if (best_id >= 0 && mx > 0.0f) {
        double inf_count = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            if (logits[i] == mx) inf_count += 1.0;
        }
        lse = std::numeric_limits<double>::infinity();
        inf_lp = inf_count > 1.0 ? -std::log(inf_count) : 0.0;
    }

    auto logp_of = [&](int32_t id) -> float {
        if (id < 0 || static_cast<int64_t>(id) >= n_vocab) return neg_inf;
        const float v = logits[id];
        if (std::isnan(v)) return neg_inf;
        if (std::isfinite(mx)) return std::isfinite(v) ? static_cast<float>(static_cast<double>(v) - lse) : neg_inf;
        if (mx > 0.0f) return v == mx ? static_cast<float>(inf_lp) : neg_inf;
        return neg_inf;
    };

    out.argmax_id = best_id;
    out.argmax_lp = best_id >= 0 ? logp_of(best_id) : neg_inf;
    out.lse = static_cast<float>(lse);
    out.lps.resize(ids.size());
    for (size_t k = 0; k < ids.size(); ++k) out.lps[k] = logp_of(ids[k]);
    return true;
}

/// Format the payload after `R` (with leading space): `" <argmax_id> <argmax_lp> <lse> <id>:<lp> ..."`.
inline std::string readout_fields(const ReadoutResult& r, const std::vector<int32_t>& ids) {
    auto fmt_f = [](float v) -> std::string {
        if (std::isnan(v)) return "-inf";
        if (std::isinf(v)) return v > 0.0f ? "inf" : "-inf";
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.6f", static_cast<double>(v));
        return buf;
    };
    std::string s = " " + std::to_string(r.argmax_id) + " " + fmt_f(r.argmax_lp) + " " + fmt_f(r.lse);
    const size_t n = ids.size() < r.lps.size() ? ids.size() : r.lps.size();
    for (size_t k = 0; k < n; ++k) {
        s += " " + std::to_string(ids[k]) + ":" + fmt_f(r.lps[k]);
    }
    return s;
}

}  // namespace basalt::program::serve
