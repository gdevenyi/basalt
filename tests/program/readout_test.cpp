// tests/program/readout_test.cpp - unit tests for exact full-vocab candidate readout (readout.hpp).
#include "readout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::program::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

bool near(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }

void test_exact_log_softmax_and_shift() {
    // 1000-vocab row with two large non-top candidates and a dominant peak outside candidates.
    const int64_t V = 1000;
    std::vector<float> lg(static_cast<size_t>(V), -10.0f);
    lg[500] = 5.0f;   // argmax outside candidate set
    lg[32] = 2.0f;    // candidate 0
    lg[33] = 1.0f;    // candidate 1
    lg[999] = -50.0f; // very low-prob candidate (outside top-64)

    ReadoutResult r;
    const std::vector<int32_t> ids{32, 33, 999};
    CHECK(compute_readout(lg.data(), V, ids, r));
    CHECK(r.argmax_id == 500);

    // Reference FP64 logsumexp.
    double sum = 0.0;
    for (float v : lg) sum += std::exp(static_cast<double>(v) - 5.0);
    const double lse = 5.0 + std::log(sum);
    CHECK(near(r.lse, static_cast<float>(lse), 1e-4f));
    CHECK(near(r.argmax_lp, static_cast<float>(5.0 - lse)));
    CHECK(near(r.lps[0], static_cast<float>(2.0 - lse)));
    CHECK(near(r.lps[1], static_cast<float>(1.0 - lse)));
    CHECK(near(r.lps[2], static_cast<float>(-50.0 - lse)));
    CHECK(near(r.lps[0] - r.lps[1], 1.0f));

    // Shift-invariance under +1000 constant offset.
    std::vector<float> shifted = lg;
    for (float& v : shifted) v += 1000.0f;
    ReadoutResult rs;
    CHECK(compute_readout(shifted.data(), V, ids, rs));
    CHECK(rs.argmax_id == 500);
    CHECK(near(rs.argmax_lp, r.argmax_lp, 1e-4f));
    CHECK(near(rs.lps[0], r.lps[0], 1e-4f));
    CHECK(near(rs.lps[1], r.lps[1], 1e-4f));
    CHECK(near(rs.lps[2], r.lps[2], 1e-4f));
}

void test_ties_and_nonfinite() {
    // Ties go to lower token id.
    const std::vector<float> tie{1.0f, 3.0f, 3.0f, 0.0f};
    ReadoutResult rt;
    CHECK(compute_readout(tie.data(), 4, {1, 2}, rt));
    CHECK(rt.argmax_id == 1);
    CHECK(near(rt.lps[0], rt.lps[1]));

    // -inf candidate stays -inf while finite entries remain valid.
    const float ninf = -std::numeric_limits<float>::infinity();
    const std::vector<float> with_ninf{ninf, 0.0f, 0.0f};
    ReadoutResult rn;
    CHECK(compute_readout(with_ninf.data(), 3, {0, 1, 2}, rn));
    CHECK(rn.argmax_id == 1);
    CHECK(std::isinf(rn.lps[0]) && rn.lps[0] < 0.0f);
    CHECK(near(rn.lps[1], -std::log(2.0f)));
    CHECK(near(rn.lps[2], -std::log(2.0f)));

    // +inf splits mass uniformly across +inf entries.
    const float pinf = std::numeric_limits<float>::infinity();
    const std::vector<float> with_pinf{pinf, 2.0f, pinf};
    ReadoutResult rp;
    CHECK(compute_readout(with_pinf.data(), 3, {0, 1, 2}, rp));
    CHECK(rp.argmax_id == 0);
    CHECK(near(rp.lps[0], -std::log(2.0f)));
    CHECK(std::isinf(rp.lps[1]) && rp.lps[1] < 0.0f);
    CHECK(near(rp.lps[2], -std::log(2.0f)));
}

void test_parse_and_wire_format() {
    std::vector<int32_t> ids;
    std::string err;
    CHECK(parse_readout_ids("32,33,34", 100, ids, err));
    CHECK(ids.size() == 3 && ids[0] == 32 && ids[1] == 33 && ids[2] == 34);

    CHECK(!parse_readout_ids("", 100, ids, err));
    CHECK(!parse_readout_ids("32,", 100, ids, err));
    CHECK(!parse_readout_ids("-1,2", 100, ids, err));
    CHECK(!parse_readout_ids("100", 100, ids, err));
    CHECK(!parse_readout_ids("12,abc", 100, ids, err));

    // Cap at kMaxReadoutIds (260).
    std::string many;
    for (int i = 0; i < kMaxReadoutIds; ++i) {
        if (i > 0) many += ",";
        many += std::to_string(i);
    }
    CHECK(parse_readout_ids(many.c_str(), 1000, ids, err));
    CHECK(static_cast<int>(ids.size()) == kMaxReadoutIds);
    many += ",260";
    CHECK(!parse_readout_ids(many.c_str(), 1000, ids, err));

    // Wire format verification.
    const std::vector<float> lg{0.0f, 0.0f};
    ReadoutResult r;
    CHECK(compute_readout(lg.data(), 2, {0, 1}, r));
    const std::string f = readout_fields(r, {0, 1});
    CHECK(f == " 0 -0.693147 0.693147 0:-0.693147 1:-0.693147");
}

}  // namespace

int main() {
    test_exact_log_softmax_and_shift();
    test_ties_and_nonfinite();
    test_parse_and_wire_format();
    if (g_fail) {
        std::printf("readout_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("readout_test: ok\n");
    return 0;
}
