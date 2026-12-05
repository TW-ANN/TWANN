// Checks TWANN on random data: recall against an exact scan, lossless pruning (Theorem 1 of the paper: the
// pruned search returns the same scores as a search of every leaf), and insertions. Run by ctest.
#include "twann/forest_search.hpp"
#include "twann/offset.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace twann;

static int failures = 0;

static void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// returned objects whose score is at most the k-th exact score (ties count as hits), over the exact answer size
static double recall(const Result& found, const Result& truth) {
    if (truth.empty()) return 1.0;
    int hits = 0;
    for (const auto& x : found) hits += x.first <= truth.back().first + 1e-6;
    return std::min(1.0, (double)hits / (double)truth.size());
}

static bool same_scores(const Result& a, const Result& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::fabs(a[i].first - b[i].first) > 1e-9) return false;
    return true;
}

static bool increasing(const Result& r) {
    for (size_t i = 1; i < r.size(); ++i)
        if (r[i].first < r[i - 1].first) return false;
    return true;
}

int main() {
    const int n = 5000, dim = 32, nq = 40, k = 10;
    const double h0 = 2.0;
    std::mt19937 rng(7);
    std::normal_distribution<float> coordinate;
    std::uniform_real_distribution<double> time(0.0, 500.0);
    std::vector<float> data((size_t)n * dim), queries((size_t)nq * dim);
    std::vector<double> times((size_t)n), query_times((size_t)nq);
    for (float& x : data) x = coordinate(rng);
    for (float& x : queries) x = coordinate(rng);
    for (double& t : times) t = time(rng);
    for (double& t : query_times) t = time(rng);

    ForestIndex index(dim, h0);
    index.build(data.data(), times);
    index.calibrate_probe(index.sample_positions());
    check(index.num_leaves() > 1, "the index has several leaves");

    std::vector<int> ids((size_t)n);
    std::iota(ids.begin(), ids.end(), 0);
    const double eta = estimate_offset(data.data(), dim, ids);
    check(eta > 0.0, "eta is positive");

    const std::vector<std::pair<const char*, Profile>> profiles = {
        {"Exponential, as-of", Profile::exponential(h0).as_of()},
        {"Exponential, both sides", Profile::exponential(h0)},
        {"Power-law, both sides", Profile::power_law(h0, 1.0)},
        {"Gaussian, both sides", Profile::gaussian(h0)},
        {"Box, as-of", Profile::box(h0).as_of()},
    };
    SearchParams every_leaf = SearchParams::twann_l();
    every_leaf.prune = false;
    SearchParams leaves_by_time = SearchParams::twann_l();
    leaves_by_time.traversal = Traversal::LeavesByTime;
    SearchParams leaves_by_ball = SearchParams::twann_l();
    leaves_by_ball.traversal = Traversal::LeavesByBall;

    const ForestSearcher searcher(index);
    for (const auto& [name, phi] : profiles) {
        double recall_l = 0.0, recall_r = 0.0;
        bool ordered = true, lossless = true;
        for (int q = 0; q < nq; ++q) {
            Query Q;
            Q.v = queries.data() + (size_t)q * dim;
            Q.t = query_times[(size_t)q];
            Q.k = k;
            Q.phi = phi;
            Q.eta = eta;
            const Result truth = searcher.exact(Q);
            const Result l = searcher.search(Q, SearchParams::twann_l());
            const Result r = searcher.search(Q, SearchParams::twann_r());
            const Result all = searcher.search(Q, every_leaf);
            recall_l += recall(l, truth);
            recall_r += recall(r, truth);
            ordered = ordered && increasing(l) && increasing(r);
            lossless = lossless && same_scores(l, all) && same_scores(searcher.search(Q, leaves_by_time), all) &&
                       same_scores(searcher.search(Q, leaves_by_ball), all);
        }
        std::printf("      %s: recall@%d TWANN-L %.3f, TWANN-R %.3f\n", name, k, recall_l / nq, recall_r / nq);
        check(recall_l / nq >= 0.95, "TWANN-L recall at least 0.95");
        check(recall_r / nq >= 0.90, "TWANN-R recall at least 0.90");
        check(ordered, "results in increasing score order");
        check(lossless, "pruning returns the scores of a search of every leaf");
    }

    bool rejected = false;
    try {
        index.insert(data.data(), 0.0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, "an insertion older than the newest object is rejected");

    const double now = index.times.back() + 1.0;
    index.insert(queries.data(), now);
    Query Q;
    Q.v = queries.data();
    Q.t = now;
    Q.k = k;
    Q.phi = Profile::exponential(h0).as_of();
    Q.eta = eta;
    const Result after = searcher.search(Q, SearchParams::twann_l());
    check(!after.empty() && after[0].second == n, "an inserted object is found");

    if (failures == 0) {
        std::printf("all checks passed\n");
        return 0;
    }
    std::printf("%d checks failed\n", failures);
    return 1;
}
