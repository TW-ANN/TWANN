#include "options.hpp"
#include "twann/forest_search.hpp"
#include "twann/io.hpp"
#include "twann/offset.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace twann;

static double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

static Profile make_profile(const Options& o, double h0) {
    const std::string kernel = o.text("kernel");
    const double h = o.number("h") * h0;
    Profile p;
    if (kernel == "exponential") p = Profile::exponential(h);
    else if (kernel == "power") p = Profile::power_law(h, o.number("beta"));
    else if (kernel == "gaussian") p = Profile::gaussian(h);
    else if (kernel == "box") p = Profile::box(h);
    else throw std::runtime_error("--kernel must be exponential, power, gaussian or box");
    if (o.text("side") == "past") return p.as_of();
    if (o.text("side") != "both") throw std::runtime_error("--side must be past or both");
    return p;
}

static Traversal make_traversal(const std::string& name) {
    if (name == "forest") return Traversal::Forest;
    if (name == "time") return Traversal::LeavesByTime;
    if (name == "ball") return Traversal::LeavesByBall;
    throw std::runtime_error("--traversal must be forest, time or ball");
}

// Runs the first `warmup` queries untimed and unreported, then times the others one after the other on this
// thread, writes their answers (each line starts with `prefix`) and reports speed and, if asked, recall.
static void run_queries(const ForestSearcher& searcher, const std::vector<Query>& Q, const SearchParams& params,
                        int warmup, int dim, bool check_recall, std::FILE* out, const std::string& prefix) {
    for (int q = 0; q < warmup; ++q) searcher.search(Q[(size_t)q], params);

    SearchStats stats;
    std::vector<Result> results;
    const auto start = std::chrono::steady_clock::now();
    for (size_t q = (size_t)warmup; q < Q.size(); ++q) results.push_back(searcher.search(Q[q], params, &stats));
    const double elapsed = seconds_since(start);
    const double timed = (double)results.size();
    std::fprintf(stderr, "searched: %zu queries, %.0f queries/s, %.0f distance computations/query\n", results.size(),
                 timed / elapsed, stats.distances(dim) / timed);

    for (size_t i = 0; i < results.size(); ++i)
        for (size_t r = 0; r < results[i].size(); ++r)
            std::fprintf(out, "%s%zu,%zu,%d,%.9g\n", prefix.c_str(), i + (size_t)warmup, r, results[i][r].second,
                         results[i][r].first);

    if (check_recall) {
        double recall = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : recall)
        for (long i = 0; i < (long)results.size(); ++i) {
            const Result truth = searcher.exact(Q[(size_t)i + (size_t)warmup]);
            int hits = 0;
            for (const auto& x : results[(size_t)i]) hits += !truth.empty() && x.first <= truth.back().first + 1e-6;
            recall += truth.empty() ? 1.0 : std::min(1.0, (double)hits / (double)truth.size());
        }
        std::fprintf(stderr, "recall@%d: %.4f\n", Q[0].k, recall / timed);
    }
}

static int run(const Options& o) {
    const Vectors base = read_fvecs(o.text("base"));
    const Vectors queries = read_fvecs(o.text("query"));
    if (base.n == 0 || queries.n == 0 || base.dim != queries.dim)
        throw std::runtime_error("base and query vectors must be non-empty and have the same dimension");
    const std::vector<float> base_times = read_times(o.text("base-ts"), base.n);
    const std::vector<double> times(base_times.begin(), base_times.end());
    const double h0 = o.number("h0");
    const int k = o.integer("k");
    const std::string mode = o.text("mode");
    const int warmup = o.integer("warmup");
    const double stream = o.number("stream");
    const int checkpoints = o.integer("checkpoints");
    if (h0 <= 0 || k <= 0 || o.number("T") <= 0 || o.integer("ef") <= 0)
        throw std::runtime_error("--h0, --k, --T and --ef must be positive");
    if (o.number("h-gamma") < 0) throw std::runtime_error("--h-gamma must not be negative");
    if (mode != "L" && mode != "R") throw std::runtime_error("--mode must be L or R");
    if (o.text("buffer") != "eager" && o.text("buffer") != "lazy")
        throw std::runtime_error("--buffer must be eager or lazy");
    if (warmup < 0 || warmup >= queries.n) throw std::runtime_error("--warmup must be less than the number of queries");
    if (stream < 0 || stream >= 1) throw std::runtime_error("--stream must be at least 0 and less than 1");
    if (stream > 0 && checkpoints < 1) throw std::runtime_error("--checkpoints must be positive");
    if (stream > 0 && !o.text("query-ts").empty())
        throw std::runtime_error("--stream runs AS-NOW queries at the newest timestamp: omit --query-ts");

    ForestIndex index(base.dim, h0, o.integer("M"), o.integer("ef-construction"));
    index.leaf_span = o.number("T") * h0;
    index.h_gamma = o.number("h-gamma") * h0;
    index.balls_per_node = o.integer("f");
    index.p_v = o.number("p-v");
    index.p_t = o.number("p-t");
    index.probe_m = o.integer("m");
    index.eager = o.text("buffer") == "eager";

    // in a stream, the oldest part is built at once and the rest is inserted later, in time order
    std::vector<int> order((size_t)base.n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return times[(size_t)a] < times[(size_t)b]; });
    const int built = stream > 0 ? std::max(1, (int)(stream * base.n)) : base.n;

    auto start = std::chrono::steady_clock::now();
    if (stream > 0) index.build(base.data.data(), times, std::vector<int>(order.begin(), order.begin() + built));
    else index.build(base.data.data(), times);
    std::fprintf(stderr, "built: %d objects, %d leaves, %.1f s\n", index.size(), index.num_leaves(),
                 seconds_since(start));

    SearchParams params = mode == "R" ? SearchParams::twann_r(o.integer("ef")) : SearchParams::twann_l(o.integer("ef"));
    params.zeta = o.number("zeta");
    params.prune = o.integer("prune") != 0;
    params.traversal = make_traversal(o.text("traversal"));
    params.probe_entry = o.integer("probe-entry") != 0;
    if (mode == "R") {
        params.alpha_g = o.number("alpha-g");
        params.alpha = o.number("alpha");
        start = std::chrono::steady_clock::now();
        index.calibrate_probe(index.sample_positions(o.integer("calibration")), o.number("eps"));
        std::fprintf(stderr, "calibrated: %.1f s\n", seconds_since(start));
    }

    double eta = o.number("eta");
    if (o.text("eta") == "auto") {
        std::vector<int> ids((size_t)base.n);
        for (int i = 0; i < base.n; ++i) ids[(size_t)i] = i;
        eta = estimate_offset(base.data.data(), base.dim, ids);
        std::fprintf(stderr, "eta: %g\n", eta);
    } else if (eta <= 0) {
        throw std::runtime_error("--eta must be positive or auto");
    }

    std::vector<float> query_times;
    if (!o.text("query-ts").empty()) query_times = read_times(o.text("query-ts"), queries.n);
    const Profile phi = make_profile(o, h0);
    const ForestSearcher searcher(index);
    const bool check_recall = o.integer("recall") != 0;
    auto make_queries = [&]() {
        std::vector<Query> Q;
        for (int q = 0; q < queries.n; ++q)
            Q.push_back({queries.row(q), query_times.empty() ? index.times.back() : (double)query_times[(size_t)q], k,
                         phi, eta});
        return Q;
    };

    std::FILE* out = std::fopen(o.text("out").c_str(), "w");
    if (!out) throw std::runtime_error("cannot write " + o.text("out"));
    if (stream == 0) {
        std::fprintf(out, "query,rank,id,log_score\n");
        run_queries(searcher, make_queries(), params, warmup, base.dim, check_recall, out, "");
    } else {
        std::fprintf(out, "checkpoint,query,rank,id,log_score\n");
        double inserting = 0.0;
        int next = built;
        for (int c = 1; c <= checkpoints; ++c) {
            const int end = built + (int)((long long)(base.n - built) * c / checkpoints);
            start = std::chrono::steady_clock::now();
            for (; next < end; ++next) {
                const int id = order[(size_t)next];
                index.insert(base.row(id), times[(size_t)id], id);
            }
            inserting += seconds_since(start);
            std::fprintf(stderr, "checkpoint %d: %d objects, %.4f ms per insertion so far\n", c, index.size(),
                         1000.0 * inserting / std::max(1, next - built));
            run_queries(searcher, make_queries(), params, warmup, base.dim, check_recall, out, std::to_string(c) + ",");
        }
    }
    std::fclose(out);
    return 0;
}

int main(int argc, char** argv) {
    const Options options(argc, argv,
                          {{"query-ts", ""}, {"out", "results.csv"}, {"mode", "L"}, {"k", "100"}, {"ef", "100"},
                           {"T", "10"}, {"h-gamma", "0.1"}, {"M", "16"}, {"ef-construction", "200"}, {"f", "0"},
                           {"p-v", "1"}, {"p-t", "1"}, {"m", "32"}, {"eps", "0.1"}, {"alpha-g", "1.5"},
                           {"alpha", "1.2"}, {"zeta", "0.01"}, {"calibration", "1000"}, {"buffer", "eager"},
                           {"eta", "auto"}, {"kernel", "exponential"}, {"h", "1"}, {"beta", "1"}, {"side", "past"},
                           {"recall", "0"}, {"warmup", "0"}, {"prune", "1"}, {"traversal", "forest"},
                           {"probe-entry", "1"}, {"stream", "0"}, {"checkpoints", "10"}},
                          "base base-ts query h0");
    try {
        return run(options);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
