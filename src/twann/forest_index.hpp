#pragma once
#include "balls.hpp"
#include "l2.hpp"
#include "hnswlib/hnswlib.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace twann {

struct Node {
    int lo = 0, hi = 0;
    double t_lo = 0.0, t_hi = 0.0;
    int height = 0;
    int left = -1, right = -1;
    int leaf = -1;
    std::vector<float> centroid;
    double radius = 0.0;
    std::vector<Ball> balls;
    double core_radius = 0.0;
    std::vector<int> vector_outliers;
    int time_outliers = 0;
    std::vector<int> sample;

    int size() const { return hi - lo; }
    bool is_leaf() const { return left < 0; }
};

struct Leaf {
    int node = -1;
    double gamma = 0.0;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> graph;
};

struct ProbeTable {
    std::vector<double> upper;
    std::vector<double> theta;
};

class ForestIndex {
public:
    int dim;
    double leaf_span;
    double h_gamma;
    int M, ef_construction;
    int balls_per_node = 0;
    double p_v = 1.0, p_t = 1.0;
    bool eager = true;
    int m_U = 64;
    int probe_m = 32;
    uint32_t seed = 1;

    std::vector<float> vecs;
    std::vector<double> times;
    std::vector<int> ext;
    std::vector<Node> nodes;
    std::vector<Leaf> leaves;
    std::vector<int> roots;
    Node buf;
    double buf_gamma = 0.0;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> buf_graph;

    ForestIndex(int dim_, double h0, int M_ = 16, int ef_construction_ = 200)
        : dim(dim_), leaf_span(10.0 * h0), h_gamma(0.1 * h0), M(M_), ef_construction(ef_construction_),
          space((size_t)dim_ + 1) {
        buf.centroid.assign((size_t)dim, 0.f);
    }

    int size() const { return (int)times.size(); }
    int num_leaves() const { return (int)leaves.size(); }
    const float* vec(int pos) const { return vecs.data() + (size_t)pos * dim; }
    double sigma(const float* x, const float* y) const { return l2_double(x, y, dim); }
    int max_height() const { return roots.empty() ? -1 : nodes[(size_t)roots[0]].height; }
    double core_end(const Node& u) const { return times[(size_t)(u.hi - 1 - u.time_outliers)]; }
    double core_start(const Node& u) const { return times[(size_t)(u.lo + u.time_outliers)]; }

    void build(const float* data, const std::vector<double>& ts) {
        std::vector<int> ids(ts.size());
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int)i;
        build(data, ts, ids);
    }

    void build(const float* data, const std::vector<double>& ts, const std::vector<int>& ids) {
        std::vector<int> order(ids);
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return ts[(size_t)a] < ts[(size_t)b]; });
        vecs.reserve(vecs.size() + order.size() * (size_t)dim);
        times.reserve(times.size() + order.size());
        ext.reserve(ext.size() + order.size());
        const bool keep_eager = eager;
        eager = false;
        batch = true;
        for (int id : order) insert(data + (size_t)id * dim, ts[(size_t)id], id);
        batch = false;
        int top = -1;
        for (const Node& u : nodes) top = std::max(top, u.height);
        for (int h = 0; h <= top; ++h) {
#pragma omp parallel for schedule(dynamic, 1)
            for (long i = 0; i < (long)nodes.size(); ++i) {
                Node& u = nodes[(size_t)i];
                if (u.height != h) continue;
                if (u.is_leaf()) summarize(u, nullptr, nullptr);
                else summarize(u, &nodes[(size_t)u.left], &nodes[(size_t)u.right]);
            }
        }
#pragma omp parallel for schedule(dynamic, 1)
        for (long l = 0; l < (long)leaves.size(); ++l)
            if (!leaves[(size_t)l].graph) make_leaf_graph((size_t)l);
        for (size_t u = 0; u < nodes.size(); ++u) {
            if (nodes[u].leaf >= 0) leaf_sample((int)u);
            else inner_sample((int)u);
        }
        if (calibrated && max_height() > calibrated_height) run_calibration();
        eager = keep_eager;
        if (eager) start_buffer_graph();
    }

    void insert(const float* v, double t, int id = -1) {
        if (!times.empty() && t < times.back())
            throw std::invalid_argument("ForestIndex::insert: timestamps must be non-decreasing");
        if (times.empty()) t_origin = t;
        if (buf.size() > 0 && period(t) != period(buf.t_lo)) append_leaf();
        const int pos = size();
        vecs.insert(vecs.end(), v, v + dim);
        times.push_back(t);
        ext.push_back(id < 0 ? pos : id);
        absorb_buffer(pos);
        if (!eager) return;
        if (buf_graph) {
            std::vector<float> p;
            if (buf_graph->getCurrentElementCount() >= buf_graph->getMaxElements())
                buf_graph->resizeIndex(2 * buf_graph->getMaxElements());
            buf_graph->addPoint(point(pos, buf_gamma, buf.t_lo, p), (hnswlib::labeltype)pos);
        } else if (buf.size() >= m_U) {
            start_buffer_graph();
        }
    }

    std::vector<int> sample_positions(int count = 1000, uint32_t sample_seed = 42) const {
        std::vector<int> p((size_t)buf.lo);
        for (size_t i = 0; i < p.size(); ++i) p[i] = (int)i;
        std::mt19937 rng(sample_seed);
        std::shuffle(p.begin(), p.end(), rng);
        if ((int)p.size() > count) p.resize((size_t)count);
        return p;
    }

    // duplicate_distance: objects at most this far from a training query count as its duplicates
    void calibrate_probe(const std::vector<int>& training_positions, double eps = 0.1, double duplicate_distance = 1e-6,
                         int bins = 10) {
        train = training_positions;
        cal_eps = eps;
        cal_duplicate = duplicate_distance;
        cal_bins = std::max(1, bins);
        calibrated = true;
        run_calibration();
    }

    double probe_theta(int height, double sample_distance) const {
        if (height < 0 || height >= (int)probe.size() || probe[(size_t)height].theta.empty())
            return std::numeric_limits<double>::quiet_NaN();
        const ProbeTable& p = probe[(size_t)height];
        const size_t b = (size_t)(std::upper_bound(p.upper.begin(), p.upper.end(), sample_distance) - p.upper.begin());
        return p.theta[std::min(b, p.theta.size() - 1)];
    }

private:
    hnswlib::L2Space space;
    std::vector<ProbeTable> probe;
    std::vector<int> train;
    double cal_eps = 0.1, cal_duplicate = 1e-6;
    int cal_bins = 10, calibrated_height = -1;
    bool calibrated = false, batch = false;
    double t_origin = 0.0;

    long long period(double t) const { return (long long)std::floor((t - t_origin) / leaf_span); }

    const float* point(int pos, double gamma, double t_lo, std::vector<float>& out) const {
        out.assign(vec(pos), vec(pos) + dim);
        out.push_back((float)(gamma * (times[(size_t)pos] - t_lo)));
        return out.data();
    }

    void absorb_buffer(int pos) {
        if (buf.size() == 0) {
            buf.lo = pos;
            buf.t_lo = times[(size_t)pos];
        }
        buf.hi = pos + 1;
        buf.t_hi = times[(size_t)pos];
        if (buf.size() <= m_U) {
            mean_centroid(buf);
            buf.radius = 0.0;
            for (int p = buf.lo; p < buf.hi; ++p) buf.radius = std::max(buf.radius, sigma(vec(p), buf.centroid.data()));
        } else {
            buf.radius = std::max(buf.radius, sigma(vec(pos), buf.centroid.data()));
        }
    }

    void start_buffer_graph() {
        if (buf_graph || buf.size() == 0) return;
        buf_gamma = estimate_gamma(buf.lo, buf.hi);
        const size_t capacity = std::max<size_t>(1024, 2 * (size_t)buf.size());
        buf_graph = std::make_unique<hnswlib::HierarchicalNSW<float>>(&space, capacity, M, ef_construction,
                                                                      seed + leaves.size());
        add_points(*buf_graph, buf.lo, buf.hi, buf_gamma, buf.t_lo);
    }

    void add_points(hnswlib::HierarchicalNSW<float>& g, int lo, int hi, double gamma, double t_lo) const {
        std::vector<float> p;
        for (int pos = lo; pos < hi; ++pos) g.addPoint(point(pos, gamma, t_lo, p), (hnswlib::labeltype)pos);
    }

    void append_leaf() {
        const int u = new_node(buf.lo, buf.hi, 0);
        Leaf leaf;
        leaf.node = u;
        if (buf_graph) {
            leaf.gamma = buf_gamma;
            leaf.graph = std::move(buf_graph);
        } else {
            leaf.gamma = estimate_gamma(buf.lo, buf.hi);
        }
        nodes[(size_t)u].leaf = (int)leaves.size();
        leaves.push_back(std::move(leaf));
        if (!batch) {
            if (!leaves.back().graph) make_leaf_graph(leaves.size() - 1);
            summarize(nodes[(size_t)u], nullptr, nullptr);
            leaf_sample(u);
        }
        roots.push_back(u);

        while (roots.size() >= 2 &&
               nodes[(size_t)roots[roots.size() - 1]].height == nodes[(size_t)roots[roots.size() - 2]].height) {
            const int b = roots.back(); roots.pop_back();
            const int a = roots.back(); roots.pop_back();
            const int p = new_node(nodes[(size_t)a].lo, nodes[(size_t)b].hi, nodes[(size_t)a].height + 1);
            nodes[(size_t)p].left = a;
            nodes[(size_t)p].right = b;
            if (!batch) {
                summarize(nodes[(size_t)p], &nodes[(size_t)a], &nodes[(size_t)b]);
                inner_sample(p);
            }
            roots.push_back(p);
        }

        buf = Node();
        buf.centroid.assign((size_t)dim, 0.f);
        buf.lo = buf.hi = size();
        buf_gamma = 0.0;
        if (calibrated && !batch && max_height() > calibrated_height) run_calibration();
    }

    void make_leaf_graph(size_t l) {
        Leaf& leaf = leaves[l];
        const Node& n = nodes[(size_t)leaf.node];
        leaf.graph = std::make_unique<hnswlib::HierarchicalNSW<float>>(&space, (size_t)n.size(), M, ef_construction,
                                                                       seed + l);
        add_points(*leaf.graph, n.lo, n.hi, leaf.gamma, n.t_lo);
    }

    int new_node(int lo, int hi, int height) {
        nodes.emplace_back();
        Node& u = nodes.back();
        u.lo = lo;
        u.hi = hi;
        u.height = height;
        u.t_lo = times[(size_t)lo];
        u.t_hi = times[(size_t)hi - 1];
        return (int)nodes.size() - 1;
    }

    void mean_centroid(Node& u) const {
        std::vector<double> sum((size_t)dim, 0.0);
        for (int pos = u.lo; pos < u.hi; ++pos) {
            const float* v = vec(pos);
            for (int i = 0; i < dim; ++i) sum[(size_t)i] += v[i];
        }
        u.centroid.resize((size_t)dim);
        for (int i = 0; i < dim; ++i) u.centroid[(size_t)i] = (float)(sum[(size_t)i] / u.size());
    }

    void summarize(Node& u, const Node* a, const Node* b) const {
        if (a && b) {
            const double na = a->size(), nb = b->size();
            u.centroid.resize((size_t)dim);
            for (size_t i = 0; i < (size_t)dim; ++i)
                u.centroid[i] = (float)((na * a->centroid[i] + nb * b->centroid[i]) / (na + nb));
        } else {
            mean_centroid(u);
        }
        std::vector<double> d((size_t)u.size());
        u.radius = 0.0;
        for (int pos = u.lo; pos < u.hi; ++pos) {
            d[(size_t)(pos - u.lo)] = sigma(vec(pos), u.centroid.data());
            u.radius = std::max(u.radius, d[(size_t)(pos - u.lo)]);
        }

        u.vector_outliers.clear();
        u.core_radius = u.radius;
        if (p_v < 1.0) {
            const size_t keep = std::max<size_t>(1, (size_t)std::ceil(p_v * u.size()));
            std::vector<double> s = d;
            std::nth_element(s.begin(), s.begin() + (long)(keep - 1), s.end());
            u.core_radius = s[keep - 1];
            for (int pos = u.lo; pos < u.hi; ++pos)
                if (d[(size_t)(pos - u.lo)] > u.core_radius) u.vector_outliers.push_back(pos);
        }
        u.time_outliers = p_t < 1.0 ? std::min((int)std::floor((1.0 - p_t) * u.size()), u.size() - 1) : 0;

        u.balls.clear();
        if (balls_per_node > 1 && u.size() > balls_per_node) {
            std::vector<int> members((size_t)u.size());
            for (int pos = u.lo; pos < u.hi; ++pos) members[(size_t)(pos - u.lo)] = pos;
            u.balls = build_balls(members, dim, balls_per_node, [this](int pos) { return vec(pos); },
                                  [this](const float* x, const float* y) { return sigma(x, y); });
        }
    }

    double estimate_gamma(int lo, int hi) const {
        const int n = hi - lo;
        if (h_gamma <= 0.0 || n < 2) return 0.0;
        std::vector<double> nearest;
        const int samples = std::min(32, n), others = std::min(64, n - 1);
        for (int s = 0; s < samples; ++s) {
            const int a = lo + (int)((long long)s * n / samples);
            double best = std::numeric_limits<double>::infinity();
            for (int j = 1; j <= others; ++j) {
                const int b = lo + (int)(((long long)(a - lo) + (long long)j * (n - 1) / others) % n);
                if (b != a) best = std::min(best, sigma(vec(a), vec(b)));
            }
            if (std::isfinite(best)) nearest.push_back(best);
        }
        if (nearest.empty()) return 0.0;
        std::nth_element(nearest.begin(), nearest.begin() + (long)(nearest.size() / 2), nearest.end());
        return nearest[nearest.size() / 2] / h_gamma;
    }

    void leaf_sample(int u) {
        Node& node = nodes[(size_t)u];
        const auto& g = *leaves[(size_t)node.leaf].graph;
        const size_t n = g.cur_element_count;
        std::vector<size_t> in(n);
        for (size_t i = 0; i < n; ++i) in[i] = i;
        std::stable_sort(in.begin(), in.end(),
                         [&](size_t x, size_t y) { return g.element_levels_[x] > g.element_levels_[y]; });
        const size_t m = std::min(n, (size_t)std::max(0, probe_m));
        node.sample.clear();
        for (size_t i = 0; i < m; ++i) node.sample.push_back((int)g.getExternalLabel((hnswlib::tableint)in[i]));
    }

    void inner_sample(int u) {
        Node& node = nodes[(size_t)u];
        std::vector<int> all = nodes[(size_t)node.left].sample;
        const std::vector<int>& right = nodes[(size_t)node.right].sample;
        all.insert(all.end(), right.begin(), right.end());
        std::mt19937 rng(seed * 2654435761u + (uint32_t)u);
        std::shuffle(all.begin(), all.end(), rng);
        if ((int)all.size() > probe_m) all.resize((size_t)std::max(0, probe_m));
        std::sort(all.begin(), all.end());
        node.sample = std::move(all);
    }

    void run_calibration() {
        calibrated_height = max_height();
        probe.assign((size_t)std::max(0, calibrated_height + 1), ProbeTable());
        if (calibrated_height < 0) return;
        const int indexed = buf.lo;
        const double inf = std::numeric_limits<double>::infinity();
        using Pairs = std::vector<std::vector<std::pair<double, double>>>;
        Pairs pairs((size_t)calibrated_height + 1);
#pragma omp parallel
        {
            Pairs mine((size_t)calibrated_height + 1);
            std::vector<double> d((size_t)indexed), nearest(nodes.size());
#pragma omp for schedule(dynamic, 1)
            for (long j = 0; j < (long)train.size(); ++j) {
                const int q = train[(size_t)j];
                if (q < 0 || q >= indexed) continue;
                for (int pos = 0; pos < indexed; ++pos) {
                    const double x = sigma(vec(q), vec(pos));
                    d[(size_t)pos] = x <= cal_duplicate ? inf : x;
                }
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const Node& u = nodes[i];
                    if (u.is_leaf()) {
                        nearest[i] = inf;
                        for (int pos = u.lo; pos < u.hi; ++pos) nearest[i] = std::min(nearest[i], d[(size_t)pos]);
                    } else {
                        nearest[i] = std::min(nearest[(size_t)u.left], nearest[(size_t)u.right]);
                    }
                    double s = inf;
                    for (int pos : u.sample) s = std::min(s, d[(size_t)pos]);
                    if (std::isfinite(s) && std::isfinite(nearest[i]) && s > 0.0)
                        mine[(size_t)u.height].push_back({s, nearest[i] / s});
                }
            }
#pragma omp critical
            for (size_t h = 0; h < pairs.size(); ++h) pairs[h].insert(pairs[h].end(), mine[h].begin(), mine[h].end());
        }
        const size_t need = (size_t)std::ceil(10.0 / cal_eps);
        for (size_t h = 0; h < pairs.size(); ++h) {
            auto& P = pairs[h];
            ProbeTable& table = probe[h];
            std::sort(P.begin(), P.end());
            if (P.size() >= need) {
                size_t bins = (size_t)cal_bins;
                while (bins > 1 && P.size() / bins < need) --bins;
                for (size_t j = 0; j < bins; ++j) {
                    const size_t a = j * P.size() / bins, b = (j + 1) * P.size() / bins;
                    std::vector<double> ratios;
                    for (size_t i = a; i < b; ++i) ratios.push_back(P[i].second);
                    table.theta.push_back(lower_quantile(ratios));
                    table.upper.push_back(j + 1 < bins ? P[b].first : inf);
                }
            } else if (h > 0 && P.size() + pairs[h - 1].size() >= need) {
                std::vector<double> ratios;
                for (const auto& x : P) ratios.push_back(x.second);
                for (const auto& x : pairs[h - 1]) ratios.push_back(x.second);
                table.theta.push_back(lower_quantile(ratios));
                table.upper.push_back(inf);
            }
        }
    }

    double lower_quantile(std::vector<double> r) const {
        std::sort(r.begin(), r.end());
        return std::min(1.0, r[std::min(r.size() - 1, (size_t)std::floor(cal_eps * (double)r.size()))]);
    }
};

}
