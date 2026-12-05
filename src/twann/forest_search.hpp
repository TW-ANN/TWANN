#pragma once
#include "forest_index.hpp"
#include "prefetch.hpp"
#include "profile.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace twann {

struct Query {
    const float* v = nullptr;
    double t = 0.0;
    int k = 100;
    Profile phi;
    double eta = 0.0;
};

enum class Traversal { Forest, LeavesByTime, LeavesByBall };

struct SearchParams {
    int ef = 100;
    double alpha = 1.0;
    bool probe = false;
    bool probe_entry = true;
    bool threshold = false;
    double alpha_g = 1.0;
    double zeta = 0.01;
    bool prune = true;
    bool time_walk = true;
    Traversal traversal = Traversal::Forest;

    static SearchParams twann_l(int ef = 100) {
        SearchParams p;
        p.ef = ef;
        return p;
    }
    static SearchParams twann_r(int ef = 100) {
        SearchParams p;
        p.ef = ef;
        p.probe = true;
        p.threshold = true;
        p.alpha_g = 1.5;
        p.alpha = 1.2;
        return p;
    }
};

struct SearchStats {
    int nodes_popped = 0;
    int leaves_searched = 0;
    int probed = 0;
    long long vector_distances = 0;
    long long time_terms = 0;
    double distances(int dim) const { return (double)vector_distances + (double)time_terms / dim; }
};

using Result = std::vector<std::pair<double, int>>;

inline double log_score(double sigma, double log_weight, double eta) {
    if (log_weight == -std::numeric_limits<double>::infinity()) return std::numeric_limits<double>::infinity();
    const double x = sigma + eta;
    return (x > 0.0 ? std::log(x) : -std::numeric_limits<double>::infinity()) - log_weight;
}

class ForestSearcher {
public:
    explicit ForestSearcher(const ForestIndex& index) : ix(index), space((size_t)index.dim) {}

    Result search(const Query& Q, const SearchParams& P, SearchStats* stats = nullptr) const {
        SearchStats local;
        Context c{Q, P, stats ? *stats : local};
        thread_local Marks offered;
        offered.next((size_t)ix.size());
        c.offered = &offered;

        const double log_alpha = std::log(std::max(1.0, P.alpha));
        Queue queue;
        if (P.traversal == Traversal::Forest) {
            for (int r : ix.roots) push(c, queue, r);
        } else {
            for (const Leaf& leaf : ix.leaves) push(c, queue, leaf.node);
        }
        if (ix.buf.size() > 0) push(c, queue, BUFFER);

        while (!queue.empty()) {
            const Entry e = queue.top();
            queue.pop();
            ++c.stats.nodes_popped;
            if (P.prune && log_alpha + e.bound >= kth(c)) break;
            if (P.prune && e.node != BUFFER && can_skip(c, e, log_alpha)) continue;
            if (e.node == BUFFER) {
                search_buffer(c);
            } else if (ix.nodes[(size_t)e.node].is_leaf()) {
                search_leaf(c, e.node, e.log_weight);
            } else {
                push(c, queue, ix.nodes[(size_t)e.node].left);
                push(c, queue, ix.nodes[(size_t)e.node].right);
            }
        }
        Result r;
        for (; !c.top.empty(); c.top.pop()) r.push_back({c.top.top().first, ix.ext[(size_t)c.top.top().second]});
        std::reverse(r.begin(), r.end());
        return r;
    }

    Result exact(const Query& Q) const {
        std::priority_queue<std::pair<double, int>> heap;
        for (int p = 0; p < ix.size(); ++p) {
            const double lw = Q.phi.log_weight(Q.t, ix.times[(size_t)p]);
            if (lw == -INF) continue;
            const double s = log_score(ix.sigma(Q.v, ix.vec(p)), lw, Q.eta);
            if ((int)heap.size() < Q.k) heap.push({s, ix.ext[(size_t)p]});
            else if (s < heap.top().first) { heap.pop(); heap.push({s, ix.ext[(size_t)p]}); }
        }
        Result r;
        for (; !heap.empty(); heap.pop()) r.push_back(heap.top());
        std::reverse(r.begin(), r.end());
        return r;
    }

private:
    static constexpr int BUFFER = -2;
    static constexpr double INF = std::numeric_limits<double>::infinity();

    const ForestIndex& ix;
    mutable hnswlib::L2Space space;

    struct Entry {
        double bound;
        double log_weight;
        double gap;
        int node;
        double centroid_distance;
        double sigma_min;
        bool operator>(const Entry& o) const {
            if (bound != o.bound) return bound > o.bound;
            if (log_weight != o.log_weight) return log_weight < o.log_weight;
            return gap > o.gap;
        }
    };
    using Queue = std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>>;

    struct Marks {
        std::vector<uint32_t> mark;
        uint32_t current = 0;
        void next(size_t n) {
            if (mark.size() < n) mark.resize(n, 0);
            if (++current == 0) { std::fill(mark.begin(), mark.end(), 0u); current = 1; }
        }
        bool on(size_t i) const { return mark[i] == current; }
        void set(size_t i) { mark[i] = current; }
        void clear(size_t i) { mark[i] = 0; }
    };

    struct Context {
        const Query& Q;
        const SearchParams& P;
        SearchStats& stats;
        std::priority_queue<std::pair<double, int>> top{};
        Marks* offered = nullptr;
        int probed_node = -1;
        int probed_entry = -1;
    };

    static double log_of(double x) { return x > 0.0 ? std::log(x) : -INF; }

    double kth(const Context& c) const { return (int)c.top.size() < c.Q.k ? INF : c.top.top().first; }

    void offer(Context& c, int pos, double score) const {
        if (score == INF || c.offered->on((size_t)pos)) return;
        if ((int)c.top.size() >= c.Q.k) {
            if (score >= c.top.top().first) return;
            c.offered->clear((size_t)c.top.top().second);
            c.top.pop();
        }
        c.top.push({score, pos});
        c.offered->set((size_t)pos);
    }

    void score_position(Context& c, int pos) const {
        if (c.offered->on((size_t)pos)) return;
        const double lw = c.Q.phi.log_weight(c.Q.t, ix.times[(size_t)pos]);
        if (lw == -INF) return;
        ++c.stats.vector_distances;
        offer(c, pos, log_score(ix.sigma(c.Q.v, ix.vec(pos)), lw, c.Q.eta));
    }

    double interval_weight(const Context& c, double lo, double hi) const {
        if (c.Q.t > hi) return c.Q.phi.log_past(c.Q.t - hi);
        if (c.Q.t < lo) return c.Q.phi.log_future(lo - c.Q.t);
        return 0.0;
    }

    void push(Context& c, Queue& queue, int id) const {
        const Node& u = id == BUFFER ? ix.buf : ix.nodes[(size_t)id];
        const double lw = interval_weight(c, u.t_lo, u.t_hi);
        if (lw == -INF) return;
        Entry e{-INF, lw, std::max({0.0, u.t_lo - c.Q.t, c.Q.t - u.t_hi}), id, 0.0, 0.0};
        if (c.P.prune) {
            if (c.P.traversal != Traversal::LeavesByTime) {
                ++c.stats.vector_distances;
                e.centroid_distance = ix.sigma(c.Q.v, u.centroid.data());
                e.sigma_min = std::max(0.0, e.centroid_distance - u.radius);
                if (!u.balls.empty()) {
                    double nearest = INF;
                    for (const Ball& b : u.balls)
                        nearest = std::min(nearest, std::max(0.0, ix.sigma(c.Q.v, b.center.data()) - b.radius));
                    c.stats.vector_distances += (long long)u.balls.size();
                    e.sigma_min = std::max(e.sigma_min, nearest);
                }
            }
            e.bound = log_of(e.sigma_min + c.Q.eta) - lw;
        }
        queue.push(e);
    }

    bool can_skip(Context& c, const Entry& e, double log_alpha) const {
        const Node& u = ix.nodes[(size_t)e.node];
        if (kth(c) == INF) return false;
        return skip_by_core(c, e, u, log_alpha) || skip_by_probe(c, e, u, log_alpha);
    }

    bool skip_by_core(Context& c, const Entry& e, const Node& u, double log_alpha) const {
        if (ix.p_v >= 1.0 && ix.p_t >= 1.0) return false;
        double lo = u.t_lo, hi = u.t_hi;
        int from = 0, to = 0;
        if (c.Q.t > u.t_hi) { hi = ix.core_end(u); from = u.hi - u.time_outliers; to = u.hi; }
        else if (c.Q.t < u.t_lo) { lo = ix.core_start(u); from = u.lo; to = u.lo + u.time_outliers; }
        const double lw = interval_weight(c, lo, hi);
        const double sigma_min = std::max(std::max(0.0, e.centroid_distance - u.core_radius), e.sigma_min);
        const double bound = lw == -INF ? INF : log_of(sigma_min + c.Q.eta) - lw;
        if (log_alpha + bound < kth(c)) return false;
        for (int p : u.vector_outliers) score_position(c, p);
        for (int p = from; p < to; ++p) score_position(c, p);
        return true;
    }

    bool skip_by_probe(Context& c, const Entry& e, const Node& u, double log_alpha) const {
        if (!c.P.probe || u.sample.empty()) return false;
        double nearest = INF;
        int entry = -1;
        for (int p : u.sample) {
            const double x = ix.sigma(c.Q.v, ix.vec(p));
            if (x < nearest) { nearest = x; entry = p; }
        }
        c.stats.vector_distances += (long long)u.sample.size();
        ++c.stats.probed;
        const double theta = ix.probe_theta(u.height, nearest);
        if (!std::isnan(theta) && log_alpha + log_of(theta * nearest + c.Q.eta) - e.log_weight >= kth(c)) return true;
        c.probed_node = e.node;
        c.probed_entry = entry;
        return false;
    }

    void search_leaf(Context& c, int id, double log_weight) const {
        const Node& u = ix.nodes[(size_t)id];
        const Leaf& leaf = ix.leaves[(size_t)u.leaf];
        ++c.stats.leaves_searched;
        search_graph(c, *leaf.graph, u, leaf.gamma, log_weight,
                     c.P.probe_entry && c.probed_node == id ? c.probed_entry : -1);
    }

    double leaf_time(const Context& c, const Node& u, double log_weight) const {
        const Profile& phi = c.Q.phi;
        const double t = c.Q.t;
        const double farthest = t > u.t_hi   ? phi.log_past(t - u.t_lo)
                                : t < u.t_lo ? phi.log_future(u.t_hi - t)
                                             : std::min(phi.log_past(t - u.t_lo), phi.log_future(u.t_hi - t));
        if (farthest > -INF && log_weight - farthest <= std::log1p(c.P.zeta)) return 0.5 * (u.t_lo + u.t_hi);
        return std::min(std::max(t, u.t_lo), u.t_hi);
    }

    void search_graph(Context& c, const hnswlib::HierarchicalNSW<float>& g, const Node& node, double gamma,
                      double log_weight, int entry) const {
        const size_t count = g.cur_element_count;
        if (count == 0) return;
        const int d = ix.dim;
        thread_local std::vector<float> point;
        point.assign(c.Q.v, c.Q.v + d);
        point.push_back((float)(gamma * (leaf_time(c, node, log_weight) - node.t_lo)));

        const size_t capacity = (size_t)std::max(c.P.ef, c.Q.k);
        const double s_k = kth(c);
        const bool limited = c.P.threshold && s_k < INF;
        const double limit = std::exp(s_k + log_weight + std::log(std::max(1.0, c.P.alpha_g)));
        auto worth_exploring = [&](double sigma) { return !limited || sigma + c.Q.eta < limit; };
        auto position = [&](unsigned in) { return (int)g.getExternalLabel(in); };
        auto vector_term = [&](const float* data) {
            ++c.stats.vector_distances;
            return (double)space.get_dist_func()(c.Q.v, data, space.get_dist_func_param());
        };
        auto time_term = [&](const float* data) {
            ++c.stats.time_terms;
            const double x = (double)data[d] - point[(size_t)d];
            return x * x;
        };

        const unsigned start = entry >= 0 ? g.label_lookup_.at((hnswlib::labeltype)entry) : descend(c, g, point.data());

        hnswlib::VisitedList* visited_list = g.visited_list_pool_->getFreeVisitedList();
        hnswlib::vl_type* visited = visited_list->mass;
        const hnswlib::vl_type tag = visited_list->curV;

        using Candidate = std::pair<double, unsigned>;
        using MinHeap = std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>>;
        std::priority_queue<Candidate> found;
        MinHeap frontier;
        thread_local std::vector<double> sigma_value;
        thread_local Marks sigma_known;
        if (sigma_value.size() < count) sigma_value.resize(count);
        sigma_known.next(count);
        auto remember = [&](unsigned in, double s) { sigma_value[in] = s; sigma_known.set(in); };

        {
            const float* data = (const float*)g.getDataByInternalId(start);
            const double v2 = vector_term(data);
            const double sigma = std::sqrt(v2);
            visited[start] = tag;
            remember(start, sigma);
            const double distance = v2 + time_term(data);
            frontier.push({distance, start});
            if (worth_exploring(sigma)) found.push({distance, start});
        }
        while (!frontier.empty()) {
            const auto [distance, u] = frontier.top();
            if (found.size() >= capacity && distance > found.top().first) break;
            frontier.pop();
            const unsigned* links = (const unsigned*)g.get_linklist0(u);
            const size_t degree = g.getListCount((hnswlib::linklistsizeint*)links);
            prefetch_next(&g, visited, links, 0, degree);
            for (size_t j = 1; j <= degree; ++j) {
                const unsigned v = links[j];
                prefetch_next(&g, visited, links, j, degree);
                if (visited[v] == tag) continue;
                visited[v] = tag;
                const float* data = (const float*)g.getDataByInternalId(v);
                const double v2 = vector_term(data);
                const double sigma = std::sqrt(v2);
                remember(v, sigma);
                const double next = v2 + time_term(data);
                if (found.size() >= capacity && next >= found.top().first) continue;
                if (!worth_exploring(sigma)) continue;
                frontier.push({next, v});
                found.push({next, v});
                if (found.size() > capacity) found.pop();
            }
        }

        std::vector<unsigned> seeds;
        for (; !found.empty(); found.pop()) seeds.push_back(found.top().second);
        std::priority_queue<Candidate> best;
        MinHeap walk;
        auto keep = [&](unsigned in, double score) {
            if (limited && score >= s_k) return false;
            if (best.size() >= capacity && score >= best.top().first) return false;
            best.push({score, in});
            if (best.size() > capacity) best.pop();
            return true;
        };
        for (unsigned in : seeds) {
            const double lw = c.Q.phi.log_weight(c.Q.t, ix.times[(size_t)position(in)]);
            const double score = log_score(sigma_value[in], lw, c.Q.eta);
            if (keep(in, score)) walk.push({score, in});
        }
        if (c.P.time_walk) {
            hnswlib::VisitedList* walked_list = g.visited_list_pool_->getFreeVisitedList();
            hnswlib::vl_type* walked = walked_list->mass;
            const hnswlib::vl_type walk_tag = walked_list->curV;
            for (unsigned in : seeds) walked[in] = walk_tag;
            while (!walk.empty()) {
                const auto [score, u] = walk.top();
                walk.pop();
                if (best.size() >= capacity && score > best.top().first) break;
                const unsigned* links = (const unsigned*)g.get_linklist0(u);
                const size_t degree = g.getListCount((hnswlib::linklistsizeint*)links);
                prefetch_next(&g, walked, links, 0, degree, true);
                for (size_t j = 1; j <= degree; ++j) {
                    const unsigned v = links[j];
                    prefetch_next(&g, walked, links, j, degree, true);
                    if (walked[v] == walk_tag) continue;
                    walked[v] = walk_tag;
                    const double lw = c.Q.phi.log_weight(c.Q.t, ix.times[(size_t)position(v)]);
                    if (lw == -INF) continue;
                    const double sigma = sigma_known.on(v)
                                             ? sigma_value[v]
                                             : std::sqrt(vector_term((const float*)g.getDataByInternalId(v)));
                    if (!worth_exploring(sigma)) continue;
                    const double next = log_score(sigma, lw, c.Q.eta);
                    if (keep(v, next)) walk.push({next, v});
                }
            }
            g.visited_list_pool_->releaseVisitedList(walked_list);
        }
        g.visited_list_pool_->releaseVisitedList(visited_list);
        for (; !best.empty(); best.pop()) offer(c, position(best.top().second), best.top().first);
    }

    unsigned descend(Context& c, const hnswlib::HierarchicalNSW<float>& g, const float* point) const {
        auto distance = [&](unsigned in) {
            ++c.stats.vector_distances;
            ++c.stats.time_terms;
            return (double)g.fstdistfunc_(point, g.getDataByInternalId(in), g.dist_func_param_);
        };
        unsigned current = g.enterpoint_node_;
        double nearest = distance(current);
        for (int level = g.maxlevel_; level > 0; --level) {
            for (bool changed = true; changed;) {
                changed = false;
                const unsigned* links = (const unsigned*)g.get_linklist(current, level);
                const size_t degree = g.getListCount((hnswlib::linklistsizeint*)links);
                for (size_t j = 1; j <= degree; ++j) {
                    const double x = distance(links[j]);
                    if (x < nearest) { nearest = x; current = links[j]; changed = true; }
                }
            }
        }
        return current;
    }

    void search_buffer(Context& c) const {
        if (ix.buf_graph) {
            search_graph(c, *ix.buf_graph, ix.buf, ix.buf_gamma, interval_weight(c, ix.buf.t_lo, ix.buf.t_hi), -1);
            return;
        }
        const Node& u = ix.buf;
        ++c.stats.vector_distances;
        const double log_min = log_of(std::max(0.0, ix.sigma(c.Q.v, u.centroid.data()) - u.radius) + c.Q.eta);
        const auto begin = ix.times.begin();
        const int middle = (int)(std::upper_bound(begin + u.lo, begin + u.hi, c.Q.t) - begin);
        for (int p = middle - 1; p >= u.lo; --p) {
            const double lw = c.Q.phi.log_past(c.Q.t - ix.times[(size_t)p]);
            if (lw == -INF || log_min - lw >= kth(c)) break;
            score_position(c, p);
        }
        for (int p = middle; p < u.hi; ++p) {
            const double lw = c.Q.phi.log_future(ix.times[(size_t)p] - c.Q.t);
            if (lw == -INF || log_min - lw >= kth(c)) break;
            score_position(c, p);
        }
    }
};

}
