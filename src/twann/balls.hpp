#pragma once
#include <algorithm>
#include <vector>

namespace twann {

struct Ball {
    std::vector<float> center;
    double radius = 0.0;
};

template <class VecFn, class DistFn>
std::vector<Ball> build_balls(const std::vector<int>& ids, int dim, int count, VecFn vec, DistFn dist,
                              int iterations = 8) {
    std::vector<Ball> out;
    if (ids.empty() || count < 1) return out;
    const int n = (int)ids.size();
    const int k = std::min(count, n);

    std::vector<std::vector<float>> centers((size_t)k, std::vector<float>((size_t)dim));
    for (int j = 0; j < k; ++j) {
        const float* v = vec(ids[(size_t)j * n / k]);
        std::copy(v, v + dim, centers[(size_t)j].begin());
    }

    std::vector<int> assign((size_t)n, 0);
    for (int it = 0; it < iterations; ++it) {
        bool changed = false;
        for (int i = 0; i < n; ++i) {
            const float* v = vec(ids[(size_t)i]);
            int best = 0;
            double best_d = dist(v, centers[0].data());
            for (int j = 1; j < k; ++j) {
                const double d = dist(v, centers[(size_t)j].data());
                if (d < best_d) { best_d = d; best = j; }
            }
            if (assign[(size_t)i] != best) { assign[(size_t)i] = best; changed = true; }
        }
        std::vector<std::vector<double>> sum((size_t)k, std::vector<double>((size_t)dim, 0.0));
        std::vector<int> members((size_t)k, 0);
        for (int i = 0; i < n; ++i) {
            const float* v = vec(ids[(size_t)i]);
            std::vector<double>& s = sum[(size_t)assign[(size_t)i]];
            for (int j = 0; j < dim; ++j) s[(size_t)j] += v[j];
            ++members[(size_t)assign[(size_t)i]];
        }
        for (int j = 0; j < k; ++j)
            if (members[(size_t)j] > 0)
                for (int x = 0; x < dim; ++x)
                    centers[(size_t)j][(size_t)x] = (float)(sum[(size_t)j][(size_t)x] / members[(size_t)j]);
        if (!changed && it > 0) break;
    }

    std::vector<double> radius((size_t)k, 0.0);
    std::vector<int> members((size_t)k, 0);
    for (int i = 0; i < n; ++i) {
        const size_t j = (size_t)assign[(size_t)i];
        radius[j] = std::max(radius[j], dist(vec(ids[(size_t)i]), centers[j].data()));
        ++members[j];
    }
    for (size_t j = 0; j < (size_t)k; ++j)
        if (members[j] > 0) out.push_back({centers[j], radius[j]});
    return out;
}

}
