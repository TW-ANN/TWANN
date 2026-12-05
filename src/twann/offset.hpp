#pragma once
#include "l2.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace twann {

inline double estimate_offset(const float* data, int dim, const std::vector<int>& ids, uint32_t seed = 42,
                              int samples = 1000) {
    if (ids.size() < 2) return 0.0;
    std::mt19937_64 rng(seed + 7);
    std::uniform_int_distribution<size_t> pick(0, ids.size() - 1);
    std::vector<int> sample;
    for (int i = 0; i < samples; ++i) sample.push_back(ids[pick(rng)]);
    std::vector<double> nearest(sample.size(), std::numeric_limits<double>::infinity());
#pragma omp parallel for schedule(dynamic, 4)
    for (long i = 0; i < (long)sample.size(); ++i) {
        const int a = sample[(size_t)i];
        for (int b : ids)
            if (b != a)
                nearest[(size_t)i] = std::min(nearest[(size_t)i],
                                              l2_double(data + (size_t)a * dim, data + (size_t)b * dim, dim));
    }
    std::nth_element(nearest.begin(), nearest.begin() + (long)(nearest.size() / 2), nearest.end());
    return nearest[nearest.size() / 2];
}

}
