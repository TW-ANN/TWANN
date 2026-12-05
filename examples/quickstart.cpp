#include "twann/forest_search.hpp"
#include "twann/offset.hpp"

#include <cstdio>
#include <numeric>
#include <random>

int main() {
    const int n = 20000, dim = 64;
    const double h0 = 2.0;
    std::mt19937 rng(1);
    std::normal_distribution<float> coordinate;
    std::uniform_real_distribution<double> hour(0.0, 1000.0);
    std::vector<float> data((size_t)n * dim);
    std::vector<double> times((size_t)n);
    for (float& x : data) x = coordinate(rng);
    for (double& t : times) t = hour(rng);

    twann::ForestIndex index(dim, h0);
    index.build(data.data(), times);
    index.calibrate_probe(index.sample_positions(), 0.1);

    std::vector<int> ids((size_t)n);
    std::iota(ids.begin(), ids.end(), 0);
    twann::Query query;
    query.v = data.data();
    query.t = 1000.0;
    query.k = 10;
    query.phi = twann::Profile::exponential(h0).as_of();
    query.eta = twann::estimate_offset(data.data(), dim, ids);

    const twann::ForestSearcher searcher(index);
    const twann::Result exact = searcher.exact(query);
    const twann::Result lossless = searcher.search(query, twann::SearchParams::twann_l());
    const twann::Result relaxed = searcher.search(query, twann::SearchParams::twann_r());
    std::printf("rank   exact   TWANN-L   TWANN-R\n");
    for (size_t i = 0; i < exact.size(); ++i)
        std::printf("%4zu  %6d    %6d    %6d\n", i + 1, exact[i].second, i < lossless.size() ? lossless[i].second : -1,
                    i < relaxed.size() ? relaxed[i].second : -1);

    index.insert(data.data(), 1001.0);
    query.t = 1001.0;
    std::printf("after one insertion the best answer is object %d\n",
                searcher.search(query, twann::SearchParams::twann_l())[0].second);
}
