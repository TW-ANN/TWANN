# TWANN: Time-Weighted Approximate Nearest Neighbor Search

TWANN finds the k objects that are both close to a query vector and close to a query time. Every object has a vector and a timestamp, and its score is

    score = (distance + eta) / phi(query time - object time)

Lower is better:

- `distance` is the Euclidean distance between the vectors.
- `eta` is a positive constant. By default, it is the median nearest-neighbor distance of the data.
- `phi` is a time profile: a weight in [0, 1] that is 1 at a time gap of 0 and never increases as the gap grows, on either side of the query time.

The profile is chosen per query, so one index serves every profile and decay rate. By default, objects newer than the query time get weight 0 and are ignored (an *as-of* query).

There are two versions of the search:

- **TWANN-L** skips only the parts of the index that cannot hold a better answer (lossless pruning).
- **TWANN-R** also skips parts that are unlikely to hold one (the relaxed mode of the paper). It usually computes fewer distances.

## Build

You need CMake 3.15 or newer and a C++17 compiler. OpenMP is optional. It makes these steps parallel: building the index, calibrating TWANN-R, estimating `eta`, and checking recall. The paper's experiments ran on Linux with GCC 13.3, on an Intel Core i9-10900X with 128 GB of RAM. The code also builds on macOS with Apple clang, without OpenMP.

```bash
cmake -S . -B build
cmake --build build -j
(cd build && ctest)        # two quick checks, a few seconds
./build/bin/quickstart     # exact search, TWANN-L and TWANN-R on random data
```

The code is compiled with `-O3 -march=native`, as in the paper. To build binaries that also run on other CPUs, configure with `-DTWANN_NATIVE=OFF`.

## Run it on your data

```bash
./build/bin/twann --base base.fvecs --base-ts base.ts --query query.fvecs --h0 2 --mode L --out results.csv
```

| File | Content |
|---|---|
| `base.fvecs`, `query.fvecs` | one vector after the other, each stored as its dimension (int32) followed by its values (float32) |
| `base.ts` | one float32 timestamp per base vector, in the same order |
| `query.ts` (optional, `--query-ts`) | one float32 time per query; without it, every query uses the newest timestamp of the data |
| `results.csv` | `query,rank,id,log_score`, where `id` is the row of the object in `base.fvecs` (from 0) and `log_score` is the natural logarithm of its score |

`--h0` is the half-life you expect most queries to use, in the unit of your timestamps. An object that is `h0` older than the query time has weight 1/2. Count your timestamps from your first object, because float32 cannot hold today's Unix time to the second.

This Python code writes the input files for random data:

```python
import numpy as np

def write_fvecs(path, x):
    x = np.asarray(x, dtype=np.float32)
    dim = np.full((len(x), 1), x.shape[1], dtype=np.int32).view(np.float32)
    np.hstack([dim, x]).tofile(path)

rng = np.random.default_rng(0)
write_fvecs("base.fvecs", rng.normal(size=(20000, 64)))
write_fvecs("query.fvecs", rng.normal(size=(100, 64)))
rng.uniform(0, 1000, 20000).astype(np.float32).tofile("base.ts")
```

With `--recall 1` added, the tool also runs an exact search (a full scan) and compares the answers. It prints:

```
built: 20000 objects, 49 leaves, 0.5 s
eta: 7.89906
searched: 100 queries, 36101 queries/s, 152 distance computations/query
recall@100: 0.9994
```

In a distance computation count, each time term of a leaf graph counts as 1/d of a distance. Run `./build/bin/twann` with no arguments to list every option and its default.

## Options

Every default is the value used in the paper; run `./build/bin/twann` with no arguments to see them. `--T`, `--h-gamma`, and `--h` are multiples of `--h0`.

**Query**

| Option | Meaning |
|---|---|
| `--mode` | `L` (TWANN-L) or `R` (TWANN-R) |
| `--k` | number of answers per query |
| `--ef` | search budget of a leaf graph: larger is slower and more accurate |
| `--kernel` | the profile: `exponential`, `power` (power-law), `gaussian`, or `box` |
| `--h` | the parameter of the profile: half-life (`exponential`), scale h (`power`), bandwidth τ (`gaussian`), or half-width τ (`box`) |
| `--beta` | exponent β of `power` |
| `--side` | `past`: as-of queries, where objects after the query time get weight 0 (workloads AS-NOW and AS-PAST); `both`: the profile applies on both sides of the query time (workload PROX-RAND) |
| `--eta` | the constant η of the score; `auto`: the median nearest-neighbor distance of 1,000 random objects |
| `--zeta` | a leaf whose weights differ by less than a factor 1 + ζ is searched at the midpoint of its time interval |

**Index**

| Option | Meaning |
|---|---|
| `--T` | leaf span T: each leaf holds the objects of a time range of this length |
| `--h-gamma` | time scale h_γ of the leaf graphs: a time gap of h_γ weighs as much as a typical distance between neighboring vectors; `0` removes time from the graphs |
| `--M` | HNSW degree M |
| `--ef-construction` | HNSW construction beam efc |
| `--buffer` | `eager`: the buffer of the newest objects keeps an HNSW graph; `lazy`: queries scan it |
| `--f` | cluster balls per node; `0`: off |
| `--p-v` | core summaries: fraction p_v of the members of a node inside its core radius; `1`: off |
| `--p-t` | core summaries in time: when the query time is outside the time interval of a node, its ⌊(1 − p_t)·n⌋ members closest to the query time are scored as outliers; `1`: off. This option is not described in the paper |

**TWANN-R** (used with `--mode R`)

| Option | Meaning |
|---|---|
| `--alpha` | relaxed threshold α |
| `--eps` | calibration level ε of the probe bound |
| `--m` | probe sample size m per node |
| `--calibration` | number of training queries for the calibration: random indexed objects, which stay indexed |
| `--alpha-g` | patience α_g of the threshold-driven leaf search |
| `--probe-entry` | start the search of a probed leaf from its sampled object closest to the query; `0`: from the entry point of its graph |

**Output**

| Option | Meaning |
|---|---|
| `--out` | the answers |
| `--recall` | `1`: also run an exact search and report recall@k |
| `--warmup` | the first N queries only warm up: they are not timed or reported |

## Datasets

| Name | Objects | Dimensions | Embedding | h0 | Source |
|---|---|---|---|---|---|
| TWITTER | 1.6M | 384 | all-MiniLM-L6-v2 | 2 hours | [Sentiment140](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip) |
| SCORED | 4.9M | 768 | INSTRUCTOR-large (released with the data) | 2 hours | [iDRAMA-Scored-2024](https://huggingface.co/datasets/iDRAMALab/iDRAMA-scored-2024) |
| NEWS | 545K | 384 | all-MiniLM-L6-v2 | 8 hours | [CC-News](https://huggingface.co/datasets/vblagoje/cc_news) |
| BLUESKY | 1.77M | 384 | all-MiniLM-L6-v2 | 30 minutes | [Two Million Bluesky Posts](https://huggingface.co/datasets/alpindale/two-million-bluesky-posts) |
| OPENAI | 499K | 1,536 | OpenAI text-embedding-3-large (released with the data) | 30 days | [DBpedia entities](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M) |

- **TWITTER, NEWS, and BLUESKY** are texts. Embed each one with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), which gives unit-norm vectors.
- **NEWS and BLUESKY**: remove the objects with an empty or invalid timestamp, the objects with an empty text, and the duplicates.
- **SCORED**: keep only the posts that have a timestamp, and normalize the released vectors to unit norm (`make_queries.py --normalize`).
- **OPENAI**: this is a sample of the DBpedia entities. Its timestamps are synthetic: they follow the topic-correlated workload of TANGO ([code](https://github.com/WeiJiuQi/Chronos)) over one year.

Write each dataset as `base.fvecs`, with its timestamps in seconds as float64 in `base.ts`. The steps below then express time in hours, so the h0 values become `--h0 2` (TWITTER, SCORED), `--h0 8` (NEWS), `--h0 0.5` (BLUESKY), and `--h0 720` (OPENAI).

## Queries

Each query is a random object of the dataset, removed from the index. The paper runs 50 untimed warm-up queries and then 200 test queries, under three workloads:

- **AS-NOW**: the query time is the newest timestamp, and only older objects count.
- **AS-PAST**: the query time is uniform over the time span, and only older objects count.
- **PROX-RAND**: the query time is uniform over the time span, and objects on both sides count.

`scripts/make_queries.py` (Python 3 with NumPy) writes the input files of one workload:

```bash
python3 scripts/make_queries.py --base raw/base.fvecs --base-ts raw/base.ts --ts-dtype float64 \
    --unit 3600 --workload prox-rand --out prox-rand
./build/bin/twann --base prox-rand/base.fvecs --base-ts prox-rand/base.ts --query prox-rand/query.fvecs \
    --query-ts prox-rand/query.ts --side both --warmup 50 --h0 2 --mode L --ef 100 --recall 1
```

It draws 250 queries (50 warm-up and 200 test). It also writes `base.ids` and `query.ids` (int32), which map the rows back to the input. `--max-time` keeps only the objects up to a time, for the first months of a dataset. `--workload as-now` and `as-past` are run with the default `--side past`.

## Compared methods

The compared methods are not part of this repository:

- HNSW (HNSW-P and HNSW-S), TA, and MBI were run on hnswlib, like TWANN.
- SeRF, iRangeGraph, WoW, and TANGO were run from their authors' code.

| Method | Code |
|---|---|
| HNSW | [nmslib/hnswlib](https://github.com/nmslib/hnswlib) |
| SeRF | [rutgers-db/SeRF](https://github.com/rutgers-db/SeRF) |
| iRangeGraph | [YuexuanXu7/iRangeGraph](https://github.com/YuexuanXu7/iRangeGraph) |
| WoW | [nju-websoft/WoW](https://github.com/nju-websoft/WoW) |
| MBI | [tknn2023/mbi](https://github.com/tknn2023/mbi) (the authors' code) |
| TANGO | [WeiJiuQi/Chronos](https://github.com/WeiJiuQi/Chronos) |

## Use as a C++ library

The index is header-only. To call it from your own C++ program, add this repository to your CMake project and link against `twann_index`:

```cmake
add_subdirectory(twann)
target_link_libraries(your_program PRIVATE twann_index)
```

```cpp
#include "twann/forest_search.hpp"

#include <cstdio>
#include <vector>

int main() {
    const int dim = 4;
    const double h0 = 2.0;
    std::vector<float> data = {0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0};
    std::vector<double> times = {0.0, 1.0, 50.0};

    twann::ForestIndex index(dim, h0);
    index.build(data.data(), times);

    std::vector<float> v = {1, 0, 0, 0};
    index.insert(v.data(), 51.0);

    twann::Query query;
    query.v = v.data();
    query.t = 51.0;
    query.k = 2;
    query.phi = twann::Profile::exponential(h0).as_of();
    query.eta = 0.5;

    twann::ForestSearcher searcher(index);
    for (auto [log_score, id] : searcher.search(query, twann::SearchParams::twann_l(100)))
        std::printf("%d %f\n", id, log_score);
}
```

- **Ids:** `build` gives each object its row as id. `insert` gives the next row by default, or takes an id as its third argument.
- **Insertion order:** insert objects in time order. An object older than the newest one is rejected.
- **TWANN-R:** call `index.calibrate_probe(index.sample_positions())` once after `build`, then search with `SearchParams::twann_r()`.
- **eta:** `estimate_offset` in `twann/offset.hpp` computes it from your data.
- **Profiles:** `Profile::exponential`, `power_law`, `gaussian`, and `box` apply on both sides of the query time, and `.as_of()` gives weight 0 to the future.
- **Asymmetric profiles:** set the logarithm of each side yourself:

  ```cpp
  twann::Profile phi;
  phi.log_past = [](double x) { return -std::log(2.0) * x / 8.0; };    // half-life 8 before the query time
  phi.log_future = [](double x) { return -std::log(2.0) * x / 2.0; };  // half-life 2 after it
  ```

- **Search settings:** the fields of `SearchParams` match the options of the tool (`ef`, `alpha`, `probe`, `threshold`, `alpha_g`, `zeta`, `prune`, `traversal`, `probe_entry`).
- **Statistics:** pass a `SearchStats*` to `search` to count nodes, leaves, and distance computations.

## License

TWANN is released under the MIT License (see `LICENSE`). hnswlib, in `external/hnswlib`, is released under the Apache License 2.0.

## Citation

```bibtex
@misc{twann,
  title  = {Time-Weighted Approximate Nearest Neighbor Search},
  author = {Dimitropoulos, Dimitris and Konstantakos, Sotirios and Mamoulis, Nikos and Bikakis, Nikos},
  year   = {2026},
  note   = {Under submission}
}
```
