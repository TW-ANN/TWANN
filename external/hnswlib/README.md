# hnswlib

The headers of [hnswlib](https://github.com/nmslib/hnswlib) v0.8.0 (Apache License 2.0, see `LICENSE`). TWANN uses them for the graphs of its leaves and its buffer.

Two files differ from the release, and each says so in its first line:

- `hnswlib/bruteforce.h`: `searchKnn` scans every element in one loop. TWANN does not use this class.
- `hnswlib/hnswalg.h`: an unused variable is removed from `saveIndex`.
