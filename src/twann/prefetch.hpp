#pragma once
#include "hnswlib/hnswlib.h"

namespace twann {

inline void prefetch_next(const hnswlib::HierarchicalNSW<float>* g, const hnswlib::vl_type* visited,
                          const unsigned* links, size_t j, size_t count, bool label = false) {
#ifdef USE_SSE
    if (j >= count) return;
    const unsigned v = links[j + 1];
    _mm_prefetch((const char*)(visited + v), _MM_HINT_T0);
    _mm_prefetch(label ? g->data_level0_memory_ + (size_t)v * g->size_data_per_element_ + g->label_offset_
                       : g->getDataByInternalId(v), _MM_HINT_T0);
#else
    (void)g; (void)visited; (void)links; (void)j; (void)count; (void)label;
#endif
}

}
