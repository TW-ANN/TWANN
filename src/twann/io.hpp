#pragma once
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace twann {

struct Vectors {
    int n = 0, dim = 0;
    std::vector<float> data;
    const float* row(int i) const { return data.data() + (size_t)i * dim; }
};

inline Vectors read_fvecs(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open " + path);
    const size_t bytes = (size_t)in.tellg();
    in.seekg(0);
    Vectors v;
    int32_t dim = 0;
    if (bytes == 0) return v;
    in.read(reinterpret_cast<char*>(&dim), sizeof dim);
    const size_t row = sizeof(int32_t) + (size_t)dim * sizeof(float);
    if (dim <= 0 || bytes % row != 0) throw std::runtime_error(path + " is not a valid .fvecs file");
    v.dim = dim;
    v.n = (int)(bytes / row);
    v.data.resize((size_t)v.n * dim);
    in.seekg(0);
    for (int i = 0; i < v.n; ++i) {
        int32_t d = 0;
        in.read(reinterpret_cast<char*>(&d), sizeof d);
        if (d != dim) throw std::runtime_error(path + " mixes dimensions");
        in.read(reinterpret_cast<char*>(v.data.data() + (size_t)i * dim), (std::streamsize)dim * sizeof(float));
    }
    if (!in) throw std::runtime_error(path + " is truncated");
    return v;
}

inline std::vector<float> read_times(const std::string& path, int expected) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<float> t;
    float x;
    while (in.read(reinterpret_cast<char*>(&x), sizeof x)) t.push_back(x);
    if ((int)t.size() != expected)
        throw std::runtime_error(path + " has " + std::to_string(t.size()) + " timestamps, expected " +
                                 std::to_string(expected));
    return t;
}

}
