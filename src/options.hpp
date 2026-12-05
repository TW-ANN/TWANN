#pragma once
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

class Options {
public:
    Options(int argc, char** argv, std::map<std::string, std::string> defaults, const std::string& required)
        : values(std::move(defaults)) {
        std::stringstream names(required);
        for (std::string name; names >> name;) values.emplace(name, "");
        for (int i = 1; i < argc; i += 2) {
            const std::string key = std::string(argv[i]).substr(0, 2) == "--" ? std::string(argv[i]).substr(2) : "";
            if (!values.count(key) || i + 1 >= argc) usage(argv[0], argv[i], required);
            values[key] = argv[i + 1];
        }
        std::stringstream again(required);
        for (std::string name; again >> name;)
            if (values[name].empty()) usage(argv[0], "missing --" + name, required);
    }

    const std::string& text(const std::string& key) const { return values.at(key); }
    double number(const std::string& key) const { return std::atof(text(key).c_str()); }
    int integer(const std::string& key) const { return std::atoi(text(key).c_str()); }

    std::vector<std::string> list(const std::string& key) const {
        std::vector<std::string> out;
        std::stringstream in(text(key));
        for (std::string x; std::getline(in, x, ',');)
            if (!x.empty()) out.push_back(x);
        return out;
    }
    std::vector<double> numbers(const std::string& key) const {
        std::vector<double> out;
        for (const std::string& x : list(key)) out.push_back(std::atof(x.c_str()));
        return out;
    }

private:
    std::map<std::string, std::string> values;

    [[noreturn]] void usage(const char* program, const std::string& problem, const std::string& required) const {
        std::fprintf(stderr, "%s: %s\nrequired: %s\noptions:\n", program, problem.c_str(), required.c_str());
        for (const auto& [key, value] : values) std::fprintf(stderr, "  --%s %s\n", key.c_str(), value.c_str());
        std::exit(2);
    }
};
