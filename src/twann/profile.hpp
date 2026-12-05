#pragma once
#include <cmath>
#include <functional>
#include <limits>

namespace twann {

struct Profile {
    std::function<double(double)> log_past, log_future;
    bool exponential_decay = false;
    bool past_only = false;
    double slope = 0.0;

    double log_weight(double t_q, double t) const {
        if (exponential_decay) {
            if (t <= t_q) return slope * (t_q - t);
            return past_only ? -std::numeric_limits<double>::infinity() : slope * (t - t_q);
        }
        return t <= t_q ? log_past(t_q - t) : log_future(t - t_q);
    }

    static Profile symmetric(std::function<double(double)> f) {
        Profile p;
        p.log_past = f;
        p.log_future = f;
        return p;
    }

    static Profile exponential(double half_life) {
        const double slope = -std::log(2.0) / half_life;
        Profile p = symmetric([slope](double x) { return slope * x; });
        p.exponential_decay = true;
        p.slope = slope;
        return p;
    }

    static Profile power_law(double scale, double beta = 1.0) {
        return symmetric([scale, beta](double x) { return -beta * std::log1p(x / scale); });
    }

    static Profile gaussian(double tau) {
        return symmetric([tau](double x) { return -x * x / (2.0 * tau * tau); });
    }

    static Profile box(double width) {
        return symmetric([width](double x) { return x <= width ? 0.0 : -std::numeric_limits<double>::infinity(); });
    }

    Profile as_of() const {
        Profile p = *this;
        p.past_only = true;
        p.log_future = [](double x) { return x <= 0.0 ? 0.0 : -std::numeric_limits<double>::infinity(); };
        return p;
    }
};

}
