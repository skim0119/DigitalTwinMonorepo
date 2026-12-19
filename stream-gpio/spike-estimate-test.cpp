#include "spike-estimate.hpp"
#include <cassert>
#include <numeric>

int main() {
    SpikeEstimate filter;
    auto batch = [&](std::array<double,5> values, unsigned flags, double expected) {
        for (double x : values) filter.observe(x);
        assert(filter.flagged == flags);
        double mean = std::accumulate(values.begin(), values.end(), 0.) / values.size();
        double result = filter.finish(mean);
        assert(std::abs(result - expected) < 1e-9);
    };
    batch({.5,.5,.5,.5,.5},0,.5);
    batch({.5,.5,.5,.5,1.99},0,.798);
    batch({2,.5,.5,.5,.5},1,.5);
    batch({6.041,123.238,.5,.5,.5},2,.5);
    batch({.5,.5,.5,.5,-3},1,.5);
    batch({3,.5,.5,.5,.5},1,.5);
    // A real two-conversion overload disappears from the estimate too.
    batch({.5,3,3,.5,.5},2,.5);
    batch({.5,.5,.5,.5,.5},0,.5);
    batch({3,3,3,.5,.5},3,2.);
    batch({3,3,3,3,3},0,3.);
}
