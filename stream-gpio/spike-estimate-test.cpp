#include "spike-estimate.hpp"
#include <cassert>

int main() {
    SpikeEstimate filter;
    auto check = [&](double raw, unsigned disposition, double validated) {
        assert(filter.observe(raw) == disposition);
        assert(filter.validated == validated);
    };
    for (int i = 0; i < 5; ++i) check(.5, 0, .5);
    check(2, 1, .5); // Exact boundary
    check(.5, 0, .5);
    check(-3, 1, .5);
    check(.5, 0, .5);
    check(1.99, 0, 1.99);
    filter = {};
    for (int i = 0; i < 5; ++i) check(-.025, 0, -.025);
    check(20.93125, 1, -.025);
    check(-.024, 0, -.024);
    check(20, 1, -.024);
    check(21, 2, 21);
    check(22, 0, 22); // Median has followed the step
    filter = {};
    check(20, 0, 20); // No suppression during warmup
}
