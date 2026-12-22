#include "spike-estimate.hpp"
#include <cassert>

int main() {
    SpikeEstimate filter;
    SpikeEstimate::Clock::time_point now{};
    auto check = [&](double raw, unsigned disposition, double validated, int elapsed_ms = 12) {
        now += std::chrono::milliseconds(elapsed_ms);
        assert(filter.observe(raw, now) == disposition);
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
    filter = {};
    for (int i = 0; i < 5; ++i) check(.003, 0, .003);
    check(-.0457, 1, .003);
    check(7.033, 1, .003, 64); // Opposite direction and late
    check(7.1, 1, .003, 64);   // Same direction but late
    filter = {};
    for (int i = 0; i < 5; ++i) check(.003, 0, .003);
    check(7.1, 1, .003);
    check(-7.1, 1, .003);      // Timely but opposite direction
    check(-7.2, 2, -7.2);      // Timely and same direction
}
