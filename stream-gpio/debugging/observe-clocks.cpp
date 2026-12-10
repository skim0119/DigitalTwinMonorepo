// Passive Pi 4 probe. Build in this directory with c++ -O2 -std=c++17 observe-clocks.cpp -o /tmp/observe-clocks.
#include "../gpio.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::array<unsigned, 6> pins{3, 6, 11, 13, 20, 19};

struct Burst {
    int motor;
    long long start, last, high_start, longest_high = 0, max_sample_gap = 0;
    unsigned rises = 0;
};

int main(int argc, char** argv) {
    const int seconds = argc == 2 ? std::atoi(argv[1]) : 0;
    if (seconds <= 0 || seconds > 300) return 2;
    GpioRegisters gpio(false);
    std::vector<Burst> bursts;
    bursts.reserve(seconds * 600);
    std::array<int, 6> active;
    active.fill(-1);
    const auto start = Clock::now();
    long long previous = 0;
    unsigned old = gpio.levels();
    for (;;) {
        const auto levels = gpio.levels();
        const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        if (now >= seconds * 1000000000LL) break;
        for (int m = 0; m < 6; ++m) {
            unsigned mask = 1u << pins[m];
            if (active[m] >= 0) {
                auto& b = bursts[active[m]];
                if (now - b.last > 2000000 && !(old & mask)) active[m] = -1;
                else b.max_sample_gap = std::max<long long>(b.max_sample_gap, now - previous);
            }
            if (!((levels ^ old) & mask)) continue;
            if (active[m] < 0) {
                if (!(levels & mask)) continue;
                active[m] = bursts.size();
                bursts.push_back({m, now, now, now});
            }
            auto& b = bursts[active[m]];
            b.last = now;
            if (levels & mask) {
                ++b.rises;
                b.high_start = now;
            } else {
                b.longest_high = std::max<long long>(b.longest_high, now - b.high_start);
            }
        }
        previous = now;
        old = levels;
    }
    std::puts("motor,start_ns,last_ns,rises,max_high_ns,max_sample_gap_ns");
    for (const auto& b : bursts)
        std::printf("%d,%lld,%lld,%u,%lld,%lld\n", b.motor, b.start, b.last, b.rises, b.longest_high, b.max_sample_gap);
}
