#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>

struct SpikeEstimate {
    std::array<double, 5> history{};
    std::size_t filled = 0, cursor = 0;
    double validated = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous_time{};
    int previous_direction = 0;

    // Wire disposition: 0 normal, 1 provisional (hold), 2 sustained (accept).
    unsigned observe(double kg, Clock::time_point now) {
        const double amplitude = std::abs(kg);
        bool high = false;
        if (filled == history.size()) {
            auto sorted = history;
            std::sort(sorted.begin(), sorted.end());
            high = amplitude > 0 && amplitude >= 4 * sorted[2];
        }
        const int direction = high ? (kg > 0 ? 1 : -1) : 0;
        const bool sustained = direction != 0 && direction == previous_direction &&
                               now > previous_time &&
                               now - previous_time <= std::chrono::milliseconds(30);
        const unsigned disposition = high ? (sustained ? 2 : 1) : 0;
        if (disposition != 1) validated = kg;
        previous_direction = direction;
        previous_time = now;
        history[cursor] = amplitude;
        cursor = (cursor + 1) % history.size();
        filled = std::min(filled + 1, history.size());
        return disposition;
    }
};
