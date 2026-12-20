#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

struct SpikeEstimate {
    std::array<double, 5> history{};
    std::size_t filled = 0, cursor = 0;
    double validated = 0;
    bool previous_high = false;

    // Wire disposition: 0 normal, 1 provisional (hold), 2 sustained (accept).
    unsigned observe(double kg) {
        const double amplitude = std::abs(kg);
        bool high = false;
        if (filled == history.size()) {
            auto sorted = history;
            std::sort(sorted.begin(), sorted.end());
            high = amplitude > 0 && amplitude >= 4 * sorted[2];
        }
        const unsigned disposition = high ? (previous_high ? 2 : 1) : 0;
        if (disposition != 1) validated = kg;
        previous_high = high;
        history[cursor] = amplitude;
        cursor = (cursor + 1) % history.size();
        filled = std::min(filled + 1, history.size());
        return disposition;
    }
};
