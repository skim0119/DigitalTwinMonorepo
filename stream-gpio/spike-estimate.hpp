#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

// Diagnostic estimate only. Never gate the raw controller stream.
struct SpikeEstimate {
    std::array<double, 5> history{};
    std::size_t filled = 0, cursor = 0;
    double retained_sum = 0;
    unsigned flagged = 0;

    void observe(double kg) {
        const double amplitude = std::abs(kg);
        bool outlier = false;
        if (filled == history.size()) {
            auto sorted = history;
            std::sort(sorted.begin(), sorted.end());
            outlier = amplitude > 0 && amplitude >= 4 * sorted[2];
        }
        if (outlier) ++flagged;
        else retained_sum += kg;
        history[cursor] = amplitude;
        cursor = (cursor + 1) % history.size();
        filled = std::min(filled + 1, history.size());
    }

    double finish(double original_mean) {
        const double result = flagged == 1 || flagged == 2
            ? retained_sum / (history.size() - flagged) : original_mean;
        retained_sum = 0;
        flagged = 0;
        return result;
    }
};
