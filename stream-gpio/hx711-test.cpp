#include "hx711.hpp"

#include <algorithm>
#include <charconv>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace {
// Upper bounds in milliseconds. The final bin includes all larger gaps.
constexpr std::array<int, 14> edges{8, 10, 11, 12, 13, 14, 15, 16, 20, 30, 80, 100, 110, 125};
using Histogram = std::array<uint64_t, edges.size() + 1>;

void draw(const std::array<Histogram, Hx711::motor_count>& counts, double elapsed) {
    std::ostringstream out;
    out << "HX711 conversion intervals   " << std::fixed << std::setprecision(1)
        << elapsed << " s\n"
        << "dt (ms)     ";
    for (size_t m = 0; m < counts.size(); ++m)
        out << " sensor " << m << "  ";
    out << '\n';
    uint64_t peak = 0;
    for (const auto& sensor : counts)
        peak = std::max(peak, *std::max_element(sensor.begin(), sensor.end()));
    for (size_t bin = 0; bin <= edges.size(); ++bin) {
        std::string label = std::to_string(bin ? edges[bin - 1] : 0);
        label += bin == edges.size() ? "+" : "-<" + std::to_string(edges[bin]);
        out << std::left << std::setw(12) << label;
        for (const auto& sensor : counts) {
            const auto n = sensor[bin];
            const auto width = n ? 1 + 7 * n / peak : 0;
            out << std::setw(11) << std::string(width, '#');
        }
        out << '\n';
    }
    out << "intervals   ";
    for (const auto& sensor : counts) {
        uint64_t total = 0;
        for (auto n : sensor) total += n;
        out << std::setw(11) << total;
    }
    out << "\nLongest bar = " << peak
        << " intervals\n";
    std::cout << out.str() << std::flush;
}
}

int main(int argc, char** argv) {
    int seconds = 0;
    const std::string_view arg = argc == 2 ? argv[1] : "";
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), seconds);
    if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || seconds <= 0) {
        std::cerr << "Usage: hx711-test SECONDS (positive whole number)\n";
        return 2;
    }
    try {
        boost::asio::io_context io;
        GpioRegisters gpio(true);
        Hx711 adc(gpio, io, std::nullopt, false);
        boost::asio::signal_set signals(io, SIGINT, SIGTERM);
        signals.async_wait([&](auto, int) { io.stop(); });
        std::array<Histogram, Hx711::motor_count> counts{};
        std::array<Clock::time_point, Hx711::motor_count> previous{};
        const auto start = Clock::now();
        const auto end = start + std::chrono::seconds(seconds);
        auto redraw = start;
        const bool interactive = isatty(STDOUT_FILENO);
        adc.start();
        while (Clock::now() < end && !io.stopped()) {
            io.run_one_until(end);
            for (size_t m = 0; m < counts.size(); ++m) {
                const auto t = adc.latest_conversions()[m].received;
                if (t <= previous[m] || t > end) continue;
                if (previous[m] != Clock::time_point{}) {
                    const double ms = std::chrono::duration<double, std::milli>(t - previous[m]).count();
                    const auto bin = std::upper_bound(edges.begin(), edges.end(), ms) - edges.begin();
                    ++counts[m][bin];
                }
                previous[m] = t;
            }
            const auto now = Clock::now();
            if (interactive && now >= redraw && now < end) {
                std::cout << "\033[H\033[2J";
                draw(counts, std::chrono::duration<double>(now - start).count());
                redraw = now + 250ms;
            }
        }
        if (interactive) std::cout << "\033[H\033[2J";
        draw(counts, std::chrono::duration<double>(std::min(end, Clock::now()) - start).count());
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
