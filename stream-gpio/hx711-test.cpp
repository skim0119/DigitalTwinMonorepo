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
// Each frequency bin includes its lower edge.
constexpr std::array<int, 14> edges{8, 10, 12, 20, 40, 50, 60, 65, 70, 75, 80, 85, 100, 125};
using Histogram = std::array<uint64_t, edges.size() + 1>;

void draw(const std::array<Histogram, Hx711::motor_count>& counts,
          Hx711::SensorMask excluded, double elapsed) {
    std::ostringstream out;
    out << "HX711 conversion frequency   " << std::fixed << std::setprecision(1)
        << elapsed << " s\n";
    uint64_t peak = 0;
    for (const auto& sensor : counts)
        peak = std::max(peak, *std::max_element(sensor.begin(), sensor.end()));

    out << "Hz from " << std::setw(4) << 0;
    for (int edge : edges) out << std::setw(4) << edge;
    out << "   total\n";
    constexpr std::array<const char*, 9> bars{" ", "▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"};
    for (size_t m = 0; m < counts.size(); ++m) {
        if (excluded[m]) continue;
        out << "sensor " << m;
        uint64_t total = 0;
        for (auto n : counts[m]) {
            total += n;
            const auto height = n ? (8 * n + peak - 1) / peak : 0;
            out << "   " << bars[height];
        }
        out << std::setw(8) << total << '\n';
    }
    out << "Bar height shows interval count (peak " << peak << ").\n";
    std::cout << out.str() << std::flush;
}
}

int main(int argc, char** argv) {
    int seconds = 0;
    Hx711::SensorMask excluded;
    auto parse_int = [](std::string_view arg, int& value) {
        const auto result = std::from_chars(arg.data(), arg.data() + arg.size(), value);
        return result.ec == std::errc{} && result.ptr == arg.data() + arg.size();
    };
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--exclude") {
            int sensor;
            if (++i == argc || !parse_int(argv[i], sensor) ||
                sensor < 0 || sensor >= static_cast<int>(Hx711::motor_count)) {
                std::cerr << "--exclude requires a sensor ID from 0 to 5\n";
                return 2;
            }
            excluded.set(sensor);
        } else if (seconds || !parse_int(argv[i], seconds) || seconds <= 0) {
            std::cerr << "Usage: hx711-test SECONDS [--exclude SENSOR]...\n";
            return 2;
        }
    }
    if (!seconds || excluded.all()) {
        std::cerr << "Specify a positive duration and leave at least one sensor enabled\n";
        return 2;
    }
    try {
        boost::asio::io_context io;
        auto config = Hx711::load_config(Hx711::default_config(argv[0]));
        GpioRegisters gpio(false);
        Hx711 adc(gpio, io, std::nullopt, false, config, excluded);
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
                if (excluded[m]) continue;
                const auto t = adc.latest_conversions()[m].received;
                if (t <= previous[m] || t > end) continue;
                if (previous[m] != Clock::time_point{}) {
                    const double hz = 1.0 / std::chrono::duration<double>(t - previous[m]).count();
                    const auto bin = std::upper_bound(edges.begin(), edges.end(), hz) - edges.begin();
                    ++counts[m][bin];
                }
                previous[m] = t;
            }
            const auto now = Clock::now();
            if (interactive && now >= redraw && now < end) {
                std::cout << "\033[H\033[2J";
                draw(counts, excluded, std::chrono::duration<double>(now - start).count());
                redraw = now + 250ms;
            }
        }
        if (interactive) std::cout << "\033[H\033[2J";
        draw(counts, excluded, std::chrono::duration<double>(std::min(end, Clock::now()) - start).count());
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
