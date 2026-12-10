#include "hx711.hpp"

#include <algorithm>
#include <limits>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstring>
#include <unistd.h>
#include <sstream>
#include <string_view>
#include <thread>

namespace asio = boost::asio;
using asio::ip::udp;
using namespace std::chrono_literals;

// Configuration for sensor calibration and pins
// TODO: move to configuration file at root
namespace {
constexpr std::array<unsigned, Hx711::motor_count> data_pins{2, 5, 7, 21, 17, 12};
constexpr std::array<unsigned, Hx711::motor_count> clock_pins{3, 6, 11, 13, 20, 19};
constexpr std::array<double, Hx711::motor_count> offsets{170539, -285116.4, 276320,
                                                         10569,  236592,    -170491};
constexpr std::array<double, Hx711::motor_count> counts_per_kg{34170, 34170, 39293.8,
                                                               34824, 33760, 31950};
constexpr int conversions_per_average = 5;
} // namespace

Hx711::Hx711(GpioRegisters& gpio, asio::io_context& io, std::optional<udp::endpoint> endpoint, bool track_failures, SensorMask excluded)
    : control_(io), excluded_(excluded), track_failures_(track_failures), gpio_(gpio), timer_(io) {
    if (endpoint) {
#ifdef __linux__
        // Abstract Unix sockets disappear when the service exits.
        const auto name = std::string(1, '\0') + "spirob-hx711-" +
                          std::to_string(geteuid()) + "-" + std::to_string(endpoint->port());
        control_listener_.emplace(io, asio::local::stream_protocol::endpoint(name));
#endif
    }
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        if (excluded_[motor]) continue;
        auto& state = motors_[motor];
        const auto data = data_pins[motor];
        const auto clock = clock_pins[motor];
        state.old_data_mode = gpio_.mode(data);
        state.old_clock_mode = gpio_.mode(clock);
        gpio_.set_mode(data, 0);
        gpio_.write(clock, false);
        gpio_.set_mode(clock, 1);
        // Hold PD_SCK high long enough to power down the HX711, then reset it by lowering the pin.
        gpio_.write(clock, true);
        std::this_thread::sleep_for(80us);
        gpio_.write(clock, false);
    }
}

Hx711::~Hx711() {
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        if (excluded_[motor]) continue;
        gpio_.write(clock_pins[motor], false);
        gpio_.set_mode(clock_pins[motor], motors_[motor].old_clock_mode);
        gpio_.set_mode(data_pins[motor], motors_[motor].old_data_mode);
    }
}

void Hx711::start() {
    if (control_listener_) accept_controller();
    poll();
}

void Hx711::accept_controller() {
    control_listener_->async_accept([this](boost::system::error_code error,
                                            [[maybe_unused]] asio::local::stream_protocol::socket connection) {
        if (!error) {
#ifdef __linux__
            struct ucred peer{};
            socklen_t size = sizeof(peer);
            if (getsockopt(connection.native_handle(), SOL_SOCKET, SO_PEERCRED, &peer, &size) == 0 &&
                peer.uid == geteuid()) {
                connection.non_blocking(true);
                control_ = std::move(connection);
            }
#endif
            accept_controller();
        }
    });
}

void Hx711::push(std::size_t motor, const Reading& reading) {
    if (!control_.is_open()) return;
    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        reading.received.time_since_epoch()).count();
    // Local fixed-width frame: motor index, monotonic timestamp, calibrated force.
    const uint64_t index = motor;
    std::array<unsigned char, 24> frame;
    static_assert(sizeof(double) == 8);
    std::memcpy(frame.data(), &index, 8);
    std::memcpy(frame.data() + 8, &ns, 8);
    std::memcpy(frame.data() + 16, &reading.kg, 8);
    boost::system::error_code error;
    if (control_.write_some(asio::buffer(frame), error) != frame.size() || error)
        control_.close(error); // Slow receiver faults rather than silently skipping conversions.
}

bool Hx711::data_is_high(std::size_t motor) const {
    return (gpio_.levels() & (1u << data_pins[motor])) != 0;
}

bool Hx711::conversion(std::size_t motor, int32_t& raw) {
    uint32_t bits = 0;
    for (int pulse = 0; pulse < 27; ++pulse) {
        const auto high = std::chrono::steady_clock::now();
        gpio_.write(clock_pins[motor], true);
        const auto raised = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - raised < 1us) {
        }
        gpio_.write(clock_pins[motor], false);
        const auto low = std::chrono::steady_clock::now();
        if (low - high >= 50us) {
            // A stretched high may have powered down the ADC mid-word. Restart
            // from a known frame boundary before selecting gain 64 again.
            gpio_.write(clock_pins[motor], true);
            std::this_thread::sleep_for(80us);
            gpio_.write(clock_pins[motor], false);
            return false;
        }
        // DOUT advances on the rising edge. Sample while SCK is safely low.
        if (pulse < 24)
            bits = (bits << 1) | data_is_high(motor);
        while (std::chrono::steady_clock::now() - low < 1us) {
        }
    }
    // 27 pulses select channel A at gain 64 for the next conversion.
    raw = static_cast<int32_t>(bits) - ((bits & 0x800000) ? 0x1000000 : 0);
    return data_is_high(motor);
}

void Hx711::poll() {
    unsigned failed_mask = 0;
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        if (excluded_[motor]) continue;
        if (data_is_high(motor))
            continue;
        auto& state = motors_[motor];
        int32_t raw;
        if (!conversion(motor, raw)) {
            ++failed_readouts_[motor];
            if (track_failures_) {
                failed_mask |= 1u << motor;
                ++state.recent_failures;
            }
            state.previous_force.reset();
            state.previous_delta.reset();
            state.sum = 0;
            state.count = 0;
            state.gain_selected = false;
            averaged_readings_[motor] = {};
            latest_conversions_[motor] = {};
            push(motor, latest_conversions_[motor]);
            continue;
        }
        // The gain selected by the clock pulses applies to the next conversion.
        if (!state.gain_selected) {
            state.gain_selected = true;
            continue;
        }
        latest_conversions_[motor] = {double(raw), (raw - offsets[motor]) / counts_per_kg[motor],
                                      std::chrono::steady_clock::now()};
        const auto& reading = latest_conversions_[motor];
        if (state.previous_time != std::chrono::steady_clock::time_point{}) {
            const double dt = std::chrono::duration<double, std::milli>(
                reading.received - state.previous_time).count();
            if (state.min_ms == 0 || dt < state.min_ms) state.min_ms = dt;
            state.max_ms = std::max(state.max_ms, dt);
        }
        state.previous_time = reading.received;
        if (state.previous_force) {
            const double delta = reading.kg - *state.previous_force;
            state.largest_jump = std::max(state.largest_jump, std::abs(delta));
            // A one-sample peak/dip needs a large edge on both sides.
            constexpr double spike_kgf = 0.1;
            if (state.previous_delta && delta * *state.previous_delta < 0 &&
                std::min(std::abs(delta), std::abs(*state.previous_delta)) >= spike_kgf)
                ++state.spikes;
            state.previous_delta = delta;
        }
        state.previous_force = reading.kg;
        ++state.accepted;
        push(motor, latest_conversions_[motor]);
        state.sum += raw;
        if (++state.count == conversions_per_average) {
            const double mean = static_cast<double>(state.sum) / conversions_per_average;
            averaged_readings_[motor] = {mean, (mean - offsets[motor]) / counts_per_kg[motor],
                                         std::chrono::steady_clock::now()};
            state.sum = 0;
            state.count = 0;
        }
    }
    if (failed_mask) {
        ++failed_poll_count_;
        failed_polls_.push_back({std::chrono::steady_clock::now(), failed_mask});
    }
    timer_.expires_after(1ms);
    timer_.async_wait([this](boost::system::error_code error) {
        if (!error)
            poll();
    });
}

void Hx711::update_sensor_rates(double elapsed_seconds, std::chrono::steady_clock::time_point now) {
    constexpr auto window = 1000s;
    reported_seconds_ = std::min(reported_seconds_ + elapsed_seconds, std::chrono::duration<double>(window).count());
    while (!failed_polls_.empty() && failed_polls_.front().time <= now - window) {
        for (std::size_t motor = 0; motor < motor_count; ++motor) {
            if (failed_polls_.front().motor_mask & (1u << motor))
                --motors_[motor].recent_failures;
        }
        failed_polls_.pop_front();
    }
    failure_rates_.emplace();
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        readout_hz_[motor] = motors_[motor].accepted / elapsed_seconds;
        motors_[motor].accepted = 0;
        failure_rates_->motor[motor] = motors_[motor].recent_failures / reported_seconds_;
    }
    failure_rates_->global = failed_polls_.size() / reported_seconds_;
}

void Hx711::print_sensor_stats(double elapsed_seconds) {
    std::ostringstream line;
    line << "\nHX711  |  " << std::fixed << std::setprecision(2) << elapsed_seconds
         << " s window\n"
         << "motor      Hz    min dt ms    max dt ms    fail Hz    spikes    max |jump| kgf\n";
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        auto& state = motors_[motor];
        line << std::setw(5) << motor << std::setw(8) << std::setprecision(1)
             << readout_hz_[motor];
        if (state.max_ms > 0)
            line << std::setprecision(2) << std::setw(13) << state.min_ms << std::setw(13) << state.max_ms;
        else
            line << std::setw(13) << "-" << std::setw(13) << "-";
        line << std::setw(11) << std::setprecision(3) << failure_rates_->motor[motor];
        line << std::setw(10) << state.spikes << std::setw(18) << std::setprecision(3)
             << state.largest_jump << '\n';
        state.spikes = 0;
        state.min_ms = state.max_ms = state.largest_jump = 0;
    }
    line << "global fail Hz: " << std::setprecision(3) << failure_rates_->global << '\n';
    std::cout << line.str() << std::flush;
}
