#include "hx711.hpp"

#include <algorithm>
#include <boost/property_tree/json_parser.hpp>
#include <filesystem>
#include <fstream>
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

namespace {
constexpr int conversions_per_average = 5;
} // namespace

std::filesystem::path Hx711::default_config([[maybe_unused]] const char* executable) {
#ifdef __linux__
    const auto binary = std::filesystem::canonical("/proc/self/exe");
#else
    const auto binary = std::filesystem::canonical(executable);
#endif
    return binary.parent_path().parent_path() / "pins.json";
}

Hx711::Config Hx711::load_config(const std::filesystem::path& path) {
    try {
        boost::property_tree::ptree root;
        boost::property_tree::read_json(path.string(), root);
        Config config{};
        SensorMask seen;
        std::bitset<28> pins;
        for (const auto& entry : root.get_child("motors")) {
            const auto& motor = entry.second;
            const auto id = motor.get<unsigned>("motor");
            if (!entry.first.empty() || id >= motor_count || seen.test(id))
                throw std::runtime_error("invalid or duplicate motor ID");
            seen.set(id);
            auto& sensor = config[id];
            sensor = {motor.get<unsigned>("dout"), motor.get<unsigned>("sck"),
                      motor.get<double>("hx711.offset_counts"), motor.get<double>("hx711.counts_per_kg")};
            for (auto pin : {sensor.dout, sensor.sck}) {
                if (pin >= pins.size() || pins.test(pin))
                    throw std::runtime_error("invalid or duplicate HX711 pin for motor " + std::to_string(id));
                pins.set(pin);
            }
            if (!std::isfinite(sensor.offset_counts) || !std::isfinite(sensor.counts_per_kg) ||
                sensor.counts_per_kg == 0)
                throw std::runtime_error("invalid calibration for motor " + std::to_string(id));
        }
        if (!seen.all()) throw std::runtime_error("missing motor entries");
        return config;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

Hx711::Hx711(GpioRegisters& gpio, asio::io_context& io, std::optional<udp::endpoint> endpoint, bool track_failures, const Config& config, SensorMask excluded)
    : control_(io), config_(config), excluded_(excluded), track_failures_(track_failures), gpio_(gpio), timer_(io) {
    if (endpoint) {
#ifdef __linux__
        // Abstract Unix sockets disappear when the service exits.
        const auto name = std::string(1, '\0') + "spirob-hx711-" +
                          std::to_string(geteuid()) + "-" + std::to_string(endpoint->port());
        control_listener_.emplace(io, asio::local::stream_protocol::endpoint(name));
#endif
    }
    // When the overlay is present the kernel owns these GPIOs, even if probe failed.
    kernel_clock_ = std::filesystem::exists("/proc/device-tree/spirob-hx711-0");
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        if (excluded_[motor]) continue;
        auto& state = motors_[motor];
        if (kernel_clock_) {
            const auto node = std::filesystem::path("/sys/bus/platform/devices") /
                              ("spirob-hx711-" + std::to_string(motor));
            for (const auto& entry : std::filesystem::directory_iterator(node)) {
                if (entry.path().filename().string().rfind("iio:device", 0) != 0) continue;
                std::ifstream scales(entry.path() / "in_voltage0_scale_available");
                state.scale_path = (entry.path() / "in_voltage_scale").string();
                std::ifstream selected(state.scale_path);
                std::string gain128, current;
                if (!(scales >> gain128 >> state.gain64_scale) || !(selected >> current))
                    throw std::runtime_error("Cannot read HX711 gain for motor " + std::to_string(motor));
                if (current != state.gain64_scale && access(state.scale_path.c_str(), W_OK) != 0)
                    throw std::runtime_error("Install the HX711 udev rule to select gain 64 for motor " +
                                             std::to_string(motor));
                state.kernel_raw.open(entry.path() / "in_voltage0_raw");
                break;
            }
            if (!state.kernel_raw.is_open())
                throw std::runtime_error("Missing kernel HX711 device for motor " + std::to_string(motor));
            continue;
        }
        const auto data = config_[motor].dout;
        const auto clock = config_[motor].sck;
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
    if (kernel_clock_) return;
    for (std::size_t motor = 0; motor < motor_count; ++motor) {
        if (excluded_[motor]) continue;
        gpio_.write(config_[motor].sck, false);
        gpio_.set_mode(config_[motor].sck, motors_[motor].old_clock_mode);
        gpio_.set_mode(config_[motor].dout, motors_[motor].old_data_mode);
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
    return (gpio_.levels() & (1u << config_[motor].dout)) != 0;
}

bool Hx711::conversion(std::size_t motor, int32_t& raw) {
    if (kernel_clock_) {
        auto& state = motors_[motor];
        if (!state.gain_selected) {
            std::string current;
            if (!(std::ifstream(state.scale_path) >> current)) return false;
            if (current != state.gain64_scale) {
                // Writing the scale clocks the pending word and selects gain 64.
                // poll() discards this conversion before publishing readings.
                std::ofstream scale(state.scale_path);
                scale << state.gain64_scale << '\n';
                scale.close();
                return scale && data_is_high(motor);
            }
        }
        auto& file = state.kernel_raw;
        file.clear();
        file.seekg(0);
        int32_t offset_binary;
        if (!(file >> offset_binary) || offset_binary < 0 || offset_binary > 0xffffff)
            return false;
        raw = offset_binary - 0x800000;
        return data_is_high(motor);
    }
    uint32_t bits = 0;
    for (int pulse = 0; pulse < 27; ++pulse) {
        const auto high = std::chrono::steady_clock::now();
        gpio_.write(config_[motor].sck, true);
        const auto raised = std::chrono::steady_clock::now();
        while (std::chrono::steady_clock::now() - raised < 1us) {
        }
        gpio_.write(config_[motor].sck, false);
        const auto low = std::chrono::steady_clock::now();
        if (low - high >= 50us) {
            // A stretched high may have powered down the ADC mid-word. Restart
            // from a known frame boundary before selecting gain 64 again.
            gpio_.write(config_[motor].sck, true);
            std::this_thread::sleep_for(80us);
            gpio_.write(config_[motor].sck, false);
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
        latest_conversions_[motor] = {double(raw), (raw - config_[motor].offset_counts) / config_[motor].counts_per_kg,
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
            averaged_readings_[motor] = {mean, (mean - config_[motor].offset_counts) / config_[motor].counts_per_kg,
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
