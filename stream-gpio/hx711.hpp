#pragma once

#include "gpio.hpp"
#include "spike-estimate.hpp"

#include <array>
#include <bitset>
#include <chrono>
#include <deque>
#include <fstream>
#include <filesystem>
#include <string>
#include <optional>

#include <boost/asio.hpp>

class Hx711 {
public:
    struct Reading {
        double raw;
        double kg;
        std::chrono::steady_clock::time_point received;
        double estimated_kg = 0;
        unsigned flagged = 0;
    };
    static constexpr std::size_t motor_count = 6;
    static constexpr std::size_t aux = motor_count;
    static constexpr std::size_t sensor_count = motor_count + 1;

    struct SensorConfig {
        unsigned dout, sck;
        double offset_counts, counts_per_kg;
    };
    using Config = std::array<SensorConfig, sensor_count>;
    static Config load_config(const std::filesystem::path& path);
    static std::filesystem::path default_config(const char* executable);

    using SensorMask = std::bitset<sensor_count>;

    Hx711(GpioRegisters& gpio, boost::asio::io_context& io,
          std::optional<boost::asio::ip::udp::endpoint> endpoint, bool track_failures,
          const Config& config, SensorMask excluded = {});

    void start();
    void update_sensor_rates(double elapsed_seconds, std::chrono::steady_clock::time_point now);
    void print_sensor_stats(double elapsed_seconds);
    struct FailureRates {
        std::array<double, motor_count> motor{};
        double aux_readout_hz = 0, aux_fail_hz = 0;
        double global = 0;
    };
    bool aux_enabled() const { return !excluded_[aux]; }
    uint64_t failed_poll_count() const { return failed_poll_count_; }
    const auto& failed_readouts() const { return failed_readouts_; }
    const auto& readout_hz() const { return readout_hz_; }
    const auto& failure_rates() const { return failure_rates_; }
    const auto& latest_conversions() const { return latest_conversions_; }
    const auto& averaged_readings() const { return averaged_readings_; }

private:
    struct MotorState {
        std::ifstream kernel_raw;
        std::string scale_path, gain64_scale;
        SpikeEstimate estimate;
        int32_t sum = 0;
        double validated_sum = 0;
        unsigned flagged = 0;
        int count = 0;
        unsigned accepted = 0, spikes = 0;
        uint64_t recent_failures = 0;
        std::chrono::steady_clock::time_point previous_time{};
        double min_ms = 0, max_ms = 0, largest_jump = 0;
        std::optional<double> previous_force, previous_delta;
        bool gain_selected = false;
    };

    bool data_is_high(std::size_t motor) const;
    bool conversion(std::size_t motor, int32_t& raw);
    void poll();

    void accept_controller();
    void push(std::size_t motor, const Reading& reading);
    std::optional<boost::asio::local::stream_protocol::acceptor> control_listener_;
    boost::asio::local::stream_protocol::socket control_;


    struct FailedPoll {
        std::chrono::steady_clock::time_point time;
        unsigned motor_mask;
    };
    std::deque<std::chrono::steady_clock::time_point> aux_failures_;
    std::deque<FailedPoll> failed_polls_;
    std::array<uint64_t, motor_count> failed_readouts_{};
    uint64_t failed_poll_count_ = 0;
    Config config_;
    SensorMask excluded_;
    bool track_failures_;
    std::optional<FailureRates> failure_rates_;
    std::array<double, motor_count> readout_hz_{};
    double reported_seconds_ = 0;
    GpioRegisters& gpio_;
    boost::asio::steady_timer timer_;

    std::array<MotorState, sensor_count> motors_{};
    std::array<Reading, sensor_count> averaged_readings_{}, latest_conversions_{};
};
