#pragma once

#include "gpio.hpp"

#include <array>
#include <chrono>
#include <deque>
#include <optional>

#include <boost/asio.hpp>

class Hx711 {
public:
    struct Reading {
        double raw;
        double kg;
        std::chrono::steady_clock::time_point received;
    };
    static constexpr std::size_t motor_count = 6;

    Hx711(GpioRegisters& gpio, boost::asio::io_context& io,
          std::optional<boost::asio::ip::udp::endpoint> endpoint, bool debug_sensor);
    ~Hx711();

    void start();
    void print_sensor_stats(double elapsed_seconds, std::chrono::steady_clock::time_point now);
    const auto& latest_conversions() const { return latest_conversions_; }
    const auto& averaged_readings() const { return averaged_readings_; }

private:
    struct MotorState {
        uint32_t old_data_mode = 0;
        uint32_t old_clock_mode = 0;
        int32_t sum = 0;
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
    std::deque<FailedPoll> failed_polls_;
    bool debug_sensor_;
    double reported_seconds_ = 0;
    GpioRegisters& gpio_;
    boost::asio::steady_timer timer_;

    std::array<MotorState, motor_count> motors_{};
    std::array<Reading, motor_count> averaged_readings_{}, latest_conversions_{};
};
