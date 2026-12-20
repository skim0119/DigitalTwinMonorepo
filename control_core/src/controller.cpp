#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/un.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include <netinet/in.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
namespace py = pybind11;

using Motor = std::tuple<int, int, double, double, double, long, long>;
using Status = std::tuple<double, long, double>;

class Gpio {
    int fd = -1;
    volatile uint32_t* registers = nullptr;
    std::vector<std::pair<int, uint32_t>> modes;

    void mode(int pin, uint32_t value) {
        auto& select = registers[pin / 10];
        const unsigned shift = (pin % 10) * 3;
        select = (select & ~(7u << shift)) | (value << shift);
    }

public:
    Gpio(const std::vector<Motor>& motors, bool simulate, unsigned enabled_mask) {
        if (simulate) return;
        std::string board;
        std::ifstream model("/proc/device-tree/model");
        if (!std::getline(model, board) || board.find("Raspberry Pi 4 Model B") != 0)
            throw std::runtime_error("Live GPIO requires a Raspberry Pi 4 Model B");
        modes.reserve(motors.size() * 2);
        fd = open("/dev/gpiomem", O_RDWR | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Cannot open /dev/gpiomem");
        if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
            close(fd);
            throw std::runtime_error("Another native controller owns the motor GPIO");
        }
        void* mapping = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (mapping == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("Cannot map /dev/gpiomem");
        }
        registers = static_cast<volatile uint32_t*>(mapping);
        for (size_t i = 0; i < motors.size(); ++i) {
            if (!(enabled_mask & (1u << i))) continue;
            const auto& motor = motors[i];
            for (int pin : {std::get<0>(motor), std::get<1>(motor)}) {
                modes.emplace_back(pin, (registers[pin / 10] >> ((pin % 10) * 3)) & 7u);
                write(pin, false);
                mode(pin, 1);
            }
        }
    }

    ~Gpio() {
        if (!registers) return;
        for (auto [pin, previous] : modes) {
            write(pin, false);
            mode(pin, previous);
        }
        munmap(const_cast<uint32_t*>(registers), 4096);
        close(fd);
    }

    void write(int pin, bool high) {
        if (registers) registers[(high ? 0x1c : 0x28) / 4] = 1u << pin;
    }
};

struct Reading {
    Clock::time_point stamp{};
    double force = 0;
};

struct Channel {
    std::mutex mutex;
    std::condition_variable wake;
    std::thread thread;
    Reading reading;
    bool pending = false;
    Clock::time_point verify_by{};
    Clock::time_point last_usable{};
    int samples_to_recover = 0;
    double target = 0, force = 0, speed = 0;
    std::array<double, 6> terms{}; // P, I, D, feedforward, requested and filtered step rates.
    double target_rate = 0, kff = 0;
    std::array<double, 3> gains{};
    bool has_target = true;
    bool reset_pid = false;
    double manual_rate = 0;
    long steps = 0, tightening_steps = 0;
};

class Controller {
    static constexpr auto sample_age = 1s;
    static constexpr auto pause_age = 250ms;
    static constexpr auto edge_guard = 10us;
    const std::vector<Motor> motors;
    const double max_force, max_rate, deadband, alpha, max_acceleration, output_tau;
    const int selected;
    const int excluded;
    const bool manual, allow_missing_sensors;
    const long tightening_limit;
    std::array<Channel, 6> channels;
    std::unique_ptr<Gpio> gpio;
    std::thread acquisition, telemetry;
    int receiver = -1;
    std::atomic<unsigned> inhibited{0}; // One bit per unresolved overload.
    std::atomic<bool> stopping{false};
    std::atomic<const char*> fault{nullptr};
    char tension_fault[160]{};
    std::mutex lifecycle;
    // Protected by each channel's mutex. A snapshot/command locks all channels.
    Clock::time_point expires{};

    bool enabled(size_t i) const {
        return i != static_cast<size_t>(excluded) &&
               (selected < 0 || i == static_cast<size_t>(selected));
    }

    void fail(const char* message) {
        const char* expected = nullptr;
        fault.compare_exchange_strong(expected, message);
        stopping = true;
        for (auto& channel : channels) {
            channel.wake.notify_one();
        }
    }

    void publish_motor_rates(int port) {
        const int fd = socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) return;
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(port);
        while (!stopping) {
            // Same-host binary datagram: tag followed by six signed native doubles.
            std::array<char, 4 + 6 * sizeof(double)> packet{'R', 'A', 'T', '1'};
            for (size_t i = 0; i < channels.size(); ++i) {
                std::lock_guard lock(channels[i].mutex);
                std::memcpy(packet.data() + 4 + i * sizeof(double), &channels[i].speed, sizeof(double));
            }
            if (!stopping)
                sendto(fd, packet.data(), packet.size(), MSG_DONTWAIT,
                       reinterpret_cast<sockaddr*>(&address), sizeof(address));
            std::this_thread::sleep_for(50ms);
        }
        close(fd);
    }

    void receive() {
        while (!stopping) {
            struct Frame { uint64_t motor; int64_t ns; double raw, force; uint64_t disposition; } frame{};
            static_assert(sizeof(Frame) == 40);
            const auto n = recv(receiver, &frame, sizeof(frame), MSG_WAITALL);
            if (n < 0 && errno == EINTR) continue;
            if (n != sizeof(frame)) {
                if (!stopping) fail("HX711 feedback disconnected");
                return;
            }
            const size_t i = frame.motor;
            Reading reading{Clock::time_point(std::chrono::duration_cast<Clock::duration>(
                                std::chrono::nanoseconds(frame.ns))), frame.force};
            if (frame.motor >= channels.size() || frame.ns < 0 || reading.stamp > Clock::now() ||
                !std::isfinite(frame.force) || !std::isfinite(frame.raw) || frame.disposition > 2 ||
                (frame.disposition != 1 && frame.raw != frame.force)) {
                fail("Invalid HX711 feedback");
                return;
            }
            if (!enabled(i)) continue;
            auto& channel = channels[i];
            std::unique_lock lock(channel.mutex);
            if (reading.stamp == channel.reading.stamp) continue;
            const bool verifying = channel.verify_by != Clock::time_point{};
            if (verifying && (Clock::now() >= channel.verify_by || reading.stamp <= channel.reading.stamp)) {
                fail("HX711 overload could not be verified");
                return;
            }
            const bool suspect = frame.disposition == 1 && frame.raw >= max_force;
            if (reading.stamp != Clock::time_point{} &&
                (reading.force >= max_force || (verifying && frame.raw >= max_force))) {
                std::snprintf(tension_fault, sizeof(tension_fault),
                              "Measured tension reached the configured limit on motor %zu "
                              "(tendon_%zu): unfiltered %.9g kgf, limit %.9g kgf",
                              i, i + 1, frame.raw, max_force);
                fail(tension_fault);
                return;  // Keep the published fault message immutable.
            }
            if (channel.pending) {
                fail("HX711 feedback overrun");
                return;
            }
            if (suspect && reading.stamp != Clock::time_point{}) {
                inhibited.fetch_or(1u << i);
                channel.verify_by = reading.stamp + pause_age;
            } else if (verifying) {
                channel.verify_by = {};
                inhibited.fetch_and(~(1u << i));
            }
            if (reading.stamp == Clock::time_point{}) {
                channel.samples_to_recover = 2;
            } else if (channel.samples_to_recover == 0 || --channel.samples_to_recover == 0) {
                channel.last_usable = reading.stamp;
            }
            channel.reading = reading;
            channel.pending = true;
            channel.wake.notify_one();
        }
    }

    void run(size_t i) {
        const auto [step_pin, dir_pin, kp, ki, kd, low, high] = motors[i];
        auto& channel = channels[i];
        Clock::time_point last_sample_stamp{}, last_step{}, earliest_step_edge{}, rate_update = Clock::now();
        double integral = 0, filtered = 0, output = 0, force_rate = 0, applied_rate = 0;
        int active_direction = 0, dir_pin_direction = 0;
        bool sensor_paused = false;
        std::unique_lock lock(channel.mutex);
        while (!stopping) {
            const auto now = Clock::now();
            const double rate_interval_s = std::chrono::duration<double>(now - rate_update).count();
            rate_update = now;
            const auto reading = channel.reading;
            channel.pending = false;
            if (channel.verify_by != Clock::time_point{} && now >= channel.verify_by) {
                fail("HX711 overload could not be verified");
                break;
            }
            if (expires != Clock::time_point{} && now >= expires && (!manual || channel.manual_rate != 0)) {
                fail("Motion command expired");
                break;
            }
            if (channel.reset_pid) {
                output = 0;
                integral = 0;
                active_direction = 0;
                applied_rate = force_rate = 0;
                channel.terms = {};
                channel.reset_pid = false;
            }
            if (!manual && expires != Clock::time_point{}) {
                if (!allow_missing_sensors && now - channel.last_usable >= sample_age) {
                    fail("HX711 reading missing or stale");
                    break;
                }
                if (channel.samples_to_recover || now - channel.last_usable >= pause_age) {
                    sensor_paused = true;
                    channel.speed = 0;
                    applied_rate = force_rate = 0;
                    channel.terms = {};
                    if (channel.verify_by != Clock::time_point{}) {
                        channel.wake.wait_until(lock, std::min(expires, channel.verify_by));
                    } else if (allow_missing_sensors) {
                        integral = output = 0;
                        active_direction = 0;
                        channel.wake.wait_until(lock, expires);
                    } else {
                        channel.wake.wait_until(lock, std::min(expires, channel.last_usable + sample_age));
                    }
                    continue;
                }
            }
            const bool fresh = reading.stamp != Clock::time_point{} && now - reading.stamp < pause_age;
            const bool new_sample = fresh && reading.stamp != last_sample_stamp;
            if (new_sample) {
                const double dt = sensor_paused || last_sample_stamp == Clock::time_point{} ? 0 :
                    std::chrono::duration<double>(reading.stamp - last_sample_stamp).count();
                sensor_paused = false;
                const double previous_measured = std::max(0.0, filtered);
                filtered = dt <= 0 ? reading.force : filtered + alpha * (reading.force - filtered);
                last_sample_stamp = reading.stamp;
                channel.force = filtered;
                if (channel.has_target && expires != Clock::time_point{}) {
                    force_rate = alpha * channel.target_rate + (1 - alpha) * force_rate;
                    const double measured = std::max(0.0, filtered);
                    const double error = channel.target - measured;
                    auto& terms = channel.terms;
                    terms[0] = terms[1] = terms[2] = 0;
                    if (active_direction && active_direction * error <= deadband / 2) {
                        active_direction = 0;
                        integral = 0;
                        output = 0;
                    } else {
                        const bool continuing = active_direction != 0;
                        if (!continuing && std::abs(error) > deadband) {
                            active_direction = error > 0 ? 1 : -1;
                        }
                        if (active_direction) {
                            if (measured == 0) integral = std::max(0.0, integral);
                            const double candidate = integral + error * dt;
                            const double derivative = continuing && dt > 0 ? (previous_measured - measured) / dt : 0;
                            const auto [kp, ki, kd] = channel.gains;
                            terms[0] = kp * error;
                            terms[1] = ki * candidate;
                            terms[2] = kd * derivative;
                            const double proposed = terms[0] + terms[1] + terms[2];
                            if (!std::isfinite(proposed)) {
                                fail("Non-finite PID output");
                                break;
                            }
                            if (std::abs(proposed + channel.kff * force_rate) <= max_rate) integral = candidate;
                            output = proposed * active_direction > 0 ? proposed : 0;
                        }
                    }
                    terms[3] = channel.kff * force_rate;
                    const double requested = output + terms[3];
                    if (!std::isfinite(requested)) {
                        fail("Non-finite PID output");
                        break;
                    }
                    terms[4] = std::clamp(requested, -max_rate, max_rate);
                    const double weight = output_tau > 0 ? -std::expm1(-dt / output_tau) : 1;
                    terms[5] += weight * (terms[4] - terms[5]);
                }
            }
            if (!channel.has_target || expires == Clock::time_point{} || (manual && channel.manual_rate == 0)) {
                channel.wake.wait_for(lock, 5ms);
                continue;
            }
            double speed;
            auto wake_deadline = manual ? expires : std::min(expires, channel.last_usable + pause_age);
            if (manual) {
                speed = channel.manual_rate;
            } else {
                speed = channel.terms[5];
                if (!std::isfinite(speed)) {
                    fail("Non-finite PID output");
                    break;
                }
                speed = std::clamp(speed, -max_rate, max_rate);
                if (max_acceleration > 0) {
                    const double goal = applied_rate * speed < 0 ? 0 : speed;
                    const double delta = max_acceleration * std::min(rate_interval_s, 0.005);
                    applied_rate += std::clamp(goal - applied_rate, -delta, delta);
                    if (applied_rate != speed) wake_deadline = std::min(wake_deadline, now + 5ms);
                    speed = applied_rate;
                }
            }
            if (speed > 0 && inhibited.load()) {
                speed = applied_rate = 0;
                wake_deadline = std::min(wake_deadline, now + 1ms);
            }
            const int direction = speed > 0 ? 1 : -1;
            channel.speed = 0;
            if (std::abs(speed) >= 0.3 &&
                (direction > 0 ? channel.steps < high : channel.steps > low)) {
                auto step_time = last_step + std::chrono::duration_cast<Clock::duration>(
                    std::chrono::duration<double>(1 / std::abs(speed)));
                step_time = std::max(step_time, earliest_step_edge);
                channel.speed = speed;
                if (now >= step_time) {
                    if (dir_pin_direction != direction) {
                        gpio->write(dir_pin, direction > 0);
                        dir_pin_direction = direction;
                        earliest_step_edge = Clock::now() + edge_guard;
                        continue;
                    }
                    if (stopping || (direction > 0 && inhibited.load()) || Clock::now() >= wake_deadline) continue;
                    gpio->write(step_pin, true);
                    last_step = Clock::now();
                    while (Clock::now() - last_step < edge_guard) {}
                    gpio->write(step_pin, false);
                    // A preempted high pulse can outlast the requested step period.
                    earliest_step_edge = Clock::now() + edge_guard;
                    channel.steps += direction;
                    if (manual && channel.steps == channel.target) {
                        channel.manual_rate = 0;
                        channel.speed = 0;
                    }
                    if (direction > 0 && ++channel.tightening_steps == tightening_limit) {
                        fail("Tightening STEP limit reached");
                        break;
                    }
                    continue;
                }
                wake_deadline = std::min(wake_deadline, step_time);
            }
            channel.wake.wait_until(lock, wake_deadline);
        }
        channel.speed = 0;
        gpio->write(step_pin, false);
    }

    auto lock_channels() {
        return std::scoped_lock(channels[0].mutex, channels[1].mutex, channels[2].mutex,
                                channels[3].mutex, channels[4].mutex, channels[5].mutex);
    }

public:
    Controller(std::vector<Motor> config, int port, double force, double rate,
               double band, double smoothing, bool simulate, int motor, long max_tightening_steps, bool manual_motion = false,
               int skip_motor = -1, double acceleration = 0, std::array<double, 6> feedforward = {}, double output_filter_ms = 0, bool allow_missing = false)
        : motors(std::move(config)), max_force(force), max_rate(rate),
          deadband(band / 1000), alpha(smoothing), max_acceleration(acceleration), output_tau(output_filter_ms / 1000),
          selected(motor), excluded(skip_motor), manual(manual_motion), allow_missing_sensors(allow_missing), tightening_limit(max_tightening_steps) {
        if (motors.size() != channels.size() || port < 1 || port > 65535 ||
            !std::isfinite(force) || force <= 0 || !std::isfinite(rate) || rate <= 0 ||
            !std::isfinite(band) || band < 0 || !(alpha > 0 && alpha <= 1) ||
            !std::isfinite(output_filter_ms) || output_filter_ms < 0 || !std::isfinite(max_acceleration) || max_acceleration < 0 ||
            selected < -1 || selected >= 6 || excluded < -1 || excluded >= 6 ||
            (selected >= 0 && excluded >= 0) || tightening_limit < 0)
            throw std::invalid_argument("Invalid controller configuration");
        uint32_t used = 0;
        unsigned enabled_mask = 0;
        for (size_t i = 0; i < motors.size(); ++i) {
            const auto [step, dir, kp, ki, kd, low, high] = motors[i];
            if (enabled(i)) enabled_mask |= 1u << i;
            channels[i].gains = {kp, ki, kd};
            channels[i].kff = feedforward[i];
            for (int pin : {step, dir}) {
                if (pin < 0 || pin > 27 || (used & (1u << pin)))
                    throw std::invalid_argument("Invalid or duplicated motor pin");
                used |= 1u << pin;
            }
            for (double gain : {kp, ki, kd, feedforward[i]})
                if (!std::isfinite(gain) || gain < 0) throw std::invalid_argument("Invalid PID gain");
            if (low > 0 || high < 0 || low >= high)
                throw std::invalid_argument("Invalid step bounds");
        }
        gpio = std::make_unique<Gpio>(motors, simulate, enabled_mask);
        try {
            if (!manual) {
                receiver = socket(AF_UNIX, SOCK_STREAM, 0);
                if (receiver < 0) throw std::runtime_error("Cannot open HX711 feedback socket");
                sockaddr_un address{};
                address.sun_family = AF_UNIX;
                std::string name = "spirob-hx711-v2-" + std::to_string(geteuid()) + "-" + std::to_string(port);
#ifdef __linux__
                name.insert(0, 1, '\0');
#else
                name = "/tmp/" + name + ".sock"; // Portable endpoint for simulated GPIO tests.
#endif
                std::memcpy(address.sun_path, name.data(), name.size());
                if (connect(receiver, reinterpret_cast<sockaddr*>(&address),
                            offsetof(sockaddr_un, sun_path) + name.size()) != 0)
                    throw std::runtime_error("Cannot connect to HX711 feedback. Start the updated GPIO streamer.");
#ifdef __linux__
                struct ucred peer{};
                socklen_t size = sizeof(peer);
                if (getsockopt(receiver, SOL_SOCKET, SO_PEERCRED, &peer, &size) || peer.uid != geteuid())
                    throw std::runtime_error("Unexpected HX711 feedback service owner");
#endif
                acquisition = std::thread(&Controller::receive, this);
            }
            for (size_t i = 0; i < channels.size(); ++i)
                if (enabled(i)) channels[i].thread = std::thread(&Controller::run, this, i);
            if (!simulate) telemetry = std::thread(&Controller::publish_motor_rates, this, port);
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Controller() { stop(); }

    void stop() {
        std::lock_guard guard(lifecycle);
        {
            auto locks = lock_channels();
            stopping = true;
            for (auto& channel : channels) {
                channel.wake.notify_one();
            }
            if (receiver >= 0) shutdown(receiver, SHUT_RDWR);
        }
        for (auto& channel : channels)
            if (channel.thread.joinable()) channel.thread.join();
        if (acquisition.joinable()) acquisition.join();
        if (telemetry.joinable()) telemetry.join();
        if (receiver >= 0) {
            close(receiver);
            receiver = -1;
        }
        gpio.reset();
    }

    bool ready() {
        auto locks = lock_channels();
        if (const char* error = fault) throw std::runtime_error(error);
        if (stopping) return false;
        if (manual) return true;
        const auto now = Clock::now();
        for (size_t i = 0; i < channels.size(); ++i) {
            const auto stamp = channels[i].reading.stamp;
            if (!enabled(i)) continue;
            const bool fresh = !channels[i].samples_to_recover && stamp != Clock::time_point{} &&
                               now - stamp < pause_age;
            if (allow_missing_sensors && fresh) return true;
            if (!allow_missing_sensors && !fresh) return false;
        }
        return !allow_missing_sensors;
    }

    void command(const std::array<std::optional<double>, 6>& targets, double command_timeout_s,
                 const std::optional<std::array<double, 3>>& gains,
                 const std::optional<std::array<double, 6>>& target_rates) {
        if (manual) throw std::logic_error("Use manual_command in manual mode");
        if (gains) {
            if (selected < 0)
                throw std::invalid_argument("Live gains require one motor in force mode");
            for (double gain : *gains)
                if (!std::isfinite(gain) || gain < 0) throw std::invalid_argument("Invalid PID gain");
        }
        if (!(command_timeout_s > 0 && command_timeout_s <= 0.35)) throw std::invalid_argument("Invalid command lifetime");
        for (size_t i = 0; i < targets.size(); ++i) {
            if (!enabled(i)) continue;
            if (!targets[i]) continue;
            const double target = *targets[i];
            if (target_rates && !std::isfinite((*target_rates)[i]))
                throw std::invalid_argument("Invalid force target rate");
            if (!std::isfinite(target) || target < 0 || target >= max_force)
                throw std::invalid_argument("Target outside configured limits");
        }
        auto locks = lock_channels();
        if (const char* error = fault) throw std::runtime_error(error);
        if (stopping) throw std::runtime_error("Controller has stopped");
        const auto now = Clock::now();
        if (expires != Clock::time_point{} && now >= expires) {
            fail("Motion command expired");
            throw std::runtime_error("Motion command expired");
        }
        for (size_t i = 0; i < channels.size(); ++i) {
            const auto& channel = channels[i];
            const auto age = now - channel.last_usable;
            if (!allow_missing_sensors && enabled(i) && (channel.last_usable == Clock::time_point{} || age >= sample_age ||
                               (expires == Clock::time_point{} &&
                                (channel.samples_to_recover || age >= pause_age))))
                throw std::runtime_error("HX711 reading missing or stale");
        }
        expires = now + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(command_timeout_s));
        for (size_t i = 0; i < channels.size(); ++i) {
            if (!enabled(i)) continue;
            auto& channel = channels[i];
            channel.reset_pid |= gains && channel.gains != *gains;
            if (gains) channel.gains = *gains;
            channel.has_target = targets[i].has_value();
            if (channel.has_target) {
                channel.target = *targets[i];
            } else {
                channel.reset_pid = true;
                channel.speed = 0;
            }
            channel.target_rate = target_rates ? (*target_rates)[i] : 0;
            channel.wake.notify_one();
        }
    }

    long manual_command(size_t motor, double rate, std::optional<long> target) {
        if (!manual || motor >= channels.size() || !enabled(motor) ||
            !std::isfinite(rate) || std::abs(rate) > max_rate)
            throw std::invalid_argument("Invalid manual motor command");
        auto locks = lock_channels();
        if (const char* error = fault) throw std::runtime_error(error);
        if (stopping) throw std::runtime_error("Controller has stopped");
        const auto now = Clock::now();
        auto& channel = channels[motor];
        const auto low = std::get<5>(motors[motor]);
        const auto high = std::get<6>(motors[motor]);
        const auto end = target.value_or(rate > 0 ? high : low);
        if (end < low || end > high)
            throw std::invalid_argument("Manual step target outside configured limits");
        for (auto& item : channels) {
            if (item.manual_rate != 0 && now >= expires) {
                fail("Motion command expired");
                throw std::runtime_error("Motion command expired");
            }
        }
        for (auto& item : channels) {
            item.manual_rate = 0;
            item.speed = 0;
            item.wake.notify_one();
        }
        channel.target = end;
        if ((rate > 0 && end > channel.steps) || (rate < 0 && end < channel.steps))
            channel.manual_rate = rate;
        expires = now + 200ms;
        return channel.steps;
    }

    long tightening_steps(size_t motor) {
        auto& channel = channels.at(motor);
        std::lock_guard lock(channel.mutex);
        return channel.tightening_steps;
    }

    std::array<std::array<double, 8>, 6> pid_status() {
        auto locks = lock_channels();
        std::array<std::array<double, 8>, 6> result{};
        for (size_t i = 0; i < channels.size(); ++i) {
            result[i][0] = channels[i].force;
            result[i][1] = channels[i].speed;
            std::copy(channels[i].terms.begin(), channels[i].terms.end(), result[i].begin() + 2);
        }
        return result;
    }

    std::array<Status, 6> status() {
        auto locks = lock_channels();
        std::array<Status, 6> result{};
        for (size_t i = 0; i < channels.size(); ++i)
            result[i] = {channels[i].force, channels[i].steps, channels[i].speed};
        return result;
    }
};

PYBIND11_MODULE(_native, module) {
    py::class_<Controller>(module, "Controller")
        .def(py::init<std::vector<Motor>, int, double, double, double, double, bool, int, long, bool, int,
                      double, std::array<double, 6>, double, bool>(),
             py::arg("motors"), py::arg("port"), py::arg("max_force"), py::arg("max_rate"),
             py::arg("deadband_g"), py::arg("filter_alpha"), py::arg("simulate") = false,
             py::arg("motor") = -1, py::arg("max_tightening_steps") = 0,
             py::arg("manual_motion") = false, py::arg("skip_motor") = -1,
             py::arg("max_acceleration") = 0, py::arg("feedforward") = std::array<double, 6>{},
             py::arg("output_filter_ms") = 0, py::arg("allow_missing_sensors") = false)
        .def("ready", &Controller::ready, py::call_guard<py::gil_scoped_release>())
        .def("command", &Controller::command, py::arg("targets"), py::kw_only(),
             py::arg("command_timeout_s"), py::arg("gains") = py::none(), py::arg("target_rates") = py::none(),
             py::call_guard<py::gil_scoped_release>())
        .def("manual_command", &Controller::manual_command, py::arg("motor"), py::arg("rate"),
             py::arg("target") = py::none(), py::call_guard<py::gil_scoped_release>())
        .def("tightening_steps", &Controller::tightening_steps, py::call_guard<py::gil_scoped_release>())
        .def("pid_status", &Controller::pid_status, py::call_guard<py::gil_scoped_release>())
        .def("status", &Controller::status, py::call_guard<py::gil_scoped_release>())
        .def("stop", &Controller::stop, py::call_guard<py::gil_scoped_release>());
}
