// Closed-loop delay benchmark only. No hardware or wall-clock waits.
#include "plant.cpp"

namespace {
constexpr int bins = 5;                   // 100 Hz motor loop, 20 Hz messages
constexpr int horizon = 25, max_age = 10; // motor bins
enum ModeAsync { Off, Local, Hold, Buffered, Async, Paced };
struct Frame {
  int stamp, due;
  double target[bins];
};

// Autonomous LIF ring, advanced 2400 neural ticks per lap. Decode at
// motor times by interpolating adjacent clock samples. No sensory inputs.
struct Rhythm {
  double xy[2401][2];
  Rhythm() {
    SpikeRing ring(0, 4);
    for (int i = 0; i < 4800; i++)
      ring.tick(nullptr);
    for (auto &v : xy) {
      ring.tick(nullptr);
      v[0] = ring.x[3];
      v[1] = ring.y[3];
    }
  }
  void at(int i, int n, double &x, double &y) const {
    double u = 2400. * ((i % n + n) % n) / n;
    int j = int(u);
    x = xy[j][0] + (u - j) * (xy[j + 1][0] - xy[j][0]);
    y = xy[j][1] + (u - j) * (xy[j + 1][1] - xy[j][1]);
  }
};

struct Remote {
  int d[6]{}, v[6]{}, blank[6]{};
  Frame compute(Plant &p, int i, int due, double x, double y, double *error) {
    double spikes[6]{}, silent[6]{};
    for (int j = 0; j < 6; j++) {
      int q =
          blank[j] ? 0 : clamp(int(nearbyint(abs(error[j]) * 100)) - 28, 0, 32);
      blank[j] = max(0, blank[j] - 1);
      d[j] = 3 * d[j] / 4 + 32 * q;
      v[j] = v[j] / 8 + 144 * q + d[j];
      if (v[j] > 2048) {
        spikes[j] = 1;
        v[j] = 0;
        blank[j] = 4;
      }
    }
    // Same directional E-I circuit as inject(). Roll out a block under
    // zero-order hold of this sample. No future force observations.
    Frame reply{i, due, {}};
    p.driver.xy[0][0] = x;
    p.driver.xy[0][1] = y;
    for (int j = 0; j < bins; j++) {
      inject(&p, 2, error, j == 0 ? spikes : silent);
      reply.target[j] = p.driver.ctrl.target;
    }
    return reply;
  }
};

struct Receiver {
  int motion = 0, source = -1, accepted = 0, expired = 0, holds = 0,
      uncovered = 0;
  double mid = 0, release = 0;
  Frame latest{}, previous{};
  void receive(const Frame &f, int now) {
    if (f.stamp <= source || now < f.stamp || now - f.stamp > max_age) {
      expired++;
      return;
    }
    previous = latest;
    latest = f;
    source = f.stamp;
    accepted++;
  }
  void step(int i, int mode) {
    // At startup the remote ring supplies the first horizon while at rest.
    // Future motion is deterministic and independent of the feedback.
    int until =
        mode == Hold ? max(0, source) + bins - 1 : max(0, source) + horizon - 1;
    // Advance by at most two bins per motor tick when catching up.
    motion = min({i, until, motion + 2});
    if (motion < i)
      holds++;
    bool fresh = source >= 0 && i - source <= max_age;
    if (!fresh)
      uncovered++;
    double goal = fresh ? latest.target[min(bins - 1, i - source)] : 0;
    // Coast down the last accepted target with the original E-I time
    // constant. No extension of the reply acceptance window.
    if (mode == Async && source >= 0 && i - source >= bins && i - source < 35)
      goal =
          latest.target[bins - 1] * exp(-.01 * (i - source - bins + 1) / .38);
    if (mode == Paced) {
      // Play each correction at a fixed 50 ms lag. If its block is
      // incomplete, decay the last available value without waiting.
      int t = i - bins;
      auto &f = source <= t ? latest : previous;
      int age = t - f.stamp;
      goal = 0;
      if (age >= 0 && i - f.stamp < 35)
        goal = age < bins
                   ? f.target[age]
                   : f.target[bins - 1] * exp(-.01 * (age - bins + 1) / .38);
    }
    // Existing two low-pass motor stages and 60 mm/s payout slew bound.
    double a = -expm1(-.0025 / .05);
    for (int m = 0; m < 4; m++) {
      mid += a * (goal - mid);
      release += clamp(a * (mid - release), -.15, .15);
    }
  }
};
} // namespace

// n motor bins. delays are source-to-delivery times in ms, one per message.
// ref contains an obstacle-free simulation. Output columns documented in
// Python.
extern "C" void trial_async(double *geom, int n, int mode, double amplitude,
                            double *ball, double *delay, double *noise,
                            double *ref, double *out, double *stats) {
  static const Rhythm ring;
  Plant p(geom);
  Remote remote;
  Receiver host;
  vector<Frame> pending;
  int head = 0, last_due = 0;
  double cmd[7]{}, err[6]{}, obs[10]{}, c[6], s[6];
  for (int j = 0; j < 6; j++) {
    c[j] = cos(pi * j / 3);
    s[j] = sin(pi * j / 3);
  }
  for (int i = -600; i < n; i++) {
    double x, y;
    if (i >= 0 && mode != Off) {
      if (i % bins == 0) {
        int k = i / bins;
        ring.at(i - 2, n, x, y);
        for (int j = 0; j < 6; j++)
          err[j] = i < 2 ? 0
                         : out[(i - 2) * 16 + j] - ref[(i - 2) * 16 + j] +
                               noise[6 * k + j];
        // Ordered stream, including any burst of replies at the same poll.
        last_due = max(last_due, i + int(ceil(delay[k] / 10.)));
        pending.push_back(remote.compute(p, i, last_due, x, y, err));
      }
      while (head < int(pending.size()) && pending[head].due <= i)
        host.receive(pending[head++], i);
      host.step(i, mode);
    } else
      host.motion = i;
    ring.at(host.motion, n, x, y);
    for (int j = 0; j < 6; j++) {
      double a = c[j] * x + s[j] * y;
      cmd[j] = 2 + amplitude * a - .5 * (abs(host.release) + host.release * a);
    }
    advance(&p, 0, -1, err, cmd, i < 0 ? nullptr : ball, obs);
    if (i < 0)
      continue;
    auto row = out + i * 16;
    copy(obs, obs + 10, row);
    row[10] = host.release;
    row[11] = host.source < 0 ? -1 : (i - host.source) * 10;
    row[12] = host.motion;
    row[13] = host.accepted;
    row[14] = host.expired;
    row[15] = host.uncovered;
  }
  stats[0] = host.accepted;
  stats[1] = host.expired;
  stats[2] = pending.size() - head;
  stats[3] = host.holds;
  stats[4] = host.uncovered;
}
