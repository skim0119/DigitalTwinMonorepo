// Continuous six-second revolutions, four mechanical steps per gauge reading.
#include "../../../deployment_loihi/plant.cpp"

struct Observer {
  V z{};
  // Rounded unloaded compliance in mm/N, no access to joint state.
  static constexpr double k = 1.42;
  Six predict(const double *cmd, double mismatch) {
    V moment{};
    Six t{};
    for (int i = 0; i < 6; i++) {
      V a{cos(pi * i / 3), sin(pi * i / 3), 0};
      t[i] = 2 * max(0., cmd[i] - dot(a, z));
      moment = moment + a * t[i];
    }
    z = z + (moment * (k * mismatch) - z) * (.0025 / .0825);
    return t;
  }
};

struct Learning {
  double elig[120]{}, pending[120]{};
  int weight[120]{};
  double input = 0, slow = 0, fast = 0, mid = 0, release = 0;
  Network net;
  Sensory aff;

  void clock(SpikeRing &ring, int mode, double cap, double retention) {
    for (int j = 0; j < 120; j++)
      if (ring.last[j]) {
        // Commit the preceding pre-post pair updates before replaying this
        // phase.
        weight[j] = clamp(int(round(retention * weight[j] + 24 * pending[j])),
                          -120, 120);
        pending[j] = 0;
        input = weight[mode == 4 ? (j + 60) % 120 : j] / 24.;
        elig[j] = 1;
      }
    ring.tick(nullptr);
    slow += .04 * (input - slow);
    double target = clamp(slow + fast, -cap, cap);
    mid += .05 * (target - mid);
    release += clamp(.05 * (mid - release), -.15, .15);
  }
  // This interface sees only delayed gauge residuals and CPG projections.
  double sense(const Six &e, V axis, int mode, const double *par) {
    double radial = 0;
    for (int i = 0; i < 6; i++)
      radial +=
          e[i] * (cos(pi * i / 3) * axis.x + sin(pi * i / 3) * axis.y) / 3;
    double gain = aff.tick(e, nullptr, false);
    double drive = copysign(max(0., abs(radial) - .045), radial);
    double event = net.tick(drive * (1 + 2 * gain), 10, nullptr);
    if (mode == 6)
      event = clamp(drive, -1., 1.);
    if (event != 0)
      aff.suppression = 1;
    fast = mode == 5 ? 0 : clamp(.965 * fast + par[1] * event, -par[2], par[2]);
    for (int j = 0; j < 120; j++) {
      if (mode >= 3)
        pending[j] += par[0] * event * elig[j];
      elig[j] *= par[3];
    }
    return event;
  }
};

// Modes 0 passive, 1 original, 2 frozen, 3 plastic, 4 shifted, 5 memory only, 6
// analog.
extern "C" int run(double *geom, double *ball, double *noise, int cycles,
                   int mode, double *par, double *out, double *nodes) {
  Plant p(geom);
  auto &b = p.body;
  for (auto &value : b.k)
    value *= par[7]; // Plant-only stiffness perturbation.
  auto &loop = p.driver;
  Learning l;
  Observer obs;
  Six reference[600]{}, queue[2]{};
  V angles[2]{};
  for (int t = -1200; t < 600 * cycles; t++) {
    int k = (t + 1200) % 600, slot = k % 2;
    double cmd[7]{};
    double event = 0;
    Six e = queue[slot];
    if (t >= 2)
      for (int i = 0; i < 6; i++)
        e[i] += noise[6 * (t - 2) + i];
    if (t == 0) // Warm-up is outside the plasticity window.
      l = Learning{};
    if (t >= 0 && mode >= 2)
      event = l.sense(e, angles[slot], mode, par);
    for (int m = 0; m < 4; m++) {
      if (mode < 2)
        control(&loop, 4 * k + m, (mode == 1 && t >= 2) ? 23 : 0, e.data(),
                cmd);
      else
        l.clock(loop.ring, mode, par[2], par[6]);
    }
    V axis{loop.ring.x[3], loop.ring.y[3], 0};
    if (mode >= 2) {
      cmd[6] = l.release;
      for (int i = 0; i < 6; i++)
        cmd[i] = 2 + (13 - l.release) *
                         (cos(pi * i / 3) * axis.x + sin(pi * i / 3) * axis.y);
    }
    if (t >= 0)
      angles[slot] = axis;
    double impulse = 0, peak = 0;
    Six tension{}, pred{};
    for (int m = 0; m < 4; m++) {
      b.pose();
      V bend{}, moment{}, point{}, normal{};
      for (int i = 0; i < D; i += 2) {
        bend.x += b.arm[i] * b.q[i];
        bend.y += b.arm[i + 1] * b.q[i + 1];
      }
      pred = obs.predict(cmd, par[4]);
      for (int i = 0; i < 6; i++) {
        V a{cos(pi * i / 3), sin(pi * i / 3), 0};
        tension[i] = 2 * max(0., cmd[i] - dot(a, bend));
        moment = moment + a * tension[i];
      }
      int j = 0;
      double gap = 1e9;
      if (t >= 0 && ball && t < 600 * par[5])
        gap = b.closest({ball[0], ball[1], ball[2]}, ball[3], point, normal, j);
      if (t == 0 && m == 0 && gap <= 0)
        return 1;
      double f = b.step(.0025, .08, moment, point, normal, j, gap, 5., 0., 0.);
      impulse += .0025 * f;
      peak = max(peak, f);
    }
    if (t < 0) {
      reference[k] = tension;
      continue;
    }
    for (int i = 0; i < 6; i++)
      queue[slot][i] = tension[i] - (mode == 1 ? reference[k][i] : pred[i]);
    double *r = out + 16 * t;
    r[0] = impulse;
    r[1] = peak;
    r[2] = cmd[6];
    r[3] = b.x[N].x;
    r[4] = b.x[N].y;
    r[5] = b.x[N].z;
    r[6] = event;
    r[7] = l.slow;
    r[8] = l.fast;
    r[9] = *max_element(tension.begin(), tension.end());
    for (int i = 0; i < 6; i++)
      r[10 + i] = tension[i];
    if (nodes)
      shape(&p, nodes + 84 * t);
  }
  return 0;
}
