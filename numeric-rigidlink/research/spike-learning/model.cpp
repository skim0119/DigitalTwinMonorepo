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
  bool supported[120]{};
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
        // A synapse with no recent phase-local reflex burst loses half
        // its magnitude. Integer division toward zero removes small residues.
        if (mode == 7 && !supported[j])
          weight[j] /= 2;
        supported[j] = false;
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
      if (mode == 7 && event != 0 && elig[j] >= .05)
        supported[j] = true;
      elig[j] *= par[3];
    }
    return event;
  }
};

// Modes 0 passive, 1 original, 2 frozen, 3 plastic, 4 shifted, 5 memory only, 6
// analog.
static int simulate_laps(double *geom, double *ball, double *noise, int cycles,
                         int mode, double *par, double *out, double *nodes,
                         const double *schedule, double *loads,
                         signed char *weights) {
  vector<Body::Contact> contacts;
  int ids[3]{};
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
    const double *scene =
        schedule && t >= 0 ? schedule + 12 * (t / 600) : nullptr;
    if (scene && !k) {
      contacts.clear();
      for (int h = 0; h < 3; ++h)
        if (scene[4 * h + 3] > 0) {
          ids[contacts.size()] = h;
          contacts.emplace_back();
        }
    }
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
      double f;
      if (scene) {
        for (size_t h = 0; h < contacts.size(); h++) {
          auto &q = contacts[h];
          const auto *v = scene + 4 * ids[h];
          q.gap = b.closest({v[0], v[1], v[2]}, v[3], q.p, q.n, q.link);
          if (!k && !m && q.gap <= 0 && (!t || scene[4 * ids[h] + 3 - 12] == 0))
            return 1;
        }
        f = b.compound(.0025, .08, moment, 5., contacts);
        if (!isfinite(f))
          return 2;
        for (size_t h = 0; h < contacts.size(); h++)
          loads[3 * (4 * t + m) + ids[h]] = .0025 * contacts[h].load;
      } else {
        int j = 0;
        double gap = 1e9;
        if (t >= 0 && ball && t < 600 * par[5])
          gap =
              b.closest({ball[0], ball[1], ball[2]}, ball[3], point, normal, j);
        if (t == 0 && m == 0 && gap <= 0)
          return 1;
        f = b.step(.0025, .08, moment, point, normal, j, gap, 5., 0., 0.);
      }
      impulse += .0025 * f;
      peak = max(peak, f);
    }
    if (t < 0) {
      reference[k] = tension;
      continue;
    }
    for (int i = 0; i < 6; i++)
      queue[slot][i] = tension[i] - (mode == 1 ? reference[k][i] : pred[i]);
    if (weights)
      copy(l.weight, l.weight + 120, weights + 120 * t);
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

extern "C" int run(double *geom, double *ball, double *noise, int cycles,
                   int mode, double *par, double *out, double *nodes) {
  return simulate_laps(geom, ball, noise, cycles, mode, par, out, nodes,
                       nullptr, nullptr, nullptr);
}

// Schedule, contact integrals and weight probes stay outside the neural API.
extern "C" int scheduled_substeps(double *geom, double *schedule, double *noise,
                                  int cycles, int mode, double *par,
                                  double *out, double *nodes, double *loads,
                                  signed char *weights) {
  return simulate_laps(geom, nullptr, noise, cycles, mode, par, out, nodes,
                       schedule, loads, weights);
}
