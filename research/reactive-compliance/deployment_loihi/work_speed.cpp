// Matched sweep benchmark. Time scale only the decoded CPG trajectory.
#include "plant.cpp"

#include "local_ei.h"
#include "surrogate.h"

extern "C" void period_record(double *weights, double *xy,
                              unsigned char *events) {
  SpikeRing ring(0, 4);
  for (int i = 0; i < 120; ++i) {
    ring.wx[i] = weights[2 * i];
    ring.wy[i] = weights[2 * i + 1];
  }
  for (int i = -2400; i < 2400; ++i) {
    ring.tick(i >= 0 && events ? events + i * SpikeRing::N : nullptr);
    if (i >= 0) {
      xy[2 * i] = ring.x[3];
      xy[2 * i + 1] = ring.y[3];
    }
  }
}

extern "C" void period(double *weights, double *xy) {
  period_record(weights, xy, nullptr);
}

// Mean tension along a substep with linearly varying extension in mm.
// k = 2 N/mm. Integrate just the taut portion if the tendon crosses slack.
extern "C" double mean_load(double a, double b) {
  if (a <= 0 && b <= 0)
    return 0;
  if (a >= 0 && b >= 0)
    return a + b;
  double taut = max(a, b);
  return taut * taut / abs(a - b);
}

static Six stretch(const Body &b, const Six &cmd, const Six &c, const Six &s) {
  double x = 0, y = 0;
  for (int i = 0; i < D; i += 2) {
    x += b.arm[i] * b.q[i];
    y += b.arm[i + 1] * b.q[i + 1];
  }
  Six z;
  for (int i = 0; i < 6; ++i)
    z[i] = cmd[i] - x * c[i] - y * s[i];
  return z;
}
extern "C" int sweep_record(double *geom, double *xy, int n, double *balls,
                            int count, int mode, double *par, double *ref,
                            double *noise, int sub, double *data, double *pose,
                            double *load, double *spikes) {
  Body b(geom, 1.);
  Reflex shared;
  LocalEI local;
  TrainEI trained;
  Six c, s, old{}, stretch0{};
  for (int i = 0; i < 6; i++) {
    c[i] = cos(pi * i / 3);
    s[i] = sin(pi * i / 3);
  }
  vector<Body::Contact> contacts(count);
  const double dt = .01 / sub;
  const double alpha = -expm1(-.0025 / .05);
  for (int t = -n; t < 2 * n; t++) {
    int phase = (t + n) % n;
    double scratch[24]{}, *row = t < 0 ? scratch : data + 24 * t;
    if (t >= 2 && mode) {
      Six err;
      for (int i = 0; i < 6; i++)
        err[i] = data[(t - 2) * 24 + i] - ref[(t - 2) * 24 + i] +
                 noise[6 * (t - 2) + i];
      double trace[24]{}, anchor[18]{};
      if (mode == 1) {
        const double x = xy[2 * ((t - 2) % n)], y = xy[2 * ((t - 2) % n) + 1];
        double r = 0, rot = 0;
        for (int i = 0; i < 6; i++) {
          r += err[i] * (c[i] * x + s[i] * y) / 3;
          rot += err[i] *
                 (c[i] * (cos(.6) * x - sin(.6) * y) +
                  s[i] * (sin(.6) * x + cos(.6) * y)) /
                 3;
        }
        double boost = 3 * shared.sensor.tick(err, nullptr, false);
        for (int i = 0; i < 6; i++)
          trace[i] = shared.sensor.recent[i] == 5;
        shared.update(23, r * rot < 0 ? r : rot, 1.8, .04, exp(-.01 / .38), .6,
                      0, .1, nullptr, true, boost);
      } else if (mode == 2)
        local.tick(err.data(), par, trace);
      else
        trained.tick(err.data(), par, trace, anchor, false, mode == 3);
      if (spikes)
        copy_n(trace, 6, spikes + 6 * t);
    }
    for (int m = 0; m < 4; m++) {
      if (mode == 1) {
        shared.mid += alpha * (shared.target - shared.mid);
        shared.release +=
            clamp(alpha * (shared.mid - shared.release), -.15, .15);
      } else if (mode == 2)
        local.follow();
      else if (mode >= 3)
        trained.follow();
    }
    Six end, du;
    for (int i = 0; i < 6; i++) {
      double proj = c[i] * xy[2 * phase] + s[i] * xy[2 * phase + 1];
      double pay = mode == 1
                       ? .5 * (abs(shared.release) + shared.release * proj)
                   : mode == 2 ? local.payout[i]
                               : trained.payout[i];
      end[i] = 2 + 13 * proj - pay;
      row[18 + i] = end[i];
      du[i] = (end[i] - old[i]) / sub;
      row[13] += abs(end[i] - old[i]);
      row[14] = max(row[14], abs(du[i]) / dt);
    }
    for (int m = 0; m < sub; m++) {
      b.pose();
      Six cmd;
      for (int i = 0; i < 6; i++)
        cmd[i] = old[i] + (m + .5) * du[i];
      auto z = stretch(b, cmd, c, s);
      V moment{};
      for (int i = 0; i < 6; i++) {
        moment.x += c[i] * 2 * max(0., z[i]);
        moment.y += s[i] * 2 * max(0., z[i]);
      }
      if (t < 0) {
        b.step(dt, .08, moment, {}, {}, 0, 1e9, 5., 0., 0.);
      } else {
        for (int j = 0; j < count; j++) {
          auto &q = contacts[j];
          auto v = balls + 4 * j;
          q.gap = b.closest({v[0], v[1], v[2]}, v[3], q.p, q.n, q.link);
          if (t == 0 && !m && q.gap <= 0)
            return 1;
        }
        double f = b.compound(dt, .08, moment, 5., contacts);
        if (!isfinite(f))
          return 2;
        if (load)
          for (int j = 0; j < count; j++)
            load[t * count + j] = max(load[t * count + j], contacts[j].load);
        row[9] = max(row[9], f);
        row[10] += dt * f;
      }
      for (int i = 0; i < 6; i++)
        cmd[i] = old[i] + (m + 1) * du[i];
      auto z1 = stretch(b, cmd, c, s);
      for (int i = 0; i < 6; i++) {
        double work = mean_load(stretch0[i], z1[i]) * du[i]; // N mm = mJ
        row[11] += max(work, 0.);
        row[12] += max(-work, 0.);
        row[i] = 2 * max(0., z1[i]);
        row[15] = max(row[15], row[i]);
      }
      stretch0 = z1;
    }
    old = end;
    if (pose && t >= -1) {
      b.pose();
      for (int j = 0; j <= N; j++) {
        double *p = pose + 84 * (t + 1) + 4 * j;
        p[0] = b.x[j].x;
        p[1] = b.x[j].y;
        p[2] = b.x[j].z;
        p[3] = b.r[j];
      }
    }
    if (t >= 0) {
      b.pose();
      row[6] = b.x[N].x;
      row[7] = b.x[N].y;
      row[8] = b.x[N].z;
    }
  }
  return 0;
}

extern "C" int sweep(double *geom, double *xy, int n, double *balls, int count,
                     int mode, double *par, double *ref, double *noise, int sub,
                     double *data) {
  return sweep_record(geom, xy, n, balls, count, mode, par, ref, noise, sub,
                      data, nullptr, nullptr, nullptr);
}
