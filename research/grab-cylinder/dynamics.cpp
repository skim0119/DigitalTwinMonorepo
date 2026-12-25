// Force law adapted from plasticity-estimation/transmission/extended.cpp,
// mode 0. Use the fitted free increment as the RHS for the contact solve.
#include "contact.hpp"
#include "marker_clearance.hpp"
struct System {
  Joint a[N];
  V velocity[N], omega[N];
  double held[6];
};
extern "C" size_t system_bytes() { return sizeof(System); }
extern "C" void start(System &s, const double *f) {
  s = {};
  for (auto &j : s.a)
    j.q = j.ref = {{}, 1};
  copy_n(f, 6, s.held);
}
// Smooth initial curvature fitted from the measured unloaded markers.
// Reference strain and velocity are unobserved at the first snapshot.
extern "C" void rest_curvature(System &s, const double *r) {
  for (int i = 0; i < N; ++i)
    s.a[i].q = s.a[i].ref = expq({r[3*i], r[3*i+1], r[3*i+2]});
}
static_assert(sizeof(Cylinder) == 30 * sizeof(double));

// Each input is the tension at the end of one integration step, guide order.
// Output link ends, world xyzw, and normal reactions for the last step in a
// frame.
extern "C" void step(const Model &c, const Settings &p, const double *xtra,
                     System &state, const Cylinder &cyl, const double *input,
                     int frames, int substeps, double dt, int dynamic,
                     Pose *body, double *loads) {
  auto &a = state.a;
  auto &held = state.held;
  double loss[6];
  const double preload = .1 * 9.80665;
  double profile[N], len = 0;
  for (int i = 0; i < N; i++) {
    if (i)
      len += c.len[i];
    profile[i] = len;
  }
  for (double &u : profile)
    u /= len;

  V ends[N + 1], axes[D];
  Q ori[N + 1];
  auto kin = [&]() {
    ori[0] = {{0, 0, 0}, 1};
    ends[0] = {0, 0, -c.len[0]};
    for (int i = 0; i < N; i++) {
      ori[i + 1] = ori[i] * a[i].q;
      ends[i + 1] = ends[i] + ori[i + 1].rot({0, 0, -c.len[i + 1]});
    }
  };
  kin();

  for (int frame = 0; frame < frames; frame++) {
    for (int sub = 0; sub < substeps; sub++, input += 6) {
      Mobility H;
      H.dynamic = dynamic;
      Row rhs;
      V elastic[N];
      double f[6], peak = 0, blend = 0;
      for (int t = 0; t < 6; t++) {
        f[t] = input[t];
        peak = max(peak, f[t]);
      }
      double u = clamp((peak - p.start) / (p.end - p.start), 0., 1.);
      blend = u * u * (3 - 2 * u);
      // Separate friction transition from routing gain. The play operator
      // stores the most recent transmitted force inside a tension-dependent
      // band.
      const double frac =
          clamp((peak - p.start - xtra[0]) / (p.end - p.start), 0., 1.);
      const double mu = frac * frac * (3 - 2 * frac);
      const double spring = 1 + xtra[1] * (1 - mu);
      const double limit = 1 + xtra[2] * (1 - mu);
      for (int t = 0; t < 6; ++t) {
        const double excess = max(0., f[t] - preload);
        const double width = xtra[3] * excess;
        held[t] = clamp(held[t], f[t] - width, f[t] + width);
        const double gain = (1 - blend) * p.low[t] +
                            blend * p.high[t] * (1 + xtra[5] + xtra[7 + t]);
        // Accumulated routing loss grows with path length. Slack cannot
        // transmit a negative tension. Loss saturates toward high preload.
        loss[t] = gain * (1 - blend) * (f[t] - held[t] + xtra[4] * excess);
        f[t] *= gain;
      }
      V sum = {};
      double sd = exp(-dt / (c.tau));
      for (int i = N - 1; i >= 0; i--) {
        Joint &j = a[i];
        sum = sum + (ends[i] + ends[i + 1]) * (.5 * c.wt[i + 1]);
        V arm = sum - ends[i] * c.distal[i];
        V moment = ori[i + 1].inv().rot({-arm.y, arm.x, 0});
        double compression = 0;
        for (int t = 0; t < 6; t++) {
          V v = j.q.inv().rot(c.parent[i][t]) - c.child[i][t];
          V F = v * ((f[t] - profile[i] * loss[t]) / v.norm());
          moment = moment + c.child[i][t].cross(F);
          compression += F.z;
        }
        V z = j.q.inv().rot({0, 0, 1});
        double s = z.bend();
        double cl = max(0., atan2(s, z.z) - c.fold[i]);
        j.mem =
            cl > 0 ? sd * j.mem + (1 - sd) * c.tau / dt * (cl - j.closure) : 0;
        j.closure = cl;
        if (cl > 0)
          moment =
              moment - V{z.y, -z.x, 0} *
                           (c.stop[i] * max(0., cl + c.fold_ratio * j.mem) / s);
        double rad = j.strain.bend();
        j.max_strain = max(j.max_strain, rad);
        compression = max(0., compression);

        double y = c.yield[i].x;
        double step = 0;

        if (rad > y * (1 - c.spread)) {
          double flow = 1 - exp(-dt * c.rate[i].x);
          step = .5 * (plastic(rad, y * (1 - c.spread), flow, c.power[i]) +
                       plastic(rad, y * (1 + c.spread), flow, c.power[i]));
        }
        double tz = 0;
        if (abs(j.strain.z) > c.yield[i].z)
          tz = copysign(plastic(abs(j.strain.z), c.yield[i].z,
                                1 - exp(-dt * c.rate[i].z), c.exponent),
                        j.strain.z);
        V e = j.strain;
        if (step > 0 || tz != 0) {
          V inc = j.strain * (step / max(rad, 1.e-15));
          inc.z = tz;
          j.ref = j.ref * expq(inc);
          e = (j.ref.inv() * j.q).logq();
        }
        j.peak = max(j.peak, j.q.logq().bend() * c.aspect[i]);
        double loss = c.soft * (1 - exp(-j.peak));
        double A = 0, B = 0;
        V transient = {};
        for (int b = 0; b < 2; b++) {
          double x = dt * c.invtau[b][i].x, u = dt * c.invtau[b][i].z;
          double d = exp(-x), g = (1 - d) / x, l = exp(-u), v = (1 - l) / u;
          auto &q = j.z[b];
          q = {d * q.x + g * (e.x - j.strain.x),
               d * q.y + g * (e.y - j.strain.y),
               l * q.z + v * (e.z - j.strain.z)};
          double rr = c.ratios[b];
          transient = transient + q * rr;
          A += g * rr;
          B += v * rr;
        }
        double mem = c.memory[i];
        V k = c.k[i];
        double cx = 1 / (k.x * ((1 - loss) + p.damping / dt + A * mem)),
               cy = cx * k.x / k.y, cz = 1 / (k.z * (1 + p.damping / dt + B));
        double x = moment.x - k.x * ((1 - loss) * e.x + mem * transient.x);
        double ynet = moment.y - k.y * ((1 - loss) * e.y + mem * transient.y);
        double tor = moment.z - k.z * (e.z + transient.z);
        double bound = limit * p.limit[i] *
                       sqrt(compression * compression + p.preload * p.preload);
        double ax = spring * cx * p.spring[i][0],
               ay = spring * cy * p.spring[i][1];
        V trial = {(j.fr.x + ax * x) / (1 + ax),
                   (j.fr.y + ay * ynet) / (1 + ay), 0};
        j.fr = trial * min(1., bound / max(trial.bend(), 1.e-15));
        double high = c.lever[i] * compression * (1 + xtra[6]);
        double fx = high * (j.direction.x * x > 0 ? c.sliding : 1.);
        double fy = high * (j.direction.y * ynet > 0 ? c.sliding : 1.);
        V capped = {clamp(x, -fx, fx), clamp(ynet, -fy, fy), 0};
        j.direction = {x - capped.x, ynet - capped.y, 0};
        j.fr = j.fr * (1 - mu) + capped * mu;
        x -= j.fr.x;
        ynet -= j.fr.y;

        elastic[i] = e;
        H.diagonal[3 * i] = cx;
        H.diagonal[3 * i + 1] = cy;
        H.diagonal[3 * i + 2] = cz;
        rhs[3 * i] = x;
        rhs[3 * i + 1] = ynet;
        rhs[3 * i + 2] = tor;
        axes[3 * i] = ori[i + 1].rot({1, 0, 0});
        axes[3 * i + 1] = ori[i + 1].rot({0, 1, 0});
        axes[3 * i + 2] = ori[i + 1].rot({0, 0, 1});
      }
      H.factor(c, cyl, ends, ori, axes, state.velocity, state.omega, dt, rhs);
      Row dq = H.solve(rhs);
      fill_n(loads, N + 1, 0.);
      resolve(c, cyl, ends, ori, axes, H, dq, loads);
      for (int i = 0; i < N; i++) {
        Joint &j = a[i];
        V e = elastic[i];
        j.q = (j.q * expq({dq[3 * i], dq[3 * i + 1], dq[3 * i + 2]})).unit();
        V strain = (j.ref.inv() * j.q).logq();
        for (int b = 0; b < 2; b++) {
          double x = dt * c.invtau[b][i].x, u = dt * c.invtau[b][i].z;
          double g = (1 - exp(-x)) / x, v = (1 - exp(-u)) / u;
          auto &q = j.z[b];
          V d = strain - e;
          q = q + V{d.x * g, d.y * g, d.z * v};
        }
        j.strain = strain;
      }

      V before = ends[0];
      for (int i = 0; i < N; i++) {
        Q q = ori[i + 1];
        V prev = ends[i + 1];
        ori[i + 1] = ori[i] * a[i].q;
        ends[i + 1] = ends[i] + ori[i + 1].rot({0, 0, -c.len[i + 1]});
        state.velocity[i] = (ends[i] + ends[i + 1] - before - prev) * (.5 / dt);
        state.omega[i] = (ori[i + 1] * q.inv()).logq() * (1 / dt);
        before = prev;
      }
    }
    for (int k = 0; k <= N; k++)
      body[k] = {ends[k], ori[k]};
    body += N + 1;
    loads += N + 1;
  }
}

// Recompute surface gaps on the accepted state, independently of the active
// set.
extern "C" void gaps(const Model &m, const Cylinder &c, const Pose *poses,
                     int frames, Hit *result) {
  for (int frame = 0; frame < frames; frame++) {
    V prev = {};
    for (int i = 0; i <= N; i++, poses++, result++) {
      *result = closest(c, i, (poses->p + prev) * .5, poses->q.rot({0, 0, 1}),
                        m.len[i] * .5, false);
      prev = poses->p;
    }
  }
}
