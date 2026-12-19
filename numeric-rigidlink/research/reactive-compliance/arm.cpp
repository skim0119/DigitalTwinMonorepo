// Overdamped tapered chain. Units throughout: mm, N, s, rad.
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <vector>
using namespace std;
constexpr int N = 20, D = 38;
constexpr double pi = 3.141592653589793;
#include "spiking.h"
struct V {
  double x, y, z;
  V operator+(V v) const { return {x + v.x, y + v.y, z + v.z}; }
  V operator-(V v) const { return {x - v.x, y - v.y, z - v.z}; }
  V operator*(double s) const { return {x * s, y * s, z * s}; }
};
double dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm(V a) { return sqrt(dot(a, a)); }
using Q = array<double, D>;
using Six = array<double, 6>;
struct Body {
  V x[N + 1], axis[D];
  Q q{}, k, arm;
  double len[N], r[N + 1];
  Body(const double *geom, double E) {
    double prev = 0;
    for (int j = 0; j < N; j++) {
      len[j] = geom[3 * j] - prev;
      prev = geom[3 * j];
      r[j + 1] = geom[3 * j + 2] / 2;
      if (j == N - 1)
        break;
      double ri = geom[3 * j + 1] / 2;
      k[2 * j] = k[2 * j + 1] =
          E * pi * (pow(r[j + 1], 4) - pow(ri, 4)) / (4 * len[j]);
      arm[2 * j] = arm[2 * j + 1] = .74 * r[j + 1];
    }
    r[0] = r[1];
  }
  void pose() {
    V a{1, 0, 0}, b{0, 1, 0}, c{0, 0, 1};
    x[0] = {0, 0, 0};
    x[1] = c * len[0];
    for (int i = 0; i < D; i += 2) {
      axis[i] = b;
      V t = c * cos(q[i]) + a * sin(q[i]);
      a = a * cos(q[i]) - c * sin(q[i]);
      axis[i + 1] = a * (-1);
      c = t * cos(q[i + 1]) + b * sin(q[i + 1]);
      b = b * cos(q[i + 1]) - t * sin(q[i + 1]);
      int j = i / 2 + 1;
      x[j + 1] = x[j] + c * len[j];
    }
  }
  // Minimize distance minus linearly interpolated radius on each span.
  double closest(V center, double R, V &point, V &normal, int &link) {
    double best = 1e9;
    for (int j = 0; j < N; j++) {
      V d = center - x[j], u = (x[j + 1] - x[j]) * (1 / len[j]);
      double p = dot(d, u), slope = (r[j + 1] - r[j]) / len[j];
      double s = clamp(p + slope * norm(d - u * p) / sqrt(1 - slope * slope),
                       0., len[j]);
      V v = u * s - d;
      double l = norm(v), gap = l - r[j] - s * slope - R;
      if (gap < best) {
        best = gap;
        link = j;
        point = x[j] + u * s;
        normal = v * (1 / max(1e-12, l));
      }
    }
    return best;
  }
  struct Contact {
    V p{}, n{};
    int link = 0;
    double gap, diagonal, load;
    Q gradient, response;
  };

  // One normal penalty per lobe, sharing the same joint increment. Projected
  // coordinate descent solves the positive-definite normal compliance system.
  double compound(double h, double tau, V moment, double kc,
                  vector<Contact> &contacts) {
    Q dq, mob;
    for (int i = 0; i < D; ++i) {
      mob[i] = h / ((tau + h) * k[i]);
      dq[i] = mob[i] * (arm[i] * (i % 2 ? moment.y : moment.x) - k[i] * q[i]);
    }
    for (auto &c : contacts) {
      c.load = 0;
      c.diagonal = 1 / kc;
      for (int i = 0; i < 2 * c.link; ++i) {
        c.gradient[i] = dot(cross(axis[i], c.p - x[i / 2 + 1]), c.n);
        c.response[i] = mob[i] * c.gradient[i];
        c.diagonal += c.gradient[i] * c.response[i];
      }
    }
    for (int sweep = 0; sweep < 2048; ++sweep) {
      double err = 0;
      for (auto &c : contacts) {
        double residual = c.gap + c.load / kc;
        for (int i = 0; i < 2 * c.link; ++i)
          residual += c.gradient[i] * dq[i];
        const double change = max(-c.load, -residual / c.diagonal);
        err = max(err, abs(change));
        if (change == 0)
          continue;
        c.load += change;
        for (int i = 0; i < 2 * c.link; ++i)
          dq[i] += change * c.response[i];
      }
      if (err < 1.e-10) {
        for (int i = 0; i < D; ++i)
          q[i] += dq[i];
        double total = 0;
        for (auto &c : contacts)
          total += c.load;
        return total;
      }
    }
    return NAN; // surfaced as a Python error
  }
  // Normal compliance and optional viscous tangential drag at the contact.
  double step(double h, double tau, V moment, V point, V n, int j, double gap,
              double kc, double drag, double mu) {
    Q dq, gn, mob;
    double predicted = gap, C = 1 / kc;
    V J[D]{}, shift{};
    for (int i = 0; i < D; i++) {
      mob[i] = h / ((tau + h) * k[i]);
      dq[i] = mob[i] * (arm[i] * (i % 2 ? moment.y : moment.x) - k[i] * q[i]);
      if (i < 2 * j) {
        J[i] = cross(axis[i], point - x[i / 2 + 1]);
        shift = shift + J[i] * dq[i];
        gn[i] = dot(J[i], n);
        predicted += gn[i] * dq[i];
        C += gn[i] * gn[i] * mob[i];
      }
    }
    double f = max(0., -predicted / C);
    if (f > 0) {
      V force = n * f;
      if (drag > 0 && mu > 0) {
        V t = cross(n, abs(n.z) < .8 ? V{0, 0, 1} : V{1, 0, 0});
        t = t * (1 / norm(t));
        V b = cross(n, t);
        // Schur complement for two tangential directions and normal.
        double A = 0, B = 0, H = A, U = 0, W = 0;
        for (int i = 0; i < 2 * j; i++) {
          double a = dot(J[i], t), z = dot(J[i], b);
          A += mob[i] * a * a;
          B += mob[i] * a * z;
          H += mob[i] * z * z;
          U += mob[i] * a * gn[i];
          W += mob[i] * z * gn[i];
        }
        // Increase tangential mobility until the Coulomb cap is satisfied.
        // lambda = h / effective drag. Normal and tangent are coupled.
        auto feasible = [&](double lambda) {
          double det = (A + lambda) * (H + lambda) - B * B;
          auto solve = [&](double a, double z) {
            return t * ((a * (H + lambda) - z * B) / det) +
                   b * ((z * (A + lambda) - a * B) / det);
          };
          V v = solve(dot(shift, t), dot(shift, b)), w = solve(U, W),
            crossTerm = t * U + b * W;
          double normal =
              (dot(crossTerm, v) - predicted) / (C - dot(crossTerm, w));
          V resist = v + w * normal;
          if (normal <= 0 || norm(resist) > mu * normal)
            return false;
          force = n * normal - resist;
          f = normal;
          return true;
        };
        double lo = h / drag, hi = lo;
        if (!feasible(lo)) {
          while (!feasible(hi))
            hi *= 2;
          for (int k = 0; k < 22; k++) {
            double mid = .5 * (lo + hi);
            if (feasible(mid))
              hi = mid;
            else
              lo = mid;
          }
        }
      }
      for (int i = 0; i < 2 * j; i++)
        dq[i] += mob[i] * dot(J[i], force);
    }
    for (int i = 0; i < D; i++)
      q[i] += dq[i];
    return f;
  }
};
// The host projects gauge residuals and decodes events. Only the signed
// integrate-and-fire recurrence needs integer arithmetic.
enum Mode {
  Passive,
  MaxGauge,
  Rate,
  Proportional,
  Bipolar,
  Replay,
  Comparator,
  Smooth,
  Guarded,
  GuardedSmooth,
  CoincidentSensory = 23,
  AnySensory = 24
};
#include "circuits.h"
#include "fixed_reflex.h"
#include "network.h"
struct Reflex {
  Network net;
  Sensory sensor;
  Circuit circuit;
  int charge = 0; // normalized charge units (1000 = one threshold)
  double mid = 0, rate = 0, target = 0, release = 0;
  double update(int mode, double residual, double gain, double threshold,
                double decay, double slew, double replay, double alpha,
                double *trace, bool continuous, double boost) {
    if (mode == Guarded)
      mode = Bipolar;
    if (mode == GuardedSmooth)
      mode = Smooth;
    double drive = copysign(max(abs(residual) - threshold, 0.), residual);
    double event = 0;
    if (mode == CoincidentSensory || mode == AnySensory) {
      event = net.tick(drive * (1 + boost), 10, trace);
      if (net.exc[0] + net.exc[1] > 0)
        sensor.suppression = 1;
    } else if (mode >= Direct)
      event = circuit.tick(mode, drive, trace);
    else if (mode >= 10)
      event = net.tick(drive, mode, trace);
    if (mode == Smooth || mode == Bipolar || mode == MaxGauge) {
      charge = (218 * charge) / 256 + lround(1000 * drive);
      if (abs(charge) >= 1000) {
        event = copysign(1., charge);
        charge = 0;
      }
    }
    if (mode == Rate) {
      rate = .85 * rate + .15 * drive;
      event = rate;
    }
    if (mode == Comparator && abs(drive) >= .15)
      event = copysign(1., drive);
    if (mode == Replay)
      event = replay;
    target = (mode == Proportional || mode == Direct)
                 ? clamp(gain * drive, -12., 12.)
                 : clamp(decay * target + gain * event, -12., 12.);
    if (continuous)
      return event; // The follower runs on the mechanical clock below.
    if (mode == Smooth) {
      mid += alpha * (target - mid);
      release += clamp(alpha * (mid - release), -slew, slew);
    } else
      release += clamp(.18 * (target - release), -slew, slew);
    return event;
  }
};
// One output row per gauge tick. No obstacle state crosses the controller
// interface.
extern "C" void simulate_sensory(const double *geom, const double *par,
                                 const double *cal, const double *noise,
                                 double *out, double *trace, double *account,
                                 double *rhythm, unsigned char *events,
                                 double motor_tau, const double *balls,
                                 int count, double *samples, double *sensory,
                                 double strength) {
  double P = par[0], A = par[1], bias = par[2], kt = par[3], tau = par[4],
         E = par[5], kc = par[6], drag = par[7];
  int sub = par[8], mode = par[9], delay = par[10];
  double gain = par[11], threshold = par[12], decay = exp(-.01 / par[13]),
         slew = .01 * par[14], direction = par[15];
  V center{par[16], par[17], par[18]};
  double R = par[19], phase = par[20], lead = par[21], h = .01 / sub;
  const double a = motor_tau > 0 ? -expm1(-h / motor_tau) : 0;
  int T = lround(P * 100);
  // Two signed, linear rate units with opposite cross-couplings.
  // Initialize at the beginning of the warm-up. No reset at insertion.
  struct Rates {
    double x, y;
  };
  const bool recurrent = par[24] != 0;
  const double step = 2 * pi / (T * sub), c = cos(step), s = sin(step);
  const double cl = cos(lead), sl = sin(lead);
  Rates u{cos(phase - 3 * pi), sin(phase - 3 * pi)};
  std::optional<SpikeRing> ring;
  if (par[25])
    ring.emplace(phase, par[25]);
  std::vector<Rates> history(T);
  Body body(geom, E);
  vector<Body::Contact> contacts(count);
  Reflex reflex;
  SpiReflex four{};
  Six co, si, previous{};
  for (int i = 0; i < 6; i++) {
    co[i] = cos(pi * i / 3);
    si[i] = sin(pi * i / 3);
  }
  for (int t = -T; t < T; t++) {
    double *row = out + max(0, t) * 80;
    double positiveWork = 0, tensionDose = 0, onset = -1, peakAt = -1;
    double spike = 0, residual = 0, peak = 0, integral = 0, gapmin = 1e9,
           peakT = 0;
    if (t >= 0 && cal) {
      int idx = t - 1 - delay;
      auto projection = [&](int i, bool advanced) {
        if (!recurrent)
          return cos(phase + (advanced ? lead : 0.) +
                     2 * pi * ((idx + 1. - 1. / sub) / T - .5) - pi * i / 3);
        Rates v = history[idx];
        if (advanced)
          v = {cl * v.x - sl * v.y, sl * v.x + cl * v.y};
        return co[i] * v.x + si[i] * v.y;
      };
      if (idx >= 0 && mode == FixedFour) {
        int16_t error[6], weights[2][6];

        for (int i = 0; i < 6; i++) {
          double err =
              out[idx * 80 + i] - cal[idx * 80 + i] + noise[idx * 6 + i];
          error[i] = (int16_t)lround(clamp(err * 1000., -32768., 32767.));
          for (int j = 0; j < 2; j++)
            weights[j][i] = (int16_t)lround(16384 * projection(i, j == 1));
        }
        auto result = spi_tick(&four, error, weights);
        residual = result.projection * .001;
        reflex.release = result.payout_um * .001;
        for (int j = 0; j < 4; j++) {
          spike += .25 * result.spike[j];
          if (trace) {
            trace[64 * t + j] = result.spike[j];
            trace[64 * t + 32 + j] = four.v[j] * .001;
          }
        }
      } else if (idx >= 0) {
        Six error{};
        double radial = 0;
        for (int i = 0; i < 6; i++) {
          double err =
              out[idx * 80 + i] - cal[idx * 80 + i] + noise[idx * 6 + i];
          error[i] = err;
          if (mode == Guarded || mode == GuardedSmooth ||
              (mode >= 10 && mode != 14))
            radial += err * projection(i, false) / 3;
          if (mode != MaxGauge)
            residual += err * projection(i, true) / 3;
          else
            residual = max(residual, err);
        }
        if (radial * residual < 0)
          residual = radial;
        double boost = 0;
        if (mode == CoincidentSensory || mode == AnySensory)
          boost = strength * reflex.sensor.tick(
                                 error, sensory ? sensory + 12 * t : nullptr,
                                 mode == AnySensory);
        spike = reflex.update(mode, residual, gain, threshold, decay, slew,
                              noise[idx * 6], par[23],
                              trace ? trace + 64 * t : nullptr, a > 0, boost);
      }
    }
    for (int m = 0; m < sub; m++) {
      if (ring) {
        ring->tick(events && t >= 0 ? events + (t * sub + m) * SpikeRing::N
                                    : nullptr);
        u = {ring->x[ring->poles - 1], ring->y[ring->poles - 1]};
      } else if (!recurrent) {
        double angle = phase + 2 * pi * ((t + m / double(sub)) / T - .5);
        u = {cos(angle), sin(angle)};
      }
      double ca = u.x, sa = u.y;
      if (t >= 0 && m == sub - 1)
        history[t] = u;
      if (recurrent && !ring)
        u = {c * ca - s * sa, s * ca + c * sa};
      if (a > 0) {
        reflex.mid += a * (reflex.target - reflex.mid);
        reflex.release +=
            clamp(a * (reflex.mid - reflex.release), -slew / sub, slew / sub);
      }
      body.pose();
      V bend{}, moment{};
      for (int i = 0; i < D; i += 2) {
        bend.x += body.arm[i] * body.q[i];
        bend.y += body.arm[i + 1] * body.q[i + 1];
      }
      for (int i = 0; i < 6; i++) {
        double cosine = co[i] * ca + si[i] * sa;
        if (rhythm && t >= 0 && m == sub - 1) {
          rhythm[8 * t] = ca;
          rhythm[8 * t + 1] = sa;
          rhythm[8 * t + 2 + i] = cosine;
        }
        double extra = abs(reflex.release) * (1 - direction) +
                       reflex.release * direction * cosine;
        double tension = kt * max(0., bias + A * cosine - extra -
                                          co[i] * bend.x - si[i] * bend.y);
        if (account) {
          // Command jump at frozen pose, followed by the mechanical step.
          // Evaluate extension with BOTH commands at that same pose.
          double old =
              kt * max(0., previous[i] - co[i] * bend.x - si[i] * bend.y);
          positiveWork += max(0., (tension * tension - old * old) / (2 * kt));
          tensionDose += h * tension * tension;
          previous[i] = bias + A * cosine - extra;
        }
        if (m == sub - 1)
          row[i] = tension;
        moment.x += co[i] * tension;
        moment.y += si[i] * tension;
        peakT = max(peakT, tension);
      }
      V point{}, normal{};
      int j = 0;
      double gap = 1e9;
      if (t >= 0 && R > 0) {
        if (!count)
          gap = body.closest(center, R, point, normal, j);
        for (int b = 0; b < count; ++b) {
          const double *ball = balls + 4 * b;
          auto &contact = contacts[b];
          contact.gap = body.closest({ball[0], ball[1], ball[2]}, ball[3],
                                     contact.p, contact.n, contact.link);
          if (contact.gap < gap) {
            gap = contact.gap;
            point = contact.p;
            normal = contact.n;
            j = contact.link;
          }
        }
      }
      gapmin = min(gapmin, gap);
      if (m == sub - 1) {
        for (int i = 0; i <= N; i++) {
          row[6 + 3 * i] = body.x[i].x;
          row[7 + 3 * i] = body.x[i].y;
          row[8 + 3 * i] = body.x[i].z;
        }
        row[69] = j;
        row[70] = normal.x;
        row[71] = normal.y;
      }
      double force = count && t >= 0
                         ? body.compound(h, tau, moment, kc, contacts)
                         : body.step(h, tau, moment, point, normal, j, gap, kc,
                                     drag, par[22]);
      if (samples && t >= 0) {
        samples[2 * (t * sub + m)] = force;
        samples[2 * (t * sub + m) + 1] = reflex.release;
      }
      if (force > 0 && onset < 0)
        onset = m;
      if (force > peak)
        peakAt = m;
      peak = max(peak, force);
      integral += h * force;
    }
    if (account && t >= 0) {
      account[4 * t] = positiveWork; // N mm = mJ
      account[4 * t + 1] = tensionDose;
      account[4 * t + 2] = onset;
      account[4 * t + 3] = peakAt;
    }
    row[72] = gapmin;
    row[73] = peak;
    row[74] = integral;
    row[75] = reflex.release;
    row[76] = residual;
    row[77] = spike;
    row[78] = peakT;
    row[79] = reflex.charge;
  }
}

extern "C" void simulate_extended(const double *geom, const double *par,
                                  const double *cal, const double *noise,
                                  double *out, double *trace, double *account,
                                  double *rhythm, unsigned char *events,
                                  double motor_tau, const double *balls,
                                  int count, double *samples) {
  simulate_sensory(geom, par, cal, noise, out, trace, account, rhythm, events,
                   motor_tau, balls, count, samples, nullptr, 0.);
}

// Preserve the legacy nine-argument entry point for external replay clients.
extern "C" void simulate(const double *geom, const double *par,
                         const double *cal, const double *noise, double *out,
                         double *trace, double *account, double *rhythm,
                         unsigned char *events) {
  simulate_extended(geom, par, cal, noise, out, trace, account, rhythm, events,
                    0, nullptr, 0, nullptr);
}
