// Double-precision, fixed-geometry Case 13 rollout for derivative-free
// training. Compare against the independent JAX implementation using verify.py.
#include <algorithm>
#include <cmath>
#include <cstring>
using namespace std;
struct V {
  double x, y, z;
  V operator+(V a) const { return {x + a.x, y + a.y, z + a.z}; }
  V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
  V operator*(double s) const { return {x * s, y * s, z * s}; }
  double dot(V a) const { return x * a.x + y * a.y + z * a.z; }
  V cross(V a) const {
    return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x};
  }
  double norm() const { return sqrt(dot(*this)); }
  double bend() const { return sqrt(x * x + y * y); }
};
struct Q {
  V v;
  double w;
  Q inv() const { return {v * (-1), w}; }
  Q operator*(Q p) const {
    return {p.v * w + v * p.w + v.cross(p.v), w * p.w - v.dot(p.v)};
  }
  V rot(V p) const {
    V a = v.cross(p);
    return p + (a * w + v.cross(a)) * 2;
  }
  V logq() const {
    double s = v.norm();
    return v * (s < 1e-14 ? 2. : 2 * atan2(s, abs(w)) / s * (w < 0 ? -1 : 1));
  }
  Q unit() const {
    double r = 1. / sqrt(w * w + v.dot(v));
    return {v * r, w * r};
  }
};
Q expq(V a) {
  double r = a.norm() / 2;
  return {a * (r < 1e-13 ? 0.5 : 0.5 * sin(r) / r), cos(r)};
}
constexpr int N = 19;
struct Model {
  double len[N + 1], wt[N + 1], distal[N];
  V parent[N][6], child[N][6], k[N];
  double lever[N], fold[N], stop[N], aspect[N], memory[N];
  V yield[N], rate[N];
  double power[N];
  V invtau[2][N];
  double ratios[2], soft, spread, exponent, tau, fold_ratio, sliding;
};
struct Pose {
  V p;
  Q q;
};
struct Observation {
  Pose pose;
  double wp, wr;
};
struct Recording {
  Q init[N];
  Pose mount[2];
  double ix[2];
};
struct Row {
  double time, f[6];
  Observation obs[2];
};
struct Joint {
  Q q, ref;
  V strain, z[2], fr, direction;
  double peak, closure, mem, max_strain;
};
struct Settings {
  double high[6], low[6], start, end, preload, limit[N], spring[N][2], damping;
};
struct Network {
  double input[3][7], output[3][4];
};

inline double bounded(double x) { return x / sqrt(1. + x * x); }

// Shared local moduli. Use only material state before the constitutive update.
// The linear control differs by a single activation. Its logits are affine.
inline V moduli(const Network &net, bool nonlinear, const Joint &j, double bend,
                double station, double compression) {
  V z = (j.z[0] + j.z[1]) * 0.5;
  double projected = (z.x * j.strain.x + z.y * j.strain.y) / (bend + .01);
  double f[] = {2 * station - 1,          bounded((compression - 6.) / 12.),
                bounded(bend / .12),      bounded(j.max_strain / .12),
                bounded(projected / .04), bounded(z.bend() / .04)};
  double h[3], v[3];
  for (int k = 0; k < 3; ++k) {
    double u = net.input[k][6];
    for (int i = 0; i < 6; ++i)
      u += net.input[k][i] * f[i];
    h[k] = nonlinear ? tanh(u) : u;
  }
  for (int k = 0; k < 3; ++k) {
    double u = net.output[k][3];
    for (int i = 0; i < 3; ++i)
      u += net.output[k][i] * h[i];
    v[k] = bounded(u);
  }
  return {1. + .6 * v[0], 1. + .8 * v[1], 1. + .65 * v[2]};
}
static_assert(sizeof(Row) == 25 * 8);
static_assert(sizeof(Recording) == 92 * 8);
static_assert(sizeof(Network) == 33 * 8);
extern "C" size_t settings_size() { return sizeof(Settings); }
extern "C" size_t model_size() { return sizeof(Model); }
inline double plastic(double e, double y, double flow, double power) {
  return e > y ? min(e - y, flow * y * pow((e - y) / y, power)) : 0.;
}
extern "C" void run(const Model &c, const Recording &r, const Row *rows,
                    int count, const Settings &p, const Network &net, int mode,
                    double hz, double *out, Pose *trace) {
  double profile[N], len = 0;
  for (int i = 0; i < N; i++) {
    if (i)
      len += c.len[i];
    profile[i] = len;
  }
  for (double &u : profile)
    u /= len;
  Joint a[N] = {};
  V ends[N + 1];
  Q ori[N + 1];
  for (int i = 0; i < N; i++)
    a[i].q = a[i].ref = r.init[i];
  auto kin = [&]() {
    ori[0] = {{0, 0, 0}, 1};
    ends[0] = {0, 0, -c.len[0]};
    for (int i = 0; i < N; i++) {
      ori[i + 1] = ori[i] * a[i].q;
      ends[i + 1] = ends[i] + ori[i + 1].rot({0, 0, -c.len[i + 1]});
    }
  };
  kin();
  double sums[4] = {}, w[4] = {};
  const Row *prev = rows;
  for (int n = 0; n < count; n++) {
    const Row &row = rows[n];
    double delta = row.time - prev->time;
    int m = ceil(delta * hz);
    double dt = m ? delta / m : 0;
    for (int h = 1; h <= m; h++) {
      double f[6], peak = 0, blend = 0;
      for (int t = 0; t < 6; t++) {
        f[t] = prev->f[t] + (row.f[t] - prev->f[t]) * (double(h) / m);
        peak = max(peak, f[t]);
      }
      double u = clamp((peak - p.start) / (p.end - p.start), 0., 1.);
      blend = u * u * (3 - 2 * u);
      for (int t = 0; t < 6; ++t)
        f[t] *= (1 - blend) * p.low[t] + blend * p.high[t];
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
          V F = v * (f[t] / v.norm());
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
        V scale = mode ? moduli(net, mode == 2, j, rad, profile[i], compression)
                       : V{1, 1, 1};
        double y = c.yield[i].x * scale.z;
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
        double mem = c.memory[i] * scale.y;
        V k = c.k[i];
        double cx = 1 /
                    (k.x * (scale.x * (1 - loss) + p.damping / dt + A * mem)),
               cy = cx * k.x / k.y, cz = 1 / (k.z * (1 + p.damping / dt + B));
        double x =
            moment.x - k.x * (scale.x * (1 - loss) * e.x + mem * transient.x);
        double ynet =
            moment.y - k.y * (scale.x * (1 - loss) * e.y + mem * transient.y);
        double tor = moment.z - k.z * (e.z + transient.z);
        double bound = p.limit[i] *
                       sqrt(compression * compression + p.preload * p.preload);
        double ax = cx * p.spring[i][0], ay = cy * p.spring[i][1];
        V trial = {(j.fr.x + ax * x) / (1 + ax),
                   (j.fr.y + ay * ynet) / (1 + ay), 0};
        j.fr = trial * min(1., bound / max(trial.bend(), 1.e-15));
        double high = c.lever[i] * compression;
        double fx = high * (j.direction.x * x > 0 ? c.sliding : 1.);
        double fy = high * (j.direction.y * ynet > 0 ? c.sliding : 1.);
        V capped = {clamp(x, -fx, fx), clamp(ynet, -fy, fy), 0};
        j.direction = {x - capped.x, ynet - capped.y, 0};
        j.fr = j.fr * (1 - blend) + capped * blend;
        x -= j.fr.x;
        ynet -= j.fr.y;
        j.q = (j.q * expq({x * cx, ynet * cy, tor * cz})).unit();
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
      kin();
    }
    prev = &row;
    for (int b = 0; b < 2; b++) {
      int i = int(r.ix[b]);
      auto &ob = row.obs[b];
      Pose guess = {ends[i] * 1000 + ori[i].rot(r.mount[b].p),
                    ori[i] * r.mount[b].q};
      if (trace)
        trace[2 * n + b] = guess;
      V dp = guess.p - ob.pose.p;
      V dq = (guess.q.inv() * ob.pose.q).logq();
      sums[2 * b] += ob.wp * dp.dot(dp);
      sums[2 * b + 1] += ob.wr * dq.dot(dq);
      w[2 * b] += ob.wp;
      w[2 * b + 1] += ob.wr;
    }
  }
  for (int k = 0; k < 4; k++)
    out[k] = sqrt(sums[k] / w[k]) * (k % 2 ? 180. / 3.141592653589793 : 1.);
}
