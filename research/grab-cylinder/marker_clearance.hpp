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
};
constexpr int N = 19;
struct Pose { V p; Q q; };
// Offline accessory screening only. Pose translations come from the twin in m.
// Clip sphere covers and obstacle dimensions below use mm.
struct Ball {
  V p;
  double r;
};

// Distance to a bounding cylinder, with cheap rejection outside the current
// search radius. Only the sign matters for overlaps.
inline double clip_gap(V d, V axis, double radius, double half, double limit) {
  double z = d.dot(axis), h = abs(z) - half;
  if (h >= limit)
    return limit;
  double r2 = max(0., d.dot(d) - z * z);
  if (r2 >= (radius + limit) * (radius + limit))
    return limit;
  double r = sqrt(r2) - radius;
  return h > 0 && r > 0 ? sqrt(h * h + r * r) : max(h, r);
}

// Target: center, axis, radius, half length, then the 20 link radii.
extern "C" double mount_gap(const Pose *poses, int frames, int link,
                            const Ball *balls, int count, const double *target,
                            double threshold, const double *guards) {
  const V center{target[0], target[1], target[2]},
      axis{target[3], target[4], target[5]};
  double best = 8.;
  for (int t = 0; t < frames; ++t, poses += N + 1) {
    const Pose &p = poses[link];
    V x = p.p * 1000.;
    V up[N + 1], mid[N + 1];
    for (int j = 0; j <= N; ++j) {
      up[j] = poses[j].q.rot({0, 0, 1});
      V end = poses[j].p * 1000., start = j ? poses[j - 1].p * 1000. : V{};
      double length = (start - end).norm();
      mid[j] = end + up[j] * min(length - .58 * target[8 + j], .5 * length);
    }
    for (int i = 0; i < count; ++i) {
      const Ball &b = balls[i];
      V a = x + p.q.rot(b.p);
      if (guards) {
        // R20 mount and free-tip marker envelopes: radius, axial min, max.
        V d = a - center;
        double h = d.dot(axis), radial = sqrt(max(0., d.dot(d) - h * h));
        for (int k : {0, 3}) {
          double gap = max(radial - guards[k],
                           max(guards[k + 1] - h, h - guards[k + 2]));
          best = min(best, gap - b.r);
        }
        if (best < threshold)
          return best;
      }
      best = min(best,
                 clip_gap(a - center, axis, target[6], target[7], best + b.r) -
                     b.r);
      if (best < threshold)
        return best;
      for (int j = 0; j <= N; ++j) {
        if (j == link)
          continue; // intentional interference fit on its own seat
        V d = a - mid[j];
        double r = target[8 + j], reach = 1.16 * r + best + b.r;
        if (d.dot(d) >= reach * reach)
          continue;
        // Supporting planes of the four-ring hull in cylinder_contact.py. The maximum
        // plane distance is a lower bound on external Euclidean distance.
        double gap = clip_gap(d, up[j], r, .58 * r, best + b.r);
        if (gap >= best + b.r)
          continue;
        double z = d.dot(up[j]), radial = sqrt(max(0., d.dot(d) - z * z));
        constexpr double slope = (1 - .046 * .62 - .21) / .13;
        gap = max(gap, (radial - .21 * r - slope * (z + .58 * r)) /
                           sqrt(1 + slope * slope));
        constexpr double top = .78 / .41;
        gap =
            max(gap, (radial - r + top * (z - .17 * r)) / sqrt(1 + top * top));
        best = min(best, gap - b.r);
        if (best < threshold)
          return best;
      }
    }
  }
  return best;
}

extern "C" bool mount_pair(const Pose *poses, int frames, int u, const Ball *a,
                           int n, int v, const Ball *b, int m, double margin) {
  for (int t = 0; t < frames; ++t, poses += N + 1) {
    Q inv = poses[v].q.inv(), rot = inv * poses[u].q;
    V delta = inv.rot((poses[u].p - poses[v].p) * 1000.);
    for (int i = 0; i < n; ++i) {
      V c = delta + rot.rot(a[i].p);
      for (int j = 0; j < m; ++j) {
        double r = a[i].r + b[j].r + margin;
        // First four spheres are the actual reflectors, enlarged for clock
        // error.
        if (i < 4 && j < 4)
          r = max(r, 15. + a[i].r + b[j].r);
        V d = c - b[j].p;
        if (d.dot(d) < r * r)
          return false;
      }
    }
  }
  return true;
}
