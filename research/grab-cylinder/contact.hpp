// Linearized backward Euler in the 19 local joint frames. SI throughout.
// Include the twin's kinematics, state types and plastic flow function.
#include "../../numeric-rigidlink/solvers/vfp.cpp"
#include <array>

struct Cylinder {
  V center, axis;
  double radius, half, friction, stiffness;
  double r[N + 1];
};

struct Hit {
  V point, normal;
  double gap;
};

// Closest surface of a *finite*, flat-ended cylinder.
inline Hit distance_to(const Cylinder &c, V x) {
  V d = x - c.center;
  double z = d.dot(c.axis);
  V radial = d - c.axis * z;
  double r = radial.norm(), side = r - c.radius, cap = abs(z) - c.half;
  V n = radial * (1 / max(1.e-14, r)), a = c.axis * copysign(1., z);
  if (side > 0 && cap > 0) {
    double gap = sqrt(side * side + cap * cap);
    return {x, (n * side + a * cap) * (1 / gap), gap};
  }
  return side > cap ? Hit{x, n, side} : Hit{x, a, cap};
}

// Support of the convex hull of the very same rings as tapered_link_mesh.
// Minimize cylinder distance on the hull by successive supporting segments.
// Use the actual offset of the terminal cap, even though the last pitch is 0.4
// mm.
inline Hit closest(const Cylinder &c, int i, V center, V up, double half,
                   bool broad = true) {
  double r = c.r[i];
  center = center - up * max(0., .58 * r - half);
  Hit h = distance_to(c, center);
  if (broad && h.gap > 1.2 * r + .006)
    return h;
  constexpr double z[4] = {-.58, -.45, .17, .58},
                   rad[4] = {.21, 1 - .046 * .62, 1, .22};
  for (int j = 0; j < 14; j++) {
    V dir = h.normal * (-1);
    double axial = dir.dot(up);
    V lateral = dir - up * axial;
    double l = lateral.norm();
    int best = 0;
    for (int k = 1; k < 4; k++)
      if (axial * (z[k] - z[best]) + l * (rad[k] - rad[best]) > 0)
        best = k;
    V x = center + (up * z[best] + lateral * (rad[best] / max(l, 1.e-14))) * r;
    V step = x - h.point;
    if (step.dot(h.normal) > -1.e-7)
      break;
    // Distance along a segment is convex outside the target. Locate the
    // minimum by the sign of its directional derivative, including cap edges.
    auto end = distance_to(c, x);
    if (step.dot(end.normal) <= 0)
      h = end;
    else {
      double lo = 0, hi = 1;
      for (int k = 0; k < 12; k++) {
        double a = (lo + hi) * .5;
        if (step.dot(distance_to(c, h.point + step * a).normal) < 0)
          lo = a;
        else
          hi = a;
      }
      h = distance_to(c, h.point + step * ((lo + hi) * .5));
    }
  }
  return h;
}

constexpr int D = N * 3;
using Row = array<double, D>;
struct Mobility {
  Row diagonal;   // C, in rad/(N m)
  double L[D][D]; // lower Cholesky factor of C^-1 + J' M J / dt^2
  bool dynamic;

  void factor(const Model &m, const Cylinder &c, const V *ends, const Q *ori,
              const V *axes, const V *velocity, const V *omega, double dt,
              Row &rhs) {
    if (!dynamic)
      return;
    // Composite mass, first moment and inertia about the world origin.
    double mass = 0, inertia[3][3] = {};
    V first = {}, momentum = {}, angular = {};
    for (int i = N - 1; i >= 0; --i) {
      double dm = m.wt[i + 1] / (9.80665 * dt * dt), r = c.r[i + 1],
             len = m.len[i + 1];
      V center = (ends[i] + ends[i + 1]) * .5, up = ori[i + 1].rot({0, 0, 1});
      double I = dm * (r * r / 4 + len * len / 12), diff = dm * r * r * .5 - I;
      mass += dm;
      first = first + center * dm;
      V dp = velocity[i] * (dt * dm);
      momentum = momentum + dp;
      angular = angular + center.cross(dp) +
                (omega[i] * I + up * (diff * omega[i].dot(up))) * dt;
      double p[] = {center.x, center.y, center.z}, u[] = {up.x, up.y, up.z};
      for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++)
          inertia[j][k] += (j == k ? I + dm * center.dot(center) : 0) +
                           diff * u[j] * u[k] - dm * p[j] * p[k];
      for (int j = 3 * i; j < 3 * i + 3; j++) {
        V a = axes[j], v = ends[i].cross(a);
        rhs[j] += a.dot(angular) + v.dot(momentum);
        auto dot = [&](int k) {
          return inertia[k][0] * a.x + inertia[k][1] * a.y +
                 inertia[k][2] * a.z;
        };
        V moment = V{dot(0), dot(1), dot(2)} + first.cross(v);
        V linear = v * mass + a.cross(first);
        for (int k = 0; k <= j; k++)
          L[j][k] = axes[k].dot(moment + linear.cross(ends[k / 3]));
        L[j][j] += 1 / diagonal[j];
      }
    }
    // Store inverse pivots. Update trailing rows using contiguous row prefixes.
    for (int j = 0; j < D; j++) {
      for (int i = 0; i < j; i++) {
        double v = L[j][i];
        for (int k = 0; k < i; k++)
          v -= L[j][k] * L[i][k];
        L[j][i] = v * L[i][i];
      }
      double v = L[j][j];
      for (int k = 0; k < j; k++)
        v -= L[j][k] * L[j][k];
      L[j][j] = 1 / sqrt(v);
    }
  }

  Row solve(Row x) const {
    if (!dynamic) {
      for (int i = 0; i < D; i++)
        x[i] *= diagonal[i];
      return x;
    }
    for (int j = 0; j < D; j++) {
      double v = x[j];
      for (int k = 0; k < j; k++)
        v -= L[j][k] * x[k];
      x[j] = v * L[j][j];
    }
    for (int j = D - 1; j >= 0; j--) {
      x[j] *= L[j][j];
      for (int k = 0; k < j; k++)
        x[k] -= L[j][k] * x[j];
    }
    return x;
  }
};

struct Constraint {
  int link;
  double gap;
  Row J[3], response[3];
  double force[3], scale[3];
  double displacement(const Row &dq, int k) const {
    double d = 0;
    for (int j = 0; j < 3 * link; j++)
      d += J[k][j] * dq[j];
    return d;
  }
  void update(Row &dq, int k, double value) {
    double change = value - force[k];
    if (change != 0)
      for (int j = 0; j < D; j++)
        dq[j] += response[k][j] * change;
    force[k] = value;
  }
};

// Unilateral normal spring plus stick/slip Coulomb disk at each loaded link.
// This corrects joint increments before updating strain and Maxwell history.
inline void resolve(const Model &m, const Cylinder &c, const V *ends,
                    const Q *ori, const V *axes, const Mobility &H, Row &dq,
                    double *loads) {
  if (c.stiffness <= 0)
    return;
  Constraint all[N];
  int count = 0;
  for (int i = 1; i <= N; i++) {
    auto h = closest(c, i, (ends[i] + ends[i - 1]) * .5, ori[i].rot({0, 0, 1}),
                     m.len[i] * .5);
    if (h.gap > .004)
      continue;
    V n = h.normal, t = n.cross(abs(n.z) < .8 ? V{0, 0, 1} : V{1, 0, 0});
    t = t * (1 / max(1e-14, t.norm()));
    V dirs[] = {n, t, n.cross(t)};
    auto &b = all[count++];
    b.link = i;
    b.gap = h.gap;
    for (int k = 0; k < 3; k++) {
      b.J[k].fill(0.);
      for (int j = 0; j < 3 * i; j++)
        b.J[k][j] = axes[j].dot((h.point - ends[j / 3]).cross(dirs[k]));
      b.response[k] = H.solve(b.J[k]);
      b.force[k] = 0.;
      b.scale[k] = b.displacement(b.response[k], k);
    }
  }
  if (!count)
    return;
  double soft = 1 / c.stiffness;
  for (int it = 0; it < 48; it++) {
    double change = 0;
    for (int ix = 0; ix < count; ix++) {
      Constraint &b = all[it % 2 ? count - 1 - ix : ix];
      double df = -(b.gap + b.displacement(dq, 0) + soft * b.force[0]) /
                  (b.scale[0] + soft);
      double fn = max(0., b.force[0] + df);
      change = max(change, abs(fn - b.force[0]));
      b.update(dq, 0, fn);
      double rho = 1 / max(1.e-12, b.scale[1] + b.scale[2]);
      double x = b.force[1] - rho * b.displacement(dq, 1);
      double y = b.force[2] - rho * b.displacement(dq, 2);
      double scale =
          min(1., fn * c.friction / max(1.e-12, sqrt(x * x + y * y)));
      change = max(
          {change, abs(scale * x - b.force[1]), abs(scale * y - b.force[2])});
      b.update(dq, 1, scale * x);
      b.update(dq, 2, scale * y);
    }
    if (change < 1.e-5)
      break;
  }
  for (int i = 0; i < count; i++)
    loads[all[i].link] = all[i].force[0];
}
