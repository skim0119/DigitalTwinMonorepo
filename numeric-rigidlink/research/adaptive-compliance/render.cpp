// Orthographic rendering of the swept-radius surface used by Body::closest.
// Input coordinates are in the camera frame (right, up, toward viewer), mm.
// A pixel ray along z intersects the envelope of a linearly tapered span or
// one of its spherical ends. Supersample silhouettes and use a depth buffer.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using std::max;
using std::min;
struct P {
  double x, y, z;
  P operator+(P v) const { return {x + v.x, y + v.y, z + v.z}; }
  P operator-(P v) const { return {x - v.x, y - v.y, z - v.z}; }
  P operator*(double f) const { return {f * x, f * y, f * z}; }
};
double dot(P u, P v) { return u.x * v.x + u.y * v.y + u.z * v.z; }
struct Hit {
  double depth = -1e6;
  P rgb{};
};
extern "C" void render(uint8_t *rgba, int stride, int width, int height,
                       double scale, double ox, double oy, const P *nodes,
                       const double *radii, const double *balls, int count,
                       const P *color) {
  // Axis-aligned bounds keep the work local to the arm.
  int w = width * 2, h = height * 2;
  scale *= 2;
  ox *= 2;
  oy *= 2;
  std::vector<Hit> buf(w * h);
  auto surface = [&](P a, P b, double r, double radius, P pigment,
                     int material) {
    double L = sqrt(dot(b - a, b - a));
    bool sphere = L == 0;
    P n = sphere ? P{} : (b - a) * (1 / L);
    double k = sphere ? 0 : (radius - r) / L;
    // Eliminate the station s from |p-sn|^2=(r+sk)^2
    // and (p-sn).n=-(r+sk)k, which gives a quadratic in depth.
    double A = 1 - k * k - n.z * n.z;
    if (A <= 1.e-10)
      return; // sphere caps cover an end-on span
    int x0 = max(0, (int)floor(ox + scale * min(a.x - r, b.x - radius)));
    int x1 = min(w, (int)ceil(ox + scale * max(a.x + r, b.x + radius)));
    int y0 = max(0, (int)floor(oy - scale * max(a.y + r, b.y + radius)));
    int y1 = min(h, (int)ceil(oy - scale * min(a.y - r, b.y - radius)));
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x) {
        double X = (x + .5 - ox) / scale - a.x, Y = (oy - y - .5) / scale - a.y;
        double m = n.x * X + n.y * Y;
        double B = n.z * (m + r * k);
        double C =
            (1 - k * k) * (X * X + Y * Y) - m * m - 2 * m * r * k - r * r;
        double det = B * B - A * C;
        if (det < 0)
          continue;
        double Z = (B + sqrt(det)) / A;
        Hit &hit = buf[y * w + x];
        if (a.z + Z <= hit.depth)
          continue;
        double s = (m + Z * n.z + r * k) / (1 - k * k);
        if (!sphere && (s < 0 || s > L))
          continue;
        P u = (P{X, Y, Z} - n * s) * (1 / (r + s * k));
        double lit = max(0., dot(u, {-.48, .57, .667}));
        double spec = max(0., dot(u, {-.263, .312, .913}));
        double rim = 1 - std::clamp(u.z, 0., 1.);
        double brightness = .50 + .53 * lit - .16 * rim;
        double glint = 94 * pow(spec, 32) + 27 * rim * rim + 14 * lit;
#ifdef PRESENTATION_LIGHT
        // Soft visibility toward the key light. Test the opposite object
        // along the light ray, using the tapered arm's interpolated radii.
        P light{-.48, .57, .667}, point{a.x + X, a.y + Y, a.z + Z};
        double visibility = 1;
        auto shadow = [&](P delta, double radius) {
          double t = dot(delta, light);
          if (t <= 0)
            return;
          P off = delta - light * t;
          double penumbra = 1.5 + .12 * t;
          double f = std::clamp(
              .5 + (sqrt(dot(off, off)) - radius) / (2 * penumbra), 0., 1.);
          visibility = min(visibility, f * f * (3 - 2 * f));
        };
        if (material == 0) {
          glint *= .16;
          for (int l = 0; l < count; l++) {
            auto row = balls + 4 * l;
            shadow(P{row[0], row[1], row[2]} - point, row[3]);
          }
        } else if (material == 1) {
          for (int j = 0; j < 20; j++) {
            P v = nodes[j] - point, e = nodes[j + 1] - nodes[j];
            P side = e - light * dot(e, light);
            double f =
                std::clamp(-dot(v, side) / max(1e-8, dot(side, side)), 0., 1.);
            shadow(v + e * f, radii[j] + f * (radii[j + 1] - radii[j]));
          }
        }
        brightness *= .55 + .45 * visibility;
        glint *= visibility;
#endif
        // Faint bands locate the simulated joints, without changing radii.
        if (material == 0) {
          double seam = sphere ? 0 : min(s, L - s);
          if (seam < .36) {
            brightness *= .73;
            glint *= .7;
          } else if (seam < .80)
#ifdef PRESENTATION_LIGHT
            glint += 6;
#else
            glint += 33;
#endif
          if (count) {
            P point = {a.x + X, a.y + Y, a.z + Z};
            double gap = 1e9;
            for (int l = 0; l < count; ++l) {
              const auto row = balls + 4 * l;
              P d = point - P{row[0], row[1], row[2]};
              gap = min(gap, sqrt(dot(d, d)) - row[3]);
            }
            brightness *= 1 - .38 * exp(-max(0., gap) * .23);
          }
        }
        hit = {a.z + Z, pigment * brightness + P{glint, glint, glint}};
      }
  };
  for (int j = 0; j < 20; ++j) {
    surface(nodes[j], nodes[j + 1], radii[j], radii[j + 1], *color, 0);
    surface(nodes[j + 1], nodes[j + 1], radii[j + 1], radii[j + 1], *color, 0);
  }
  for (int l = 0; l < count; ++l) {
    const auto row = balls + 4 * l;
    P center{row[0], row[1], row[2]};
    surface(center, center, row[3], row[3], {255, 172, 38}, 1);
  }
  // The mounting collar is a visual marker on the fixed first span.
  P d = nodes[1] * (1 / sqrt(dot(nodes[1], nodes[1])));
  const P dark{48, 68, 85}, metal{155, 174, 182};
  surface(d * (-4), d * 10, 22, 22, dark, 2);
  surface(d * 5, d * 7, 22.1, 22.1, metal, 2);
  // Flat cap facing the camera. The view looks down the fixed first span.
  P a = d * (-4);
  for (int y = 0; y < min(h, int(oy + scale * 24)); y++) {
    for (int x = max(0, int(ox - scale * 23)); x < min(w, int(ox + scale * 23));
         x++) {
      P v{(x + .5 - ox) / scale - a.x, (oy - y - .5) / scale - a.y, 0};
      v.z = -dot(v, d) / d.z;
      double r = sqrt(dot(v, v));
      Hit &hit = buf[y * w + x];
      if (r <= 22 && hit.depth < a.z + v.z)
        hit = {a.z + v.z,
               (r > 21 || (r > 16 && r < 17)) ? metal : P{81, 103, 117}};
    }
  }
  for (int y = 0; y < height; y++)
    for (int x = 0; x < width; x++) {
      int t = 2 * y * w + 2 * x;
      if (buf[t].depth == -1e6 && buf[t + 1].depth == -1e6 &&
          buf[t + w].depth == -1e6 && buf[t + w + 1].depth == -1e6)
        continue;
      uint8_t *p = rgba + stride * y + 4 * x;
      P sum{};
      for (int i : {t, t + 1, t + w, t + w + 1}) {
        P col = buf[i].depth == -1e6
                    ? P{double(p[0]), double(p[1]), double(p[2])}
                    : buf[i].rgb;
        sum = sum + col;
      }
      int i = 0;
      for (double c : {sum.x, sum.y, sum.z})
        p[i++] = static_cast<uint8_t>(std::clamp(c * .25 + .5, 0., 255.));
    }
}
