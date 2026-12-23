// Offscreen orthographic rendering of surfaces of revolution. Coordinates
// are in camera-space mm with +Z toward the viewer. No graphics context.
#include <algorithm>
#include <cmath>
#include <vector>

using namespace std;
struct V {
  float x, y, z;
  V operator+(V v) const { return {x + v.x, y + v.y, z + v.z}; }
  V operator-(V v) const { return {x - v.x, y - v.y, z - v.z}; }
  V operator*(float a) const { return {x * a, y * a, z * a}; }
  float dot(V v) const { return x * v.x + y * v.y + z * v.z; }
  V cross(V v) const {
    return {y * v.z - z * v.y, z * v.x - x * v.z, x * v.y - y * v.x};
  }
  V unit() const { return *this * (1.f / sqrtf(max(1.e-12f, dot(*this)))); }
};
struct Surface {
  V a, b;
  float r, s;
  V rgb;
};
struct Color {
  unsigned char r, g, b;
};
static_assert(sizeof(Surface) == 11 * sizeof(float));
static float sat(float x) { return clamp(x, 0.f, 1.f); }
static float gloss(float x) {
  x = sat(x);
  x *= x;
  x *= x;
  x *= x;
  x *= x;
  return x * x;
}
static Color color(V c) {
  return {(unsigned char)clamp(c.x, 0.f, 255.f),
          (unsigned char)clamp(c.y, 0.f, 255.f),
          (unsigned char)clamp(c.z, 0.f, 255.f)};
}
struct Studio {
  int w, h;
  float scale;
  vector<float> depth;
  Color *pixels;
  const V sun = V{-.52, -.81, .56}.unit(), shine = V{-.52, -.81, 1.56}.unit(),
          rim = V{.85, -.3, .35}.unit();
  V pixel(V v) const { return v * scale + V{w * .5f - .5f, h * .5f - .5f, 0}; }
  void triangle(V a, V b, V c, V na, V nb, V nc, V rgb) {
    auto e = b - a, f = c - a;
    float det = e.x * f.y - e.y * f.x;
    if (fabsf(det) < 1.e-6f)
      return;
    int x0 = max(0, (int)ceilf(min({a.x, b.x, c.x}))),
        x1 = min(w - 1, (int)floorf(max({a.x, b.x, c.x})));
    int y0 = max(0, (int)ceilf(min({a.y, b.y, c.y}))),
        y1 = min(h - 1, (int)floorf(max({a.y, b.y, c.y})));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float u = ((x - a.x) * f.y - (y - a.y) * f.x) / det;
        float v = ((y - a.y) * e.x - (x - a.x) * e.y) / det;
        if (u < -.0001f || v < -.0001f || u + v > 1.0001f)
          continue;
        float z = a.z + u * e.z + v * f.z;
        int k = y * w + x;
        if (z < depth[k])
          continue;
        depth[k] = z;
        V n = (na + (nb - na) * u + (nc - na) * v).unit();
        if (n.z < 0)
          n = n * (-1);
        float d = n.dot(sun);
        float l = .50f + .47f * sat(d + .06f) + .11f * n.z - .05f * n.y;
        float spec = 42 * gloss(n.dot(shine)) + 32 * gloss(n.dot(rim)) +
                     24 * gloss(1 - .55f * n.z);
        pixels[k] = color(rgb * l + V{spec, spec + 2, spec + 5} +
                          V{6, 11, 19} * sat(n.x));
      }
  }
  void paint(Surface item) {
    auto [a, b, r, s, rgb] = item;
    V direction = b - a;
    float length = sqrtf(direction.dot(direction));
    if (length < 1e-7f)
      return;
    V axis = direction * (1 / length);
    V u = axis.cross(abs(axis.z) < .8f ? V{0, 0, 1} : V{1, 0, 0}).unit();
    V v = axis.cross(u);
    int steps = clamp((int)ceilf(10 * sqrtf(max(r, s) * scale)), 12, 192);
    V x = pixel(a + u * r), y = pixel(b + u * s),
      n = u * length + axis * (r - s);
    for (int i = 1; i <= steps; i++) {
      float angle = i * (6.28318530718f / steps);
      V radial = i == steps ? u : u * cosf(angle) + v * sinf(angle);
      auto xx = pixel(a + radial * r), yy = pixel(b + radial * s);
      V nn = radial * length + axis * (r - s);
      triangle(x, xx, y, n, nn, n, rgb);
      triangle(y, xx, yy, n, nn, nn, rgb);
      x = xx;
      y = yy;
      n = nn;
    }
  }
  void finish() {
    // Four physical radii keep crevice shading consistent through zooms.
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        int k = y * w + x;
        float z = depth[k];
        if (z < -1.e7f)
          continue;
        float occlusion = 0;
        for (float radius : {.5f, 1.5f, 4.f, 10.f}) {
          int count = max(1, (int)roundf(radius * scale));
          for (int j = -1; j <= 1; j++)
            for (int i = -1; i <= 1; i++)
              if (i || j) {
                int tx = x + i * count, ty = y + j * count;
                if (tx < 0 || ty < 0 || tx >= w || ty >= h)
                  continue;
                float dz = depth[ty * w + tx] - z;
                if (dz > count * .6f)
                  occlusion += sat(.65f * (dz / count - .6f)) *
                               sat(1 - dz / (scale * 35));
              }
        }
        auto p = pixels[k];
        pixels[k] = color(V{float(p.r), float(p.g), float(p.b)} *
                          (1 - .032f * occlusion));
      }
  }
};
extern "C" void studio(Color *im, int w, int h, float scale,
                       const Surface *items, int n) {
  Studio target{w, h, scale, vector<float>(w * h, -1.e8f), im};
  for (int i = 0; i < n; i++)
    target.paint(items[i]);
  target.finish();
}
