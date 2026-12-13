// Reuse the exact study circuit, including both motor filters.
#include "../adaptive-compliance/arm.cpp"
struct Loop {
  SpikeRing ring;
  Reflex ctrl;
  double xy[600][2]{};
  Loop(double phase) : ring(phase, 4) {}
};
extern "C" void *init_loop(double phase) { return new Loop(phase); }
extern "C" void destroy_loop(Loop *l) { delete l; }
extern "C" void control(Loop *l, int k, int mode, double *error, double *out) {
  auto &f = l->ctrl;
  int t = k / 4;
  if (mode && k >= 8 && k % 4 == 0) {
    Six e;
    double r = 0, b = 0, x = l->xy[t - 2][0], y = l->xy[t - 2][1];
    for (int i = 0; i < 6; i++) {
      e[i] = error[i];
      double c = cos(pi * i / 3), s = sin(pi * i / 3);
      r += e[i] * (c * x + s * y) / 3;
      b += e[i] *
           (c * (cos(.6) * x - sin(.6) * y) + s * (sin(.6) * x + cos(.6) * y)) /
           3;
    }
    double boost = mode == 23 ? 3 * f.sensor.tick(e, nullptr, false) : 0;
    f.update(mode, r * b < 0 ? r : b, 1.8, .04, exp(-.01 / .38), .6, 0, .1,
             nullptr, true, boost);
  }
  l->ring.tick(nullptr);
  double x = l->ring.x[3], y = l->ring.y[3];
  if (k >= 0) {
    l->xy[t][0] = x;
    l->xy[t][1] = y;
  }
  double a = -expm1(-.0025 / .05);
  f.mid += a * (f.target - f.mid);
  f.release += clamp(a * (f.mid - f.release), -.15, .15);
  for (int i = 0; i < 6; i++) {
    double c = cos(pi * i / 3) * x + sin(pi * i / 3) * y;
    out[i] = 2 + 13 * c - .5 * (abs(f.release) + f.release * c);
  }
  out[6] = f.release;
}
