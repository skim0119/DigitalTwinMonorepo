// Use the existing rigid-link body and numerical controller directly.
// The FEM backend is never called. No serial or physical motor interfaces.
#include "../numeric-rigidlink/research/sofa-compliance/controller.cpp"
struct Plant {
  Body body;
  Loop driver{0};
  Plant(const double *geom) : body(geom, 1.) {}
};
extern "C" Plant *create_arm(double *geom) { return new Plant(geom); }
extern "C" void drop_arm(Plant *p) { delete p; }
extern "C" void advance(Plant *p, int tick, int mode, double *err, double *cmd,
                        double *sphere, double *out) {
  Body &b = p->body;
  if (mode >= 0) {
    // End-of-bin command held for one 10 ms client interval.
    for (int m = 0; m < 4; m++)
      control(&p->driver, 4 * tick + m, mode, err, cmd);
  }
  out[6] = 0;
  for (int m = 0; m < 4; m++) {
    b.pose();
    V bend{}, moment{}, point{}, normal{};
    for (int i = 0; i < D; i += 2) {
      bend.x += b.arm[i] * b.q[i];
      bend.y += b.arm[i + 1] * b.q[i + 1];
    }
    for (int i = 0; i < 6; i++) {
      double c = cos(pi * i / 3), s = sin(pi * i / 3);
      out[i] = 2 * max(0., cmd[i] - c * bend.x - s * bend.y);
      moment.x += c * out[i];
      moment.y += s * out[i];
    }
    int j = 0;
    double gap = sphere ? b.closest({sphere[0], sphere[1], sphere[2]}, 14.,
                                    point, normal, j)
                        : 1e9;
    double force =
        b.step(.0025, .08, moment, point, normal, j, gap, 5., 0., 0.);
    out[6] = max(out[6], force);
    out[7] = b.x[N].x;
    out[8] = b.x[N].y;
    out[9] = b.x[N].z;
  }
}

// Same projection and coincidence gate as mode 23, with external sensory spikes.
// Follow with advance(mode=0) to run the original CPG, filters and mechanics.
extern "C" void inject(Plant *p, int t, double *error, double *spikes) {
  if (t < 2) return;
  auto &f = p->driver.ctrl;
  auto &a = f.sensor;
  double r = 0, b = 0, x = p->driver.xy[t-2][0], y = p->driver.xy[t-2][1];
  int count = 0;
  bool any = false;
  for (int i = 0; i < 6; i++) {
    double c = cos(pi * i / 3), s = sin(pi * i / 3);
    r += error[i] * (c * x + s * y) / 3;
    b += error[i] * (c * (cos(.6)*x - sin(.6)*y) +
                     s * (sin(.6)*x + cos(.6)*y)) / 3;
    int &u = a.recent[i];
    if (u > 0) --u;
    if (spikes[i]) {
      u = 5;
      any = true;
    }
    count += u >= 3;
  }
  a.facilitation = any && count >= 2 ? 1. : .8 * a.facilitation;
  a.suppression *= .95;
  f.update(23, r*b < 0 ? r : b, 1.8, .04, exp(-.01/.38), .6, 0, .1,
           nullptr, true, 3 * (a.facilitation * (1 - a.suppression)));
}

// Pose sampled at the same substep as the reported tip.
extern "C" void shape(Plant *p, double *out) {
  for (int i = 0; i <= N; ++i) {
    V v = p->body.x[i];
    out[4*i] = v.x;
    out[4*i+1] = v.y;
    out[4*i+2] = v.z;
    out[4*i+3] = p->body.r[i];
  }
}

// Replay the warmed-up CPG on a copy. The autonomous ring has no reflex inputs.
extern "C" void movement(Plant *p, unsigned char *events, double *xy) {
  auto ring = p->driver.ring;
  for (int i = 0; i < 600; ++i) {
    for (int m = 0; m < 4; ++m)
      ring.tick(events + (4 * i + m) * SpikeRing::N);
    xy[2 * i] = ring.x[3];
    xy[2 * i + 1] = ring.y[3];
  }
}
