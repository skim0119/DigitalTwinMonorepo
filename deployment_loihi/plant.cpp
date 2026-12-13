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
