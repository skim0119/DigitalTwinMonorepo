// Standalone numerical study. Uses the same controller and joint solver.
#include "plant.cpp"

#include "local_ei.h"
#include "surrogate.h"
extern "C" int path_trial_train(double *geom, double *weights, double *balls,
                                int count, double *baseline, double *noise,
                                double *rows, double *nodes,
                                unsigned char *events, double *loads,
                                const double *par, double *trace, int mode,
                                double *anchor, double *commands) {
  TrainEI trained;
  LocalEI local;
  Plant p(geom);
  auto &b = p.body;
  auto &l = p.driver;
  for (int j = 0; j < 120; j++) {
    l.ring.wx[j] = weights[2 * j];
    l.ring.wy[j] = weights[2 * j + 1];
  }
  vector<Body::Contact> contacts(count);
  for (int t = -600; t < 600; t++) {
    double scratch[19]{}, err[6]{}, cmd[7]{};
    double *row = t < 0 ? scratch : rows + 19 * t;
    if (t == 0) {
      double xy[1200];
      movement(&p, events, xy);
    }
    if (baseline && t >= 2)
      for (int i = 0; i < 6; i++) {
        int k = 19 * (t - 2) + i;
        err[i] = rows[k] - baseline[k] + noise[6 * (t - 2) + i];
      }
    if (mode && t >= 2)
      trained.tick(err, par, trace + 24 * t, anchor + 18 * t, mode == 2,
                   mode == 3);
    else if (par && t >= 2)
      local.tick(err, par, trace + 24 * t);
    for (int m = 0; m < 4; m++) {
      control(&l, 4 * t + m, baseline && !par ? 23 : 0, err, cmd);
      if (mode)
        trained.follow();
      else if (par)
        local.follow();
    }
    if (t >= 0)
      for (int i = 0; i < 6; i++) {
        if (par)
          cmd[i] -= mode ? trained.payout[i] : local.payout[i];
        commands[6 * t + i] = cmd[i];
        double c = cos(pi * i / 3) * l.xy[t][0] + sin(pi * i / 3) * l.xy[t][1];
        trace[24 * t + 18 + i] = 2 + 13 * c - cmd[i];
        if (!par)
          trace[24 * t + i] = l.ctrl.sensor.recent[i] == 5;
      }
    row[8] = cmd[6];
    for (int i = 0; i < 6; i++)
      row[9 + i] = t >= 0 ? trace[24 * t + i] : 0;
    for (int m = 0; m < 4; m++) {
      b.pose();
      V bend{}, moment{};
      for (int i = 0; i < D; i += 2) {
        bend.x += b.arm[i] * b.q[i];
        bend.y += b.arm[i + 1] * b.q[i + 1];
      }
      for (int i = 0; i < 6; i++) {
        double c = cos(pi * i / 3), s = sin(pi * i / 3);
        row[i] = 2 * max(0., cmd[i] - c * bend.x - s * bend.y);
        moment.x += c * row[i];
        moment.y += s * row[i];
      }
      if (t < 0) {
        b.step(.0025, .08, moment, {}, {}, 0, 1e9, 5., 0., 0.);
        continue;
      }
      for (int h = 0; h < count; h++) {
        auto &q = contacts[h];
        auto v = balls + 4 * h;
        q.gap = b.closest({v[0], v[1], v[2]}, v[3], q.p, q.n, q.link);
        if (!t && !m && q.gap <= 0)
          return 1;
      }
      double total = b.compound(.0025, .08, moment, 5., contacts);
      if (!isfinite(total))
        return 2;
      row[17] = max(row[17], total);
      for (int h = 0; h < count; h++) {
        loads[(4 * t + m) * count + h] = contacts[h].load;
        if (h >= 2)
          continue; // Legacy columns reserved for A and B.
        row[6 + h] = max(row[6 + h], contacts[h].load);
        row[15 + h] += .0025 * contacts[h].load;
      }
      if (total > 0)
        row[18] += .0025;
    }
    if (t >= 0)
      shape(&p, nodes + 84 * t);
  }
  return 0;
}
