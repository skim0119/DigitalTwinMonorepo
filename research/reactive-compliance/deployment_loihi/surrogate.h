// Hard LIF forward. During gradient probes only, replace a threshold by
// its affine surrogate anchored at the recorded hard pre-reset voltage.
struct TrainEI {
  Six vs{}, ve{}, vi{}, epsc{}, ipsc{}, prev{}, target{}, mid{}, payout{};
  int blank[6]{};
  double fire(double &v, double threshold, double *anchor, bool probe) {
    double z = v / threshold - 1;
    if (!probe)
      *anchor = z;
    double hard = *anchor >= 0;
    double slope = .5 / pow(1 + 4 * abs(*anchor), 2);
    if (hard)
      v = 0; // fixed reset and refractory masks for the tangent
    return hard + (probe ? slope * (z - *anchor) : 0.);
  }
  void tick(const double *err, const double *p, double *out, double *anchor,
            bool probe, bool direct) {
    for (int i = 0; i < 6; i++) {
      if (blank[i])
        --blank[i];
      else {
        vs[i] = .6 * vs[i] + max(0., err[i] - .09);
        out[i] = fire(vs[i], p[4], anchor + i, probe);
        if (anchor[i] >= 0)
          blank[i] = 4;
      }
      if (direct)
        continue;
      epsc[i] = .55 * epsc[i] + out[i];
      vi[i] = max(0., .8 * vi[i] + 1.1 * prev[i]);
      out[12 + i] = fire(vi[i], 1., anchor + 12 + i, probe);
      ipsc[i] = .7 * ipsc[i] + out[12 + i];
    }
    for (int i = 0; i < 6; i++) {
      double spike = out[i];
      if (!direct) {
        double lateral = ipsc[(i + 5) % 6] + ipsc[(i + 1) % 6];
        ve[i] = max(0., .8 * ve[i] + p[3] * epsc[i] - p[2] * lateral);
        spike = out[6 + i] = prev[i] = fire(ve[i], 1., anchor + 6 + i, probe);
      }
      target[i] = min(12., exp(-.01 / p[1]) * target[i] + p[0] * spike);
    }
  }
  void follow() {
    double a = -expm1(-.0025 / .05);
    for (int i = 0; i < 6; i++) {
      mid[i] += a * (target[i] - mid[i]);
      payout[i] += clamp(a * (mid[i] - payout[i]), -.15, .15);
    }
  }
};
