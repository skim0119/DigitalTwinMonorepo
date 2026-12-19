// 100 Hz spiking reflex. Each channel owns one afferent, E and I cell.
// Only filtered binary spikes connect channels. Tendon k reads only E_k.
struct LocalEI {
  Sensory sensor;
  Six epsc{}, ipsc{}, ve{}, vi{}, prev{}, target{}, mid{}, payout{};
  static double fire(double &v, double drive) {
    v = max(0., .8 * v + drive);
    if (v < 1.)
      return 0;
    v = 0;
    return 1;
  }
  void tick(const double *err, const double *par, double *trace) {
    Six input;
    for (int i = 0; i < 6; i++)
      input[i] = par[3] ? abs(err[i]) : max(0., err[i]);
    // Retain the established deadband, leak, threshold and refractory time.
    // No use of the global coincidence output.
    sensor.tick(input, nullptr, false);
    for (int i = 0; i < 6; i++) {
      trace[i] = sensor.recent[i] == 5;
      epsc[i] = .55 * epsc[i] + trace[i];
      trace[12 + i] = fire(vi[i], prev[i] * 1.1);
      ipsc[i] = .7 * ipsc[i] + trace[12 + i];
    }
    for (int i = 0; i < 6; i++) {
      double lateral = ipsc[(i + 5) % 6] + ipsc[(i + 1) % 6];
      trace[6 + i] = prev[i] = fire(ve[i], 1.1 * epsc[i] - par[2] * lateral);
      target[i] = min(12., exp(-.01 / par[1]) * target[i] + par[0] * prev[i]);
    }
  }
  void follow() {
    const double a = -expm1(-.0025 / .05);
    for (int i = 0; i < 6; i++) {
      mid[i] += a * (target[i] - mid[i]);
      payout[i] += clamp(a * (mid[i] - payout[i]), -.15, .15);
    }
  }
};
