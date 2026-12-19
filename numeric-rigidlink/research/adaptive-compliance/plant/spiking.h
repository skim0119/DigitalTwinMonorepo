// 400 Hz LIF ring. Only binary emissions cross cell boundaries.
// Reset both synaptic current and membrane on emission.
struct SpikeRing {
  static constexpr int N = 120;
  int v[N]{}, current[N]{};
  unsigned char last[N]{};
  double wx[N], wy[N], x[4]{}, y[4]{};
  int poles;
  SpikeRing(double phase, int order) : poles(order) {
    last[0] = 1; // single startup pulse
    // Invert the discrete synaptic poles at the design fundamental.
    double w = 2 * pi / 2400, a = 1 + 63 * (1 - cos(w)), b = 63 * sin(w);
    double gain = 20 * pow(hypot(a, b), poles);
    for (int j = 0; j < N; j++) {
      double angle = phase - 3 * pi + 2 * pi * j / N + poles * atan2(b, a);
      wx[j] = gain * cos(angle);
      wy[j] = gain * sin(angle);
    }
  }
  void tick(unsigned char *record) {
    double dx = 0, dy = 0;
    unsigned char next[N];
    for (int j = 0; j < N; j++) {
      if (record)
        record[j] = last[j];
      dx += last[j] * wx[j];
      dy += last[j] * wy[j];
      current[j] = 63 * current[j] / 64 + 1024 * last[(j + N - 1) % N];
      v[j] = 31 * v[j] / 32 + current[j];
      next[j] = v[j] >= 12850;
      if (next[j])
        v[j] = current[j] = 0;
    }
    std::copy(next, next + N, last);
    for (int j = 0; j < poles; j++) {
      x[j] += (dx - x[j]) / 64;
      y[j] += (dy - y[j]) / 64;
      dx = x[j];
      dy = y[j];
    }
  }
};
