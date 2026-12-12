// Decoder inputs AFTER the common projection, gate and deadband.
// The amplitude of the filter input is calibrated only on development data.
enum Alternative {
  Direct = 16,
  Leaky,
  Schmitt,
  Ladder,
  FourCell,
  ThresholdRC,
  FixedFour
};
struct Circuit {
  double latch = 0;
  double v[4]{};
  double tick(int mode, double x, double *trace) {
    if (mode == Leaky)
      return x;
    if (mode == ThresholdRC) {
      v[0] = .85 * v[0] + x;
      return std::copysign(std::max(0., std::abs(v[0]) - .65), v[0]);
    }
    if (mode == Schmitt) {
      if (std::abs(x) >= .15)
        latch = std::copysign(1., x);
      else if (x * latch <= .075)
        latch = 0;
      return latch;
    }
    if (mode == Ladder) {
      // DC rheobase of the leaky cell with threshold theta is (1-.85)*theta.
      int count = 0;
      for (int j = 0; j < 12; j++)
        count += std::abs(x) >= .15 * (.65 + .06 * j);
      return std::copysign(count / 12., x);
    }
    if (mode == FourCell) {
      int sum = 0;
      for (int j = 0; j < 4; j++) {
        v[j] = .85 * v[j] + x;
        int event = 0;
        if (std::abs(v[j]) >= .65 + .22 * j) {
          event = v[j] > 0 ? 1 : -1;
          v[j] = 0;
        }
        sum += event;
        if (trace) {
          trace[j] = event;
          trace[j + 32] = v[j];
        }
      }
      return sum / 4.;
    }
    return 0;
  }
};
