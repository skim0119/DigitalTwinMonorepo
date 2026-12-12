// Two mirrored pools. Rates are fractions of the pool firing on the previous
// tick.
struct Network {
  double v[32]{}, adapt[24]{}, exc[2]{}, inh[2]{};
  double tick(double drive, int mode, double *trace) {
    double e[2]{}, i[2]{};
    for (int side = 0; side < 2; side++) {
      for (int j = 0; j < 16; j++) {
        bool principal = j < 12;
        int k = principal ? 12 * side + j : 24 + 4 * side + j - 12;
        double threshold = principal ? .65 + .06 * j : .35 + .15 * (j - 12);
        if (mode == 15)
          threshold = principal ? .98 : .575;
        double current =
            principal ? std::max(0., side ? -drive : drive) +
                            (mode == 13 ? 0. : .18 * exc[side]) -
                            (mode == 11 ? 0. : .55 * inh[1 - side]) - adapt[k]
                      : 1.5 * exc[side];
        v[k] = std::max(0., .85 * v[k] + current);
        bool fired = v[k] >= threshold;
        if (trace) {
          trace[k] = fired;
          trace[32 + k] = v[k];
        }
        if (fired)
          v[k] = 0;
        if (principal) {
          e[side] += fired / 12.;
          if (mode != 12)
            adapt[k] = .93 * adapt[k] + .075 * fired;
        } else
          i[side] += fired / 4.;
      }
    }
    for (int s = 0; s < 2; s++) {
      exc[s] = e[s];
      inh[s] = i[s];
    }
    return e[0] - e[1];
  }
};
