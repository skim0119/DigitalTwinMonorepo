#ifndef SPIROB_FIXED_REFLEX_H
#define SPIROB_FIXED_REFLEX_H
#include <stdint.h>

/* Signed four-cell policy at 100 Hz. Caller supplies the six aligned tension
 * residuals (mN) and precomputed cosines for the MEASUREMENT phase (Q14).
 * row 0 = radial, row 1 = advanced by 0.6 rad. Zero-initialize once per run.
 * The host is responsible for calibration, phase, timing and motor control.
 * No dynamic allocation, transcendental calls or floating-point math here. */
typedef struct {
  int16_t v[4];      /* after reset: magnitude below threshold */
  int16_t target, y; /* micrometres */
} SpiReflex;

typedef struct {
  int32_t projection;
  int8_t spike[4];
  int16_t payout_um;
} SpiDecision;

static inline int32_t spi_clip(int32_t x, int32_t limit) {
  return x > limit ? limit : (x < -limit ? -limit : x);
}

static inline SpiDecision spi_tick(SpiReflex *state, const int16_t error[6],
                                   const int16_t weights[2][6]) {
  SpiDecision decision = {0, {0, 0, 0, 0}, 0};
  int32_t r[2];
  for (int j = 0; j < 2; ++j) {
    int64_t dot = 0;
    for (int i = 0; i < 6; ++i)
      dot += (int64_t)error[i] * weights[j][i];
    r[j] = (int32_t)((dot + (dot >= 0 ? 24576 : -24576)) / 49152);
  }
  int32_t selected =
      ((r[0] < 0 && r[1] > 0) || (r[0] > 0 && r[1] < 0)) ? r[0] : r[1];
  decision.projection = selected;
  int32_t drive = selected - spi_clip(selected, 80);
  int32_t sum = 0;
  for (int j = 0; j < 4; ++j) {
    int32_t q = 218 * (int32_t)state->v[j] / 256 + drive, theta = 650 + 220 * j;
    int s = (q >= theta) - (q <= -theta);
    decision.spike[j] = (int8_t)s;
    state->v[j] = s ? 0 : (int16_t)q;
    sum += s;
  }
  state->target =
      (int16_t)spi_clip(246 * (int32_t)state->target / 256 + 178 * sum, 12000);
  int32_t delta = 46 * ((int32_t)state->target - state->y) / 256;
  state->y = (int16_t)(state->y + spi_clip(delta, 600));
  decision.payout_um = state->y;
  return decision;
}
#endif
