/* Standalone C99 smoke and saturation tests, without the arm simulator. */
#include "fixed_reflex.h"
#include <assert.h>
#include <stddef.h>

int main(void) {
  SpiReflex s = {0};
  assert(sizeof(s) == 12);
  const int16_t input[6] = {800, 400, -400, -800, -400, 400};
  const int16_t weights[2][6] = {{16384, 8192, -8192, -16384, -8192, 8192},
                                 {16384, 8192, -8192, -16384, -8192, 8192}};
  SpiDecision d = spi_tick(&s, input, weights);
  assert(d.projection == 800 && d.spike[0] == 1 && d.spike[1] == 0 &&
         d.payout_um == 31);
  const int16_t high[6] = {32767, 32767, -32768, -32768, -32768, 32767};
  const int16_t low[6] = {-32768, -32768, 32767, 32767, 32767, -32768};
  for (int i = 0; i < 400; i++) {
    int y = s.y;
    d = spi_tick(&s, i < 200 ? high : low, weights);
    assert(s.y <= 12000 && s.y >= -12000 && s.y - y <= 600 && s.y - y >= -600);
    assert(d.spike[3] == (i < 200 ? 1 : -1));
    if (i == 199)
      assert(s.target == 12000);
  }
  assert(s.target == -12000);
}
