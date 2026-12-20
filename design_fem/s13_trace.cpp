// Rasterize the variable-width paths in a bed-aligned frame, one slice per
// layer. Flags 1 = body, 2 = support or brim, 4 = air reachable from inlet, 8 =
// island visit, 16 = virtual plug used only for the air flood.
#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>
using namespace std;

extern "C" int audit(unsigned char *b, int U, int V, int H, double dx,
                     double *paths, int n, double scale, int seed,
                     double *stats, int support_gap) {
  int B = U * V;
  for (int i = 0; i < n; ++i, paths += 7) {
    double x = paths[0], y = paths[1], u = paths[2] - x, v = paths[3] - y;
    double l = u * u + v * v;
    int layer = lround(paths[4]), flag = paths[6] ? 2 : 1;
    double r = paths[5] * .5 * (flag == 1 ? scale : 1.);
    if (l < 1.e-12)
      continue;
    int xmin = floor((min(x, x + u) - r) / dx),
        xmax = ceil((max(x, x + u) + r) / dx);
    int ymin = floor((min(y, y + v) - r) / dx),
        ymax = ceil((max(y, y + v) + r) / dx);
    if (xmin < 1 || xmax >= U - 1 || ymin < 1 || ymax >= V - 1 || layer < 0 ||
        layer >= H)
      return -2;
    for (int j = ymin; j <= ymax; j++) {
      for (int k = xmin; k <= xmax; k++) {
        double a = k * dx - x, c = j * dx - y;
        double t = clamp((a * u + c * v) / l, 0., 1.);
        a -= u * t;
        c -= v * t;
        if (a * a + c * c <= r * r)
          b[layer * B + j * U + k] |= flag;
      }
    }
  }
  int dirs[] = {1, -1, U, -U, B, -B};
  if (scale == 1) {
    vector<int> q;
    for (int h = 1; h < H; h++) {
      for (int i = h * B; i < (h + 1) * B; i++) {
        if ((b[i] & 9) != 1)
          continue;
        q.clear();
        q.push_back(i);
        b[i] |= 8;
        bool attached = false;
        for (size_t j = 0; j < q.size(); j++) {
          int k = q[j];
          if (b[k - B] & 1)
            attached = true;
          for (int f = 1; !attached && f <= min(h, support_gap + 1); f++)
            if (b[k - f * B] & 2)
              attached = true;
          for (int d = 0; d < 4; d++) {
            int x = k + dirs[d];
            if ((b[x] & 9) == 1) {
              b[x] |= 8;
              q.push_back(x);
            }
          }
        }
        if (!attached) {
          stats[0]++;
          if (q.size() > stats[1]) {
            stats[1] = q.size();
            stats[2] = i;
          }
        }
      }
    }
  }
  if (b[seed] & 1)
    return -1;
  deque<int> q{seed};
  b[seed] |= 4;
  while (!q.empty()) {
    int x = q.front();
    q.pop_front();
    if (x % U == 0 || x % U == U - 1 || x % B / U == 0 || x % B / U == V - 1 ||
        x < B || x >= (H - 1) * B)
      return 1;
    if (b[x] & 2)
      stats[3]++;
    for (int d : dirs) {
      int j = x + d;
      if (!(b[j] & (1 | 4 | 16))) {
        b[j] |= 4;
        q.push_back(j);
      }
    }
  }
  return 0;
}
