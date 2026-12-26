
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "tam.h"
void decide(int, const uint8_t *, const uint8_t *, const float[N][T][F], const float[][T][FE], float *, float *);
int main(void)
{
  static float x[N][T][F], e[272][T][FE], p[5], q[N]; static uint8_t i[272], j[272]; int32_t n; double t = 0; long c = 0;
  while(fread(&n, 4, 1, stdin) == 1) {
    if(fread(x, sizeof(x), 1, stdin) != 1 || (n && (fread(i, n, 1, stdin) != 1 || fread(j, n, 1, stdin) != 1 || fread(e, sizeof(e[0]), n, stdin) != (size_t)n))) { return 1; }
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a); decide(n, i, j, x, e, p, q); clock_gettime(CLOCK_MONOTONIC, &b); t += (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6; c++;
    fwrite(p, sizeof(p), 1, stdout); fwrite(q, sizeof(q), 1, stdout);
  }
  fprintf(stderr, "%ld decisiones, %.4f ms por decision\n", c, t / c); return 0;
}
