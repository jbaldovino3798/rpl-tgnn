
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "modelo.h"

typedef struct { const int8_t *w; const float *s, *b; float e; uint8_t z; uint16_t m, n; } capa_t;

static uint8_t ent[ENT];
static float H_[N][H], A_[NE][H / 2], AG[4][N][H], Z_[N][5];
static uint16_t GI[N], GJ[N];

static void
lin(const capa_t *c, const float *x, float *y, int relu)
{
  for(int k = 0; k < c->m; k++) {
    float v = rintf(x[k] / c->e + c->z); ent[k] = v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v;
  }
  for(int r = 0; r < c->n; r++) {
    int32_t a = 0; uint32_t o = (uint32_t)r * c->m;
#if BITS == 8
    const int8_t *w = c->w + o;
    for(int k = 0; k < c->m; k++) { a += w[k] * ((int32_t)ent[k] - c->z); }
#else
    for(int k = 0; k < c->m; k++, o++) { int8_t b = c->w[o >> 1]; a += (o & 1 ? b >> 4 : (int8_t)(b << 4) >> 4) * ((int32_t)ent[k] - c->z); }
#endif
    float v = c->s[r] * c->e * a + c->b[r]; y[r] = relu && v < 0 ? 0 : v;
  }
}

static void
suave(float *x)
{
  float m = x[0], s = 0;
  for(int k = 1; k < 5; k++) { if(x[k] > m) { m = x[k]; } }
  for(int k = 0; k < 5; k++) { x[k] = expf(x[k] - m); s += x[k]; }
  for(int k = 0; k < 5; k++) { x[k] /= s; }
}

static void
vista(int n, const uint8_t *i, const uint8_t *j, const float x[N][T][F], float *p, float *q)
{
  static float t[5 * H], y[H]; float u[5];
  for(int v = 0; v < N; v++) {
    memset(H_[v], 0, sizeof(H_[v]));
    for(int k = 0; k < T; k++) { lin(&EN, x[v][k], y, 1); for(int c = 0; c < H; c++) { H_[v][c] += y[c] / T; } }
  }
  for(int l = 0; l < CAPAS; l++) {
    memset(AG, 0, sizeof(AG)); memset(GI, 0, sizeof(GI)); memset(GJ, 0, sizeof(GJ));
    for(int a = 0; a < n; a++) {
      memcpy(t, H_[i[a]], sizeof(H_[0])); memcpy(t + H, H_[j[a]], sizeof(H_[0])); memcpy(t + 2 * H, A_[a], sizeof(A_[0])); GI[i[a]]++; GJ[j[a]]++;
      for(int d = 0; d < 2; d++) {
        int v = d ? i[a] : j[a]; lin(&M_[l][d], t, y, 1);
        for(int c = 0; c < H; c++) { AG[2 * d][v][c] += y[c]; if(y[c] > AG[2 * d + 1][v][c]) { AG[2 * d + 1][v][c] = y[c]; } }
      }
    }
    for(int v = 0; v < N; v++) {
      float m = 0, s = 0; memcpy(t, H_[v], sizeof(H_[0]));
      for(int c = 0; c < H; c++) { t[H + c] = AG[0][v][c] / (GJ[v] ? GJ[v] : 1); t[2 * H + c] = AG[1][v][c]; t[3 * H + c] = AG[2][v][c] / (GI[v] ? GI[v] : 1); t[4 * H + c] = AG[3][v][c]; }
      lin(&U_[l], t, y, 1);
      for(int c = 0; c < H; c++) { y[c] += H_[v][c]; m += y[c] / H; }
      for(int c = 0; c < H; c++) { s += (y[c] - m) * (y[c] - m) / H; }
      s = 1 / sqrtf(s + 1e-5f);
      for(int c = 0; c < H; c++) { H_[v][c] = (y[c] - m) * s * LNW[l][c] + LNB[l][c]; }
    }
  }
  memset(t, 0, sizeof(t));
  for(int c = 0; c < H; c++) { t[H + c] = H_[0][c]; t[2 * H + c] = H_[0][c]; }
  for(int c = 0; c < 4; c++) { t[3 * H + c] = -INFINITY; }
  for(int v = 0; v < N; v++) {
    lin(&NO0, H_[v], y, 1); lin(&NO3, y, Z_[v], 0);
    for(int c = 0; c < H; c++) { t[c] += H_[v][c] / N; if(H_[v][c] > t[H + c]) { t[H + c] = H_[v][c]; } }
    for(int c = 0; v && c < 4; c++) { float d = Z_[v][c + 1] - Z_[v][0]; if(d > t[3 * H + c]) { t[3 * H + c] = d; } }
    suave(Z_[v]); q[v] += (1 - Z_[v][0]) / 2;
  }
  lin(&RE0, t, y, 1); lin(&RE3, y, u, 0); suave(u);
  for(int c = 0; c < 5; c++) { p[c] += u[c] / 2; }
}

void
decide(int n, const uint8_t *i, const uint8_t *j, const float x[N][T][F], const float e[][T][FE], float *p, float *q)
{
  float y[H / 2]; memset(p, 0, 5 * sizeof(float)); memset(q, 0, N * sizeof(float)); n = n > NE ? NE : n;
  for(int a = 0; a < n; a++) {
    memset(A_[a], 0, sizeof(A_[a]));
    for(int k = 0; k < T; k++) { lin(&EE, e[a][k], y, 1); for(int c = 0; c < H / 2; c++) { A_[a][c] += y[c] / T; } }
  }
  vista(n, i, j, x, p, q); vista(0, i, j, x, p, q);
}
