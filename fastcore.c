/* The fast brain's step loop in C, for Android, where numba can't run.
   A line-for-line port of _advance and _simulate in fastbrain.py; fastbrain.py loads it with ctypes
   only when numba is missing. Constants come from fastbrain.py through fc_init. */
#include <stdint.h>
#include <math.h>

static double EM, EG, K, V_TH, W_STIM, KMAX, TAU_S, TAU_M;
static int64_t DELAY, NKT;
static const double *EMK, *EGK;
static uint64_t rng = 0x9E3779B97F4A7C15ull;

void fc_init(double em, double eg, double k, double v_th, double w_stim, double kmax, double tau_s, double tau_m,
             int64_t delay, const double *emk, const double *egk, int64_t nkt) {
    EM = em; EG = eg; K = k; V_TH = v_th; W_STIM = w_stim; KMAX = kmax; TAU_S = tau_s; TAU_M = tau_m;
    DELAY = delay; EMK = emk; EGK = egk; NKT = nkt;
}

void fc_seed(int64_t seed) { rng = (uint64_t)seed * 0x9E3779B97F4A7C15ull + 1; }

static double uniform(void) {                     /* xorshift64*: [0, 1) */
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return (double)((rng * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}

static void advance(int64_t i, int64_t n, double *u, double *g, double *a, double ea, double tau_a,
                    const int64_t *last, const int64_t *rfc, int64_t *tupd) {
    int64_t start = tupd[i];
    if (last[i] + rfc[i] > start) start = last[i] + rfc[i];
    int64_t k = n + 1 - start;
    if (k > 0 && (u[i] != 0.0 || g[i] != 0.0 || a[i] != 0.0)) {
        double em = k < NKT ? EMK[k] : pow(EM, (double)k);
        double eg = k < NKT ? EGK[k] : pow(EG, (double)k);
        double ui = u[i] * em + g[i] * (TAU_S / (TAU_S - TAU_M) * (eg - em));
        if (a[i] != 0.0) {
            double eak = pow(ea, (double)k);
            ui -= a[i] * (tau_a / (tau_a - TAU_M)) * (eak - em);
            a[i] *= eak;
        }
        u[i] = ui;
        g[i] *= eg;
    }
    tupd[i] = n + 1;
}

int64_t fc_simulate(int64_t steps, int64_t step0, double *u, double *g, double *a, double ea, double ka, double tau_a,
                    double ainc, int64_t *last, const int64_t *rfc, int64_t *tupd, const int64_t *ptr, const int32_t *post,
                    const double *w, const double *gain, const int64_t *targets, int64_t ntargets, const double *p,
                    int64_t *A, int64_t na, uint8_t *active, int64_t *ring, int64_t n_neurons, int64_t *ring_len,
                    int64_t *spk, int64_t *counts) {
    for (int64_t s = 0; s < steps; s++) {
        int64_t n = step0 + s, slot = n % DELAY, ns = 0, m = 0;
        for (int64_t k = 0; k < na; k++) {                       /* step the neurons that could fire */
            int64_t i = A[k];
            if (n - last[i] >= rfc[i]) {
                double gi = g[i];
                u[i] = u[i] * EM + gi * K - a[i] * ka;
                g[i] = gi * EG;
                a[i] *= ea;
                if (u[i] > V_TH) { spk[ns++] = i; A[m++] = i; continue; }
            }
            if (u[i] + KMAX * (g[i] > 0.0 ? g[i] : 0.0) >= V_TH - 1e-6) A[m++] = i;
            else { active[i] = 0; tupd[i] = n + 1; }               /* can't fire without new input: sleep */
        }
        na = m;
        for (int64_t k = 0; k < ntargets; k++) {                 /* Poisson drive lands this step */
            if (p[k] > 0.0 && uniform() < p[k]) {
                int64_t i = targets[k];
                if (!active[i]) advance(i, n, u, g, a, ea, tau_a, last, rfc, tupd);
                u[i] += W_STIM;
                if (!active[i]) { active[i] = 1; A[na++] = i; }
            }
        }
        int64_t *row = ring + slot * n_neurons;
        for (int64_t k = 0; k < ring_len[slot]; k++) {           /* spikes from 1.8 ms ago arrive */
            int64_t j = row[k];
            for (int64_t q = ptr[j]; q < ptr[j + 1]; q++) {
                int64_t i = post[q];
                if (n - last[i] >= rfc[i]) {                     /* refractory neurons ignore input */
                    if (!active[i]) advance(i, n, u, g, a, ea, tau_a, last, rfc, tupd);
                    double x = w[q];
                    g[i] += x * (x > 0.0 ? gain[0] : gain[1]);
                    if (!active[i] && u[i] + KMAX * (g[i] > 0.0 ? g[i] : 0.0) >= V_TH - 1e-6) {
                        active[i] = 1; A[na++] = i;
                    }
                }
            }
        }
        for (int64_t k = 0; k < ns; k++) row[k] = spk[k];
        ring_len[slot] = ns;
        for (int64_t k = 0; k < ns; k++) {                       /* reset */
            int64_t i = spk[k];
            u[i] = 0.0; g[i] = 0.0; last[i] = n; a[i] += ainc; counts[i]++;
        }
    }
    return na;
}
