/*
 * Midori64: truncated differentials with the largest |Pa/Pr - 1| (double precision),
 * counting the multiply-add updates of the probability propagation.
 * Build: gcc -O3 -march=native -std=gnu11 -fopenmp midori64_cost_count.c -lm -o midori64_cost_count
 * ROUNDS is the number of rounds with MixColumns (r-round Midori64: ROUNDS = r - 1).
 * Pattern encoding: cell i corresponds to bit 15 - i.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 7
#endif
#define S 65536u
#define TOP 40
#define EPS 1e-10L

static const uint8_t dest[16] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};

static uint16_t perm[S];
static double w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];

typedef struct {
    long double score;
    double pa, pr;
    uint16_t in, out;
    uint64_t count;
} best_t;

typedef struct {
    best_t v[TOP];
    int n;
    long double cutoff;
} top_t;

static double pij(int i, int j)
{
    const double q = 1.0 / 15.0, q2 = q * q, q3 = q2 * q;

    if (i == 0 && j == 0)
        return 1;
    if (j > i)
        return 0;
    switch (i) {
    case 4:
        switch (j) {
        case 0: return 1 - 4 * q + 10 * q2 - 6 * q3;
        case 1: return q - 4 * q2 + 3 * q3;
        case 2: return q2 - q3;
        default: return 0;
        }
    case 3:
        switch (j) {
        case 0: return 1 - 4 * q + 3 * q2;
        case 1: return q - q2;
        case 3: return q2;
        default: return 0;
        }
    case 2:
        switch (j) {
        case 0: return 1 - q;
        case 2: return q;
        default: return 0;
        }
    case 1:
        return j == 1 ? 1 : 0;
    default:
        return j == 0 ? 1 : 0;
    }
}

static void init(void)
{
    for (unsigned a = 0; a < 16; a++) {
        int i = __builtin_popcount(a);
        if (i == 0) {
            w[a][0] = 1;
        } else if (i == 1) {
            w[a][15 ^ a] = pij(1, 1);
        } else if (i == 2) {
            w[a][15] = pij(2, 0);
            w[a][a] = pij(2, 2);
        } else {
            for (int j = 0; j <= i; j++) {
                double p = pij(i, j);
                if (p == 0)
                    continue;
                if (j == i) {
                    w[a][15 ^ a] += p;
                    continue;
                }
                for (unsigned passive = 0; passive < 16; passive++)
                    if (__builtin_popcount(passive) == j)
                        w[a][15 ^ passive] += p;
            }
        }
        for (unsigned b = 0; b < 16; b++)
            if (w[a][b] != 0)
                outs[a][counts[a]++] = (uint8_t)b;
    }

    for (unsigned m = 0; m < S; m++) {
        unsigned p = 0;
        for (int i = 0; i < 16; i++)
            if (m & (1u << (15 - dest[i])))
                p |= 1u << (15 - i);
        perm[m] = (uint16_t)p;
        int k = __builtin_popcount(m);
        pr[m] = pow(15.0 / 16.0, k) * pow(1.0 / 16.0, 16 - k) / (1.0 - 0x1p-64);
    }
}

static void column(const double *src, double *dst, int c, uint64_t *updates)
{
    unsigned shift = 4 * c;

    for (unsigned base = 0; base < S; base += 16u << shift) {
        for (unsigned off = 0; off < (1u << shift); off++) {
            double v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                double x = src[base + off + (a << shift)];
                if (x == 0)
                    continue;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    v[b] += x * w[a][b];
                    (*updates)++;
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

static void round_step(double *d, double *t, uint64_t *updates)
{
    for (unsigned m = 0; m < S; m++)
        t[perm[m]] = d[m];
    column(t, d, 0, updates);
    column(d, t, 1, updates);
    column(t, d, 2, updates);
    column(d, t, 3, updates);
    memcpy(d, t, S * sizeof(double));
}

static void offer(top_t *t, uint16_t in, uint16_t out, double pa, double rand, uint64_t mult)
{
    if (pa <= 0 || rand <= 0)
        return;

    long double ratio = (long double)pa / (long double)rand;
    long double score = fabsl(ratio - 1.0L);
    if (t->n == TOP && score < t->v[t->n - 1].score - EPS)
        return;
    for (int i = 0; i < t->n; i++) {
        if (fabsl(score - t->v[i].score) <= EPS) {
            t->v[i].count += mult;
            return;
        }
    }

    int pos = 0;
    while (pos < t->n && t->v[pos].score > score)
        pos++;
    if (pos >= TOP)
        return;
    if (t->n < TOP)
        t->n++;
    for (int i = t->n - 1; i > pos; i--)
        t->v[i] = t->v[i - 1];
    t->v[pos] = (best_t){score, pa, rand, in, out, mult};
}

static void merge(top_t *a, const top_t *b)
{
    for (int i = 0; i < b->n; i++)
        offer(a, b->v[i].in, b->v[i].out, b->v[i].pa, b->v[i].pr, b->v[i].count);
}

static double seconds(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

int main(void)
{
    const long rounds = ROUNDS;
    const unsigned limit = 65535u;

    if (rounds < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }

    init();

    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    top_t *local = calloc((size_t)threads, sizeof(*local));
    if (!local) {
        perror("calloc");
        return 1;
    }
    uint64_t *thread_updates = calloc((size_t)threads, sizeof(*thread_updates));
    if (!thread_updates) {
        perror("calloc counters");
        free(local);
        return 1;
    }

    double start = seconds();
    fprintf(stderr, "%ld rounds; inputs 1..%u; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
            rounds, limit, threads);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *d = calloc(S, sizeof(double)), *tmp = malloc(S * sizeof(double));
        if (!d || !tmp) {
            fprintf(stderr, "Memory allocation failed\n");
            exit(2);
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (unsigned in = 1; in <= limit; in++) {
            memset(d, 0, S * sizeof(double));
            d[in] = 1;
            for (int r = 0; r < rounds; r++)
                round_step(d, tmp, &thread_updates[tid]);
            for (unsigned out = 1; out < S; out++)
                offer(&local[tid], (uint16_t)in, (uint16_t)out, d[out], pr[out], 1);

            if (in % 4096 == 0) {
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
                fprintf(stderr, "Completed input %u / %u; %.1f seconds elapsed\n",
                        in, limit, seconds() - start);
            }
        }
        free(d);
        free(tmp);
    }

    top_t all = {0};
    for (int t = 0; t < threads; t++)
        merge(&all, &local[t]);

    printf("\nMidori64, %ld rounds, %u nonzero inputs, 65535 nonzero outputs\n", rounds, limit);
    printf("%-4s %-8s %-8s %-17s %-17s %-16s %-10s\n",
           "Rank", "Input", "Output", "log2(Pa)", "log2(Pr)", "Pa/Pr", "Multiplicity");
    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        printf("%-4d 0x%04X   0x%04X   %17.10f %17.10f %16.10f %-10llu\n",
               i + 1, v->in, v->out, (double)log2l(v->pa), (double)log2l(v->pr),
               (double)((long double)v->pa / (long double)v->pr), (unsigned long long)v->count);
    }

    uint64_t total_updates = 0;
    for (int t = 0; t < threads; t++)
        total_updates += thread_updates[t];
    printf("DP multiply-add updates: %llu\n", (unsigned long long)total_updates);
    printf("DP arithmetic operations (2 per update): %llu\n", (unsigned long long)(2 * total_updates));
    printf("log2(DP updates): %.10f\n", total_updates ? log2((double)total_updates) : -INFINITY);
    printf("log2(DP arithmetic operations): %.10f\n", total_updates ? log2((double)total_updates) + 1.0 : -INFINITY);
    printf("Elapsed seconds: %.3f\n", seconds() - start);
    puts("Absolute (Pa/Pr - 1) biases grouped with tolerance 1e-10; a representative mask pair is printed.");

    free(thread_updates);
    free(local);
    return 0;
}
