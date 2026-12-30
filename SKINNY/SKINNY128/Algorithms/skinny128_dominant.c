/*
 * SKINNY128: truncated differentials ranked by the probability of their dominant
 * characteristic (Pdom/Pr), with the total probability Pa of the retained pairs (binary128).
 * Build: gcc -O3 -std=gnu11 -fopenmp skinny128_dominant.c -lquadmath -lm -o skinny128_dominant
 * Run:   ./skinny128_dominant [rounds] [input_limit]   (defaults: ROUNDS, all 65535 inputs)
 * rounds is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <limits.h>
#include <quadmath.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 10
#endif
#define S 65536u
#define TOP 40
#define MAX_OUT_PER_IN 8

static const int input_indices[4][4] = {
    {0, 7, 10, 13},
    {1, 4, 11, 14},
    {2, 5, 8, 15},
    {3, 6, 9, 12}};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static __float128 rule_prob[16][MAX_OUT_PER_IN];
static uint16_t perm[S], unpack[S];
static __float128 w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];

typedef struct {
    __float128 score, pdom, pr;
    uint16_t in, out;
} best_t;

typedef struct {
    best_t v[TOP];
    int n;
} top_t;

static void add_rule(int a, int b, __float128 p)
{
    int k = rule_count[a]++;
    if (k >= MAX_OUT_PER_IN) {
        fprintf(stderr, "Too many rules\n");
        exit(1);
    }
    rule_out_mask[a][k] = (uint8_t)b;
    rule_prob[a][k] = p;
}

static void verify_and_normalize_rules(void)
{
    for (int m = 0; m < 16; m++) {
        if (!rule_count[m]) {
            fprintf(stderr, "Missing mask %X\n", m);
            exit(1);
        }
        __float128 sum = 0;
        for (int k = 0; k < rule_count[m]; k++)
            sum += rule_prob[m][k];
        if (fabsq(sum - 1.0Q) > 1e-28Q) {
            fprintf(stderr, "WARNING: mask %X sums to %.17g; normalizing\n", m, (double)sum);
            if (sum <= 0)
                exit(1);
            for (int k = 0; k < rule_count[m]; k++)
                rule_prob[m][k] /= sum;
        }
    }
}

/* Column transitions of Table A2 (row: input mask, entries: output mask and probability). */
static void init_rules(void)
{
    const __float128 q = 255.0Q, t = 254.0Q;

    memset(rule_count, 0, sizeof(rule_count));
    add_rule(0, 0, 1);
    add_rule(1, 8, 1);
    add_rule(2, 11, 1);
    add_rule(3, 3, 1 / q);
    add_rule(3, 11, t / q);
    add_rule(4, 2, 1);
    add_rule(5, 10, 1);
    add_rule(6, 9, 1 / q);
    add_rule(6, 11, t / q);
    add_rule(7, 1, 1 / (q * q));
    add_rule(7, 3, t / (q * q));
    add_rule(7, 9, t / (q * q));
    add_rule(7, 11, t * t / (q * q));
    add_rule(8, 13, 1);
    add_rule(9, 5, 1 / q);
    add_rule(9, 13, t / q);
    add_rule(10, 6, 1 / q);
    add_rule(10, 15, t / q);
    add_rule(11, 7, t / (q * q));
    add_rule(11, 14, 1 / q);
    add_rule(11, 15, t * t / (q * q));
    add_rule(12, 15, 1);
    add_rule(13, 7, 1 / q);
    add_rule(13, 15, t / q);
    add_rule(14, 4, 1 / (q * q));
    add_rule(14, 6, t / (q * q));
    add_rule(14, 13, t / (q * q));
    add_rule(14, 15, t * t / (q * q));
    add_rule(15, 5, t / (q * q * q));
    add_rule(15, 7, t * t / (q * q * q));
    add_rule(15, 12, 1 / (q * q));
    add_rule(15, 13, t * t / (q * q * q));
    add_rule(15, 14, t / (q * q));
    add_rule(15, 15, t * t * t / (q * q * q));
    verify_and_normalize_rules();
}

static uint16_t pack_after_sr(uint16_t mask)
{
    uint16_t packed = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (mask & (1u << (15 - input_indices[c][r])))
                packed |= (uint16_t)(1u << (4 * c + 3 - r));
    return packed;
}

static uint16_t unpack_after_mc(uint16_t packed)
{
    uint16_t mask = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (packed & (1u << (4 * c + 3 - r)))
                mask |= (uint16_t)(1u << (15 - (4 * r + c)));
    return mask;
}

static void init(void)
{
    const __float128 random_denominator = ldexpq(1.0Q, 128) - 1.0Q;

    init_rules();
    for (int a = 0; a < 16; a++)
        for (int k = 0; k < rule_count[a]; k++)
            w[a][rule_out_mask[a][k]] += rule_prob[a][k];
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            if (w[a][b] > 0)
                outs[a][counts[a]++] = (uint8_t)b;

    for (unsigned m = 0; m < S; m++) {
        perm[m] = pack_after_sr((uint16_t)m);
        unpack[m] = unpack_after_mc((uint16_t)m);
        __float128 num = 1.0Q;
        for (int j = 0; j < __builtin_popcount(m); j++)
            num *= 255.0Q;
        pr[m] = num / random_denominator;
    }
}

/* sum = 0: maximum over characteristics; sum = 1: total probability. */
static void column(const __float128 *src, __float128 *dst, int c, int sum)
{
    unsigned shift = 4 * c;

    for (unsigned base = 0; base < S; base += 16u << shift) {
        for (unsigned off = 0; off < (1u << shift); off++) {
            __float128 v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                __float128 x = src[base + off + (a << shift)];
                if (x == 0)
                    continue;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    __float128 candidate = x * w[a][b];
                    if (sum)
                        v[b] += candidate;
                    else if (candidate > v[b])
                        v[b] = candidate;
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

static void round_step(__float128 *d, __float128 *t, int sum)
{
    for (unsigned m = 0; m < S; m++)
        t[perm[m]] = d[m];
    column(t, d, 0, sum);
    column(d, t, 1, sum);
    column(t, d, 2, sum);
    column(d, t, 3, sum);
    for (unsigned m = 0; m < S; m++)
        d[unpack[m]] = t[m];
}

static int better(best_t a, best_t b)
{
    if (a.score != b.score)
        return a.score > b.score;
    if (a.in != b.in)
        return a.in < b.in;
    return a.out < b.out;
}

static void offer(top_t *t, best_t x)
{
    if (t->n == TOP && !better(x, t->v[TOP - 1]))
        return;
    int pos = t->n;
    if (pos == TOP)
        pos--;
    else
        t->n++;
    while (pos > 0 && better(x, t->v[pos - 1])) {
        t->v[pos] = t->v[pos - 1];
        pos--;
    }
    t->v[pos] = x;
}

static double seconds(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

static long parse(const char *s, long lo, long hi)
{
    char *end;

    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < lo || v > hi) {
        fprintf(stderr, "Invalid argument: %s (expected %ld..%ld)\n", s, lo, hi);
        exit(1);
    }
    return v;
}

int main(int argc, char **argv)
{
    if (argc > 3) {
        fprintf(stderr, "Usage: %s [rounds] [input_limit]\n", argv[0]);
        return 1;
    }
    int rounds = argc > 1 ? (int)parse(argv[1], 1, INT_MAX) : ROUNDS;
    unsigned limit = argc > 2 ? (unsigned)parse(argv[2], 1, 65535) : 65535u;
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

    double start = seconds();
    unsigned completed = 0;
    fprintf(stderr, "SKINNY-128: %d rounds; inputs 1..%u; outputs 1..65535; threads %d; ranking Pdom/Pr.\n",
            rounds, limit, threads);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        __float128 *d = calloc(S, sizeof(*d)), *tmp = malloc(S * sizeof(*tmp));
        if (!d || !tmp) {
            fprintf(stderr, "Allocation failed\n");
            exit(2);
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (unsigned in = 1; in <= limit; in++) {
            memset(d, 0, S * sizeof(*d));
            d[in] = 1;
            for (int r = 0; r < rounds; r++)
                round_step(d, tmp, 0);
            for (unsigned out = 1; out < S; out++) {
                if (d[out] == 0)
                    continue;
                best_t x = {d[out] / pr[out], d[out], pr[out], (uint16_t)in, (uint16_t)out};
                offer(&local[tid], x);
            }
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
            {
                ++completed;
                if (completed % 4096 == 0 || completed == limit)
                    fprintf(stderr, "Completed %u / %u inputs; %.1f seconds elapsed\n",
                            completed, limit, seconds() - start);
            }
        }
        free(d);
        free(tmp);
    }

    top_t all = {0};
    for (int t = 0; t < threads; t++)
        for (int i = 0; i < local[t].n; i++)
            offer(&all, local[t].v[i]);

    printf("\nSKINNY128 dominant characteristic search%s\n", limit == 65535 ? "" : " (partial)");
    printf("rounds: %d; inputs: %u; outputs per input: 65535\n", rounds, limit);
    printf("TOP %d individual mask pairs ranked by Pdom/Pr\n\n", all.n);
    printf("Rank Input  Output HW_in HW_out log2(Pa) log2(Pdom) log2(Pr) Pa/Pr Pdom/Pr\n");

    __float128 *sum = calloc(S, sizeof(*sum)), *work = malloc(S * sizeof(*work));
    if (!sum || !work) {
        fprintf(stderr, "Allocation failed\n");
        free(sum);
        free(work);
        free(local);
        return 2;
    }
    __float128 pa[TOP] = {0};
    for (int i = 0; i < all.n; i++) {
        int seen = 0;
        for (int j = 0; j < i; j++)
            if (all.v[j].in == all.v[i].in) {
                seen = 1;
                break;
            }
        if (seen)
            continue;
        memset(sum, 0, S * sizeof(*sum));
        sum[all.v[i].in] = 1;
        for (int r = 0; r < rounds; r++)
            round_step(sum, work, 1);
        for (int j = i; j < all.n; j++)
            if (all.v[j].in == all.v[i].in)
                pa[j] = sum[all.v[j].out];
    }
    free(sum);
    free(work);

    for (int i = 0; i < all.n; i++) {
        best_t x = all.v[i];
        char a[128], b[128], c[128], d[128], e[128];
        quadmath_snprintf(d, sizeof(d), "%.26Qf", log2q(pa[i]));
        quadmath_snprintf(e, sizeof(e), "%.34Qf", pa[i] / x.pr);
        quadmath_snprintf(a, sizeof(a), "%.26Qf", log2q(x.pdom));
        quadmath_snprintf(b, sizeof(b), "%.26Qf", log2q(x.pr));
        quadmath_snprintf(c, sizeof(c), "%.34Qf", x.score);
        printf("%4d 0x%04X 0x%04X %5d %6d %s %s %s %s %s\n", i + 1, x.in, x.out,
               __builtin_popcount((unsigned)x.in), __builtin_popcount((unsigned)x.out), d, a, b, e, c);
    }
    if (all.n) {
        char ratio[128];
        quadmath_snprintf(ratio, sizeof(ratio), "%.34Qf", all.v[0].score);
        printf("\nMAX Pdom/Pr = %s\nInput = 0x%04X; Output = 0x%04X\n", ratio, all.v[0].in, all.v[0].out);
        quadmath_snprintf(ratio, sizeof(ratio), "%.34Qf", pa[0] / all.v[0].pr);
        printf("Pa/Pr for the same pair = %s\n", ratio);
        printf("Computed maximum %s 1 (%s search).\n",
               all.v[0].score < 1 ? "<" : all.v[0].score > 1 ? ">" : "=", limit == 65535 ? "full" : "partial");
    }
    printf("Elapsed seconds: %.3f\n", seconds() - start);
    puts("NOTE: max-product activity-pattern model; binary128 numerical result, not an interval proof.");

    free(local);
    return 0;
}
