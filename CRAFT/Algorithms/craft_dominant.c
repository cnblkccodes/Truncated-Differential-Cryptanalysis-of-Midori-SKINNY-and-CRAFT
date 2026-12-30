/*
 * CRAFT: dominant characteristic probability Pdom and total probability Pa of truncated
 * differentials (binary128). The search ranks all differentials by Pdom/Pr and also prints Pa.
 * Build: gcc -O3 -march=native -std=gnu11 -fopenmp craft_dominant.c -lquadmath -lm -o craft_dominant
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * ROUNDS = n means n MixColumns and n - 1 PN layers (the last round has no PN).
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Single differential: add -DCHECK_PAIR_ONLY -DCHECK_INPUT=0x.... -DCHECK_OUTPUT=0x....
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <quadmath.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 16
#endif
#ifndef CHECK_INPUT
#define CHECK_INPUT 0x1C00
#endif
#ifndef CHECK_OUTPUT
#define CHECK_OUTPUT 0x0062
#endif
#define S 65536u
#define TOP 40
#define MAX_OUT_PER_IN 8

/* PN: output cell i takes input cell pn_source[i]. */
static const uint8_t pn_source[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static __float128 rule_prob[16][MAX_OUT_PER_IN];
static __float128 w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];
static uint16_t pack[S], unpack[S], perm[S], sym[S], reps[S], first[S];
static unsigned nc;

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

static void verify_rules(void)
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
            char b[100];
            quadmath_snprintf(b, sizeof(b), "%.30Qg", sum);
            fprintf(stderr, "Bad rule row %X, sum %s\n", m, b);
            exit(1);
        }
    }
}

/* Column transitions of Table A1 (row: input mask, entries: output mask and probability). */
static void init_rules(void)
{
    memset(rule_count, 0, sizeof(rule_count));
    add_rule(0, 0, 1);
    add_rule(1, 13, 1);
    add_rule(2, 10, 1);
    add_rule(3, 7, 1.0Q / 15);
    add_rule(3, 15, 14.0Q / 15);
    add_rule(4, 4, 1);
    add_rule(5, 9, 1.0Q / 15);
    add_rule(5, 13, 14.0Q / 15);
    add_rule(6, 14, 1);
    add_rule(7, 3, 1.0Q / 225);
    add_rule(7, 7, 14.0Q / 225);
    add_rule(7, 11, 14.0Q / 225);
    add_rule(7, 15, 196.0Q / 225);
    add_rule(8, 8, 1);
    add_rule(9, 5, 1.0Q / 15);
    add_rule(9, 13, 14.0Q / 15);
    add_rule(10, 2, 1.0Q / 15);
    add_rule(10, 10, 14.0Q / 15);
    add_rule(11, 7, 14.0Q / 225);
    add_rule(11, 15, 211.0Q / 225);
    add_rule(12, 12, 1);
    add_rule(13, 1, 1.0Q / 225);
    add_rule(13, 5, 14.0Q / 225);
    add_rule(13, 9, 14.0Q / 225);
    add_rule(13, 13, 196.0Q / 225);
    add_rule(14, 6, 1.0Q / 15);
    add_rule(14, 14, 14.0Q / 15);
    add_rule(15, 3, 14.0Q / 3375);
    add_rule(15, 7, 196.0Q / 3375);
    add_rule(15, 11, 211.0Q / 3375);
    add_rule(15, 15, 2954.0Q / 3375);
    verify_rules();
}

static uint16_t pack_columns(uint16_t mask)
{
    uint16_t p = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (mask & (1u << (15 - (4 * r + c))))
                p |= (uint16_t)(1u << (4 * c + 3 - r));
    return p;
}

static uint16_t unpack_columns(uint16_t p)
{
    uint16_t mask = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (p & (1u << (4 * c + 3 - r)))
                mask |= (uint16_t)(1u << (15 - (4 * r + c)));
    return mask;
}

static uint16_t apply_pn(uint16_t mask)
{
    uint16_t out = 0;
    for (int i = 0; i < 16; i++)
        if (mask & (1u << (15 - pn_source[i])))
            out |= (uint16_t)(1u << (15 - i));
    return out;
}

static void init(void)
{
    init_rules();
    for (int a = 0; a < 16; a++)
        for (int k = 0; k < rule_count[a]; k++)
            w[a][rule_out_mask[a][k]] += rule_prob[a][k];
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            if (w[a][b] > 0)
                outs[a][counts[a]++] = (uint8_t)b;

    for (unsigned m = 0; m < S; m++) {
        pack[m] = pack_columns((uint16_t)m);
        unpack[m] = unpack_columns((uint16_t)m);
        perm[m] = apply_pn((uint16_t)m);
        __float128 num = 1.0Q;
        for (int j = 0; j < __builtin_popcount(m); j++)
            num *= 15.0Q;
        pr[m] = num / 18446744073709551615.0Q;
    }
}

/* Input symmetry: the column swap c -> c XOR 2 commutes with MC and PN. */
static void init_sym(void)
{
    for (unsigned m = 0; m < S; m++)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                if (m & (1u << (15 - (4 * r + c))))
                    sym[m] |= (uint16_t)(1u << (15 - (4 * r + (c ^ 2))));
    for (unsigned m = 1; m < S; m++) {
        unsigned a = sym[m] < m ? sym[m] : m;
        if (!first[a]) {
            first[a] = (uint16_t)m;
            reps[nc++] = (uint16_t)m;
        }
    }
}

/* sum = 0: maximum over characteristics; sum = 1: total probability. */
static void column(const __float128 *src, __float128 *dst, int c, int sum)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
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

/* One round: MixColumns, then PN unless with_pn is 0. */
static void round_step(__float128 *d, __float128 *t, int sum, int with_pn)
{
    for (unsigned m = 0; m < S; m++)
        t[pack[m]] = d[m];
    column(t, d, 0, sum);
    column(d, t, 1, sum);
    column(t, d, 2, sum);
    column(d, t, 3, sum);
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            d[perm[unpack[m]]] = t[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            d[unpack[m]] = t[m];
    }
}

static void propagate(__float128 *d, __float128 *t, int sum)
{
    for (int r = 0; r < ROUNDS; r++)
        round_step(d, t, sum, r < ROUNDS - 1);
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

#ifdef CHECK_PAIR_ONLY
static void print_log2(const char *label, __float128 x)
{
    char b[160];

    if (x <= 0) {
        printf("%s-inf\n", label);
        return;
    }
    quadmath_snprintf(b, sizeof b, "%.26Qf", log2q(x));
    printf("%s%s\n", label, b);
}
#endif

int main(void)
{
    if (ROUNDS < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }
    init();

#ifdef CHECK_PAIR_ONLY
    __float128 *d = calloc(S, sizeof *d), *t = malloc(S * sizeof *t);
    if (!d || !t)
        return 2;
    d[CHECK_INPUT] = 1;
    propagate(d, t, 0);
    __float128 pdom = d[CHECK_OUTPUT];
    memset(d, 0, S * sizeof *d);
    d[CHECK_INPUT] = 1;
    propagate(d, t, 1);
    __float128 pa = d[CHECK_OUTPUT], prr = pr[CHECK_OUTPUT];

    printf("CRAFT dominant vs total, %d rounds (last round no PN)\n", ROUNDS);
    printf("Input 0x%04X -> Output 0x%04X\n", CHECK_INPUT, CHECK_OUTPUT);
    print_log2("log2(Pdom) : ", pdom);
    print_log2("log2(Pa)   : ", pa);
    print_log2("log2(Pr)   : ", prr);
    print_log2("log2(Pdom/Pr): ", pdom / prr);
    print_log2("log2(Pa/Pr)  : ", pa / prr);
    free(d);
    free(t);
    return 0;
#else
    init_sym();
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    top_t *local = calloc((size_t)threads, sizeof *local);
    if (!local) {
        perror("calloc");
        return 1;
    }
    fprintf(stderr, "CRAFT dominant: %d rounds; %u classes; threads %d\n", ROUNDS, nc, threads);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        __float128 *d = calloc(S, sizeof *d), *t = malloc(S * sizeof *t);
        if (!d || !t) {
            fprintf(stderr, "Allocation failed\n");
            exit(2);
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (unsigned ci = 0; ci < nc; ci++) {
            unsigned in = reps[ci];
            memset(d, 0, S * sizeof *d);
            d[in] = 1;
            propagate(d, t, 0);
            for (unsigned out = 1; out < S; out++) {
                if (d[out] == 0)
                    continue;
                best_t x = {d[out] / pr[out], d[out], pr[out], (uint16_t)in, (uint16_t)out};
                offer(&local[tid], x);
            }
        }
        free(d);
        free(t);
    }

    top_t all = {0};
    for (int tt = 0; tt < threads; tt++)
        for (int i = 0; i < local[tt].n; i++)
            offer(&all, local[tt].v[i]);

    __float128 pa[TOP] = {0};
    __float128 *d = calloc(S, sizeof *d), *t = malloc(S * sizeof *t);
    if (!d || !t)
        return 2;
    for (int i = 0; i < all.n; i++) {
        int seen = 0;
        for (int j = 0; j < i; j++)
            if (all.v[j].in == all.v[i].in) {
                seen = 1;
                break;
            }
        if (seen)
            continue;
        memset(d, 0, S * sizeof *d);
        d[all.v[i].in] = 1;
        propagate(d, t, 1);
        for (int j = i; j < all.n; j++)
            if (all.v[j].in == all.v[i].in)
                pa[j] = d[all.v[j].out];
    }
    free(d);
    free(t);

    printf("CRAFT dominant characteristic search, %d rounds\n", ROUNDS);
    printf("Rank Input  Output HWin HWout log2(Pdom) log2(Pa) log2(Pr) Pdom/Pr Pa/Pr\n");
    for (int i = 0; i < all.n; i++) {
        best_t x = all.v[i];
        char a[80], b[80], c[80], e[80], f[80];
        quadmath_snprintf(a, sizeof a, "%.20Qf", log2q(x.pdom));
        quadmath_snprintf(b, sizeof b, "%.20Qf", log2q(pa[i]));
        quadmath_snprintf(c, sizeof c, "%.20Qf", log2q(x.pr));
        quadmath_snprintf(e, sizeof e, "%.6Qe", x.score);
        quadmath_snprintf(f, sizeof f, "%.6Qe", pa[i] / x.pr);
        printf("%3d 0x%04X 0x%04X %4d %5d %s %s %s %s %s\n", i + 1, x.in, x.out,
               __builtin_popcount(x.in), __builtin_popcount(x.out), a, b, c, e, f);
    }
    free(local);
    return 0;
#endif
}
