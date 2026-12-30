/*
 * CRAFT: truncated differentials with the largest |Pa/Pr - 1| (double precision).
 * Build: gcc -O3 -march=native -std=gnu11 -fopenmp craft_max_deviation_double.c -lm -o craft_max_deviation_double
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * ROUNDS = n means n MixColumns and n - 1 PN layers (the last round has no PN);
 * -DLAST_ROUND_PN adds PN to the last round, which only relabels the output masks.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Single differential: add -DCHECK_PAIR_ONLY -DCHECK_INPUT=0x.... -DCHECK_OUTPUT=0x....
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
#define ROUNDS 9
#endif
#ifndef CHECK_INPUT
#define CHECK_INPUT 0x1C00
#endif
#ifndef CHECK_OUTPUT
#define CHECK_OUTPUT 0x0062
#endif
#define S 65536u
#define TOP 40
#define EPS 1e-10L
#define MAX_OUT_PER_IN 8

/* PN: output cell i takes input cell pn_source[i]. */
static const uint8_t pn_source[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static long double rule_prob[16][MAX_OUT_PER_IN];
static double w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];
static uint16_t pack[S], unpack[S], perm[S], sym[S], reps[S], first[S];
static unsigned mult[S], nc;

typedef struct {
    long double score;
    double pa, pr;
    uint16_t in, out;
    uint64_t count;
} best_t;

typedef struct {
    best_t v[TOP];
    int n;
} top_t;

/* Input symmetry: the column swap c -> c XOR 2 commutes with MC and PN. */
static void init_sym(void)
{
    for (unsigned m = 0; m < S; m++)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                if (m & (1u << (15 - (4 * r + c))))
                    sym[m] |= (uint16_t)(1u << (15 - (4 * r + (c ^ 2))));
    for (unsigned m = 0; m < S; m++)
        if (sym[sym[m]] != m || sym[perm[m]] != perm[sym[m]])
            abort();
    for (unsigned m = 1; m < S; m++) {
        unsigned a = sym[m] < m ? sym[m] : m;
        if (!first[a]) {
            first[a] = (uint16_t)m;
            reps[nc++] = (uint16_t)m;
        }
        mult[first[a]]++;
    }
    unsigned total = 0;
    for (unsigned i = 0; i < nc; i++)
        total += mult[reps[i]];
    if (total != S - 1)
        abort();
    fprintf(stderr, "Symmetry classes: %u; represented inputs: %u\n", nc, total);
}

static void add_rule(int a, int b, long double p)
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
        long double sum = 0;
        for (int k = 0; k < rule_count[m]; k++)
            sum += rule_prob[m][k];
        if (fabsl(sum - 1.0L) > 1e-12L) {
            fprintf(stderr, "Bad rule row %X, sum %.17Lg\n", m, sum);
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
    add_rule(3, 7, 1.0L / 15);
    add_rule(3, 15, 14.0L / 15);
    add_rule(4, 4, 1);
    add_rule(5, 9, 1.0L / 15);
    add_rule(5, 13, 14.0L / 15);
    add_rule(6, 14, 1);
    add_rule(7, 3, 1.0L / 225);
    add_rule(7, 7, 14.0L / 225);
    add_rule(7, 11, 14.0L / 225);
    add_rule(7, 15, 196.0L / 225);
    add_rule(8, 8, 1);
    add_rule(9, 5, 1.0L / 15);
    add_rule(9, 13, 14.0L / 15);
    add_rule(10, 2, 1.0L / 15);
    add_rule(10, 10, 14.0L / 15);
    add_rule(11, 7, 14.0L / 225);
    add_rule(11, 15, 211.0L / 225);
    add_rule(12, 12, 1);
    add_rule(13, 1, 1.0L / 225);
    add_rule(13, 5, 14.0L / 225);
    add_rule(13, 9, 14.0L / 225);
    add_rule(13, 13, 196.0L / 225);
    add_rule(14, 6, 1.0L / 15);
    add_rule(14, 14, 14.0L / 15);
    add_rule(15, 3, 14.0L / 3375);
    add_rule(15, 7, 196.0L / 3375);
    add_rule(15, 11, 211.0L / 3375);
    add_rule(15, 15, 2954.0L / 3375);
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
            w[a][rule_out_mask[a][k]] += (double)rule_prob[a][k];
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            if (w[a][b] > 0)
                outs[a][counts[a]++] = (uint8_t)b;

    for (unsigned m = 0; m < S; m++) {
        pack[m] = pack_columns((uint16_t)m);
        unpack[m] = unpack_columns((uint16_t)m);
        perm[m] = apply_pn((uint16_t)m);
        int k = __builtin_popcount(m);
        pr[m] = pow(15.0 / 16.0, k) * pow(1.0 / 16.0, 16 - k) / (1.0 - 0x1p-64);
    }
}

static void column(const double *src, double *dst, int c)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
            double v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                double x = src[base + off + (a << shift)];
                if (x == 0)
                    continue;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    v[b] += x * w[a][b];
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

/* One round: MixColumns, then PN unless with_pn is 0. */
static void round_step(double *d, double *t, int with_pn)
{
    for (unsigned m = 0; m < S; m++)
        t[pack[m]] = d[m];
    column(t, d, 0);
    column(d, t, 1);
    column(t, d, 2);
    column(d, t, 3);
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            d[perm[unpack[m]]] = t[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            d[unpack[m]] = t[m];
    }
}

static void propagate(double *d, double *t)
{
    for (int r = 0; r < ROUNDS; r++) {
#ifdef LAST_ROUND_PN
        round_step(d, t, 1);
#else
        round_step(d, t, r < ROUNDS - 1);
#endif
    }
}

static void offer(top_t *t, uint16_t in, uint16_t out, double pa, double rand, uint64_t mult)
{
    if (pa <= 0 || rand <= 0)
        return;

    long double score = fabsl((long double)pa / (long double)rand - 1.0L);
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

static void symmetry_self_test(void)
{
    double *a = calloc(S, sizeof(*a)), *b = calloc(S, sizeof(*b)), *t = malloc(S * sizeof(*t));
    if (!a || !b || !t)
        abort();
    unsigned samples[] = {1, 0x1234, 0x8421, 0x1C00, 0xFFFF};
    for (unsigned j = 0; j < 5; j++) {
        memset(a, 0, S * sizeof(*a));
        memset(b, 0, S * sizeof(*b));
        a[samples[j]] = 1;
        b[sym[samples[j]]] = 1;
        propagate(a, t);
        propagate(b, t);
        for (unsigned m = 0; m < S; m++)
            if (fabs(a[m] - b[sym[m]]) > 1e-12 * fabs(a[m]) + 1e-300)
                abort();
    }
    free(a);
    free(b);
    free(t);
    fprintf(stderr, "Symmetry DP self-test passed\n");
}

int main(void)
{
    if (ROUNDS < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }
    init();
#ifdef LAST_ROUND_PN
    const int npn = ROUNDS;
#else
    const int npn = ROUNDS - 1;
#endif

#ifdef CHECK_PAIR_ONLY
    {
        double *d = calloc(S, sizeof(double)), *tmp = malloc(S * sizeof(double));
        if (!d || !tmp)
            return 2;
        d[CHECK_INPUT] = 1;
        propagate(d, tmp);
        printf("CHECK_PAIR %d rounds (%d MC, %d PN) 0x%04X -> 0x%04X: log2(Pa)=%.10f\n",
               ROUNDS, ROUNDS, npn, CHECK_INPUT, CHECK_OUTPUT, log2(d[CHECK_OUTPUT]));
        free(d);
        free(tmp);
        return 0;
    }
#endif

    init_sym();
    symmetry_self_test();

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
    fprintf(stderr, "CRAFT %d rounds (%d MC, %d PN); inputs 1..65535; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
            ROUNDS, ROUNDS, npn, threads);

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
        for (unsigned ci = 0; ci < nc; ci++) {
            unsigned in = reps[ci];
            memset(d, 0, S * sizeof(double));
            d[in] = 1;
            propagate(d, tmp);
            for (unsigned out = 1; out < S; out++)
                offer(&local[tid], (uint16_t)in, (uint16_t)out, d[out], pr[out], mult[in]);

            if ((ci + 1) % 4096 == 0) {
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
                fprintf(stderr, "Completed class %u / %u; %.1f seconds elapsed\n", ci + 1, nc, seconds() - start);
            }
        }
        free(d);
        free(tmp);
    }

    top_t all = {0};
    for (int t = 0; t < threads; t++)
        merge(&all, &local[t]);

    printf("\nCRAFT, %d rounds (%d MC, %d PN), 65535 nonzero inputs, 65535 nonzero outputs\n", ROUNDS, ROUNDS, npn);
    printf("%-4s %-8s %-8s %-17s %-17s %-16s %-10s\n",
           "Rank", "Input", "Output", "log2(Pa)", "log2(Pr)", "Pa/Pr", "Multiplicity");
    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        printf("%-4d 0x%04X   0x%04X   %17.10f %17.10f %16.10f %-10llu\n",
               i + 1, v->in, v->out, log2(v->pa), log2(v->pr), v->pa / v->pr, (unsigned long long)v->count);
    }
    printf("Elapsed seconds: %.3f\n", seconds() - start);
    puts("Absolute (Pa/Pr - 1) biases grouped with tolerance 1e-10; a representative mask pair is printed.");

    free(local);
    return 0;
}
