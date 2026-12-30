/*
 * CRAFT: smallest-data search that also counts the DP arithmetic operations (double precision).
 * Build: gcc -O3 -march=native -std=gnu11 -fopenmp craft_cost_count.c -lm -o craft_cost_count
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * Every round here is MC followed by PN; PN only relabels cells, so the operation count
 * does not depend on whether the last round has PN.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Single differential: add -DCHECK_PAIR_ONLY -DCHECK_INPUT=0x.... -DCHECK_OUTPUT=0x....
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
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
#define EPS 1e-10
#define MAX_OUT_PER_IN 8

/* PN: output cell i takes input cell pn_source[i]. */
static const uint8_t pn_source[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static double rule_prob[16][MAX_OUT_PER_IN];
static double w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];
static uint16_t pack[S], unpack[S], perm[S];

typedef struct {
    double score, log2n, pa, pr;
    uint16_t in, out;
    uint64_t count;
} best_t;

typedef struct {
    best_t v[TOP];
    int n;
} top_t;

static void add_rule(int a, int b, double p)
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
        double sum = 0;
        for (int k = 0; k < rule_count[m]; k++)
            sum += rule_prob[m][k];
        if (fabs(sum - 1.0) > 1e-12) {
            fprintf(stderr, "Bad rule row %X, sum %.17g\n", m, sum);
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
    add_rule(3, 7, 1.0 / 15);
    add_rule(3, 15, 14.0 / 15);
    add_rule(4, 4, 1);
    add_rule(5, 9, 1.0 / 15);
    add_rule(5, 13, 14.0 / 15);
    add_rule(6, 14, 1);
    add_rule(7, 3, 1.0 / 225);
    add_rule(7, 7, 14.0 / 225);
    add_rule(7, 11, 14.0 / 225);
    add_rule(7, 15, 196.0 / 225);
    add_rule(8, 8, 1);
    add_rule(9, 5, 1.0 / 15);
    add_rule(9, 13, 14.0 / 15);
    add_rule(10, 2, 1.0 / 15);
    add_rule(10, 10, 14.0 / 15);
    add_rule(11, 7, 14.0 / 225);
    add_rule(11, 15, 211.0 / 225);
    add_rule(12, 12, 1);
    add_rule(13, 1, 1.0 / 225);
    add_rule(13, 5, 14.0 / 225);
    add_rule(13, 9, 14.0 / 225);
    add_rule(13, 13, 196.0 / 225);
    add_rule(14, 6, 1.0 / 15);
    add_rule(14, 14, 14.0 / 15);
    add_rule(15, 3, 14.0 / 3375);
    add_rule(15, 7, 196.0 / 3375);
    add_rule(15, 11, 211.0 / 3375);
    add_rule(15, 15, 2954.0 / 3375);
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
        double num = 1.0;
        for (int j = 0; j < __builtin_popcount(m); j++)
            num *= 15.0;
        pr[m] = num / 18446744073709551615.0;
    }
}

static void column(const double *src, double *dst, int c, uint64_t *updates)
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
                    (*updates)++;
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

/* One round: MixColumns, then PN. */
static void round_step(double *d, double *t, uint64_t *updates)
{
    for (unsigned m = 0; m < S; m++)
        t[pack[m]] = d[m];
    column(t, d, 0, updates);
    column(d, t, 1, updates);
    column(t, d, 2, updates);
    column(d, t, 3, updates);
    for (unsigned m = 0; m < S; m++)
        d[perm[unpack[m]]] = t[m];
}

static void offer(top_t *t, uint16_t in, uint16_t out, double pa, double rand, uint64_t mult)
{
    static const double ln20 = 2.9957322735539909934352235761425407756766;
    static const double ln40 = 3.6888794541139363028524556976007173437521;

    if (pa <= 0.0 || rand <= 0.0)
        return;
    double delta = fabs(pa - rand);
    if (delta == 0.0)
        return;
    double term = sqrt(pa * ln20) + sqrt(rand * ln40);
    double log2n = log2(3.0) + 2.0 * (log2(term) - log2(delta));
    int n = __builtin_popcount((unsigned)in);
    double capacity_log2 = 8.0 * n - 1.0;
    double score = (log2n <= capacity_log2) ? (log2n + 1.0) / 2.0 : log2n + 1.0 - 4.0 * n;

    if (t->n == TOP && score > t->v[t->n - 1].score + EPS)
        return;
    for (int i = 0; i < t->n; i++) {
        if (fabs(score - t->v[i].score) <= EPS) {
            t->v[i].count += mult;
            return;
        }
    }
    int pos = 0;
    while (pos < t->n && t->v[pos].score < score)
        pos++;
    if (pos >= TOP)
        return;
    if (t->n < TOP)
        t->n++;
    for (int i = t->n - 1; i > pos; i--)
        t->v[i] = t->v[i - 1];
    t->v[pos] = (best_t){score, log2n, pa, rand, in, out, mult};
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
    if (ROUNDS < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }
    init();
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

#ifdef CHECK_PAIR_ONLY
    {
        double *d = calloc(S, sizeof(double)), *tmp = malloc(S * sizeof(double));
        if (!d || !tmp)
            return 2;
        uint64_t check_updates = 0;
        d[CHECK_INPUT] = 1;
        for (int r = 0; r < ROUNDS; r++)
            round_step(d, tmp, &check_updates);
        printf("CHECK_PAIR 0x%04X -> 0x%04X: log2(Pa)=%.17f\n", CHECK_INPUT, CHECK_OUTPUT, log2(d[CHECK_OUTPUT]));
        free(d);
        free(tmp);
        return 0;
    }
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
    fprintf(stderr, "CRAFT %d rounds; inputs 1..65535; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
            ROUNDS, threads);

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
        for (unsigned in = 1; in < S; in++) {
            memset(d, 0, S * sizeof(double));
            d[in] = 1;
            for (int r = 0; r < ROUNDS; r++)
                round_step(d, tmp, &thread_updates[tid]);
            for (unsigned out = 1; out < S; out++)
                offer(&local[tid], (uint16_t)in, (uint16_t)out, d[out], pr[out], 1);
            if (in % 4096 == 0) {
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
                fprintf(stderr, "Completed input %u / 65535; %.1f seconds elapsed\n", in, seconds() - start);
            }
        }
        free(d);
        free(tmp);
    }

    top_t all = {0};
    for (int t = 0; t < threads; t++)
        merge(&all, &local[t]);

    printf("\nCRAFT, %d MC+PN rounds, 65535 nonzero inputs, 65535 nonzero outputs\n", ROUNDS);
    printf("%-4s %-8s %-8s %-28s %-28s %-28s %-28s %-28s %-10s\n",
           "Rank", "Input", "Output", "log2(Pa)", "log2(Pr)", "Pa/Pr", "log2(N)", "log2(Data)", "Multiplicity");
    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        printf("%-4d 0x%04X   0x%04X   %18.10f %18.10f %18.10f %18.10f %18.10f %-10llu\n",
               i + 1, v->in, v->out, log2(v->pa), log2(v->pr), v->pa / v->pr,
               v->log2n, v->score, (unsigned long long)v->count);
    }

    uint64_t total_updates = 0;
    for (int t = 0; t < threads; t++)
        total_updates += thread_updates[t];
    printf("DP multiply-add updates: %llu\n", (unsigned long long)total_updates);
    printf("DP arithmetic operations (2 per update): %llu\n", (unsigned long long)(2 * total_updates));
    printf("log2(DP updates): %.10f\n", total_updates ? log2((double)total_updates) : -INFINITY);
    printf("log2(DP arithmetic operations): %.10f\n", total_updates ? log2((double)total_updates) + 1.0 : -INFINITY);
    printf("Elapsed seconds: %.3f\n", seconds() - start);
    puts("Ranked by increasing log2(Data): (log2(N)+1)/2 if log2(N)<=8*n-1; otherwise log2(N)+1-4*n.");
    puts("alpha=beta=0.05; equal log2(Data) grouped within 1e-10; one representative printed.");
    puts("NOTE: arithmetic count excludes ranking and memory operations.");

    free(thread_updates);
    free(local);
    return 0;
}
