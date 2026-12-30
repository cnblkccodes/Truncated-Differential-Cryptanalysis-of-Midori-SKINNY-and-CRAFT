/*
 * SKINNY64: truncated differentials with the smallest data complexity (double precision),
 * counting the multiply-add updates of the probability propagation.
 * Build: gcc -O3 -march=native -std=gnu11 -fopenmp skinny64_cost_count.c -lm -o skinny64_cost_count
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Success probabilities: alpha = beta = 0.05.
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
#define S 65536u
#define TOP 40
#define EPS 1e-10L
#define MAX_OUT_PER_IN 8

static const int input_indices[4][4] = {
    {0, 7, 10, 13},
    {1, 4, 11, 14},
    {2, 5, 8, 15},
    {3, 6, 9, 12}};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static double rule_prob[16][MAX_OUT_PER_IN];
static double w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];
static uint16_t perm[S], unpack[S];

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

static void verify_and_normalize_rules(void)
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
            fprintf(stderr, "WARNING: mask %X sums to %.17g; normalizing\n", m, sum);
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
    memset(rule_count, 0, sizeof(rule_count));
    add_rule(0, 0, 1);
    add_rule(1, 8, 1);
    add_rule(2, 11, 1);
    add_rule(3, 3, 1.0 / 15);
    add_rule(3, 11, 14.0 / 15);
    add_rule(4, 2, 1);
    add_rule(5, 10, 1);
    add_rule(6, 9, 1.0 / 15);
    add_rule(6, 11, 14.0 / 15);
    add_rule(7, 1, 1.0 / 225);
    add_rule(7, 3, 14.0 / 225);
    add_rule(7, 9, 14.0 / 225);
    add_rule(7, 11, 196.0 / 225);
    add_rule(8, 13, 1);
    add_rule(9, 5, 1.0 / 15);
    add_rule(9, 13, 14.0 / 15);
    add_rule(10, 6, 1.0 / 15);
    add_rule(10, 15, 14.0 / 15);
    add_rule(11, 7, 14.0 / 225);
    add_rule(11, 14, 1.0 / 15);
    add_rule(11, 15, 196.0 / 225);
    add_rule(12, 15, 1);
    add_rule(13, 7, 1.0 / 15);
    add_rule(13, 15, 14.0 / 15);
    add_rule(14, 4, 1.0 / 225);
    add_rule(14, 6, 14.0 / 225);
    add_rule(14, 13, 14.0 / 225);
    add_rule(14, 15, 196.0 / 225);
    add_rule(15, 5, 14.0 / 3375);
    add_rule(15, 7, 196.0 / 3375);
    add_rule(15, 12, 15.0 / 3375);
    add_rule(15, 13, 196.0 / 3375);
    add_rule(15, 14, 14.0 / 225);
    add_rule(15, 15, 2744.0 / 3375);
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

/* One round: ShiftRows followed by MixColumns. */
static void round_step(double *d, double *t, uint64_t *updates)
{
    for (unsigned m = 0; m < S; m++)
        t[perm[m]] = d[m];
    column(t, d, 0, updates);
    column(d, t, 1, updates);
    column(t, d, 2, updates);
    column(d, t, 3, updates);
    for (unsigned m = 0; m < S; m++)
        d[unpack[m]] = t[m];
}

static void offer(top_t *t, uint16_t in, uint16_t out, double pa, double rand, uint64_t mult)
{
    static const double ln20 = 2.9957322735539909934;
    static const double ln40 = 3.6888794541139363029;

    if (pa <= 0 || rand <= 0)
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
        d[0x0001] = 1;
        uint64_t check_updates = 0;
        for (int r = 0; r < ROUNDS; r++)
            round_step(d, tmp, &check_updates);
        printf("CHECK_PAIR 0x0001 -> 0x68A0: log2(Pa)=%.12f\n", log2(d[0x68A0]));
        free(d);
        free(tmp);
        return 0;
    }
#endif

    uint64_t *thread_updates = calloc((size_t)threads, sizeof(*thread_updates));
    if (!thread_updates) {
        perror("calloc counters");
        return 1;
    }
    top_t *local = calloc((size_t)threads, sizeof(*local));
    if (!local) {
        perror("calloc");
        free(thread_updates);
        return 1;
    }

    double start = seconds();
    fprintf(stderr, "%d rounds; inputs 1..65535; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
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

    printf("\nSKINNY64, %d rounds, 65535 nonzero inputs, 65535 nonzero outputs\n", ROUNDS);
    printf("%-4s %-8s %-8s %-28s %-28s %-28s %-28s %-28s %-10s\n",
           "Rank", "Input", "Output", "log2(Pa)", "log2(Pr)", "Pa/Pr", "log2(N)", "log2(Data)", "Multiplicity");
    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        printf("%-4d 0x%04X   0x%04X   %.12f %.12f %.12f %.12f %.12f %-10llu\n",
               i + 1, v->in, v->out, log2(v->pa), log2(v->pr), v->pa / v->pr, v->log2n, v->score,
               (unsigned long long)v->count);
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

    free(thread_updates);
    free(local);
    return 0;
}
