/*
 * CRAFT: truncated differentials with the largest |Pa/Pr - 1| (binary128).
 * Build: gcc -O3 -std=gnu11 -fopenmp craft_max_deviation.c -lquadmath -lm -o craft_max_deviation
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
#include <inttypes.h>
#include <time.h>
#include <quadmath.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 9
#endif
#ifndef TOP
#define TOP 5000
#endif
#ifndef CHECK_INPUT
#define CHECK_INPUT 0x1C00
#endif
#ifndef CHECK_OUTPUT
#define CHECK_OUTPUT 0x0062
#endif
#define S 65536u
#define EPS 1e-24Q
#define MAX_OUT_PER_IN 8

/* PN: output cell i takes input cell pn_source[i]. */
static const uint8_t pn_source[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static __float128 rule_prob[16][MAX_OUT_PER_IN];
static __float128 w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];
static uint16_t pack[S], unpack[S], perm[S], sym[S], reps[S], first[S];
static unsigned mult[S], nc;

typedef struct {
    __float128 score, pa, pr;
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

static void column(const __float128 *src, __float128 *dst, int c)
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
                    v[b] += x * w[a][b];
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

/* One round: MixColumns, then PN unless with_pn is 0. */
static void round_step(__float128 *d, __float128 *t, int with_pn)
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

static void propagate(__float128 *d, __float128 *t)
{
    for (int r = 0; r < ROUNDS; r++) {
#ifdef LAST_ROUND_PN
        round_step(d, t, 1);
#else
        round_step(d, t, r < ROUNDS - 1);
#endif
    }
}

static int bias_sign(__float128 pa, __float128 rand)
{
    return (pa > rand) - (pa < rand);
}

static int same_group(const best_t *v, uint16_t in, uint16_t out,
                      __float128 pa, __float128 rand, __float128 score)
{
    if (fabsq(score - v->score) > EPS)
        return 0;
    if (__builtin_popcount((unsigned)in) != __builtin_popcount((unsigned)v->in))
        return 0;
    if (__builtin_popcount((unsigned)out) != __builtin_popcount((unsigned)v->out))
        return 0;
    if (bias_sign(pa, rand) != bias_sign(v->pa, v->pr))
        return 0;
    return 1;
}

static void offer(top_t *t, uint16_t in, uint16_t out,
                  __float128 pa, __float128 rand, uint64_t mult)
{
    if (pa <= 0.0Q || rand <= 0.0Q)
        return;

    __float128 score = fabsq((pa - rand) / rand);
    if (t->n == TOP && score < t->v[t->n - 1].score - EPS)
        return;

    int lo = 0, hi = t->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (t->v[mid].score > score + EPS)
            lo = mid + 1;
        else
            hi = mid;
    }
    for (int i = lo; i < t->n && t->v[i].score >= score - EPS; i++) {
        if (same_group(&t->v[i], in, out, pa, rand, score)) {
            t->v[i].count += mult;
            return;
        }
    }

    lo = 0;
    hi = t->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (t->v[mid].score > score)
            lo = mid + 1;
        else
            hi = mid;
    }
    int pos = lo;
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

#ifndef CHECK_PAIR_ONLY
static void symmetry_self_test(void)
{
    __float128 *a = calloc(S, sizeof(*a)), *b = calloc(S, sizeof(*b)), *t = malloc(S * sizeof(*t));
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
            if (fabsq(a[m] - b[sym[m]]) > 1e-30Q)
                abort();
    }
    free(a);
    free(b);
    free(t);
    fprintf(stderr, "Symmetry DP self-test passed\n");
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
    {
        __float128 *d = calloc(S, sizeof(__float128)), *tmp = malloc(S * sizeof(__float128));
        if (!d || !tmp) {
            free(d);
            free(tmp);
            return 2;
        }
        d[CHECK_INPUT] = 1;
        propagate(d, tmp);
        char buf[100], ratio[100];
        quadmath_snprintf(buf, sizeof(buf), "%.24Qf", log2q(d[CHECK_OUTPUT]));
        quadmath_snprintf(ratio, sizeof(ratio), "%.24Qf", d[CHECK_OUTPUT] / pr[CHECK_OUTPUT]);
        printf("CHECK_PAIR 0x%04X -> 0x%04X: log2(Pa)=%s Pa/Pr=%s\n", CHECK_INPUT, CHECK_OUTPUT, buf, ratio);
        free(d);
        free(tmp);
        return 0;
    }
#else
    init_sym();
    symmetry_self_test();

#if defined(_OPENMP) && defined(NUM_THREADS)
    omp_set_dynamic(0);
    omp_set_num_threads(NUM_THREADS);
#endif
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
    fprintf(stderr, "%d rounds; inputs 1..65535; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
            ROUNDS, threads);
    fprintf(stderr, "Ranking: absolute bias.\nGrouping: absolute bias + input HW + output HW + bias sign.\n");

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        __float128 *d = calloc(S, sizeof(__float128)), *tmp = malloc(S * sizeof(__float128));
        if (!d || !tmp) {
            fprintf(stderr, "Memory allocation failed\n");
            exit(2);
        }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (unsigned ci = 0; ci < nc; ci++) {
            unsigned in = reps[ci];
            memset(d, 0, S * sizeof(__float128));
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

#ifdef LAST_ROUND_PN
    const int pn_layers = ROUNDS;
#else
    const int pn_layers = ROUNDS - 1;
#endif
    printf("\nCRAFT, %d rounds (%d MC, %d PN), 65535 nonzero inputs, 65535 nonzero outputs\n", ROUNDS, ROUNDS, pn_layers);
    printf("TOP %d groups ranked by absolute bias\n\n", TOP);
    printf("%-4s %-8s %-8s %-6s %-6s %-5s %-28s %-28s %-28s %-28s %-12s\n",
           "Rank", "Input", "Output", "HW_in", "HW_out", "Sign",
           "log2(Pa)", "log2(Pr)", "Pa/Pr", "abs(Pa/Pr-1)", "Multiplicity");

    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        int sign = bias_sign(v->pa, v->pr);
        char sign_char = sign > 0 ? '+' : (sign < 0 ? '-' : '0');
        char a[128], b[128], c[128], bias[128];

        quadmath_snprintf(a, sizeof(a), "%.26Qf", log2q(v->pa));
        quadmath_snprintf(b, sizeof(b), "%.26Qf", log2q(v->pr));
        quadmath_snprintf(c, sizeof(c), "%.26Qf", v->pa / v->pr);
        quadmath_snprintf(bias, sizeof(bias), "%.26Qf", v->score);
        printf("%-4d 0x%04X   0x%04X   %-6d %-6d %-5c %s %s %s %s %-12llu\n",
               i + 1, v->in, v->out,
               __builtin_popcount((unsigned)v->in), __builtin_popcount((unsigned)v->out),
               sign_char, a, b, c, bias, (unsigned long long)v->count);
    }

    printf("\nElapsed seconds: %.3f\n", seconds() - start);
    puts("\nRanked by decreasing absolute relative bias |Pa/Pr-1| using IEEE binary128.");
    puts("\nGrouping conditions:\n"
         "  1. Equal absolute bias within EPS=1e-24.\n"
         "  2. Equal input active nibble count.\n"
         "  3. Equal output active nibble count.\n"
         "  4. Equal bias sign.\n"
         "A representative mask pair is printed for each group.");
    puts("NOTE: differences below binary128 resolution cannot be reliably ranked.");

    free(local);
#endif
    return 0;
}
