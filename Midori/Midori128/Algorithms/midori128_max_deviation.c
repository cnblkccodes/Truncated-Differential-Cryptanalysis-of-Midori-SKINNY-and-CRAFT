/*
 * Midori128: truncated differentials with the largest |Pa/Pr - 1| (binary128).
 * Build: gcc -O3 -std=gnu11 -fopenmp midori128_max_deviation.c -lquadmath -lm -o midori128_max_deviation
 * ROUNDS is the number of rounds with MixColumns (r-round Midori128: ROUNDS = r - 1).
 * Pattern encoding: cell i corresponds to bit 15 - i.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <quadmath.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 5
#endif
#ifndef INPUT_LAST
#define INPUT_LAST 65535u
#endif
#ifndef NUM_THREADS
#define NUM_THREADS 12
#endif
#ifndef TOP
#define TOP 5000
#endif
#define S 65536u
#define EPS 1e-28Q
#define CELL_NONZERO 255.0Q

static const uint8_t dest[16] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};
static const unsigned g[16] = {13, 12, 15, 14, 9, 8, 11, 10, 5, 4, 7, 6, 1, 0, 3, 2};

static uint16_t perm[S], sym[S], reps[S], first[S];
static unsigned mult[S], nc;
static __float128 w[16][16], pr[S];
static uint8_t outs[16][16], counts[16];

typedef struct {
    __float128 score, pa, pr;
    uint16_t in, out;
    uint64_t count;
} best_t;

typedef struct {
    best_t v[TOP];
    int n;
} top_t;

static void init_sym(void)
{
    for (unsigned m = 0; m < S; m++)
        for (unsigned i = 0; i < 16; i++)
            if (m & (1u << (15 - i)))
                sym[m] |= 1u << (15 - g[i]);
    for (unsigned m = 0; m < S; m++)
        if (sym[sym[m]] != m || sym[perm[m]] != perm[sym[m]])
            abort();
    for (unsigned m = 1; m <= INPUT_LAST; m++) {
        unsigned a = sym[m] < m ? sym[m] : m;
        if (!first[a]) {
            first[a] = m;
            reps[nc++] = m;
        }
        mult[first[a]]++;
    }
    unsigned total = 0;
    for (unsigned i = 0; i < nc; i++)
        total += mult[reps[i]];
    if (total != INPUT_LAST)
        abort();
    fprintf(stderr, "Symmetry classes: %u; represented inputs: %u\n", nc, total);
}

static __float128 pij(int i, int j)
{
    const __float128 q = 1.0Q / CELL_NONZERO, q2 = q * q, q3 = q2 * q;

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
                __float128 p = pij(i, j);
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

        __float128 num = 1.0Q;
        for (int j = 0; j < __builtin_popcount(m); j++)
            num *= CELL_NONZERO;
        pr[m] = num / (ldexpq(1.0Q, 128) - 1.0Q);
    }
}

static void column(const __float128 *src, __float128 *dst, int c)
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
                    v[b] += x * w[a][b];
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

static void round_step(__float128 *d, __float128 *t)
{
    for (unsigned m = 0; m < S; m++)
        t[perm[m]] = d[m];
    column(t, d, 0);
    column(d, t, 1);
    column(t, d, 2);
    column(d, t, 3);
    memcpy(d, t, S * sizeof(__float128));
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
    if (pa <= 0 || rand <= 0)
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

static void symmetry_self_test(void)
{
    __float128 *a = calloc(S, sizeof(*a)), *b = calloc(S, sizeof(*b)), *t = malloc(S * sizeof(*t));
    if (!a || !b || !t)
        abort();
    unsigned samples[] = {1, 0x1234, 0x8421, 0xFFFF};
    for (unsigned j = 0; j < 4; j++) {
        memset(a, 0, S * sizeof(*a));
        memset(b, 0, S * sizeof(*b));
        a[samples[j]] = 1;
        b[sym[samples[j]]] = 1;
        for (int r = 0; r < ROUNDS; r++) {
            round_step(a, t);
            round_step(b, t);
        }
        for (unsigned m = 0; m < S; m++)
            if (fabsq(a[m] - b[sym[m]]) > 1e-30Q)
                abort();
    }
    free(a);
    free(b);
    free(t);
    fprintf(stderr, "Symmetry DP self-test passed\n");
}

int main(void)
{
    const long rounds = ROUNDS;
    const unsigned limit = INPUT_LAST;

    if (rounds < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }

    init();
    init_sym();
    symmetry_self_test();

#ifdef _OPENMP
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
    fprintf(stderr, "%ld rounds; inputs 1..%u; outputs 1..65535; threads %d; no Pa/Pr threshold.\n",
            rounds, limit, threads);
    fprintf(stderr, "Ranking: absolute bias.\nGrouping: absolute bias + input HW + output HW + bias sign.\n");

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        __float128 *d = calloc(S, sizeof(__float128));
        __float128 *tmp = malloc(S * sizeof(__float128));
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
            for (int r = 0; r < rounds; r++)
                round_step(d, tmp);
            for (unsigned out = 1; out < S; out++)
                offer(&local[tid], (uint16_t)in, (uint16_t)out, d[out], pr[out], mult[in]);

            if ((ci + 1) % 4096 == 0) {
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
                fprintf(stderr, "Completed class %u / %u; %.1f seconds elapsed\n",
                        ci + 1, nc, seconds() - start);
            }
        }
        free(d);
        free(tmp);
    }

    top_t all = {0};
    for (int t = 0; t < threads; t++)
        merge(&all, &local[t]);

    printf("\nMidori128, %ld rounds, %u nonzero inputs, 65535 nonzero outputs\n",
           rounds, limit);
    printf("TOP %d groups ranked by absolute bias\n\n", TOP);
    printf("%-4s %-8s %-8s %-6s %-6s %-5s %-32s %-32s %-32s %-32s %-12s\n",
           "Rank", "Input", "Output", "HW_in", "HW_out", "Sign",
           "log2(Pa)", "log2(Pr)", "Pa/Pr", "abs(Pa/Pr-1)", "Multiplicity");

    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        int sign = bias_sign(v->pa, v->pr);
        char sign_char = sign > 0 ? '+' : (sign < 0 ? '-' : '0');
        char a[128], b[128], c[128], e[128];

        quadmath_snprintf(a, sizeof(a), "%.26Qf", log2q(v->pa));
        quadmath_snprintf(b, sizeof(b), "%.26Qf", log2q(v->pr));
        quadmath_snprintf(c, sizeof(c), "%.26Qf", v->pa / v->pr);
        quadmath_snprintf(e, sizeof(e), "%.26Qf", v->score);
        printf("%-4d 0x%04X   0x%04X   %-6d %-6d %-5c %s %s %s %s %-12llu\n",
               i + 1, v->in, v->out,
               __builtin_popcount((unsigned)v->in), __builtin_popcount((unsigned)v->out),
               sign_char, a, b, c, e, (unsigned long long)v->count);
    }

    printf("\nElapsed seconds: %.3f\n", seconds() - start);
    puts("\nGrouping conditions:\n"
         "  1. Equal absolute bias within EPS=1e-28.\n"
         "  2. Equal input active byte count.\n"
         "  3. Equal output active byte count.\n"
         "  4. Equal bias sign.\n"
         "A representative mask pair is printed for each group.");

    puts("NOTE: binary128 is high precision, not a rigorous interval proof.");

    free(local);
    return 0;
}
