/*
 * SKINNY128: truncated differentials with the smallest data complexity (MPFR, 256-bit precision).
 * Build: gcc -O3 -std=c11 -fopenmp skinny128_min_data_mpfr.c -lmpfr -lgmp -lm -o skinny128_min_data_mpfr
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Success probabilities: alpha = beta = 0.05.
 * Single differential: add -DCHECK_PAIR_ONLY -DCHECK_INPUT=0x.... -DCHECK_OUTPUT=0x....
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpfr.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef ROUNDS
#define ROUNDS 9
#endif
#ifndef INPUT_LIMIT
#define INPUT_LIMIT 65535u
#endif
#ifndef CHECK_INPUT
#define CHECK_INPUT 0x0001
#endif
#ifndef CHECK_OUTPUT
#define CHECK_OUTPUT 0x68A0
#endif
#ifndef TOP
#define TOP 5000
#endif
#define PREC 256
#define S 65536u
#define RN MPFR_RNDN

static const int input_indices[4][4] = {
    {0, 7, 10, 13},
    {1, 4, 11, 14},
    {2, 5, 8, 15},
    {3, 6, 9, 12}};

static uint16_t perm[S], unpack[S], rot[S], reps[S], first[S];
static unsigned mult[S], nc;
static mpfr_t w[16][16], pr[S], ln20, ln40, eps;
static uint8_t outs[16][16], counts[16];

typedef struct {
    mpfr_t score, log2n, pa, rand;
    uint16_t in, out;
    uint64_t count;
} best_t;

typedef struct {
    best_t *v;
    int n;
} top_t;

static uint16_t rotate_cols(uint16_t m)
{
    uint16_t x = 0;
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            if (m & (1u << (15 - (4 * r + c))))
                x |= (uint16_t)(1u << (15 - (4 * r + ((c + 1) & 3))));
    return x;
}

static void init_sym(void)
{
    for (unsigned m = 0; m < S; m++)
        rot[m] = rotate_cols((uint16_t)m);
    for (unsigned m = 1; m <= INPUT_LIMIT; m++) {
        unsigned o1 = rot[m], o2 = rot[o1], o3 = rot[o2];
        if (rot[o3] != m)
            abort();
        unsigned key = m;
        if (o1 < key)
            key = o1;
        if (o2 < key)
            key = o2;
        if (o3 < key)
            key = o3;
        if (!first[key]) {
            first[key] = (uint16_t)m;
            reps[nc++] = (uint16_t)m;
        }
        mult[first[key]]++;
    }
    unsigned total = 0;
    for (unsigned i = 0; i < nc; i++)
        total += mult[reps[i]];
    if (total != INPUT_LIMIT)
        abort();
    fprintf(stderr, "Symmetry orbits: %u; represented inputs: %u\n", nc, total);
}

static void setui(mpfr_t x, unsigned long v)
{
    mpfr_set_ui(x, v, RN);
}

static void init_best(best_t *b)
{
    mpfr_inits2(PREC, b->score, b->log2n, b->pa, b->rand, (mpfr_ptr)0);
    b->count = 0;
}

static void clear_best(best_t *b)
{
    mpfr_clears(b->score, b->log2n, b->pa, b->rand, (mpfr_ptr)0);
}

static void copy_best(best_t *d, const best_t *s)
{
    mpfr_set(d->score, s->score, RN);
    mpfr_set(d->log2n, s->log2n, RN);
    mpfr_set(d->pa, s->pa, RN);
    mpfr_set(d->rand, s->rand, RN);
    d->in = s->in;
    d->out = s->out;
    d->count = s->count;
}

static void init_top(top_t *t)
{
    t->v = malloc(TOP * sizeof(best_t));
    if (!t->v) {
        perror("malloc top");
        exit(2);
    }
    t->n = 0;
    for (int i = 0; i < TOP; i++)
        init_best(&t->v[i]);
}

static void clear_top(top_t *t)
{
    for (int i = 0; i < TOP; i++)
        clear_best(&t->v[i]);
    free(t->v);
}

/* Column transitions of Table A2: probability num * 254^power / 255^den_power. */
static void rule(int a, int b, unsigned num, unsigned power, unsigned den_power)
{
    mpfr_t v;

    mpfr_init2(v, PREC);
    setui(v, num);
    for (unsigned k = 0; k < power; k++)
        mpfr_mul_ui(v, v, 254, RN);
    for (unsigned k = 0; k < den_power; k++)
        mpfr_div_ui(v, v, 255, RN);
    mpfr_add(w[a][b], w[a][b], v, RN);
    mpfr_clear(v);
}

static void init_rules(void)
{
    rule(0, 0, 1, 0, 0);
    rule(1, 8, 1, 0, 0);
    rule(2, 11, 1, 0, 0);
    rule(3, 3, 1, 0, 1);
    rule(3, 11, 1, 1, 1);
    rule(4, 2, 1, 0, 0);
    rule(5, 10, 1, 0, 0);
    rule(6, 9, 1, 0, 1);
    rule(6, 11, 1, 1, 1);
    rule(7, 1, 1, 0, 2);
    rule(7, 3, 1, 1, 2);
    rule(7, 9, 1, 1, 2);
    rule(7, 11, 1, 2, 2);
    rule(8, 13, 1, 0, 0);
    rule(9, 5, 1, 0, 1);
    rule(9, 13, 1, 1, 1);
    rule(10, 6, 1, 0, 1);
    rule(10, 15, 1, 1, 1);
    rule(11, 7, 1, 1, 2);
    rule(11, 14, 1, 0, 1);
    rule(11, 15, 1, 2, 2);
    rule(12, 15, 1, 0, 0);
    rule(13, 7, 1, 0, 1);
    rule(13, 15, 1, 1, 1);
    rule(14, 4, 1, 0, 2);
    rule(14, 6, 1, 1, 2);
    rule(14, 13, 1, 1, 2);
    rule(14, 15, 1, 2, 2);
    rule(15, 5, 1, 1, 3);
    rule(15, 7, 1, 2, 3);
    rule(15, 12, 1, 0, 2);
    rule(15, 13, 1, 2, 3);
    rule(15, 14, 1, 1, 2);
    rule(15, 15, 1, 3, 3);

    mpfr_t sum, one, diff;
    mpfr_inits2(PREC, sum, one, diff, (mpfr_ptr)0);
    setui(one, 1);
    for (int a = 0; a < 16; a++) {
        setui(sum, 0);
        for (int b = 0; b < 16; b++)
            mpfr_add(sum, sum, w[a][b], RN);
        mpfr_sub(diff, sum, one, RN);
        mpfr_abs(diff, diff, RN);
        if (mpfr_cmp_ui(sum, 0) <= 0 || mpfr_cmp_d(diff, 1e-50) > 0) {
            fprintf(stderr, "Bad MC row %X: ", a);
            mpfr_fprintf(stderr, "%.18Re\n", sum);
            exit(2);
        }
        for (int b = 0; b < 16; b++)
            if (!mpfr_zero_p(w[a][b]))
                mpfr_div(w[a][b], w[a][b], sum, RN);
    }
    mpfr_clears(sum, one, diff, (mpfr_ptr)0);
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
    mpfr_t den, num;

    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++) {
            mpfr_init2(w[a][b], PREC);
            mpfr_set_zero(w[a][b], 0);
        }
    for (unsigned m = 0; m < S; m++) {
        mpfr_init2(pr[m], PREC);
        mpfr_set_zero(pr[m], 0);
    }
    mpfr_inits2(PREC, ln20, ln40, eps, (mpfr_ptr)0);
    setui(ln20, 20);
    mpfr_log(ln20, ln20, RN);
    setui(ln40, 40);
    mpfr_log(ln40, ln40, RN);
    setui(eps, 1);
    mpfr_div_2ui(eps, eps, 80, RN);
    init_rules();
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            if (!mpfr_zero_p(w[a][b]))
                outs[a][counts[a]++] = (uint8_t)b;

    mpfr_inits2(PREC, den, num, (mpfr_ptr)0);
    setui(den, 1);
    mpfr_mul_2ui(den, den, 128, RN);
    mpfr_sub_ui(den, den, 1, RN);
    for (unsigned m = 0; m < S; m++) {
        perm[m] = pack_after_sr((uint16_t)m);
        unpack[m] = unpack_after_mc((uint16_t)m);
        setui(num, 1);
        for (int k = 0; k < __builtin_popcount(m); k++)
            mpfr_mul_ui(num, num, 255, RN);
        mpfr_div(pr[m], num, den, RN);
    }
    mpfr_clears(den, num, (mpfr_ptr)0);
}

static mpfr_t *make_vec(void)
{
    mpfr_t *v = malloc(S * sizeof(mpfr_t));
    if (!v) {
        perror("vector malloc");
        exit(2);
    }
    for (unsigned i = 0; i < S; i++) {
        mpfr_init2(v[i], PREC);
        mpfr_set_zero(v[i], 0);
    }
    return v;
}

static void free_vec(mpfr_t *v)
{
    for (unsigned i = 0; i < S; i++)
        mpfr_clear(v[i]);
    free(v);
}

static void column(mpfr_t *src, mpfr_t *dst, int c)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
            mpfr_t v[16];
            for (int b = 0; b < 16; b++) {
                mpfr_init2(v[b], PREC);
                mpfr_set_zero(v[b], 0);
            }
            for (unsigned a = 0; a < 16; a++) {
                mpfr_ptr x = src[base + off + (a << shift)];
                if (mpfr_zero_p(x))
                    continue;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    mpfr_fma(v[b], x, w[a][b], v[b], RN);
                }
            }
            for (unsigned b = 0; b < 16; b++) {
                mpfr_set(dst[base + off + (b << shift)], v[b], RN);
                mpfr_clear(v[b]);
            }
        }
    }
}

static void round_step(mpfr_t *d, mpfr_t *t)
{
    for (unsigned m = 0; m < S; m++)
        mpfr_set(t[perm[m]], d[m], RN);
    column(t, d, 0);
    column(d, t, 1);
    column(t, d, 2);
    column(d, t, 3);
    for (unsigned m = 0; m < S; m++)
        mpfr_set(d[unpack[m]], t[m], RN);
}

static void printnum(const mpfr_t x, int digits)
{
    mpfr_printf("%.*Rf", digits, x);
}

static void print_ratio(const mpfr_t pa, const mpfr_t rand)
{
    mpfr_t delta, ab, threshold, logbias, ratio;

    mpfr_inits2(PREC, delta, ab, threshold, logbias, ratio, (mpfr_ptr)0);
    mpfr_sub(delta, pa, rand, RN);
    mpfr_div(delta, delta, rand, RN);
    mpfr_abs(ab, delta, RN);
    mpfr_set_str(threshold, "5e-21", 10, RN);
    if (mpfr_zero_p(delta)) {
        printf("1 (256-bit equal)");
    } else if (mpfr_less_p(ab, threshold)) {
        mpfr_log2(logbias, ab, RN);
        printf("1 %c 2^(", mpfr_sgn(delta) > 0 ? '+' : '-');
        printnum(logbias, 15);
        printf(")");
    } else {
        mpfr_div(ratio, pa, rand, RN);
        printnum(ratio, 20);
    }
    mpfr_clears(delta, ab, threshold, logbias, ratio, (mpfr_ptr)0);
}

static void calc_score(mpfr_t log2n, mpfr_t score, const mpfr_t pa, const mpfr_t rand, int n)
{
    mpfr_t delta, a, b, term, t, capacity, l255, nl;

    mpfr_inits2(PREC, delta, a, b, term, t, capacity, l255, nl, (mpfr_ptr)0);
    mpfr_sub(delta, pa, rand, RN);
    mpfr_abs(delta, delta, RN);
    mpfr_mul(a, pa, ln20, RN);
    mpfr_sqrt(a, a, RN);
    mpfr_mul(b, rand, ln40, RN);
    mpfr_sqrt(b, b, RN);
    mpfr_add(term, a, b, RN);
    mpfr_div(term, term, delta, RN);
    mpfr_log2(log2n, term, RN);
    mpfr_mul_ui(log2n, log2n, 2, RN);
    setui(t, 3);
    mpfr_log2(t, t, RN);
    mpfr_add(log2n, log2n, t, RN);

    setui(l255, 255);
    mpfr_log2(l255, l255, RN);
    mpfr_mul_ui(nl, l255, (unsigned)n, RN);
    setui(capacity, (unsigned)(8 * n));
    mpfr_add(capacity, capacity, nl, RN);
    mpfr_sub_ui(capacity, capacity, 1, RN);
    if (mpfr_lessequal_p(log2n, capacity)) {
        mpfr_add_ui(score, log2n, 1, RN);
        mpfr_sub(score, score, nl, RN);
        mpfr_add_ui(score, score, (unsigned)(8 * n), RN);
        mpfr_div_ui(score, score, 2, RN);
    } else {
        mpfr_add_ui(score, log2n, 1, RN);
        mpfr_sub(score, score, nl, RN);
    }
    mpfr_clears(delta, a, b, term, t, capacity, l255, nl, (mpfr_ptr)0);
}

static void offer(top_t *t, uint16_t in, uint16_t out, const mpfr_t pa, const mpfr_t rand, uint64_t mult)
{
    if (mpfr_sgn(pa) <= 0 || mpfr_sgn(rand) <= 0 || mpfr_equal_p(pa, rand))
        return;

    mpfr_t score, log2n, diff;
    mpfr_inits2(PREC, score, log2n, diff, (mpfr_ptr)0);
    calc_score(log2n, score, pa, rand, __builtin_popcount((unsigned)in));

    if (t->n == TOP) {
        mpfr_sub(diff, score, t->v[t->n - 1].score, RN);
        if (mpfr_greater_p(diff, eps))
            goto done;
    }

    {
        int lo = 0, hi = t->n;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            mpfr_sub(diff, score, t->v[mid].score, RN);
            if (mpfr_greater_p(diff, eps))
                lo = mid + 1;
            else
                hi = mid;
        }
        if (lo < t->n) {
            mpfr_sub(diff, t->v[lo].score, score, RN);
            if (!mpfr_greater_p(diff, eps)) {
                t->v[lo].count += mult;
                goto done;
            }
        }
    }

    int pos;
    {
        int lo = 0, hi = t->n;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (mpfr_less_p(t->v[mid].score, score))
                lo = mid + 1;
            else
                hi = mid;
        }
        pos = lo;
    }
    if (pos >= TOP)
        goto done;
    if (t->n < TOP)
        t->n++;
    for (int i = t->n - 1; i > pos; i--)
        copy_best(&t->v[i], &t->v[i - 1]);
    mpfr_set(t->v[pos].score, score, RN);
    mpfr_set(t->v[pos].log2n, log2n, RN);
    mpfr_set(t->v[pos].pa, pa, RN);
    mpfr_set(t->v[pos].rand, rand, RN);
    t->v[pos].in = in;
    t->v[pos].out = out;
    t->v[pos].count = mult;

done:
    mpfr_clears(score, log2n, diff, (mpfr_ptr)0);
}

static void merge(top_t *dst, const top_t *src)
{
    for (int i = 0; i < src->n; i++)
        offer(dst, src->v[i].in, src->v[i].out, src->v[i].pa, src->v[i].rand, src->v[i].count);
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
    mpfr_t *a = make_vec(), *b = make_vec(), *t = make_vec(), df, tol;
    unsigned samples[] = {1, 0x68A0};

    mpfr_inits2(PREC, df, tol, (mpfr_ptr)0);
    mpfr_set_ui(tol, 1, RN);
    mpfr_div_2ui(tol, tol, 200, RN);
    for (unsigned j = 0; j < 2; j++) {
        for (unsigned m = 0; m < S; m++) {
            mpfr_set_zero(a[m], 0);
            mpfr_set_zero(b[m], 0);
        }
        setui(a[samples[j]], 1);
        setui(b[rot[samples[j]]], 1);
        for (int r = 0; r < ROUNDS; r++) {
            round_step(a, t);
            round_step(b, t);
        }
        for (unsigned m = 0; m < S; m++) {
            mpfr_sub(df, a[m], b[rot[m]], RN);
            mpfr_abs(df, df, RN);
            if (mpfr_greater_p(df, tol))
                abort();
        }
    }
    mpfr_clears(df, tol, (mpfr_ptr)0);
    free_vec(a);
    free_vec(b);
    free_vec(t);
    fprintf(stderr, "Symmetry DP self-test passed\n");
}
#endif

int main(void)
{
    if (ROUNDS < 1 || INPUT_LIMIT > S - 1) {
        fprintf(stderr, "Invalid rounds or input limit\n");
        return 1;
    }
    init();

#ifdef CHECK_PAIR_ONLY
    mpfr_t *d = make_vec(), *t = make_vec();
    setui(d[CHECK_INPUT], 1);
    for (int r = 0; r < ROUNDS; r++)
        round_step(d, t);
    printf("CHECK_PAIR rounds=%d input=0x%04X output=0x%04X\n", ROUNDS, CHECK_INPUT, CHECK_OUTPUT);
    printf("Pa = ");
    printnum(d[CHECK_OUTPUT], 70);
    printf("\nPr = ");
    printnum(pr[CHECK_OUTPUT], 70);
    printf("\nPa/Pr = ");
    print_ratio(d[CHECK_OUTPUT], pr[CHECK_OUTPUT]);

    mpfr_t a, b, log2n, score;
    mpfr_inits2(PREC, a, b, log2n, score, (mpfr_ptr)0);
    if (mpfr_sgn(d[CHECK_OUTPUT]) > 0) {
        mpfr_log2(a, d[CHECK_OUTPUT], RN);
        printf("\nlog2(Pa) = ");
        printnum(a, 35);
    }
    mpfr_log2(b, pr[CHECK_OUTPUT], RN);
    printf("\nlog2(Pr) = ");
    printnum(b, 35);
    if (mpfr_sgn(d[CHECK_OUTPUT]) > 0 && !mpfr_equal_p(d[CHECK_OUTPUT], pr[CHECK_OUTPUT])) {
        calc_score(log2n, score, d[CHECK_OUTPUT], pr[CHECK_OUTPUT], __builtin_popcount(CHECK_INPUT));
        printf("\nlog2(N) = ");
        printnum(log2n, 35);
        printf("\nlog2(Data) = ");
        printnum(score, 35);
    }
    printf("\n");
    mpfr_clears(a, b, log2n, score, (mpfr_ptr)0);
    free_vec(d);
    free_vec(t);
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
    top_t *local = malloc((size_t)threads * sizeof(top_t));
    if (!local)
        return 2;
    for (int i = 0; i < threads; i++)
        init_top(&local[i]);

    double start = seconds();
    fprintf(stderr, "SKINNY-128 MPFR %d-bit: %d rounds, %u inputs, 65535 outputs, threads %d\n",
            PREC, ROUNDS, INPUT_LIMIT, threads);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        mpfr_t *d = make_vec(), *t = make_vec();

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (unsigned ci = 0; ci < nc; ci++) {
            unsigned in = reps[ci];
            for (unsigned m = 0; m < S; m++)
                mpfr_set_zero(d[m], 0);
            setui(d[in], 1);
            for (int r = 0; r < ROUNDS; r++)
                round_step(d, t);
            for (unsigned out = 1; out < S; out++)
                offer(&local[tid], (uint16_t)in, (uint16_t)out, d[out], pr[out], mult[in]);

            if ((ci + 1) % 4096 == 0) {
#ifdef _OPENMP
#pragma omp critical(progress)
#endif
                fprintf(stderr, "Completed orbit %u / %u; %.1f seconds\n", ci + 1, nc, seconds() - start);
            }
        }
        free_vec(d);
        free_vec(t);
    }

    top_t all;
    init_top(&all);
    for (int i = 0; i < threads; i++)
        merge(&all, &local[i]);

    printf("\nSKINNY128 MPFR %d-bit, %d rounds, %u nonzero inputs, 65535 nonzero outputs\n", PREC, ROUNDS, INPUT_LIMIT);
    printf("Rank Input  Output  log2(Pa)  log2(Pr)  Pa/Pr  log2(N)  log2(Data)  Multiplicity\n");
    for (int i = 0; i < all.n; i++) {
        best_t *v = &all.v[i];
        mpfr_t a, b;
        mpfr_inits2(PREC, a, b, (mpfr_ptr)0);
        printf("%d 0x%04X 0x%04X ", i + 1, v->in, v->out);
        mpfr_log2(a, v->pa, RN);
        mpfr_log2(b, v->rand, RN);
        printnum(a, 24);
        printf(" ");
        printnum(b, 24);
        printf(" ");
        print_ratio(v->pa, v->rand);
        printf(" ");
        printnum(v->log2n, 24);
        printf(" ");
        printnum(v->score, 24);
        printf(" %llu\n", (unsigned long long)v->count);
        mpfr_clears(a, b, (mpfr_ptr)0);
    }
    printf("Elapsed seconds: %.3f\n", seconds() - start);
    puts("Ranked by increasing log2(Data): (log2(N)+1-n*log2(255/256))/2 if log2(N)<=8n+n*log2(255)-1; "
         "otherwise log2(N)+1-n*log2(255).");
    if (all.n == 0)
        fprintf(stderr, "ERROR: No ranked results. Check DP initialization.\n");

    for (int i = 0; i < threads; i++)
        clear_top(&local[i]);
    free(local);
    clear_top(&all);
#endif
    return 0;
}
