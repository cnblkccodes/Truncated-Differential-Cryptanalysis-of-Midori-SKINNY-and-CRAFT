/*
 * CRAFT: probability of a given truncated differential (meet-in-the-middle, binary128).
 * Build: gcc -O3 -std=gnu11 craft_pair_probability.c -lquadmath -lm -o craft_pair_probability
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * ROUNDS = n means n MixColumns and n - 1 PN layers (the last round has no PN);
 * -DLAST_ROUND_PN adds PN to the last round.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Set the input and output active cells in main().
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <quadmath.h>

#ifndef ROUNDS
#define ROUNDS 16
#endif
#define S 65536u
#define MAX_OUT_PER_IN 8

typedef struct {
    uint8_t active[16];
} state_t;

/* PN: output cell i takes input cell pn_source[i]. */
static const uint8_t pn_source[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static __float128 rule_prob[16][MAX_OUT_PER_IN];
static __float128 w[16][16];
static uint8_t outs[16][16], counts[16];
static uint16_t pack[S], unpack[S], perm[S], invperm[S];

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
        invperm[perm[m]] = (uint16_t)m;
    }
}

static void column_forward(const __float128 *src, __float128 *dst, int c)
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

/* Transpose of the column transition (not the inverse cipher MC). */
static void column_backward(const __float128 *src, __float128 *dst, int c)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
            __float128 v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                __float128 z = 0;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    z += src[base + off + (b << shift)] * w[a][b];
                }
                v[a] = z;
            }
            for (unsigned a = 0; a < 16; a++)
                dst[base + off + (a << shift)] = v[a];
        }
    }
}

/* Path counting: the same dynamic programming with every nonzero transition weighted by one. */
static void column_forward_count(const uint64_t *src, uint64_t *dst, int c)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
            uint64_t v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                uint64_t x = src[base + off + (a << shift)];
                if (x == 0)
                    continue;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    v[b] += x;
                }
            }
            for (unsigned b = 0; b < 16; b++)
                dst[base + off + (b << shift)] = v[b];
        }
    }
}

static void column_backward_count(const uint64_t *src, uint64_t *dst, int c)
{
    unsigned shift = 4u * (unsigned)c, stride = 1u << shift;

    for (unsigned base = 0; base < S; base += 16u * stride) {
        for (unsigned off = 0; off < stride; off++) {
            uint64_t v[16] = {0};
            for (unsigned a = 0; a < 16; a++) {
                uint64_t z = 0;
                for (unsigned k = 0; k < counts[a]; k++) {
                    unsigned b = outs[a][k];
                    z += src[base + off + (b << shift)];
                }
                v[a] = z;
            }
            for (unsigned a = 0; a < 16; a++)
                dst[base + off + (a << shift)] = v[a];
        }
    }
}

/* One forward round: MC, then PN if with_pn is set. */
static void forward_round(__float128 *d, __float128 *t, int with_pn)
{
    for (unsigned m = 0; m < S; m++)
        t[pack[m]] = d[m];
    column_forward(t, d, 0);
    column_forward(d, t, 1);
    column_forward(t, d, 2);
    column_forward(d, t, 3);
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            d[perm[unpack[m]]] = t[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            d[unpack[m]] = t[m];
    }
}

/* One backward round: undo PN if with_pn is set, then the transposed MC. */
static void backward_round(__float128 *d, __float128 *t, int with_pn)
{
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            t[pack[invperm[m]]] = d[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            t[pack[m]] = d[m];
    }
    column_backward(t, d, 3);
    column_backward(d, t, 2);
    column_backward(t, d, 1);
    column_backward(d, t, 0);
    for (unsigned m = 0; m < S; m++)
        d[unpack[m]] = t[m];
}

static void forward_round_count(uint64_t *d, uint64_t *t, int with_pn)
{
    for (unsigned m = 0; m < S; m++)
        t[pack[m]] = d[m];
    column_forward_count(t, d, 0);
    column_forward_count(d, t, 1);
    column_forward_count(t, d, 2);
    column_forward_count(d, t, 3);
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            d[perm[unpack[m]]] = t[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            d[unpack[m]] = t[m];
    }
}

static void backward_round_count(uint64_t *d, uint64_t *t, int with_pn)
{
    if (with_pn) {
        for (unsigned m = 0; m < S; m++)
            t[pack[invperm[m]]] = d[m];
    } else {
        for (unsigned m = 0; m < S; m++)
            t[pack[m]] = d[m];
    }
    column_backward_count(t, d, 3);
    column_backward_count(d, t, 2);
    column_backward_count(t, d, 1);
    column_backward_count(d, t, 0);
    for (unsigned m = 0; m < S; m++)
        d[unpack[m]] = t[m];
}

/* Round r (1..total) has PN, except the last round. */
static int round_has_pn(int r, int total)
{
#ifdef LAST_ROUND_PN
    (void)r;
    (void)total;
    return 1;
#else
    return r < total;
#endif
}

static void showq(const char *label, __float128 x)
{
    char buf[160];
    quadmath_snprintf(buf, sizeof(buf), "%.36Qe", x);
    printf("%s%s\n", label, buf);
}

static void showlog(const char *label, __float128 x)
{
    char buf[160];

    if (x <= 0) {
        printf("%s-inf\n", label);
        return;
    }
    quadmath_snprintf(buf, sizeof(buf), "%.36Qf", log2q(x));
    printf("%s%s\n", label, buf);
}

int main(void)
{
    const int total_rounds = ROUNDS;

    if (total_rounds < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return 1;
    }

    /* Input and output active cells (0..15, left to right). */
    state_t in = {0};
    in.active[3] = 1;
    in.active[11] = 1;


    state_t tgt = {0};
    tgt.active[1] = 1;
    tgt.active[9] = 1;


    uint16_t input = 0, target = 0;
    for (int i = 0; i < 16; i++) {
        if (in.active[i])
            input |= (uint16_t)(1u << (15 - i));
        if (tgt.active[i])
            target |= (uint16_t)(1u << (15 - i));
    }

    init();
    __float128 *f = calloc(S, sizeof(*f)), *b = calloc(S, sizeof(*b)), *t = malloc(S * sizeof(*t));
    if (!f || !b || !t) {
        perror("allocation");
        return 2;
    }
    int split = (total_rounds + 1) / 2;
    f[input] = 1.0Q;
    b[target] = 1.0Q;
    for (int r = 1; r <= split; r++)
        forward_round(f, t, round_has_pn(r, total_rounds));
    for (int r = total_rounds; r > split; r--)
        backward_round(b, t, round_has_pn(r, total_rounds));
    __float128 probability = 0;
    unsigned matched = 0;
    for (unsigned m = 0; m < S; m++) {
        if (f[m] != 0 && b[m] != 0) {
            matched++;
            probability += f[m] * b[m];
        }
    }

    uint64_t *cf = calloc(S, sizeof(*cf)), *cb = calloc(S, sizeof(*cb)), *ct = malloc(S * sizeof(*ct));
    if (!cf || !cb || !ct) {
        perror("allocation");
        return 2;
    }
    cf[input] = 1;
    cb[target] = 1;
    for (int r = 1; r <= split; r++)
        forward_round_count(cf, ct, round_has_pn(r, total_rounds));
    for (int r = total_rounds; r > split; r--)
        backward_round_count(cb, ct, round_has_pn(r, total_rounds));
    uint64_t paths = 0;
    for (unsigned m = 0; m < S; m++)
        paths += cf[m] * cb[m];

    int npn = 0;
    for (int r = 1; r <= total_rounds; r++)
        npn += round_has_pn(r, total_rounds);
    printf("CRAFT MITM truncated differential search (binary128)\n");
    printf("Rounds: %d (%d MC, %d PN); split after: %d\n", total_rounds, total_rounds, npn, split);
    printf("Input mask: 0x%04X; target mask: 0x%04X\n", input, target);
    printf("Input active nibble indices:");
    for (int i = 0; i < 16; i++)
        if (in.active[i])
            printf(" %d", i);
    printf("\nTarget active nibble indices:");
    for (int i = 0; i < 16; i++)
        if (tgt.active[i])
            printf(" %d", i);
    printf("\nMatching intermediate masks: %u\n", matched);
    printf("Contributing paths: %llu\n", (unsigned long long)paths);
    showq("MITM probability: ", probability);
    showlog("MITM log2(Pa): ", probability);

    memset(f, 0, S * sizeof(*f));
    f[input] = 1.0Q;
    for (int r = 1; r <= total_rounds; r++)
        forward_round(f, t, round_has_pn(r, total_rounds));
    showq("Forward-only probability: ", f[target]);
    showlog("Forward-only log2(Pa): ", f[target]);
    showq("Absolute difference: ", fabsq(probability - f[target]));

    free(f);
    free(b);
    free(t);
    free(cf);
    free(cb);
    free(ct);
    return 0;
}
