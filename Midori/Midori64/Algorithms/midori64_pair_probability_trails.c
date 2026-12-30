/*
 * Midori64: probability of a given truncated differential (meet-in-the-middle)
 * and its ten most probable truncated characteristics.
 * Build: gcc -O3 -std=gnu11 midori64_pair_probability_trails.c -lquadmath -lm -o midori64_pair_probability_trails
 * ROUNDS is the number of rounds with MixColumns (r-round Midori64: ROUNDS = r - 1).
 * Pattern encoding: cell i corresponds to bit 15 - i.
 * Set the input and output active cells in main().
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <quadmath.h>

#ifndef ROUNDS
#define ROUNDS 8
#endif
#define BLOCK_SIZE 16
#define NUM_COLUMNS 4
#define MASK_COUNT (1u << BLOCK_SIZE)

typedef unsigned __int128 u128;

typedef struct {
    uint8_t active[BLOCK_SIZE];
} state_t;

typedef struct {
    __float128 prob;
    u128 paths;
} entry_t;

static const uint8_t dest[BLOCK_SIZE] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};

static __float128 P_ij(int i, int j)
{
    const __float128 q = 1.0Q / 15.0Q, q2 = q * q, q3 = q2 * q;

    if (i == 0 && j == 0)
        return 1.0Q;
    if (j > i)
        return 0.0Q;
    switch (i) {
    case 4:
        switch (j) {
        case 0: return 1 - 4 * q + 10 * q2 - 6 * q3;
        case 1: return q - 4 * q2 + 3 * q3;
        case 2: return q2 - q3;
        default: return 0.0Q;
        }
    case 3:
        switch (j) {
        case 0: return 1 - 4 * q + 3 * q2;
        case 1: return q - q2;
        case 3: return q2;
        default: return 0.0Q;
        }
    case 2:
        switch (j) {
        case 0: return 1 - q;
        case 2: return q;
        default: return 0.0Q;
        }
    case 1:
        return (j == 1) ? 1.0Q : 0.0Q;
    default:
        return (j == 0) ? 1.0Q : 0.0Q;
    }
}

static int column_outputs(uint8_t inmask, uint8_t outmask[16], __float128 weights[16])
{
    int i = __builtin_popcount((unsigned)inmask);
    int n = 0;

#define ADD_OUT(m, w) do { outmask[n] = (uint8_t)(m); weights[n] = (w); ++n; } while (0)
    if (i == 0) {
        ADD_OUT(0, P_ij(0, 0));
    } else if (i == 1) {
        ADD_OUT((uint8_t)(0xF ^ inmask), P_ij(1, 1));
    } else if (i == 2) {
        ADD_OUT(0xF, P_ij(2, 0));
        ADD_OUT(inmask, P_ij(2, 2));
    } else {
        for (int j = 0; j <= i; ++j) {
            __float128 p = P_ij(i, j);
            if (p <= 0.0Q)
                continue;
            if (j == i) {
                ADD_OUT((uint8_t)(0xF ^ inmask), p);
            } else {
                for (int passive = 0; passive < 16; ++passive)
                    if (__builtin_popcount((unsigned)passive) == j)
                        ADD_OUT((uint8_t)(0xF ^ passive), p);
            }
        }
    }
#undef ADD_OUT
    return n;
}

static uint16_t apply_pn(uint16_t mask)
{
    uint16_t out = 0;
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (mask & (1u << (15 - dest[i])))
            out |= (uint16_t)(1u << (15 - i));
    return out;
}

static uint16_t inverse_pn(uint16_t mask)
{
    uint16_t in = 0;
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (mask & (1u << (15 - i)))
            in |= (uint16_t)(1u << (15 - dest[i]));
    return in;
}

static void add_entry(entry_t *dst, const entry_t *src, __float128 weight)
{
    if (src->paths == 0 && src->prob == 0.0Q)
        return;
    dst->prob += src->prob * weight;
    dst->paths += src->paths;
}

static void forward_column(entry_t *dist, int col)
{
    entry_t *next = calloc(MASK_COUNT, sizeof(*next));
    if (!next) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    int shift = col * 4;
    for (unsigned mask = 0; mask < MASK_COUNT; ++mask) {
        if (dist[mask].paths == 0 && dist[mask].prob == 0.0Q)
            continue;
        uint8_t x = (uint8_t)((mask >> shift) & 0xF);
        uint8_t outs[16];
        __float128 ws[16];
        int n = column_outputs(x, outs, ws);
        for (int k = 0; k < n; ++k) {
            unsigned outmask = (mask & ~(0xFu << shift)) | ((unsigned)outs[k] << shift);
            add_entry(&next[outmask], &dist[mask], ws[k]);
        }
    }
    memcpy(dist, next, MASK_COUNT * sizeof(*dist));
    free(next);
}

static void forward_round(entry_t *dist)
{
    entry_t *permuted = calloc(MASK_COUNT, sizeof(*permuted));
    if (!permuted) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    for (unsigned m = 0; m < MASK_COUNT; ++m) {
        if (dist[m].paths == 0 && dist[m].prob == 0.0Q)
            continue;
        uint16_t pm = apply_pn((uint16_t)m);
        permuted[pm].prob += dist[m].prob;
        permuted[pm].paths += dist[m].paths;
    }
    memcpy(dist, permuted, MASK_COUNT * sizeof(*dist));
    free(permuted);
    for (int col = 0; col < NUM_COLUMNS; ++col)
        forward_column(dist, col);
}

static void backward_column(entry_t *dist, int col)
{
    entry_t *prev = calloc(MASK_COUNT, sizeof(*prev));
    if (!prev) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    int shift = col * 4;
    for (unsigned outfull = 0; outfull < MASK_COUNT; ++outfull) {
        if (dist[outfull].paths == 0 && dist[outfull].prob == 0.0Q)
            continue;
        uint8_t y = (uint8_t)((outfull >> shift) & 0xF);
        for (int x = 0; x < 16; ++x) {
            uint8_t outs[16];
            __float128 ws[16];
            int n = column_outputs((uint8_t)x, outs, ws);
            for (int k = 0; k < n; ++k) {
                if (outs[k] != y)
                    continue;
                unsigned pred = (outfull & ~(0xFu << shift)) | ((unsigned)x << shift);
                prev[pred].prob += dist[outfull].prob * ws[k];
                prev[pred].paths += dist[outfull].paths;
            }
        }
    }
    memcpy(dist, prev, MASK_COUNT * sizeof(*dist));
    free(prev);
}

static void backward_round(entry_t *dist)
{
    for (int col = NUM_COLUMNS - 1; col >= 0; --col)
        backward_column(dist, col);

    entry_t *unpermuted = calloc(MASK_COUNT, sizeof(*unpermuted));
    if (!unpermuted) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    for (unsigned afterpn = 0; afterpn < MASK_COUNT; ++afterpn) {
        if (dist[afterpn].paths == 0 && dist[afterpn].prob == 0.0Q)
            continue;
        uint16_t before = inverse_pn((uint16_t)afterpn);
        unpermuted[before].prob += dist[afterpn].prob;
        unpermuted[before].paths += dist[afterpn].paths;
    }
    memcpy(dist, unpermuted, MASK_COUNT * sizeof(*dist));
    free(unpermuted);
}

static void print_u128(u128 x)
{
    char buf[64];
    int i = 0;

    if (x == 0) {
        putchar('0');
        return;
    }
    while (x) {
        buf[i++] = (char)('0' + x % 10);
        x /= 10;
    }
    while (i--)
        putchar(buf[i]);
}

#define TOP_K 10

typedef struct {
    __float128 p;
    uint16_t masks[ROUNDS + 1];
} trail_t;

typedef struct {
    int n;
    trail_t t[TOP_K];
} top_t;

static void top_insert(top_t *d, const trail_t *s, __float128 p)
{
    int i = d->n;
    if (i == TOP_K) {
        if (p <= d->t[TOP_K - 1].p)
            return;
        --i;
    } else {
        ++d->n;
    }
    while (i > 0 && p > d->t[i - 1].p) {
        d->t[i] = d->t[i - 1];
        --i;
    }
    d->t[i] = *s;
    d->t[i].p = p;
}

static top_t *top_alloc(void)
{
    top_t *a = calloc(MASK_COUNT, sizeof(*a));
    if (!a) {
        perror("top calloc");
        exit(EXIT_FAILURE);
    }
    return a;
}

static void top_column(top_t **dist, int col, int reverse)
{
    top_t *a = *dist, *b = top_alloc();
    int shift = 4 * col;
    __float128 w[16][16] = {{0}};

    for (int x = 0; x < 16; ++x) {
        uint8_t out[16];
        __float128 ws[16];
        int n = column_outputs((uint8_t)x, out, ws);
        for (int k = 0; k < n; ++k)
            w[x][out[k]] = ws[k];
    }
    for (unsigned m = 0; m < MASK_COUNT; ++m) {
        if (!a[m].n)
            continue;
        int x = (m >> shift) & 15;
        for (int y = 0; y < 16; ++y) {
            __float128 p = reverse ? w[y][x] : w[x][y];
            if (p <= 0)
                continue;
            unsigned z = (m & ~(15u << shift)) | ((unsigned)y << shift);
            for (int k = 0; k < a[m].n; ++k)
                top_insert(&b[z], &a[m].t[k], a[m].t[k].p * p);
        }
    }
    free(a);
    *dist = b;
}

static void top_permute(top_t **dist, int reverse)
{
    top_t *a = *dist, *b = top_alloc();
    for (unsigned m = 0; m < MASK_COUNT; ++m) {
        if (a[m].n) {
            uint16_t z = reverse ? inverse_pn((uint16_t)m) : apply_pn((uint16_t)m);
            b[z] = a[m];
        }
    }
    free(a);
    *dist = b;
}

static void top_round(top_t **dist, int reverse, int boundary)
{
    if (!reverse) {
        top_permute(dist, 0);
        for (int c = 0; c < 4; ++c)
            top_column(dist, c, 0);
    } else {
        for (int c = 3; c >= 0; --c)
            top_column(dist, c, 1);
        top_permute(dist, 1);
    }
    for (unsigned m = 0; m < MASK_COUNT; ++m)
        for (int k = 0; k < (*dist)[m].n; ++k)
            (*dist)[m].t[k].masks[boundary] = (uint16_t)m;
}

static void print_top_trails(int total_rounds, uint16_t input, uint16_t target, int split, __float128 total)
{
    top_t *f = top_alloc(), *b = top_alloc();

    f[input].n = 1;
    f[input].t[0].p = 1;
    f[input].t[0].masks[0] = input;
    b[target].n = 1;
    b[target].t[0].p = 1;
    b[target].t[0].masks[total_rounds] = target;
    for (int r = 1; r <= split; ++r)
        top_round(&f, 0, r);
    for (int r = total_rounds; r > split; --r)
        top_round(&b, 1, r - 1);

    top_t best = {0};
    for (unsigned m = 0; m < MASK_COUNT; ++m) {
        for (int i = 0; i < f[m].n; ++i) {
            for (int j = 0; j < b[m].n; ++j) {
                __float128 p = f[m].t[i].p * b[m].t[j].p;
                if (best.n == TOP_K && p <= best.t[TOP_K - 1].p)
                    continue;
                trail_t t = f[m].t[i];
                for (int r = split + 1; r <= total_rounds; ++r)
                    t.masks[r] = b[m].t[j].masks[r];
                top_insert(&best, &t, p);
            }
        }
    }
    free(f);
    free(b);

    printf("\nTOP %d INDIVIDUAL TRUNCATED CHARACTERISTICS\n", best.n);
    __float128 sum = 0;
    for (int i = 0; i < best.n; ++i) {
        trail_t *t = &best.t[i];
        char p[100], l[100], share[100];
        sum += t->p;
        quadmath_snprintf(p, sizeof p, "%.20Qe", t->p);
        quadmath_snprintf(l, sizeof l, "%.15Qf", log2q(t->p));
        quadmath_snprintf(share, sizeof share, "%.12Qe", 100 * t->p / total);
        printf("%2d  P=%s  log2(P)=%s  share=%s%%\n    ", i + 1, p, l, share);
        for (int r = 0; r <= total_rounds; ++r)
            printf("%s0x%04X", r ? " -> " : "", t->masks[r]);
        putchar('\n');
    }
    if (total > 0) {
        char s[100], q[100];
        quadmath_snprintf(s, sizeof s, "%.20Qe", sum);
        quadmath_snprintf(q, sizeof q, "%.12Qe", 100 * sum / total);
        printf("Top %d probability sum: %s\nTop %d contribution: %s%%\n", best.n, s, best.n, q);
    }
}

int main(void)
{
    const int total_rounds = ROUNDS;

    if (total_rounds < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return EXIT_FAILURE;
    }

    /* Input and output active cells (0..15, left to right). */
    state_t in = {0};
    in.active[2] = 1;
    in.active[7] = 1;
    in.active[8] = 1;

    state_t tgt = {0};
    tgt.active[12] = 1;
    tgt.active[14] = 1;
    tgt.active[15] = 1;

    uint16_t input = 0, target = 0;
    for (int i = 0; i < BLOCK_SIZE; ++i) {
        if (in.active[i])
            input |= (uint16_t)(1u << (15 - i));
        if (tgt.active[i])
            target |= (uint16_t)(1u << (15 - i));
    }

    int split = (total_rounds + 1) / 2;
    entry_t *forward = calloc(MASK_COUNT, sizeof(*forward));
    entry_t *backward = calloc(MASK_COUNT, sizeof(*backward));
    if (!forward || !backward) {
        perror("calloc");
        free(forward);
        free(backward);
        return EXIT_FAILURE;
    }

    forward[input].prob = 1.0Q;
    forward[input].paths = 1;
    for (int r = 0; r < split; ++r)
        forward_round(forward);

    backward[target].prob = 1.0Q;
    backward[target].paths = 1;
    for (int r = total_rounds; r > split; --r)
        backward_round(backward);

    __float128 total_prob = 0.0Q;
    u128 total_paths = 0;
    unsigned matched_masks = 0;
    for (unsigned mask = 0; mask < MASK_COUNT; ++mask) {
        if (forward[mask].paths == 0 || backward[mask].paths == 0)
            continue;
        ++matched_masks;
        total_prob += forward[mask].prob * backward[mask].prob;
        total_paths += forward[mask].paths * backward[mask].paths;
    }

    printf("\nMeet-in-the-middle truncated-differential search\n");
    printf("Rounds (MC layers): %d\n", total_rounds);
    printf("Split: after MC layer %d (ceil(N/2))\n", split);
    printf("Input mask:  0x%04X\n", input);
    printf("Target mask: 0x%04X\n", target);
    printf("Input active nibble indices: ");
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (input & (1u << (15 - i)))
            printf("%d ", i);
    printf("\nTarget active nibble indices: ");
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (target & (1u << (15 - i)))
            printf("%d ", i);
    printf("\nMatching intermediate masks: %u\n", matched_masks);
    printf("Contributing paths: ");
    print_u128(total_paths);
    putchar('\n');

    if (total_prob > 0.0Q) {
        char pbuf[160], lbuf[160];
        quadmath_snprintf(pbuf, sizeof(pbuf), "%.36Qe", total_prob);
        quadmath_snprintf(lbuf, sizeof(lbuf), "%.36Qf", log2q(total_prob));
        printf("Total probability: %s\n", pbuf);
        printf("log2(total probability): %s\n", lbuf);
    } else {
        puts("Total probability: 0");
        puts("log2(total probability): -inf (zero probability)");
    }

    entry_t *direct = calloc(MASK_COUNT, sizeof(*direct));
    if (!direct) {
        perror("calloc");
        return 2;
    }
    direct[input].prob = 1.0Q;
    direct[input].paths = 1;
    for (int r = 0; r < total_rounds; r++)
        forward_round(direct);

    char directbuf[160], diffbuf[160];
    quadmath_snprintf(directbuf, sizeof(directbuf), "%.36Qe", direct[target].prob);
    quadmath_snprintf(diffbuf, sizeof(diffbuf), "%.12Qe", fabsq(total_prob - direct[target].prob));
    printf("Forward-only probability: %s\n", directbuf);
    printf("Absolute difference: %s\n", diffbuf);

    free(direct);
    print_top_trails(total_rounds, input, target, split, total_prob);

    free(forward);
    free(backward);
    return 0;
}
