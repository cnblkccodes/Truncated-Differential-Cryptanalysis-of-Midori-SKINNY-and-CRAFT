/*
 * SKINNY64: probability of a given truncated differential (meet-in-the-middle, binary128)
 * and its ten most probable truncated characteristics.
 * Build: gcc -O3 -std=gnu11 skinny64_pair_probability_trails.c -lquadmath -lm -o skinny64_pair_probability_trails
 * ROUNDS is the number of rounds of the truncated differential itself; the one-round
 * extensions at both ends used in the paper are not included.
 * Pattern encoding: cell i = 4*row + column corresponds to bit 15 - i.
 * Set the input and output active cells in main().
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <quadmath.h>

#ifndef ROUNDS
#define ROUNDS 9
#endif
#define BLOCK_SIZE 16
#define NUM_COLUMNS 4
#define MASK_COUNT (1u << BLOCK_SIZE)
#define MAX_OUT_PER_IN 8

typedef unsigned __int128 u128;

typedef struct {
    uint8_t active[BLOCK_SIZE];
} state_t;

typedef struct {
    __float128 prob;
    u128 paths;
} entry_t;

/* Column transitions of Table A2; packed column masks have the top row as bit 3. */
static const int input_indices[4][4] = {
    {0, 7, 10, 13},
    {1, 4, 11, 14},
    {2, 5, 8, 15},
    {3, 6, 9, 12}};

static int rule_count[16];
static uint8_t rule_out_mask[16][MAX_OUT_PER_IN];
static __float128 rule_prob[16][MAX_OUT_PER_IN];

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

static void init_rules(void)
{
    memset(rule_count, 0, sizeof(rule_count));
    add_rule(0, 0, 1);
    add_rule(1, 8, 1);
    add_rule(2, 11, 1);
    add_rule(3, 3, 1.0Q / 15);
    add_rule(3, 11, 14.0Q / 15);
    add_rule(4, 2, 1);
    add_rule(5, 10, 1);
    add_rule(6, 9, 1.0Q / 15);
    add_rule(6, 11, 14.0Q / 15);
    add_rule(7, 1, 1.0Q / 225);
    add_rule(7, 3, 14.0Q / 225);
    add_rule(7, 9, 14.0Q / 225);
    add_rule(7, 11, 196.0Q / 225);
    add_rule(8, 13, 1);
    add_rule(9, 5, 1.0Q / 15);
    add_rule(9, 13, 14.0Q / 15);
    add_rule(10, 6, 1.0Q / 15);
    add_rule(10, 15, 14.0Q / 15);
    add_rule(11, 7, 14.0Q / 225);
    add_rule(11, 14, 1.0Q / 15);
    add_rule(11, 15, 196.0Q / 225);
    add_rule(12, 15, 1);
    add_rule(13, 7, 1.0Q / 15);
    add_rule(13, 15, 14.0Q / 15);
    add_rule(14, 4, 1.0Q / 225);
    add_rule(14, 6, 14.0Q / 225);
    add_rule(14, 13, 14.0Q / 225);
    add_rule(14, 15, 196.0Q / 225);
    add_rule(15, 5, 14.0Q / 3375);
    add_rule(15, 7, 196.0Q / 3375);
    add_rule(15, 12, 15.0Q / 3375);
    add_rule(15, 13, 196.0Q / 3375);
    add_rule(15, 14, 14.0Q / 225);
    add_rule(15, 15, 2744.0Q / 3375);
    verify_and_normalize_rules();
}

static int column_outputs(uint8_t inmask, uint8_t outmask[16], __float128 weights[16])
{
    int n = rule_count[inmask];
    for (int k = 0; k < n; ++k) {
        outmask[k] = rule_out_mask[inmask][k];
        weights[k] = rule_prob[inmask][k];
    }
    return n;
}

static uint16_t apply_pn(uint16_t mask)
{
    uint16_t packed = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (mask & (1u << (15 - input_indices[c][r])))
                packed |= (uint16_t)(1u << (4 * c + 3 - r));
    return packed;
}

static uint16_t inverse_pn(uint16_t packed)
{
    uint16_t mask = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (packed & (1u << (4 * c + 3 - r)))
                mask |= (uint16_t)(1u << (15 - input_indices[c][r]));
    return mask;
}

static uint16_t transpose_state(uint16_t packed)
{
    uint16_t mask = 0;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            if (packed & (1u << (4 * c + 3 - r)))
                mask |= (uint16_t)(1u << (15 - (4 * r + c)));
    return mask;
}

static entry_t *alloc_dist(void)
{
    entry_t *p = calloc(MASK_COUNT, sizeof(*p));
    if (!p) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

static void transpose_distribution(entry_t *dist)
{
    entry_t *next = alloc_dist();
    for (unsigned m = 0; m < MASK_COUNT; ++m)
        next[transpose_state((uint16_t)m)] = dist[m];
    memcpy(dist, next, MASK_COUNT * sizeof(*dist));
    free(next);
}

static void inverse_transpose_distribution(entry_t *dist)
{
    entry_t *next = alloc_dist();
    for (unsigned packed = 0; packed < MASK_COUNT; ++packed)
        next[packed] = dist[transpose_state((uint16_t)packed)];
    memcpy(dist, next, MASK_COUNT * sizeof(*dist));
    free(next);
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
    entry_t *next = alloc_dist();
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
    entry_t *permuted = alloc_dist();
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
    transpose_distribution(dist);
}

static void backward_column(entry_t *dist, int col)
{
    entry_t *prev = alloc_dist();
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
    inverse_transpose_distribution(dist);
    for (int col = NUM_COLUMNS - 1; col >= 0; --col)
        backward_column(dist, col);
    entry_t *unpermuted = alloc_dist();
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

static void top_transpose(top_t **dist, int reverse)
{
    top_t *a = *dist, *b = top_alloc();
    for (unsigned m = 0; m < MASK_COUNT; ++m) {
        uint16_t z = transpose_state((uint16_t)m);
        if (reverse)
            b[m] = a[z];
        else
            b[z] = a[m];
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
        top_transpose(dist, 0);
    } else {
        top_transpose(dist, 1);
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

    init_rules();
    if (total_rounds < 1) {
        fprintf(stderr, "ROUNDS must be at least 1\n");
        return EXIT_FAILURE;
    }

    /* Input and output active cells (0..15, left to right). */
    state_t in = {0};
    in.active[15] = 1;

    state_t tgt = {0};
    tgt.active[2] = 1;
    tgt.active[10] = 1;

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
    printf("Input pattern (s0..s15):  ");
    for (int i = 15; i >= 0; --i)
        putchar((input & (1u << i)) ? '1' : '0');
    printf("\nTarget pattern (s0..s15): ");
    for (int i = 15; i >= 0; --i)
        putchar((target & (1u << i)) ? '1' : '0');
    printf("\nInput active nibble indices (real SKINNY): ");
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (in.active[i])
            printf("%d ", i);
    printf("\nTarget active nibble indices (real SKINNY): ");
    for (int i = 0; i < BLOCK_SIZE; ++i)
        if (tgt.active[i])
            printf("%d ", i);
    printf("\nMatching intermediate masks: %u\n", matched_masks);
    printf("Contributing paths: ");
    print_u128(total_paths);
    putchar('\n');

    if (total_prob > 0.0Q) {
        char probstr[160], logstr[160];
        quadmath_snprintf(probstr, sizeof(probstr), "%.36Qe", total_prob);
        quadmath_snprintf(logstr, sizeof(logstr), "%.36Qf", log2q(total_prob));
        printf("MITM probability: %s\n", probstr);
        printf("MITM log2(Pa): %s\n", logstr);
    } else {
        puts("MITM probability: 0");
        puts("MITM log2(Pa): -inf");
    }

    entry_t *check = alloc_dist();
    check[input].prob = 1.0Q;
    check[input].paths = 1;
    for (int r = 0; r < total_rounds; r++)
        forward_round(check);
    __float128 direct = check[target].prob;
    __float128 difference = fabsq(direct - total_prob);
    char fstr[160], fdlog[160], diffstr[160];
    quadmath_snprintf(fstr, sizeof(fstr), "%.36Qe", direct);
    quadmath_snprintf(diffstr, sizeof(diffstr), "%.12Qe", difference);
    printf("Forward-only probability: %s\n", fstr);
    if (direct > 0.0Q) {
        quadmath_snprintf(fdlog, sizeof(fdlog), "%.36Qf", log2q(direct));
        printf("Forward-only log2(Pa): %s\n", fdlog);
    } else {
        puts("Forward-only log2(Pa): -inf");
    }
    printf("Absolute difference: %s\n", diffstr);
    free(check);
    print_top_trails(total_rounds, input, target, split, total_prob);

    free(forward);
    free(backward);
    return 0;
}
