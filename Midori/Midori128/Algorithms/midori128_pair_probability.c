/*
 * Midori128: probability of a given truncated differential (meet-in-the-middle, binary128).
 * Build: gcc -O3 -std=gnu11 midori128_pair_probability.c -lquadmath -lm -o midori128_pair_probability
 * ROUNDS is the number of rounds with MixColumns (r-round Midori128: ROUNDS = r - 1).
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
#define ROUNDS 6
#endif
#define S 65536u
#define CHECK_FORWARD 1

typedef unsigned __int128 u128;

typedef struct {
    uint8_t active[16];
} state_t;

typedef struct {
    __float128 p;
    u128 paths;
} entry_t;

static const uint8_t dest[16] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};

static uint16_t perm[S], invperm[S];
static __float128 w[16][16];
static uint8_t outs[16][16], counts[16];

static void print_u128(u128 x)
{
    char b[64];
    int n = 0;

    if (!x) {
        putchar('0');
        return;
    }
    while (x) {
        b[n++] = (char)('0' + x % 10);
        x /= 10;
    }
    while (n)
        putchar(b[--n]);
}

static __float128 pij(int i, int j)
{
    const __float128 q = 1.0Q / 255.0Q, q2 = q * q, q3 = q2 * q;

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
        return j == 1 ? 1.0Q : 0.0Q;
    default:
        return j == 0 ? 1.0Q : 0.0Q;
    }
}

static void init(void)
{
    for (unsigned a = 0; a < 16; a++) {
        int i = __builtin_popcount(a);
        if (i == 0) {
            w[a][0] = 1;
        } else if (i == 1) {
            w[a][15 ^ a] = 1;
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
        invperm[p] = (uint16_t)m;
    }
}

static entry_t *vec(void)
{
    entry_t *p = calloc(S, sizeof(*p));
    if (!p) {
        perror("calloc");
        exit(2);
    }
    return p;
}

static void forward_column(entry_t *d, int c)
{
    entry_t *t = vec();
    unsigned shift = 4u * (unsigned)c;

    for (unsigned m = 0; m < S; m++) {
        if (!d[m].paths)
            continue;
        unsigned a = (m >> shift) & 15u;
        for (unsigned k = 0; k < counts[a]; k++) {
            unsigned b = outs[a][k], n = (m & ~(15u << shift)) | (b << shift);
            t[n].p += d[m].p * w[a][b];
            t[n].paths += d[m].paths;
        }
    }
    memcpy(d, t, S * sizeof(*d));
    free(t);
}

static void backward_column(entry_t *d, int c)
{
    entry_t *t = vec();
    unsigned shift = 4u * (unsigned)c;

    for (unsigned m = 0; m < S; m++) {
        if (!d[m].paths)
            continue;
        unsigned b = (m >> shift) & 15u;
        for (unsigned a = 0; a < 16; a++) {
            if (w[a][b] == 0)
                continue;
            unsigned n = (m & ~(15u << shift)) | (a << shift);
            t[n].p += d[m].p * w[a][b];
            t[n].paths += d[m].paths;
        }
    }
    memcpy(d, t, S * sizeof(*d));
    free(t);
}

static void forward_round(entry_t *d)
{
    entry_t *t = vec();
    for (unsigned m = 0; m < S; m++)
        if (d[m].paths)
            t[perm[m]] = d[m];
    memcpy(d, t, S * sizeof(*d));
    free(t);
    for (int c = 0; c < 4; c++)
        forward_column(d, c);
}

static void backward_round(entry_t *d)
{
    for (int c = 3; c >= 0; c--)
        backward_column(d, c);
    entry_t *t = vec();
    for (unsigned m = 0; m < S; m++)
        if (d[m].paths)
            t[invperm[m]] = d[m];
    memcpy(d, t, S * sizeof(*d));
    free(t);
}

static void printq(const char *label, __float128 x)
{
    char s[160];
    quadmath_snprintf(s, sizeof(s), "%.36Qe", x);
    printf("%s%s\n", label, s);
}

static void printlog(const char *label, __float128 x)
{
    char s[160];
    if (x <= 0) {
        printf("%s-inf\n", label);
        return;
    }
    quadmath_snprintf(s, sizeof(s), "%.36Qf", log2q(x));
    printf("%s%s\n", label, s);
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
    in.active[1] = 1;
    in.active[4] = 1;
    in.active[11] = 1;

    state_t tgt = {0};
    tgt.active[0] = 1;
    tgt.active[1] = 1;
    tgt.active[2] = 1;
    tgt.active[3] = 1;
    tgt.active[5] = 1;
    tgt.active[8] = 1;
    tgt.active[9] = 1;
    tgt.active[10] = 1;
    tgt.active[11] = 1;
    tgt.active[12] = 1;
    tgt.active[13] = 1;
    tgt.active[14] = 1;
    tgt.active[15] = 1;

    uint16_t input = 0, target = 0;
    for (int i = 0; i < 16; i++) {
        if (in.active[i])
            input |= (uint16_t)(1u << (15 - i));
        if (tgt.active[i])
            target |= (uint16_t)(1u << (15 - i));
    }

    init();
    {
        entry_t *t = vec();
        t[0x8000].p = 1;
        t[0x8000].paths = 1;
        forward_round(t);
        if (t[0x7000].p != 1.0Q) {
            fprintf(stderr, "Self-test FAILED: 0x8000 does not map to 0x7000\n");
            return 1;
        }
        free(t);
    }

    int split = (total_rounds + 1) / 2;
    entry_t *f = vec(), *b = vec();
    f[input].p = b[target].p = 1;
    f[input].paths = b[target].paths = 1;
    for (int r = 0; r < split; r++)
        forward_round(f);
    for (int r = split; r < total_rounds; r++)
        backward_round(b);

    __float128 total = 0;
    u128 paths = 0;
    unsigned matched = 0;
    for (unsigned m = 0; m < S; m++) {
        if (f[m].paths && b[m].paths) {
            matched++;
            total += f[m].p * b[m].p;
            paths += f[m].paths * b[m].paths;
        }
    }

    printf("Midori-128 MITM, binary128 (113-bit), %d rounds\n", total_rounds);
    printf("Split after round %d\nInput mask: 0x%04X\nOutput mask: 0x%04X\n", split, input, target);
    printf("Input active byte indices:");
    for (int i = 0; i < 16; i++)
        if (input & (1u << (15 - i)))
            printf(" %d", i);
    printf("\nOutput active byte indices:");
    for (int i = 0; i < 16; i++)
        if (target & (1u << (15 - i)))
            printf(" %d", i);
    printf("\nMatching intermediate masks: %u\nContributing paths (u128, may overflow): ", matched);
    print_u128(paths);
    putchar('\n');
    printq("MITM Pa: ", total);
    printlog("MITM log2(Pa): ", total);

    {
        int k = __builtin_popcount(target);
        __float128 pr = 1.0Q;
        for (int i = 0; i < k; i++)
            pr *= 255.0Q;
        pr /= (powq(2.0Q, 128) - 1.0Q);
        printlog("log2(Pr): ", pr);

        __float128 dev = total / pr - 1.0Q;
        char s[160];
        if (dev == 0) {
            printf("Pa/Pr: exactly 1\n");
        } else {
            quadmath_snprintf(s, sizeof(s), "%.6Qf", log2q(fabsq(dev)));
            printf("Pa/Pr: 1 %c 2^%s\n", dev > 0 ? '+' : '-', s);
        }
    }

#if CHECK_FORWARD
    entry_t *d = vec();
    d[input].p = 1;
    d[input].paths = 1;
    for (int r = 0; r < total_rounds; r++)
        forward_round(d);
    __float128 direct = d[target].p;
    printq("Forward-only Pa: ", direct);
    printlog("Forward-only log2(Pa): ", direct);
    printq("Absolute difference: ", fabsq(total - direct));
    if (direct > 0)
        printq("Relative difference: ", fabsq(total - direct) / direct);
    free(d);
#endif

    free(f);
    free(b);
    return 0;
}
