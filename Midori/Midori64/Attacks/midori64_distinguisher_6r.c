/*
 * Midori64: 6-round distinguishing attack (6-round Midori64 versus a random permutation).
 * Input active cells {0,5,10} (0x8420); output passive cells {0,1} (0x3FFF).
 * Build: gcc -O3 -std=c11 midori64_distinguisher_6r.c -lm -o midori64_distinguisher_6r   (Windows: add -lbcrypt)
 * The number of structures is the minimum from the Chernoff bound (alpha = beta = 0.05).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define PAIRS_PER_STRUCTURE UINT64_C(6912000)
#define NUM_TRIALS 100U
#define TEXTS 4096
#define PA_EXP 9.302625426805252

#define QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

typedef struct {
    uint8_t wk[16], rk[5][16];
} keyctx;

typedef struct {
    uint64_t *slots;
    uint8_t *used;
    size_t capacity, mask;
} output_set;

static uint32_t chacha_state[16], chacha_buffer[16];
static unsigned chacha_pos = 16;

static const uint8_t sb[16] = {0xc, 0xa, 0xd, 3, 0xe, 0xb, 0xf, 7, 8, 9, 1, 5, 0, 2, 4, 6};
static const uint8_t sh[16] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};
static const char *alpha_rows[5][4] = {
    {"0010", "0100", "0011", "1111"}, {"0110", "1010", "1000", "1000"},
    {"1000", "0101", "1010", "0011"}, {"0000", "1000", "1101", "0011"},
    {"0001", "0011", "0001", "1001"}};

static uint32_t rotl32(uint32_t x, unsigned n)
{
    return (x << n) | (x >> (32 - n));
}

static uint32_t load32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int os_random(void *buf, size_t len)
{
#ifdef _WIN32
    return BCryptGenRandom(NULL, (PUCHAR)buf, (ULONG)len, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0)
        return 0;
    uint8_t *p = buf;
    while (len) {
        ssize_t n = read(fd, p, len);
        if (n <= 0) {
            close(fd);
            return 0;
        }
        p += n;
        len -= (size_t)n;
    }
    close(fd);
    return 1;
#endif
}

static void chacha_refill(void)
{
    uint32_t x[16];

    memcpy(x, chacha_state, sizeof x);
    for (int i = 0; i < 10; i++) {
        QR(x[0], x[4], x[8], x[12]);
        QR(x[1], x[5], x[9], x[13]);
        QR(x[2], x[6], x[10], x[14]);
        QR(x[3], x[7], x[11], x[15]);
        QR(x[0], x[5], x[10], x[15]);
        QR(x[1], x[6], x[11], x[12]);
        QR(x[2], x[7], x[8], x[13]);
        QR(x[3], x[4], x[9], x[14]);
    }
    for (int i = 0; i < 16; i++)
        chacha_buffer[i] = x[i] + chacha_state[i];
    chacha_state[12]++;
    if (!chacha_state[12]) {
        fprintf(stderr, "ChaCha20 block counter exhausted\n");
        exit(1);
    }
    chacha_pos = 0;
}

static int chacha_reseed(void)
{
    static const uint32_t constants[4] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
    uint8_t seed[44];

    if (!os_random(seed, sizeof seed))
        return 0;
    for (int i = 0; i < 4; i++)
        chacha_state[i] = constants[i];
    for (int i = 0; i < 8; i++)
        chacha_state[4 + i] = load32(seed + 4 * i);
    chacha_state[12] = 0;
    for (int i = 0; i < 3; i++)
        chacha_state[13 + i] = load32(seed + 32 + 4 * i);
    memset(seed, 0, sizeof seed);
    chacha_pos = 16;
    return 1;
}

static uint32_t next32(void)
{
    if (chacha_pos == 16)
        chacha_refill();
    return chacha_buffer[chacha_pos++];
}

static uint64_t next64(void)
{
    uint64_t a = next32(), b = next32();
    return a | (b << 32);
}

static void init_key(keyctx *k)
{
    uint8_t master[32];

    for (int i = 0; i < 32; i++)
        master[i] = (uint8_t)(next64() & 15);
    for (int i = 0; i < 16; i++)
        k->wk[i] = master[i] ^ master[i + 16];
    for (int r = 0; r < 5; r++)
        for (int i = 0; i < 16; i++) {
            int row = i % 4, col = i / 4;
            k->rk[r][i] = master[(r % 2) * 16 + i] ^ (uint8_t)(alpha_rows[r][row][col] - '0');
        }
}

static inline void encrypt6(uint8_t s[16], const keyctx *k)
{
    uint8_t t[16];

    for (int i = 0; i < 16; i++)
        s[i] ^= k->wk[i];
    for (int r = 0; r < 5; r++) {
        for (int i = 0; i < 16; i++)
            s[i] = sb[s[i]];
        for (int i = 0; i < 16; i++)
            t[i] = s[sh[i]];
        for (int col = 0; col < 4; col++) {
            int b = col * 4;
            uint8_t a = t[b], c = t[b + 1], d = t[b + 2], e = t[b + 3];
            s[b] = c ^ d ^ e;
            s[b + 1] = a ^ d ^ e;
            s[b + 2] = a ^ c ^ e;
            s[b + 3] = a ^ c ^ d;
        }
        for (int i = 0; i < 16; i++)
            s[i] ^= k->rk[r][i];
    }
    for (int i = 0; i < 16; i++)
        s[i] = sb[s[i]] ^ k->wk[i];
}

static inline int output_condition(const uint8_t a[16], const uint8_t b[16])
{
    if (a[0] != b[0] || a[1] != b[1])
        return 0;
    for (int i = 2; i < 16; i++)
        if (a[i] == b[i])
            return 0;
    return 1;
}

static inline int active_input_pair(int a, int b)
{
    return ((a >> 8) != (b >> 8)) && (((a >> 4) & 15) != ((b >> 4) & 15)) && ((a & 15) != (b & 15));
}

static uint64_t hash64(uint64_t x)
{
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static void expand_fixed(uint64_t f, uint8_t s[16])
{
    for (int i = 15; i >= 0; i--) {
        if (i == 0 || i == 5 || i == 10) {
            s[i] = 0;
        } else {
            s[i] = (uint8_t)(f & 15);
            f >>= 4;
        }
    }
}

static uint64_t *make_fixed(uint64_t structures)
{
    if (structures > SIZE_MAX / sizeof(uint64_t))
        return NULL;
    uint64_t *f = malloc((size_t)structures * sizeof(*f));
    if (!f)
        return NULL;
    for (uint64_t i = 0; i < structures; i++) {
        uint64_t v;
        int unique;
        do {
            v = next64() & ((UINT64_C(1) << 52) - 1);
            unique = 1;
            for (uint64_t j = 0; j < i; j++)
                if (f[j] == v) {
                    unique = 0;
                    break;
                }
        } while (!unique);
        f[i] = v;
    }
    return f;
}

static int set_init(output_set *h, uint64_t n)
{
    if (n > UINT64_MAX / 2)
        return 0;
    size_t cap = 1;
    while ((uint64_t)cap < n * 2) {
        if (cap > SIZE_MAX / 2)
            return 0;
        cap *= 2;
    }
    if (cap > SIZE_MAX / sizeof(uint64_t))
        return 0;
    h->slots = malloc(cap * sizeof(uint64_t));
    h->used = calloc((cap + 7) / 8, 1);
    if (!h->slots || !h->used) {
        free(h->slots);
        free(h->used);
        return 0;
    }
    h->capacity = cap;
    h->mask = cap - 1;
    return 1;
}

static void set_reset(output_set *h)
{
    memset(h->used, 0, (h->capacity + 7) / 8);
}

static int set_insert(output_set *h, uint64_t value)
{
    size_t i = (size_t)hash64(value) & h->mask;
    for (;;) {
        size_t byte = i >> 3;
        uint8_t bit = (uint8_t)(1u << (i & 7));
        if (!(h->used[byte] & bit)) {
            h->used[byte] |= bit;
            h->slots[i] = value;
            return 1;
        }
        if (h->slots[i] == value)
            return 0;
        i = (i + 1) & h->mask;
    }
}

static uint64_t sample_unused(output_set *h)
{
    uint64_t v;
    do {
        v = next64();
    } while (!set_insert(h, v));
    return v;
}

static void unpack64(uint64_t v, uint8_t s[16])
{
    for (int i = 15; i >= 0; i--) {
        s[i] = (uint8_t)(v & 15);
        v >>= 4;
    }
}

static uint64_t run_one(const uint64_t *fixed, uint64_t structures, int is_midori, const keyctx *key,
                        output_set *set, uint8_t (*ct)[16])
{
    uint64_t success = 0;
    int next[TEXTS], head[256];

    if (!is_midori)
        set_reset(set);
    for (uint64_t st = 0; st < structures; st++) {
        uint8_t base[16];
        expand_fixed(fixed[st], base);
        for (int i = 0; i < 256; i++)
            head[i] = -1;
        for (int x = 0; x < TEXTS; x++) {
            if (is_midori) {
                memcpy(ct[x], base, 16);
                ct[x][0] = (uint8_t)(x >> 8);
                ct[x][5] = (uint8_t)((x >> 4) & 15);
                ct[x][10] = (uint8_t)(x & 15);
                encrypt6(ct[x], key);
            } else {
                unpack64(sample_unused(set), ct[x]);
            }
            int bucket = (ct[x][0] << 4) | ct[x][1];
            for (int a = head[bucket]; a != -1; a = next[a])
                if (active_input_pair(a, x) && output_condition(ct[a], ct[x]))
                    success++;
            next[x] = head[bucket];
            head[bucket] = x;
        }
    }
    return success;
}

int main(void)
{
    const unsigned trials = NUM_TRIALS;
    const long double pa = exp2l(-(long double)PA_EXP);
    const long double pr = ldexpl(1.0L, -8) * powl(15.0L / 16.0L, 14) / (1.0L - ldexpl(1.0L, -64));
    const long double alpha = 0.05L, beta = 0.05L;
    const long double delta = pa - pr;

    if (delta <= 0) {
        fprintf(stderr, "Expected Pa > Pr for this test.\n");
        return 1;
    }
    const long double required = 3.0L * powl((sqrtl(pa * logl(1 / alpha)) + sqrtl(pr * logl(2 / beta))) / delta, 2);
    const uint64_t structures = (uint64_t)ceill(required / (long double)PAIRS_PER_STRUCTURE);
    if (!structures || !trials || structures > UINT64_MAX / PAIRS_PER_STRUCTURE ||
        structures > UINT64_MAX / TEXTS || structures > SIZE_MAX / sizeof(uint64_t) ||
        structures > UINT64_MAX / (TEXTS * 2ULL)) {
        fprintf(stderr, "Invalid settings\n");
        return 1;
    }

    const uint64_t nqueries = structures * TEXTS;
    const long double n = (long double)structures * (long double)PAIRS_PER_STRUCTURE;
    const long double threshold = sqrtl(3 * n * pr * logl(2 / beta));

    output_set set = {0};
    if (!set_init(&set, nqueries)) {
        fprintf(stderr, "Cannot allocate random output hash table (try fewer structures)\n");
        return 1;
    }
    uint8_t (*ct)[16] = malloc(TEXTS * sizeof(*ct));
    if (!ct) {
        perror("malloc");
        free(set.slots);
        free(set.used);
        return 1;
    }

    unsigned tp = 0, fp = 0;
    long double sum_pa = 0, sum_pa2 = 0, sum_pr = 0, sum_pr2 = 0;

    printf("Paired 6-round Midori64 vs lazy-sampled random permutation\n");
    printf("Single Chernoff threshold; alpha=beta=0.05; trials=%u\n", trials);
    printf("Input active {0,5,10}; output passive {0,1}\n");
    printf("Required pairs=%.0f; full structures=%" PRIu64 "; actual pairs=%.0f\n", (double)required, structures, (double)n);
    printf("Plaintexts per oracle=%" PRIu64 "\n", nqueries);
    printf("Theoretical Pa=%.15g Pr=%.15g\n", (double)pa, (double)pr);
    printf("Chernoff threshold=%.9f\n", (double)threshold);
    printf("Decision: T-N*Pr > threshold => MIDORI; otherwise RANDOM\n");
    printf("RANDOM: unique outputs across all structures in each trial (lazy sampling)\n");
    printf("RNG: ChaCha20, fresh OS entropy per trial\n");
    printf("trial,type,T,experimental_P,score,decision,correct\n");
    fflush(stdout);

    for (unsigned k = 0; k < trials; k++) {
        if (!chacha_reseed()) {
            fprintf(stderr, "Cannot obtain OS entropy\n");
            return 1;
        }
        uint64_t *fixed = make_fixed(structures);
        if (!fixed) {
            fprintf(stderr, "Cannot allocate structures\n");
            return 1;
        }
        keyctx key;
        init_key(&key);
        for (int which = 0; which < 2; which++) {
            uint64_t t = run_one(fixed, structures, which == 0, &key, &set, ct);
            long double p = (long double)t / n, score = (long double)t - n * pr;
            int decision = score > threshold;
            int correct = (decision == (which == 0));
            if (which == 0) {
                tp += (unsigned)decision;
                sum_pa += p;
                sum_pa2 += p * p;
            } else {
                fp += (unsigned)decision;
                sum_pr += p;
                sum_pr2 += p * p;
            }
            printf("%u,%s,%" PRIu64 ",%.15g,%.9f,%s,%s\n", k + 1, which == 0 ? "MIDORI" : "RANDOM", t,
                   (double)p, (double)score, decision ? "MIDORI" : "RANDOM", correct ? "YES" : "NO");
            fflush(stdout);
        }
        free(fixed);
    }

    unsigned fn = trials - tp, tn = trials - fp;
    long double avg_pa = sum_pa / trials, avg_pr = sum_pr / trials;
    long double sd_pa = trials > 1 ? sqrtl(fmaxl(0, (sum_pa2 - trials * avg_pa * avg_pa) / (trials - 1))) : 0;
    long double sd_pr = trials > 1 ? sqrtl(fmaxl(0, (sum_pr2 - trials * avg_pr * avg_pr) / (trials - 1))) : 0;

    printf("\n===== SUMMARY =====\n");
    printf("Trials per oracle: %u\n", trials);
    printf("TP=%u FN=%u FP=%u TN=%u\n", tp, fn, fp, tn);
    printf("Midori detection rate: %.2f%%\n", 100.0 * (double)tp / trials);
    printf("Random rejection rate: %.2f%%\n", 100.0 * (double)tn / trials);
    printf("Overall accuracy: %.2f%% (%u/%u)\n", 100.0 * (double)(tp + tn) / (2.0 * trials), tp + tn, 2 * trials);
    printf("Average experimental Pa: %.15g (theoretical %.15g)\n", (double)avg_pa, (double)pa);
    printf("Average experimental Pr: %.15g (theoretical %.15g)\n", (double)avg_pr, (double)pr);
    printf("Pa average - theory: %.12g\n", (double)(avg_pa - pa));
    printf("Pr average - theory: %.12g\n", (double)(avg_pr - pr));
    printf("Standard deviation Pa across keys: %.12g\n", (double)sd_pa);
    printf("Standard deviation Pr across trials: %.12g\n", (double)sd_pr);
    printf("NOTE: Pair dependence within structures is not modeled by iid Chernoff bounds.\n");

    free(ct);
    free(set.slots);
    free(set.used);
    return 0;
}
