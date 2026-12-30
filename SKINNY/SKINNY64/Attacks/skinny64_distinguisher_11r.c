/*
 * SKINNY-64-64: 11-round distinguishing attack (11-round SKINNY-64-64 versus a random permutation).
 * 9-round truncated differential 0x0124 -> 0xDAB9 extended by one round at each end:
 * input active cells {7,10,13}, output passive cells {2,5,7,9,13,14} checked on SR^-1(MC^-1(C)).
 * Build: gcc -O3 -std=c11 -fopenmp skinny64_distinguisher_11r.c -lm -o skinny64_distinguisher_11r   (Windows: add -lbcrypt)
 * NUM_STRUCTURES 0 = minimum from the Chernoff bound (alpha = beta = 0.05).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <inttypes.h>
#include <limits.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define NUM_STRUCTURES 0ULL       /* 0 = minimum from the Chernoff bound */
#define NUM_TRIALS 100U
#define NUM_THREADS 6

#define ROUNDS 11
#define TEXTS 4096
#define PAIRS_PER_STRUCTURE UINT64_C(6912000)
#define LOG2_PA (-24.826811321779465991704661L)
#define BUCKETS (1u << 24)

#define QR(a, b, c, d) do { \
    a += b; d ^= a; d = rotl32(d, 16); \
    c += d; b ^= c; b = rotl32(b, 12); \
    a += b; d ^= a; d = rotl32(d, 8);  \
    c += d; b ^= c; b = rotl32(b, 7);  \
} while (0)

typedef struct {
    uint32_t state[16], block[16];
    unsigned at;
} chacha;

typedef struct {
    uint8_t tk[ROUNDS][8], rc[ROUNDS];
} keyctx;

typedef struct {
    uint64_t *slots;
    uint8_t *used;
    size_t capacity, mask;
} output_set;

typedef struct {
    int32_t *head;
    uint32_t *stamp, epoch;
} buckets_t;

typedef struct {
    uint64_t count[2];
    int ok;
} trial_result;

static _Thread_local chacha rng;

static const uint8_t sb[16] = {0xc, 6, 9, 0, 1, 0xa, 2, 0xb, 3, 8, 5, 0xd, 4, 0xe, 7, 0xf};
static const uint8_t sbinv[16] = {3, 4, 6, 8, 0xc, 0xa, 1, 0xe, 9, 2, 5, 7, 0, 0xb, 0xd, 0xf};
static const uint8_t sr[16] = {0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12};
static const uint8_t pt[16] = {9, 15, 8, 13, 10, 14, 12, 11, 0, 1, 2, 3, 4, 5, 6, 7};

static int os_random(void *buf, size_t n)
{
#ifdef _WIN32
    while (n) {
        ULONG k = n > 0xffffffffUL ? 0xffffffffUL : (ULONG)n;
        if (BCryptGenRandom(NULL, (PUCHAR)buf, k, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
            return 0;
        buf = (unsigned char *)buf + k;
        n -= k;
    }
    return 1;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0)
        return 0;
    unsigned char *p = buf;
    while (n) {
        ssize_t k = read(fd, p, n);
        if (k <= 0) {
            close(fd);
            return 0;
        }
        p += k;
        n -= (size_t)k;
    }
    close(fd);
    return 1;
#endif
}

static inline uint32_t rotl32(uint32_t v, unsigned k)
{
    return (v << k) | (v >> (32 - k));
}

static void chacha_init(chacha *c)
{
    static const uint32_t sigma[4] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574};
    uint32_t entropy[11];

    if (!os_random(entropy, sizeof(entropy))) {
        fprintf(stderr, "OS secure RNG failed\n");
        abort();
    }
    memcpy(c->state, sigma, 16);
    memcpy(c->state + 4, entropy, 32);
    c->state[12] = 0;
    memcpy(c->state + 13, entropy + 8, 12);
    c->at = 16;
    memset(entropy, 0, sizeof(entropy));
}

static void chacha_refill(chacha *c)
{
    uint32_t x[16];

    memcpy(x, c->state, sizeof(x));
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
        c->block[i] = x[i] + c->state[i];
    if (++c->state[12] == 0) {
        fprintf(stderr, "ChaCha20 counter exhausted\n");
        abort();
    }
    c->at = 0;
}

static inline uint32_t rand32(chacha *c)
{
    if (c->at == 16)
        chacha_refill(c);
    return c->block[c->at++];
}

static inline uint64_t next64(void)
{
    uint64_t a = rand32(&rng);
    return a | ((uint64_t)rand32(&rng) << 32);
}

static void init_key_from_nibbles(keyctx *k, const uint8_t master[16])
{
    uint8_t tk[16], rc = 0;

    memcpy(tk, master, 16);
    for (int r = 0; r < ROUNDS; r++) {
        rc = (uint8_t)(((rc << 1) & 63) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1));
        k->rc[r] = rc;
        memcpy(k->tk[r], tk, 8);
        uint8_t next[16];
        for (int i = 0; i < 16; i++)
            next[i] = tk[pt[i]];
        memcpy(tk, next, 16);
    }
}

static void init_key(keyctx *k)
{
    uint8_t master[16];

    for (int i = 0; i < 16; i++)
        master[i] = (uint8_t)(next64() & 15);
    init_key_from_nibbles(k, master);
}

static void skinny_round(uint8_t s[16], uint8_t rc, const uint8_t tk[8])
{
    uint8_t t[16];

    for (int i = 0; i < 16; i++)
        s[i] = sb[s[i]];
    s[0] ^= rc & 15;
    s[4] ^= (rc >> 4) & 3;
    s[8] ^= 2;
    for (int i = 0; i < 8; i++)
        s[i] ^= tk[i];
    for (int i = 0; i < 16; i++)
        t[i] = s[sr[i]];
    for (int c = 0; c < 4; c++) {
        uint8_t a = t[c], b = t[4 + c], d = t[8 + c], e = t[12 + c];
        s[c] = a ^ d ^ e;
        s[4 + c] = a;
        s[8 + c] = b ^ d;
        s[12 + c] = a ^ d;
    }
}

static void encrypt_n(uint8_t s[16], const keyctx *k, int rounds)
{
    for (int r = 0; r < rounds; r++)
        skinny_round(s, k->rc[r], k->tk[r]);
}

static void encrypt32(uint8_t s[16], const uint8_t master[16])
{
    uint8_t tk[16], t[16], rc = 0;

    memcpy(tk, master, 16);
    for (int r = 0; r < 32; r++) {
        rc = (uint8_t)(((rc << 1) & 63) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1));
        skinny_round(s, rc, tk);
        for (int i = 0; i < 16; i++)
            t[i] = tk[pt[i]];
        memcpy(tk, t, 16);
    }
}

static void undo_last_linear(uint8_t s[16])
{
    uint8_t t[16];

    for (int c = 0; c < 4; c++) {
        uint8_t w = s[c], x = s[4 + c], y = s[8 + c], z = s[12 + c];
        t[c] = x;
        t[4 + c] = x ^ y ^ z;
        t[8 + c] = x ^ z;
        t[12 + c] = w ^ z;
    }
    for (int i = 0; i < 16; i++)
        s[sr[i]] = t[i];
}

static void from_hex(const char *hex, uint8_t out[16])
{
    for (int i = 0; i < 16; i++) {
        char ch = hex[i];
        out[i] = (uint8_t)(ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : ch - 'A' + 10);
    }
}

static void to_hex(const uint8_t s[16], char hex[17])
{
    for (int i = 0; i < 16; i++)
        hex[i] = "0123456789abcdef"[s[i]];
    hex[16] = 0;
}

static int selftest(void)
{
    uint8_t key[16], p[16];
    char got[17];

    from_hex("f5269826fc681238", key);
    from_hex("06034f957724d19d", p);
    encrypt32(p, key);
    to_hex(p, got);
    int ok = strcmp(got, "bb39dfb2429b8ac7") == 0;
    printf("SKINNY-64-64 KAT: expected bb39dfb2429b8ac7, obtained %s: %s\n", got, ok ? "PASS" : "FAIL");
    return ok;
}

static inline int active_input_pair(int a, int b)
{
    return ((a >> 8) != (b >> 8)) && (((a >> 4) & 15) != ((b >> 4) & 15)) && ((a & 15) != (b & 15));
}

static inline int output_condition(const uint8_t a[16], const uint8_t b[16])
{
    static const uint8_t passive[6] = {2, 5, 7, 9, 13, 14};
    static const uint8_t active[10] = {0, 1, 3, 4, 6, 8, 10, 11, 12, 15};

    for (int j = 0; j < 6; j++)
        if (a[passive[j]] != b[passive[j]])
            return 0;
    for (int j = 0; j < 10; j++)
        if (a[active[j]] == b[active[j]])
            return 0;
    return 1;
}

static inline uint32_t bucket_of(const uint8_t s[16])
{
    return ((uint32_t)s[2] << 20) | ((uint32_t)s[5] << 16) | ((uint32_t)s[7] << 12) |
           ((uint32_t)s[9] << 8) | ((uint32_t)s[13] << 4) | s[14];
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
        if (i == 3 || i == 4 || i == 5) {
            s[i] = 0;
        } else {
            s[i] = (uint8_t)(f & 15);
            f >>= 4;
        }
    }
}

/* Structure: coset y0 + W at the SC output of round 1 (u on {3,6,9}, v on {5}, w on {4,11,14}). */
static void coset_plaintext(const uint8_t base[16], int x, uint8_t p[16])
{
    uint8_t u = (uint8_t)(x >> 8), v = (uint8_t)((x >> 4) & 15), w = (uint8_t)(x & 15);
    uint8_t y[16];

    memcpy(y, base, 16);
    y[3] ^= u;
    y[6] ^= u;
    y[9] ^= u;
    y[5] ^= v;
    y[4] ^= w;
    y[11] ^= w;
    y[14] ^= w;
    for (int i = 0; i < 16; i++)
        p[i] = sbinv[y[i]];
}

static uint64_t *make_fixed(uint64_t structures)
{
    if (structures > SIZE_MAX / sizeof(uint64_t) || structures > (UINT64_C(1) << 52) || structures > UINT64_MAX / 2)
        return NULL;
    uint64_t *f = malloc((size_t)structures * sizeof(*f));
    if (!f)
        return NULL;
    size_t cap = 1;
    while ((uint64_t)cap < structures * 2) {
        if (cap > SIZE_MAX / 2) {
            free(f);
            return NULL;
        }
        cap *= 2;
    }
    uint64_t *table = malloc(cap * sizeof(uint64_t));
    uint8_t *used = calloc(cap, 1);
    if (!table || !used) {
        free(f);
        free(table);
        free(used);
        return NULL;
    }
    for (uint64_t i = 0; i < structures; i++) {
        for (;;) {
            uint64_t v = next64() & ((UINT64_C(1) << 52) - 1);
            size_t j = (size_t)((v ^ (v >> 27)) * UINT64_C(0x9e3779b97f4a7c15)) & (cap - 1);
            while (used[j] && table[j] != v)
                j = (j + 1) & (cap - 1);
            if (used[j])
                continue;
            used[j] = 1;
            table[j] = v;
            f[i] = v;
            break;
        }
    }
    free(table);
    free(used);
    return f;
}

static int set_init(output_set *h, uint64_t n)
{
    size_t cap = 1;

    if (n > SIZE_MAX / 2)
        return 0;
    while ((uint64_t)cap < n * 2) {
        if (cap > SIZE_MAX / 2)
            return 0;
        cap *= 2;
    }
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

static int buckets_init(buckets_t *b)
{
    b->head = malloc(BUCKETS * sizeof(int32_t));
    b->stamp = calloc(BUCKETS, sizeof(uint32_t));
    b->epoch = 0;
    return b->head && b->stamp;
}

static uint64_t run_one(const uint64_t *fixed, uint64_t structures, int is_skinny, const keyctx *key,
                        output_set *set, uint8_t (*ct)[16], buckets_t *b)
{
    uint64_t success = 0;
    int next[TEXTS];

    if (!is_skinny)
        set_reset(set);
    for (uint64_t st = 0; st < structures; st++) {
        uint8_t base[16];
        expand_fixed(fixed[st], base);
        if (++b->epoch == 0) {
            memset(b->stamp, 0, BUCKETS * sizeof(uint32_t));
            b->epoch = 1;
        }
        for (int x = 0; x < TEXTS; x++) {
            if (is_skinny) {
                coset_plaintext(base, x, ct[x]);
                encrypt_n(ct[x], key, ROUNDS);
            } else {
                unpack64(sample_unused(set), ct[x]);
            }
            undo_last_linear(ct[x]);
            uint32_t bucket = bucket_of(ct[x]);
            int a = b->stamp[bucket] == b->epoch ? b->head[bucket] : -1;
            for (int j = a; j != -1; j = next[j])
                if (active_input_pair(j, x) && output_condition(ct[j], ct[x]))
                    success++;
            next[x] = a;
            b->head[bucket] = x;
            b->stamp[bucket] = b->epoch;
        }
    }
    return success;
}

int main(void)
{
    if (!selftest())
        return 2;

    const unsigned trials = NUM_TRIALS;
    const long double pa = exp2l(LOG2_PA);
    const long double pr = powl(15.0L / 16.0L, 10) / powl(2.0L, 24) / (1.0L - ldexpl(1.0L, -64));
    const long double alpha = 0.05L, beta = 0.05L;
    const long double delta = pa - pr;

    if (!(delta > 0.0L)) {
        fprintf(stderr, "Expected Pa > Pr for this test\n");
        return 1;
    }
    const long double required = 3.0L * powl((sqrtl(pa * logl(1.0L / alpha)) + sqrtl(pr * logl(2.0L / beta))) / delta, 2);
    if (!isfinite(required) || required < 0.0L || required > (long double)UINT64_MAX) {
        fprintf(stderr, "Invalid required pair count\n");
        return 1;
    }
    uint64_t structures = NUM_STRUCTURES ? NUM_STRUCTURES : (uint64_t)ceill(required / (long double)PAIRS_PER_STRUCTURE);
    if (!structures || !trials || structures > UINT64_MAX / PAIRS_PER_STRUCTURE || structures > UINT64_MAX / TEXTS ||
        structures > SIZE_MAX / sizeof(uint64_t) || structures > (UINT64_C(1) << 52)) {
        fprintf(stderr, "Invalid settings\n");
        return 1;
    }

    const uint64_t nqueries = structures * TEXTS;
    const uint64_t actual_pairs = structures * PAIRS_PER_STRUCTURE;
    const long double n = (long double)actual_pairs;
    const long double threshold = sqrtl(3.0L * n * pr * logl(2.0L / beta));

    trial_result *results = calloc(trials, sizeof(*results));
    if (!results) {
        fprintf(stderr, "Cannot allocate results\n");
        return 1;
    }

    printf("Paired %d-round SKINNY-64-64 vs lazy-sampled random permutation\n", ROUNDS);
    printf("Single Chernoff threshold; alpha=beta=0.05; trials=%u\n", trials);
    printf("Distinguisher core: rounds 2-10, input active {7,10,13}, output active {0,1,3,4,6,8,10,11,12,15}\n");
    printf("Prepended round: coset structures of size 2^12 at the SC output (u on {3,6,9}, v on {5}, w on {4,11,14})\n");
    printf("Appended round: output condition checked on SR^-1(MC^-1(C)); passive {2,5,7,9,13,14}\n");
    printf("Required pairs=%.0f; full structures=%" PRIu64 "; actual pairs=%" PRIu64 "\n", (double)required, structures, actual_pairs);
    printf("Plaintexts per oracle=%" PRIu64 "\n", nqueries);
    printf("Theoretical Pa=%.15g Pr=%.15g; log2(Pa)=%.10f log2(Pr)=%.10f\n", (double)pa, (double)pr, (double)log2l(pa), (double)log2l(pr));
    printf("Threshold on S=T-N*Pr: %.9f\n", (double)threshold);
    printf("Decision: T-N*Pr > Threshold => SKINNY; otherwise RANDOM\n");
    printf("RANDOM: unique outputs across all structures in each trial (lazy sampling); same plaintext structures for SKINNY and RANDOM\n");
    printf("RNG: ChaCha20, fresh OS entropy per trial\n");
    omp_set_dynamic(0);
    omp_set_num_threads(NUM_THREADS);
    printf("OpenMP threads: %d (one independent trial per worker)\n", NUM_THREADS);
    printf("trial,type,T,experimental_P,score,decision,correct\n");
    fflush(stdout);

    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1)
    for (unsigned k = 0; k < trials; k++) {
        chacha_init(&rng);
        uint64_t *fixed = make_fixed(structures);
        output_set set = {0};
        buckets_t b = {0};
        uint8_t (*ct)[16] = NULL;
        if (fixed && set_init(&set, nqueries) && buckets_init(&b))
            ct = malloc(TEXTS * sizeof(*ct));
        if (!fixed || !set.slots || !set.used || !b.head || !b.stamp || !ct) {
#pragma omp atomic write
            failed = 1;
        } else {
            keyctx key;
            init_key(&key);
            results[k].count[0] = run_one(fixed, structures, 1, &key, &set, ct, &b);
            results[k].count[1] = run_one(fixed, structures, 0, &key, &set, ct, &b);
            results[k].ok = 1;
#pragma omp critical(output)
            {
                for (int which = 0; which < 2; which++) {
                    uint64_t t = results[k].count[which];
                    long double p = (long double)t / n, score = (long double)t - n * pr;
                    int decision = score > threshold;
                    int correct = (decision == (which == 0));
                    printf("%u,%s,%" PRIu64 ",%.15g,%.6f,%s,%s\n", k + 1, which == 0 ? "SKINNY" : "RANDOM", t,
                           (double)p, (double)score, decision ? "SKINNY" : "RANDOM", correct ? "YES" : "NO");
                }
                fflush(stdout);
            }
        }
        free(fixed);
        free(ct);
        free(set.slots);
        free(set.used);
        free(b.head);
        free(b.stamp);
    }
    if (failed) {
        fprintf(stderr, "Worker allocation failed: reduce NUM_THREADS or NUM_STRUCTURES.\n");
        free(results);
        return 1;
    }

    unsigned tp = 0, fp = 0;
    long double sum_skinny = 0, sum_random = 0, sum2_skinny = 0, sum2_random = 0;
    for (unsigned k = 0; k < trials; k++) {
        long double pskinny = (long double)results[k].count[0] / n;
        long double prandom = (long double)results[k].count[1] / n;
        sum_skinny += pskinny;
        sum_random += prandom;
        sum2_skinny += pskinny * pskinny;
        sum2_random += prandom * prandom;
        tp += (unsigned)((long double)results[k].count[0] - n * pr > threshold);
        fp += (unsigned)((long double)results[k].count[1] - n * pr > threshold);
    }
    unsigned fn = trials - tp, tn = trials - fp;
    long double avg = sum_skinny / trials, avg_random = sum_random / trials;
    long double sd_pa = trials > 1 ? sqrtl(fmaxl(0, (sum2_skinny - trials * avg * avg) / (trials - 1))) : 0;
    long double sd_pr = trials > 1 ? sqrtl(fmaxl(0, (sum2_random - trials * avg_random * avg_random) / (trials - 1))) : 0;

    printf("\n===== SUMMARY =====\n");
    printf("Trials per oracle: %u\n", trials);
    printf("TP=%u FN=%u FP=%u TN=%u\n", tp, fn, fp, tn);
    printf("SKINNY detection rate: %.2f%%\n", 100.0 * (double)tp / trials);
    printf("Random rejection rate: %.2f%%\n", 100.0 * (double)tn / trials);
    printf("Overall accuracy: %.2f%% (%u/%u)\n", 100.0 * (double)(tp + tn) / (2.0 * trials), tp + tn, 2 * trials);
    printf("Average experimental Pa: %.15g (theoretical %.15g)\n", (double)avg, (double)pa);
    printf("Average experimental Pr: %.15g (theoretical %.15g)\n", (double)avg_random, (double)pr);
    printf("Pa average - theory: %.12g\n", (double)(avg - pa));
    printf("Pr average - theory: %.12g\n", (double)(avg_random - pr));
    printf("Standard deviation Pa across keys: %.12g\n", (double)sd_pa);
    printf("Standard deviation Pr across trials: %.12g\n", (double)sd_pr);
    if (n < required)
        printf("NOTE: Below theoretical sufficient pair count; no simultaneous alpha/beta guarantee.\n");
    printf("NOTE: Pair dependence within structures is not modeled by iid Chernoff bounds.\n");
    free(results);
    return 0;
}
