/*
 * CRAFT: 13-round distinguishing attack (13-round CRAFT versus a random permutation).
 * 11-round truncated differential 0x6322 -> 0x7323 extended by one round at each end:
 * plaintext structures are cosets so that the state after round 1 has pattern 0x6322,
 * and the pattern is checked on MC(PN(SB(C))) (0x989E after PN).
 * Build: gcc -O3 -std=c11 -fopenmp craft_distinguisher_13r.c -o craft_distinguisher_13r -lm   (Windows: add -lbcrypt)
 * NUM_STRUCTURES is raised automatically to the minimum from the Chernoff bound (alpha = beta = 0.05).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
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

#define ALPHA 0.05L
#define BETA 0.05L
#define NUM_TRIALS 100
#define NUM_STRUCTURES 1
#define NUM_THREADS 12

#define ROUNDS 13
#define IN_MASK 0x6322u
#define OUT_MASK 0x7323u
#define CIPHERTEXT_OUT_MASK 0x989eu
#define LOG2_PA (-32.645716231305636752660908L)
#define LOG2_PR (-32.744875235131851765329324L)
#define TEXTS (1u << 24)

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
    uint64_t tk[4];
} keyctx;

typedef struct {
    uint64_t ct;
    uint32_t idx, bucket;
} rec;

typedef struct {
    uint64_t k[8];
} sampler;

typedef struct {
    uint64_t *slots;
    uint8_t *used;
    size_t cap, mask;
} output_set;

typedef struct {
    uint64_t craft, random;
} result;

static const uint8_t SB[16] = {12, 10, 13, 3, 14, 11, 15, 7, 8, 9, 1, 5, 0, 2, 4, 6};
static const uint8_t PN[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};
static const uint8_t Q[16] = {12, 10, 15, 5, 14, 8, 9, 2, 11, 3, 7, 4, 6, 0, 1, 13};
static const uint8_t RC[32] = {0x11, 0x84, 0x42, 0x25, 0x96, 0xc7, 0x63, 0xb1, 0x54, 0xa2, 0xd5, 0xe6, 0xf7, 0x73, 0x31, 0x14,
                               0x82, 0x45, 0x26, 0x97, 0xc3, 0x61, 0xb4, 0x52, 0xa5, 0xd6, 0xe7, 0xf3, 0x71, 0x34, 0x12, 0x85};

static int inpos[6], outpass[8];
static uint16_t observed_out_mask, pre_mask;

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

static inline uint64_t rand64(chacha *c)
{
    uint64_t a = rand32(c);
    return a | ((uint64_t)rand32(c) << 32);
}

static inline uint64_t hash64(uint64_t x)
{
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline uint64_t pn64(uint64_t x, const uint8_t p[16])
{
    uint64_t y = 0;
    for (int i = 0; i < 16; i++)
        y = (y << 4) | ((x >> (60 - 4 * p[i])) & 15u);
    return y;
}

static inline uint64_t sb64(uint64_t x)
{
    uint64_t y = 0;
    for (int i = 0; i < 16; i++)
        y = (y << 4) | SB[(x >> (60 - 4 * i)) & 15u];
    return y;
}

static inline uint64_t mc64(uint64_t x)
{
    uint64_t y = 0;
    for (int j = 0; j < 4; j++) {
        uint64_t a = (x >> (60 - 4 * j)) & 15, b = (x >> (44 - 4 * j)) & 15;
        uint64_t c = (x >> (28 - 4 * j)) & 15, d = (x >> (12 - 4 * j)) & 15;
        y |= (a ^ c ^ d) << (60 - 4 * j);
        y |= (b ^ d) << (44 - 4 * j);
        y |= c << (28 - 4 * j);
        y |= d << (12 - 4 * j);
    }
    return y;
}

static void init_key(keyctx *ctx, uint64_t k0, uint64_t k1, uint64_t tweak)
{
    uint64_t qt = pn64(tweak, Q);
    ctx->tk[0] = k0 ^ tweak;
    ctx->tk[1] = k1 ^ tweak;
    ctx->tk[2] = k0 ^ qt;
    ctx->tk[3] = k1 ^ qt;
}

static inline uint64_t encrypt(uint64_t x, const keyctx *ctx, int rounds)
{
    for (int i = 0; i < rounds; i++) {
        x = mc64(x);
        x ^= (uint64_t)(RC[i] >> 4) << (60 - 4 * 4);
        x ^= (uint64_t)(RC[i] & 15) << (60 - 4 * 5);
        x ^= ctx->tk[i & 3];
        if (i != 31) {
            x = pn64(x, PN);
            x = sb64(x);
        }
    }
    return x;
}

static int selftest(void)
{
    keyctx k, k2;

    init_key(&k, 0, 0, 0);
    uint64_t y = encrypt(0, &k, 32);
    init_key(&k2, UINT64_C(0x0123456789abcdef), UINT64_C(0xfedcba9876543210), 0);
    uint64_t z = encrypt(UINT64_C(0xfedcba9876543210), &k2, 32);
    int ok1 = y == UINT64_C(0xf630538883063100), ok2 = z == UINT64_C(0x9eda9131b9155b51);
    printf("CRAFT KAT 1: %s; KAT 2: %s\n", ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL");
    return ok1 && ok2;
}

static void init_masks(void)
{
    uint16_t shifted = 0;

    observed_out_mask = CIPHERTEXT_OUT_MASK;
    for (int i = 0; i < 16; i++)
        shifted = (uint16_t)((shifted << 1) | ((OUT_MASK >> (15 - PN[i])) & 1u));
    if (shifted != CIPHERTEXT_OUT_MASK) {
        fprintf(stderr, "Output mask does not match PN permutation\n");
        exit(2);
    }
    pre_mask = 0;
    for (int i = 0; i < 16; i++)
        pre_mask = (uint16_t)((pre_mask << 1) | ((IN_MASK >> (15 - PN[i])) & 1u));
    int ni = 0, np = 0;
    for (int i = 0; i < 16; i++) {
        if ((pre_mask >> (15 - i)) & 1) {
            if (ni < 6)
                inpos[ni] = i;
            ni++;
        }
        if (!((observed_out_mask >> (15 - i)) & 1)) {
            if (np < 8)
                outpass[np] = i;
            np++;
        }
    }
    if (ni != 6 || np != 8) {
        fprintf(stderr, "Invalid masks\n");
        exit(2);
    }
}

/* Structure: p = MC(base | e(idx)), the six nibbles of idx on the cells of PN(IN_MASK). */
static inline uint64_t plaintext(uint32_t idx, uint64_t base)
{
    uint64_t p = base;
    for (int k = 0; k < 6; k++)
        p |= (uint64_t)((idx >> (4 * k)) & 15u) << (60 - 4 * inpos[k]);
    return mc64(p);
}

/* Undo the key-independent SB, PN and MC of the appended round. */
static inline uint64_t undo_last_round(uint64_t c)
{
    return mc64(pn64(sb64(c), PN));
}

static inline uint32_t bucket_of(uint64_t ct)
{
    uint32_t v = 0;
    for (int k = 0; k < 8; k++)
        v |= (uint32_t)((ct >> (60 - 4 * outpass[k])) & 15u) << (4 * k);
    return v;
}

static inline int all_six_differ(uint32_t x)
{
    return (x & 15u) && ((x >> 4) & 15u) && ((x >> 8) & 15u) && ((x >> 12) & 15u) && ((x >> 16) & 15u) &&
           ((x >> 20) & 15u);
}

static inline int all_active_output(uint64_t d)
{
    for (int i = 0; i < 16; i++)
        if ((observed_out_mask >> (15 - i)) & 1)
            if (!((d >> (60 - 4 * i)) & 15u))
                return 0;
    return 1;
}

/* Keyed 24-bit Feistel permutation: distinct random plaintext indices. */
static uint32_t perm24(uint32_t x, const sampler *s)
{
    uint32_t l = x >> 12, r = x & 4095;
    for (int i = 0; i < 8; i++) {
        uint32_t f = (uint32_t)hash64((uint64_t)r ^ s->k[i]) & 4095;
        uint32_t t = l ^ f;
        l = r;
        r = t;
    }
    return (l << 12) | r;
}

static int set_init(output_set *h, uint64_t n)
{
    size_t cap = 1;

    if (n > SIZE_MAX / 2)
        return 0;
    while ((uint64_t)cap < 2 * n) {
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
    h->cap = cap;
    h->mask = cap - 1;
    return 1;
}

static void set_clear(output_set *h)
{
    memset(h->used, 0, (h->cap + 7) / 8);
}

static inline int set_insert(output_set *h, uint64_t value)
{
    size_t i = (size_t)hash64(value) & h->mask;
    for (;;) {
        size_t b = i >> 3;
        uint8_t bit = (uint8_t)(1u << (i & 7));
        if (!(h->used[b] & bit)) {
            h->used[b] |= bit;
            h->slots[i] = value;
            return 1;
        }
        if (h->slots[i] == value)
            return 0;
        i = (i + 1) & h->mask;
    }
}

static inline uint64_t sample_unused(output_set *h, chacha *c)
{
    uint64_t v;
    do {
        v = rand64(c);
    } while (!set_insert(h, v));
    return v;
}

static void radix_sort(rec *a, rec *b, size_t n)
{
    size_t count[256];

    for (int shift = 0; shift < 32; shift += 8) {
        memset(count, 0, sizeof(count));
        for (size_t i = 0; i < n; i++)
            count[(a[i].bucket >> shift) & 255u]++;
        size_t s = 0;
        for (int j = 0; j < 256; j++) {
            size_t q = count[j];
            count[j] = s;
            s += q;
        }
        for (size_t i = 0; i < n; i++) {
            unsigned k = (a[i].bucket >> shift) & 255u;
            b[count[k]++] = a[i];
        }
        rec *t = a;
        a = b;
        b = t;
    }
}

static uint64_t count_hits(rec *a, size_t n)
{
    uint64_t hits = 0;

    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && a[j].bucket == a[i].bucket)
            j++;
        for (size_t u = i; u < j; u++)
            for (size_t v = u + 1; v < j; v++)
                if (all_six_differ(a[u].idx ^ a[v].idx) && all_active_output(a[u].ct ^ a[v].ct))
                    hits++;
        i = j;
    }
    return hits;
}

static uint64_t one_structure(rec *a, rec *b, size_t m, uint64_t base, const sampler *s, const keyctx *key,
                              int random_oracle, chacha *rng, output_set *set)
{
    for (size_t i = 0; i < m; i++) {
        uint32_t idx = perm24((uint32_t)i, s);
        uint64_t ct = random_oracle ? sample_unused(set, rng) : encrypt(plaintext(idx, base), key, ROUNDS);
        ct = undo_last_round(ct);
        a[i] = (rec){ct, idx, bucket_of(ct)};
    }
    radix_sort(a, b, m);
    return count_hits(a, m);
}

int main(void)
{
    if (!selftest())
        return 2;
    init_masks();

    const unsigned trials = NUM_TRIALS;
    unsigned structures = NUM_STRUCTURES;
    if (!trials || !structures || NUM_THREADS < 1 || ALPHA <= 0 || ALPHA >= 1 || BETA <= 0 || BETA >= 1) {
        fprintf(stderr, "Invalid settings\n");
        return 1;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(NUM_THREADS);

    const long double pa = exp2l(LOG2_PA), pr = exp2l(LOG2_PR);
    const long double diff = pa - pr;
    if (diff <= 0) {
        fprintf(stderr, "Pa must exceed Pr for this one-sided test\n");
        return 1;
    }
    const long double required = 3.0L * powl((sqrtl(pa * logl(1.0L / ALPHA)) + sqrtl(pr * logl(2.0L / BETA))) / diff, 2);
    const long double full_pairs = 0.5L * 16777216.0L * powl(15.0L, 6);
    if (required > (long double)UINT64_MAX) {
        fprintf(stderr, "Required pair count too large\n");
        return 1;
    }
    long double need_struct = ceill(required / full_pairs);
    if (need_struct > (long double)UINT_MAX) {
        fprintf(stderr, "Too many structures\n");
        return 1;
    }
    if (structures < (unsigned)need_struct)
        structures = (unsigned)need_struct;

    /* Expected valid pairs for m distinct sampled plaintexts per structure. */
    const long double q = full_pairs / (0.5L * (long double)TEXTS * (TEXTS - 1.0L));
    long double mf = (1.0L + sqrtl(1.0L + 8.0L * required / ((long double)structures * q))) / 2.0L;
    size_t m = (size_t)ceill(mf);
    if (m < 2)
        m = 2;
    if (m > TEXTS) {
        fprintf(stderr, "Insufficient structures for required pairs\n");
        return 1;
    }
    const long double n = (long double)structures * 0.5L * m * (m - 1.0L) * q;
    const long double threshold = sqrtl(3.0L * n * pr * logl(2.0L / BETA));

    printf("Paired 13-round CRAFT (1 + 11 + 1) vs lazy-sampled random permutation\n");
    printf("Single Chernoff threshold; alpha=%.4f beta=%.4f; trials=%u\n", (double)ALPHA, (double)BETA, trials);
    printf("Distinguisher input mask=%04x (after round 1); coset mask before MC=%04x; DP output mask=%04x; "
           "mask checked on MC(PN(SB(C)))=%04x\n", IN_MASK, pre_mask, OUT_MASK, observed_out_mask);
    printf("Required pairs=%.0f; expected valid pairs=%.0f (log2=%.9f)\n", (double)required, (double)n, (double)log2l(n));
    printf("Random distinct plaintexts/structure=%zu of %u; structures=%u; plaintexts/oracle=%llu\n",
           m, TEXTS, structures, (unsigned long long)((uint64_t)structures * m));
    printf("Theoretical Pa=%.24f Pr=%.24f; Pa/Pr=%.12f\n", (double)pa, (double)pr, (double)(pa / pr));
    printf("Chernoff threshold on score T-N*Pr: %.9f\n", (double)threshold);
    printf("Decision: score > threshold => CRAFT; otherwise RANDOM\n");
    printf("OpenMP max threads=%d; approx memory/worker: %.2f GiB\n", omp_get_max_threads(),
           (double)((2.0L * m * sizeof(rec) + 16.0L * m + ((long double)structures * m / 4)) / 1073741824.0L));
    printf("RNG: ChaCha20, fresh OS entropy per trial; RANDOM rejects duplicate 64-bit outputs\n");
    printf("trial,type,method,T,experimental_P,score,decision\n");
    fflush(stdout);

    result *res = calloc(trials, sizeof(*res));
    if (!res)
        return 1;

#pragma omp parallel for schedule(dynamic, 1)
    for (unsigned trial = 0; trial < trials; trial++) {
        chacha rng;
        chacha_init(&rng);
        rec *a = malloc(m * sizeof(rec)), *b = malloc(m * sizeof(rec));
        output_set set = {0};
        if (!a || !b || !set_init(&set, (uint64_t)structures * m)) {
            fprintf(stderr, "Memory allocation failed in trial %u; lower NUM_THREADS\n", trial + 1);
            abort();
        }
        keyctx key;
        init_key(&key, rand64(&rng), rand64(&rng), 0);
        uint64_t *bases = malloc((size_t)structures * sizeof(uint64_t));
        sampler *samples = malloc((size_t)structures * sizeof(sampler));
        if (!bases || !samples) {
            fprintf(stderr, "Allocation failed\n");
            abort();
        }
        for (unsigned st = 0; st < structures; st++) {
            uint64_t base;
            for (;;) {
                base = rand64(&rng);
                for (int k = 0; k < 6; k++)
                    base &= ~(UINT64_C(15) << (60 - 4 * inpos[k]));
                int collision = 0;
                for (unsigned j = 0; j < st; j++)
                    if (bases[j] == base) {
                        collision = 1;
                        break;
                    }
                if (!collision)
                    break;
            }
            bases[st] = base;
            for (int r = 0; r < 8; r++)
                samples[st].k[r] = rand64(&rng);
        }

        uint64_t ta = 0, tr = 0;
        for (unsigned st = 0; st < structures; st++)
            ta += one_structure(a, b, m, bases[st], &samples[st], &key, 0, &rng, &set);
        set_clear(&set);
        for (unsigned st = 0; st < structures; st++)
            tr += one_structure(a, b, m, bases[st], &samples[st], &key, 1, &rng, &set);
        res[trial] = (result){ta, tr};
        free(a);
        free(b);
        free(set.slots);
        free(set.used);
        free(bases);
        free(samples);

#pragma omp critical
        {
            for (int w = 0; w < 2; w++) {
                uint64_t t = w ? tr : ta;
                long double score = (long double)t - n * pr;
                int detect = score > threshold;
                printf("%u,%s,%" PRIu64 ",%.24f,%.9f,%s,%s\n", trial + 1, w ? "RANDOM" : "CRAFT", t,
                       (double)((long double)t / n), (double)score, detect ? "CRAFT" : "RANDOM",
                       detect == (!w) ? "YES" : "NO");
            }
        }
        fflush(stdout);
    }

    unsigned tp = 0, fp = 0;
    long double spa = 0, spr = 0, spa2 = 0, spr2 = 0;
    for (unsigned k = 0; k < trials; k++) {
        long double pk = (long double)res[k].craft / n;
        long double rk = (long double)res[k].random / n;
        spa += pk;
        spa2 += pk * pk;
        spr += rk;
        spr2 += rk * rk;
        if ((long double)res[k].craft - n * pr > threshold)
            tp++;
        if ((long double)res[k].random - n * pr > threshold)
            fp++;
    }
    long double avga = spa / trials, avgr = spr / trials;
    long double sda = trials > 1 ? sqrtl(fmaxl(0, (spa2 - trials * avga * avga) / (trials - 1))) : 0;
    long double sdr = trials > 1 ? sqrtl(fmaxl(0, (spr2 - trials * avgr * avgr) / (trials - 1))) : 0;
    unsigned fn = trials - tp, tn = trials - fp;

    printf("\n===== SUMMARY =====\n");
    printf("Trials per oracle: %u\n", trials);
    printf("TP=%u FN=%u FP=%u TN=%u\n", tp, fn, fp, tn);
    printf("CRAFT detection rate: %.2f%%\n", 100.0 * tp / trials);
    printf("Random rejection rate: %.2f%%\n", 100.0 * tn / trials);
    printf("Overall accuracy: %.2f%% (%u/%u)\n", 100.0 * (tp + tn) / (2.0 * trials), tp + tn, 2 * trials);
    printf("Average experimental Pa: %.24f (theoretical %.24f)\n", (double)avga, (double)pa);
    printf("Average experimental Pr: %.24f (theoretical %.24f)\n", (double)avgr, (double)pr);
    printf("Pa average - theory: %.24f\n", (double)(avga - pa));
    printf("Pr average - theory: %.24f\n", (double)(avgr - pr));
    printf("Standard deviation Pa across keys: %.24f\n", (double)sda);
    printf("Standard deviation Pr across trials: %.24f\n", (double)sdr);
    printf("NOTE: N is the expected valid-input-pair count for sampled plaintexts.\n");
    printf("NOTE: Pair dependence within structures is not modeled by iid Chernoff bounds.\n");
    free(res);
    return 0;
}
