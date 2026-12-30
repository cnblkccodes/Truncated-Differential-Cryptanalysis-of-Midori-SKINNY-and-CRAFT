/*
 * SKINNY-64-64: 12-round key recovery, procedure 4 of 4.
 * Round 1 is a key-independent filter, round 2 guesses TK1[2],TK1[0],TK1[6] (12 bits),
 * rounds 3-11 use the 9-round truncated differential 0x0004 -> 0xDEFD, and the SR and MC of
 * round 12 are undone on the ciphertext; the passive cells {2,7,14} are checked there.
 * Pa < Pr, so the correct key has the smallest counter.
 *
 * Build: gcc -O3 -fopenmp -std=c11 skinny64_key_recovery_12r_proc4.c -o skinny64_key_recovery_12r_proc4 -lm   (Windows: add -lbcrypt)
 * Memory: about 3 GiB for a full structure (2^28 plaintexts). SAMPLES_LOG2 < 28 is for testing only.
 * Results are also appended to RESULT_FILE.
 *
 * The four procedures differ only in the differential and the cells used:
 *   proc1  0x0008 -> 0xBDFB : guess TK1[1,3,5]   PASSIVE {1,6,13}
 *   proc2  0x0001 -> 0x7BF7 : guess TK1[0,2,4]   PASSIVE {0,5,12}
 *   proc3  0x0002 -> 0xE7FE : guess TK1[1,3,7]   PASSIVE {3,4,15}
 *   proc4  0x0004 -> 0xDEFD : guess TK1[0,2,6]   PASSIVE {2,7,14}
 */

#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#if defined(_WIN32) && defined(__MINGW32__)
#define vprintf __mingw_vprintf
#define vfprintf __mingw_vfprintf
#define printf __mingw_printf
#endif
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define NUM_TRIALS 100U
#define NUM_STRUCTURES 0ULL       /* 0 = minimum from the Chernoff bound */
#define SAMPLES_LOG2 28           /* 28 = all 2^28 plaintexts of each structure */
#define NUM_THREADS 12
#define RESULT_FILE "skinny64_key_recovery_12r_proc4_results.txt"
#define VERIFY_SIGNATURE 1

#define ROUNDS 12
#define KEY_CANDIDATES 4096
#define NUM_BUCKETS (1U << ((SAMPLES_LOG2 < 20) ? 20 : 28))
#define MASK28 ((UINT32_C(1) << 28) - 1)
#define INVALID_INDEX UINT32_MAX

typedef struct {
    uint8_t tk[ROUNDS][8], rc[ROUNDS];
} keyctx;

static const uint8_t sb[16] = {0xc, 6, 9, 0, 1, 0xa, 2, 0xb, 3, 8, 5, 0xd, 4, 0xe, 7, 0xf};
static const uint8_t sr[16] = {0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12};
static const uint8_t pt[16] = {9, 15, 8, 13, 10, 14, 12, 11, 0, 1, 2, 3, 4, 5, 6, 7};
static const int activepos[7] = {0, 5, 6, 7, 10, 8, 15};
static const int passive[3] = {2, 7, 14};
static const long double LOG2_DIST_PA = -13.216871535536188305386496L;

static int os_random(void *buf, size_t n)
{
#ifdef _WIN32
    while (n) {
        ULONG k = n > 0xffffffffUL ? 0xffffffffUL : (ULONG)n;
        if (BCryptGenRandom(NULL, (PUCHAR)buf, k, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
            return 0;
        buf = (uint8_t *)buf + k;
        n -= k;
    }
    return 1;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0)
        return 0;
    uint8_t *p = buf;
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

static uint64_t random64(void)
{
    uint64_t x;
    if (!os_random(&x, sizeof(x))) {
        perror("OS random");
        exit(2);
    }
    return x;
}

static void init_key(keyctx *k, const uint8_t master[16])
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

static inline void encrypt_rounds(uint8_t s[16], const keyctx *k)
{
    for (int r = 0; r < ROUNDS; r++) {
        uint8_t t[16];
        for (int i = 0; i < 16; i++)
            s[i] = sb[s[i]];
        s[0] ^= k->rc[r] & 15;
        s[4] ^= (k->rc[r] >> 4) & 3;
        s[8] ^= 2;
        for (int i = 0; i < 8; i++)
            s[i] ^= k->tk[r][i];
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
}

static inline void undo_last_linear(uint8_t s[16])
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

static int kat(void)
{
    const char *p = "06034f957724d19d", *k = "f5269826fc681238", *expected = "bb39dfb2429b8ac7";
    uint8_t s[16], tk[16], rc = 0;

    for (int i = 0; i < 16; i++) {
        s[i] = (uint8_t)(p[i] <= '9' ? p[i] - '0' : p[i] - 'a' + 10);
        tk[i] = (uint8_t)(k[i] <= '9' ? k[i] - '0' : k[i] - 'a' + 10);
    }
    for (int r = 0; r < 32; r++) {
        uint8_t t[16];
        rc = (uint8_t)(((rc << 1) & 63) | (((rc >> 5) ^ (rc >> 4) ^ 1) & 1));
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
        for (int i = 0; i < 16; i++)
            t[i] = tk[pt[i]];
        memcpy(tk, t, 16);
    }
    for (int i = 0; i < 16; i++)
        if ("0123456789abcdef"[s[i]] != expected[i])
            return 0;
    return 1;
}

static inline uint64_t pack64(const uint8_t s[16])
{
    uint64_t v = 0;
    for (int i = 0; i < 16; i++)
        v = (v << 4) | s[i];
    return v;
}

static inline int nib(uint64_t s, int pos)
{
    return (int)((s >> (4 * (15 - pos))) & 15);
}

static inline uint16_t bucket(uint64_t ct)
{
    return (uint16_t)((nib(ct, passive[0]) << 8) | (nib(ct, passive[1]) << 4) | nib(ct, passive[2]));
}

static inline uint16_t input_signature(uint32_t code)
{
    uint8_t v[7];

    for (int j = 6; j >= 0; j--) {
        v[j] = sb[code & 15];
        code >>= 4;
    }
    return (uint16_t)(((v[0] ^ v[3]) << 12) | ((v[0] ^ v[4]) << 8) | ((v[1] ^ v[5]) << 4) | (v[1] ^ v[6]));
}

static int signature_selftest(void)
{
    uint32_t seed = 0x72c4385bU;

    for (unsigned i = 0; i < 100000; i++) {
        seed = seed * 1664525U + 1013904223U;
        uint32_t a = seed & MASK28;
        seed = seed * 1664525U + 1013904223U;
        uint32_t b = seed & MASK28;
        uint16_t sa = input_signature(a), sb_ = input_signature(b);
        uint8_t x[7], y[7];
        uint32_t aa = a, bb = b;
        for (int j = 6; j >= 0; j--) {
            x[j] = sb[aa & 15];
            y[j] = sb[bb & 15];
            aa >>= 4;
            bb >>= 4;
        }
        int eq = (x[0] ^ y[0]) == (x[3] ^ y[3]) && (x[0] ^ y[0]) == (x[4] ^ y[4]) &&
                 (x[1] ^ y[1]) == (x[5] ^ y[5]) && (x[1] ^ y[1]) == (x[6] ^ y[6]);
        if (eq != (sa == sb_))
            return 0;
    }
    return 1;
}

static inline int ct_pattern(uint64_t a, uint64_t b)
{
    uint64_t d = a ^ b;

    for (int i = 0; i < 16; i++) {
        int active = (i != passive[0] && i != passive[1] && i != passive[2]);
        int nonzero = ((d >> (4 * (15 - i))) & 15) != 0;
        if (nonzero != active)
            return 0;
    }
    return 1;
}

static inline void plaintext(uint32_t code, const uint8_t base[16], uint8_t s[16])
{
    memcpy(s, base, 16);
    for (int j = 6; j >= 0; j--) {
        s[activepos[j]] = (uint8_t)(code & 15);
        code >>= 4;
    }
}

static inline int valid_input(uint32_t a, uint32_t b)
{
    uint32_t x = a ^ b;

    for (int j = 0; j < 7; j++) {
        if (!(x & 15))
            return 0;
        x >>= 4;
    }
    return 1;
}

static inline int first_round_mask(uint32_t a, uint32_t b)
{
    uint8_t d[16] = {0}, t[16];

    for (int j = 0; j < 7; j++) {
        int shift = 4 * (6 - j);
        int x = (a >> shift) & 15, y = (b >> shift) & 15;
        d[activepos[j]] = sb[x] ^ sb[y];
    }
    for (int i = 0; i < 16; i++)
        t[i] = d[sr[i]];
    return t[0] && t[0] == t[4] && t[4] == t[8] && t[6] && t[6] == t[10] && t[10] == t[14] && t[7];
}

static inline void update_counters(uint64_t counters[KEY_CANDIDATES], uint32_t a, uint32_t b, const uint8_t base[16])
{
    uint8_t p[16], q[16], d0[16], d1[16], d2[16];

    plaintext(a, base, p);
    plaintext(b, base, q);
    const uint8_t u0 = sb[p[2]] ^ sb[p[8]] ^ 2, v0 = sb[q[2]] ^ sb[q[8]] ^ 2;
    const uint8_t u1 = sb[p[0]] ^ 1, v1 = sb[q[0]] ^ 1;
    const uint8_t u2 = sb[p[6]] ^ sb[p[9]], v2 = sb[q[6]] ^ sb[q[9]];
    for (int k = 0; k < 16; k++) {
        d0[k] = sb[u0 ^ k] ^ sb[v0 ^ k];
        d1[k] = sb[u1 ^ k] ^ sb[v1 ^ k];
        d2[k] = sb[u2 ^ k] ^ sb[v2 ^ k];
    }
    for (int k0 = 0; k0 < 16; k0++)
        for (int k1 = 0; k1 < 16; k1++) {
            uint8_t d = d0[k0];
            if (!d || d1[k1] != d)
                continue;
            for (int k2 = 0; k2 < 16; k2++)
                if (d2[k2] == d)
                    counters[(k0 << 8) | (k1 << 4) | k2]++;
        }
}

static FILE *logf_;

static void out(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vprintf(fmt, ap);
    va_end(ap);
    fflush(stdout);
    va_start(ap, fmt);
    vfprintf(logf_, fmt, ap);
    va_end(ap);
    fflush(logf_);
}

int main(void)
{
    logf_ = fopen(RESULT_FILE, "a");
    if (!logf_) {
        perror(RESULT_FILE);
        return 1;
    }
    {
        time_t now = time(NULL);
        char d[32];
        strftime(d, sizeof d, "%Y-%m-%d %H:%M:%S", localtime(&now));
        out("\n######## RUN %s ########\n", d);
    }
    if (!kat()) {
        fprintf(stderr, "SKINNY-64-64 KAT FAILED\n");
        return 2;
    }
    out("SKINNY-64-64 32-round known-answer test: PASS\n");
    if (VERIFY_SIGNATURE && !signature_selftest()) {
        fprintf(stderr, "Signature test FAILED\n");
        return 2;
    }
    out("MC1 signature self-test: PASS\n");
    out("OpenMP: %d threads\n", NUM_THREADS);
    if (SAMPLES_LOG2 < 1 || SAMPLES_LOG2 > 28 || NUM_TRIALS == 0 || NUM_THREADS < 1) {
        fprintf(stderr, "Invalid settings\n");
        return 2;
    }

    const uint64_t ntexts = UINT64_C(1) << SAMPLES_LOG2;
    if (ntexts > SIZE_MAX / sizeof(uint64_t) || ntexts > SIZE_MAX / sizeof(uint32_t))
        return 2;
    const long double q = powl(2.0L, -12) * powl(15.0L / 16.0L, 13) / (1.0L - powl(2.0L, -64));
    const long double pr = 1.0L / 225.0L;
    const long double pa = exp2l(LOG2_DIST_PA) * pr / q;
    const long double alpha = 0.0125L, beta = ldexpl(1.0L, -12);
    if (!(pa < pr)) {
        fprintf(stderr, "Expected negative advantage Pa < Pr\n");
        return 2;
    }
    const long double required = 3.0L * powl((sqrtl(pa * logl(1.0L / alpha)) + sqrtl(pr * logl(2.0L / beta))) / (pr - pa), 2);
    const long double pairsper = (long double)ntexts * (ntexts - 1.0L) / 2.0L * powl(15.0L / 16.0L, 7);
    const long double expected_filtered_per_structure = pairsper * q / (225.0L * 225.0L);
    if (!(expected_filtered_per_structure > 0.0L))
        return 2;
    const long double min_st_ld = ceill(required / expected_filtered_per_structure);
    if (min_st_ld > (long double)UINT64_MAX) {
        fprintf(stderr, "Too many structures required\n");
        return 2;
    }
    const uint64_t minimum_structures = (uint64_t)min_st_ld;
    const uint64_t structures = NUM_STRUCTURES ? NUM_STRUCTURES : minimum_structures;

    out("SKINNY-64-64 12-round key recovery, procedure 4: 1 free + 1 key-guess + 9-round 0x0004 -> 0xDEFD + 1 free\n");
    out("Guess TK1[2],TK1[0],TK1[6] (12 bits, 4096 candidates); passive {2,7,14} checked on SR^-1(MC^-1(C))\n");
    out("Structures=%" PRIu64 "; minimum estimated=%" PRIu64 "; trials=%u; samples/structure=2^%d\n",
        structures, minimum_structures, NUM_TRIALS, SAMPLES_LOG2);
    out("Theoretical Pa=%.24f; Pr=%.24f; Pa/Pr=%.12f\n", (double)pa, (double)pr, (double)(pa / pr));
    out("Expected filtered pairs per structure=%.3f; required N=%.3f\n",
        (double)expected_filtered_per_structure, (double)required);
    out("Expected N=%.3f; Chernoff threshold=%.6f\n",
        (double)((long double)structures * expected_filtered_per_structure),
        (double)sqrtl(3.0L * (long double)structures * expected_filtered_per_structure * pr * logl(2.0L / beta)));
    out("Memory approx %.2f GiB for ciphertexts+chains+bucket heads\n",
        (double)(((long double)ntexts * 12.0L + (long double)NUM_BUCKETS * 4.0L) / 1073741824.0L));

    uint64_t *ct = malloc((size_t)ntexts * sizeof(*ct));
    uint32_t *next = malloc((size_t)ntexts * sizeof(*next));
    uint32_t *heads = malloc((size_t)NUM_BUCKETS * sizeof(*heads));
    if (!ct || !next || !heads) {
        fprintf(stderr, "Allocation failed (requires approx 4 GiB for full structure)\n");
        free(ct);
        free(next);
        free(heads);
        return 3;
    }

    uint64_t threshold_hits = 0, unique_threshold_hits = 0, unique_rank_hits = 0;
    long double sum_pa = 0.0L, sum_pa2 = 0.0L, sum_n = 0.0L;

    for (unsigned trial = 0; trial < NUM_TRIALS; trial++) {
        const double trial_start = omp_get_wtime();
        uint8_t master[16];
        for (int i = 0; i < 16; i++)
            master[i] = (uint8_t)(random64() & 15);
        keyctx key;
        init_key(&key, master);
        const unsigned true_guess = (master[2] << 8) | (master[0] << 4) | master[6];
        uint64_t *count = calloc(KEY_CANDIDATES, sizeof(*count));
        if (!count)
            return 3;
        uint64_t filtered = 0, firstpassed = 0;

        for (uint64_t st = 0; st < structures; st++) {
            uint8_t base[16];
            for (int i = 0; i < 16; i++)
                base[i] = (uint8_t)(random64() & 15);
            uint32_t mul = (uint32_t)random64() | 1U, add = (uint32_t)random64() & MASK28;
            memset(heads, 0xff, (size_t)NUM_BUCKETS * sizeof(*heads));

#pragma omp parallel for schedule(static) num_threads(NUM_THREADS)
            for (int64_t i = 0; i < (int64_t)ntexts; i++) {
                uint32_t code = (((uint32_t)i * mul) + add) & MASK28;
                uint8_t state[16];
                plaintext(code, base, state);
                encrypt_rounds(state, &key);
                undo_last_linear(state);
                ct[i] = pack64(state);
            }

            for (uint64_t i = 0; i < ntexts; i++) {
                uint32_t code = (((uint32_t)i * mul) + add) & MASK28;
                uint32_t b = (((uint32_t)input_signature(code) << 12) | bucket(ct[i])) & (NUM_BUCKETS - 1);
                next[i] = heads[b];
                heads[b] = (uint32_t)i;
            }

            uint64_t *local = calloc((size_t)NUM_THREADS * KEY_CANDIDATES, sizeof(uint64_t));
            if (!local) {
                fprintf(stderr, "Thread-local allocation failed\n");
                return 3;
            }
            uint64_t stage_filtered = 0, stage_firstpassed = 0;
#pragma omp parallel num_threads(NUM_THREADS) reduction(+ : stage_filtered, stage_firstpassed)
            {
                uint64_t *mycount = local + (size_t)omp_get_thread_num() * KEY_CANDIDATES;
#pragma omp for schedule(static)
                for (uint32_t bi = 0; bi < NUM_BUCKETS; bi++)
                    for (uint32_t i = heads[bi]; i != INVALID_INDEX; i = next[i]) {
                        uint32_t code = (((uint32_t)i * mul) + add) & MASK28;
                        for (uint32_t j = next[i]; j != INVALID_INDEX; j = next[j]) {
                            uint32_t prev = (((uint32_t)j * mul) + add) & MASK28;
                            if (input_signature(prev) != input_signature(code))
                                continue;
                            if (!valid_input(prev, code))
                                continue;
                            if (!ct_pattern(ct[j], ct[i]))
                                continue;
                            stage_filtered++;
                            if (!first_round_mask(prev, code))
                                continue;
                            stage_firstpassed++;
                            update_counters(mycount, prev, code, base);
                        }
                    }
            }
            for (int tid = 0; tid < NUM_THREADS; tid++)
                for (int k = 0; k < KEY_CANDIDATES; k++)
                    count[k] += local[(size_t)tid * KEY_CANDIDATES + k];
            free(local);
            filtered += stage_filtered;
            firstpassed += stage_firstpassed;
            if (((st + 1) % 4) == 0 || st + 1 == structures) {
                fprintf(stderr, "Trial %u: %" PRIu64 "/%" PRIu64 " structures; %.1f s\n",
                        trial + 1, st + 1, structures, omp_get_wtime() - trial_start);
                fflush(stderr);
            }
        }

        const uint64_t truecount = count[true_guess];
        const long double n = (long double)filtered;
        const long double experimental_pa = n ? (long double)truecount / n : 0.0L;
        const long double score = n * pr - (long double)truecount;
        const long double threshold = sqrtl(3.0L * n * pr * logl(2.0L / beta));
        unsigned survivors = 0, rank = 1, ties = 0;
        for (int k = 0; k < KEY_CANDIDATES; k++) {
            const long double candidate_score = n * pr - (long double)count[k];
            if (candidate_score > threshold) {
                survivors++;
                if ((unsigned)k != true_guess)
                    out("false survivor %03X (xor true=%03X) score=%.1f\n",
                        (unsigned)k, (unsigned)k ^ true_guess, (double)candidate_score);
            }
            rank += (count[k] < truecount);
            ties += (count[k] == truecount);
        }
        const int true_pass = (score > threshold);
        const int unique_threshold = (true_pass && survivors == 1);
        const int unique_rank = (rank == 1 && ties == 1);
        threshold_hits += true_pass;
        unique_threshold_hits += unique_threshold;
        unique_rank_hits += unique_rank;
        sum_pa += experimental_pa;
        sum_pa2 += experimental_pa * experimental_pa;
        sum_n += n;

        out("\nTRIAL %u: true (TK1[2],TK1[0],TK1[6])=%03X\n", trial + 1, true_guess);
        out("N=%" PRIu64 "; true count=%" PRIu64 "; first-round-filtered=%" PRIu64 "\n", filtered, truecount, firstpassed);
        if (n)
            out("Experimental Pa=%.24f (theoretical %.24f)\n", (double)experimental_pa, (double)pa);
        else
            out("Experimental Pa=undefined (N=0)\n");
        out("Score=%.6f; threshold=%.6f; survivors=%u; true key passes=%s\n",
            (double)score, (double)threshold, survivors, true_pass ? "YES" : "NO");
        out("Unique threshold recovery=%s; unique rank-1=%s (rank=%u, ties=%u)\n",
            unique_threshold ? "YES" : "NO", unique_rank ? "YES" : "NO", rank, ties);
        free(count);
    }

    long double avg = sum_pa / (long double)NUM_TRIALS;
    long double sd = NUM_TRIALS > 1 ? sqrtl(fmaxl(0.0L, (sum_pa2 - (long double)NUM_TRIALS * avg * avg) / (NUM_TRIALS - 1))) : 0.0L;
    out("\n===== SUMMARY =====\n");
    out("Trials: %u\n", NUM_TRIALS);
    out("True key passed Chernoff threshold: %" PRIu64 "/%u (%.2f%%)\n", threshold_hits, NUM_TRIALS, 100.0 * (double)threshold_hits / NUM_TRIALS);
    out("Unique threshold recovery: %" PRIu64 "/%u (%.2f%%)\n", unique_threshold_hits, NUM_TRIALS, 100.0 * (double)unique_threshold_hits / NUM_TRIALS);
    out("Unique rank-1 recovery: %" PRIu64 "/%u (%.2f%%)\n", unique_rank_hits, NUM_TRIALS, 100.0 * (double)unique_rank_hits / NUM_TRIALS);
    out("Average experimental Pa: %.24f (theoretical %.24f)\n", (double)avg, (double)pa);
    out("Pa average - theory: %.24f\n", (double)(avg - pa));
    out("Standard deviation Pa across keys: %.24f\n", (double)sd);
    out("Average filtered pairs per trial: %.3f\n", (double)(sum_n / NUM_TRIALS));
    out("NOTE: Pair dependence within structures is not modeled by iid Chernoff bounds.\n");
    free(ct);
    free(next);
    free(heads);
    fclose(logf_);
    return 0;
}
