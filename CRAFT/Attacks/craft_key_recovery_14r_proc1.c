/*
 * CRAFT: 14-round key recovery, procedure 1 of 4.
 * Rounds 1-2 guess TK0[2,4,5,9,13] (20 bits), rounds 3-13 use the 11-round truncated
 * differential 0x2C00 -> 0xEC4C, and round 14 is a free round: its MC is undone on the ciphertext.
 * -DROUNDS=13 runs the attack without the free round.
 * Pa > Pr, so the correct key has the largest counter.
 *
 * Build: gcc -O3 -mssse3 -fopenmp -std=c11 craft_key_recovery_14r_proc1.c -o craft_key_recovery_14r_proc1 -lm   (Windows: add -lbcrypt)
 * Run:   ./craft_key_recovery_14r_proc1 [structures] [trials] [threads]   (structures 0 = minimum from the Chernoff bound)
 * Results are also appended to RESULT_FILE.
 * alpha = 0.05/8 (eight procedures: these four for TK0 and four for TK1), beta = 2^-20.
 *
 * The four procedures differ only in the differential and the cells used:
 *   proc1  0x2C00 -> 0xEC4C : guess TK0[2,4,5,9,13]
 *   proc2  0x1C00 -> 0xDC8C : guess TK0[3,4,5,8,12]
 *   proc3  0x4300 -> 0x7323 : guess TK0[1,6,7,10,14]
 *   proc4  0x8300 -> 0xB313 : guess TK0[0,6,7,11,15]
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <inttypes.h>
#include <tmmintrin.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#ifndef ROUNDS
#define ROUNDS 14
#endif
#define DEFAULT_STRUCTURES 0
#define DEFAULT_TRIALS 100
#define DEFAULT_THREADS 12
#define RESULT_FILE "craft_key_recovery_14r_proc1_results.txt"
#define LN_INV_ALPHA 5.075173815233827 /* ln(1/0.00625) */
#define LOG2_INV_BETA 20

#define KEYS (1U << 20)
#define HB 17

/* Varying plaintext cells: index = (A, B, C, L) nibbles, and cell X = C ^ class. */
#define CELL_A 2
#define CELL_B 4
#define CELL_C 13
#define CELL_L 5
#define CELL_X 9

static const uint8_t SB[16] = {12, 10, 13, 3, 14, 11, 15, 7, 8, 9, 1, 5, 0, 2, 4, 6};
static const uint8_t PN[16] = {15, 12, 13, 14, 10, 9, 8, 11, 6, 5, 4, 7, 1, 2, 3, 0};
static const uint8_t RC[32] = {0x11, 0x84, 0x42, 0x25, 0x96, 0xc7, 0x63, 0xb1, 0x54, 0xa2, 0xd5, 0xe6, 0xf7, 0x73, 0x31, 0x14,
                               0x82, 0x45, 0x26, 0x97, 0xc3, 0x61, 0xb4, 0x52, 0xa5, 0xd6, 0xe7, 0xf3, 0x71, 0x34, 0x12, 0x85};
#if ROUNDS == 14
static const int PASSIVE[8] = {0, 3, 4, 6, 7, 8, 11, 14};
static const int ACTIVE[8] = {1, 2, 5, 9, 10, 12, 13, 15};
#elif ROUNDS == 13
static const int PASSIVE[8] = {3, 6, 7, 8, 10, 11, 14, 15};
static const int ACTIVE[8] = {0, 1, 2, 4, 5, 9, 12, 13};
#else
#error ROUNDS must be 13 or 14
#endif

typedef struct {
    uint32_t tag[65536];
    uint16_t next[65536];
    int32_t head[1 << HB];
    uint32_t count[KEYS];
} worker;

static FILE *logf_;

static void out(const char *fmt, ...)
{
    va_list ap;
    char buf[1024];

    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fflush(stdout);
    fputs(buf, logf_);
    fflush(logf_);
}

static uint64_t random64(void)
{
    uint64_t x;
    int ok;
#ifdef _WIN32
    ok = BCryptGenRandom(NULL, (PUCHAR)&x, 8, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    ok = fd >= 0 && read(fd, &x, 8) == 8;
    if (fd >= 0)
        close(fd);
#endif
    if (!ok) {
        fprintf(stderr, "OS RNG error\n");
        exit(2);
    }
    return x;
}

static uint64_t mix64(uint64_t z)
{
    z += UINT64_C(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static int nib(uint64_t x, int i)
{
    return (int)((x >> (60 - 4 * i)) & 15);
}

/* Reference cipher, one nibble per byte, tweak = 0. */
static void mc(uint8_t s[16])
{
    for (int c = 0; c < 4; c++) {
        s[c] ^= s[8 + c] ^ s[12 + c];
        s[4 + c] ^= s[12 + c];
    }
}

static void encrypt_ref(uint8_t s[16], const uint64_t K[2], int rounds)
{
    for (int r = 0; r < rounds; r++) {
        mc(s);
        s[4] ^= RC[r] >> 4;
        s[5] ^= RC[r] & 15;
        for (int i = 0; i < 16; i++)
            s[i] ^= nib(K[r & 1], i);
        if (r != rounds - 1) {
            uint8_t t[16];
            for (int i = 0; i < 16; i++)
                t[i] = SB[s[PN[i]]];
            memcpy(s, t, 16);
        }
    }
}

static int kat(void)
{
    uint8_t s[16] = {0};
    uint64_t K[2] = {0, 0}, y = 0;

    encrypt_ref(s, K, 32);
    for (int i = 0; i < 16; i++)
        y = y << 4 | s[i];
    if (y != UINT64_C(0xf630538883063100))
        return 0;
    K[0] = UINT64_C(0x0123456789abcdef);
    K[1] = UINT64_C(0xfedcba9876543210);
    for (int i = 0; i < 16; i++)
        s[i] = nib(UINT64_C(0xfedcba9876543210), i);
    encrypt_ref(s, K, 32);
    y = 0;
    for (int i = 0; i < 16; i++)
        y = y << 4 | s[i];
    return y == UINT64_C(0x9eda9131b9155b51);
}

/* 16 texts in parallel: s[i] holds cell i of all 16 texts. */
static inline void mcv(__m128i s[16])
{
    for (int c = 0; c < 4; c++) {
        s[c] = _mm_xor_si128(s[c], _mm_xor_si128(s[8 + c], s[12 + c]));
        s[4 + c] = _mm_xor_si128(s[4 + c], s[12 + c]);
    }
}

static inline void encrypt_vec(__m128i s[16], const __m128i rk[ROUNDS][16])
{
    const __m128i sb = _mm_loadu_si128((const __m128i *)SB);

    for (int r = 0; r < ROUNDS - 1; r++) {
        __m128i t[16];
        mcv(s);
        for (int i = 0; i < 16; i++)
            t[i] = _mm_shuffle_epi8(sb, _mm_xor_si128(s[PN[i]], rk[r][PN[i]]));
        for (int i = 0; i < 16; i++)
            s[i] = t[i];
    }
    mcv(s);
    for (int i = 0; i < 16; i++)
        s[i] = _mm_xor_si128(s[i], rk[ROUNDS - 1][i]);
    if (ROUNDS == 14)
        mcv(s);
}

/* Key counters for the guessed TK0 cells; p, q are the states after the first MC. */
static void update(const uint8_t p[16], const uint8_t q[16], uint32_t *count)
{
    static const int at[5] = {2, 4, 5, 9, 13};
    uint8_t d[5][16];

    for (int j = 0; j < 5; j++)
        for (int k = 0; k < 16; k++)
            d[j][k] = SB[p[at[j]] ^ k] ^ SB[q[at[j]] ^ k];
    for (unsigned a = 0; a < 16; a++)
        for (unsigned b = 0; b < 16; b++)
            for (unsigned c = 0; c < 16; c++) {
                if (d[0][a] != d[2][c])
                    continue;
                for (unsigned e = 0; e < 16; e++) {
                    if (d[2][c] != d[3][e])
                        continue;
                    for (unsigned f = 0; f < 16; f++)
                        if (d[4][f] == d[1][b])
                            count[a << 16 | b << 12 | c << 8 | e << 4 | f]++;
                }
            }
}

static void run_structure(worker *w, uint64_t base, const uint64_t K[2], const __m128i rk[ROUNDS][16],
                          uint64_t *filtered, uint64_t *bad)
{
    const __m128i lane = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m128i fix[16];

    for (int i = 0; i < 16; i++)
        fix[i] = _mm_set1_epi8((char)nib(base, i));
    for (int cls = 0; cls < 16; cls++) {
        for (int hi = 0; hi < 4096; hi++) {
            __m128i s[16];
            for (int i = 0; i < 16; i++)
                s[i] = fix[i];
            int xa = hi >> 8, xb = hi >> 4 & 15, xc = hi & 15;
            s[CELL_A] = _mm_set1_epi8((char)xa);
            s[CELL_B] = _mm_set1_epi8((char)xb);
            s[CELL_C] = _mm_set1_epi8((char)xc);
            s[CELL_X] = _mm_set1_epi8((char)(xc ^ cls));
            s[CELL_L] = lane;
            encrypt_vec(s, rk);
            __m128i b[4];
            for (int j = 0; j < 4; j++)
                b[j] = _mm_or_si128(s[PASSIVE[2 * j]], _mm_slli_epi16(s[PASSIVE[2 * j + 1]], 4));
            __m128i l0 = _mm_unpacklo_epi8(b[0], b[1]), h0 = _mm_unpackhi_epi8(b[0], b[1]);
            __m128i l1 = _mm_unpacklo_epi8(b[2], b[3]), h1 = _mm_unpackhi_epi8(b[2], b[3]);
            __m128i *o = (__m128i *)(w->tag + 16 * hi);
            _mm_storeu_si128(o, _mm_unpacklo_epi16(l0, l1));
            _mm_storeu_si128(o + 1, _mm_unpackhi_epi16(l0, l1));
            _mm_storeu_si128(o + 2, _mm_unpacklo_epi16(h0, h1));
            _mm_storeu_si128(o + 3, _mm_unpackhi_epi16(h0, h1));
        }
        memset(w->head, 0xff, sizeof w->head);
        for (int i = 0; i < 65536; i++) {
            uint32_t t = w->tag[i], h = (t * UINT32_C(2654435761)) >> (32 - HB);
            int32_t first = w->head[h];
            for (int32_t j = first; j >= 0;) {
                int d = i ^ j;
                if (w->tag[j] == t && (d >> 12) && (d >> 8 & 15) && (d >> 4 & 15) && (d & 15) &&
                    (d & 15) != (d >> 4 & 15)) {
                    uint8_t x[2][16], p[2][16];
                    int id[2] = {j, i};
                    for (int m = 0; m < 2; m++) {
                        for (int c = 0; c < 16; c++)
                            x[m][c] = (uint8_t)nib(base, c);
                        x[m][CELL_A] = id[m] >> 12;
                        x[m][CELL_B] = id[m] >> 8 & 15;
                        x[m][CELL_C] = id[m] >> 4 & 15;
                        x[m][CELL_L] = id[m] & 15;
                        x[m][CELL_X] = x[m][CELL_C] ^ cls;
                        memcpy(p[m], x[m], 16);
                        mc(p[m]);
                        encrypt_ref(x[m], K, ROUNDS);
                        if (ROUNDS == 14)
                            mc(x[m]);
                    }
                    int ok = 1;
                    for (int c = 0; c < 8; c++)
                        if (x[0][PASSIVE[c]] != x[1][PASSIVE[c]])
                            (*bad)++;
                    for (int c = 0; c < 8; c++)
                        if (x[0][ACTIVE[c]] == x[1][ACTIVE[c]])
                            ok = 0;
                    if (ok) {
                        (*filtered)++;
                        update(p[0], p[1], w->count);
                    }
                }
                uint16_t n = w->next[j];
                j = (n == (uint16_t)j) ? -1 : (int32_t)n;
            }
            w->next[i] = (uint16_t)(first < 0 ? i : first);
            w->head[h] = i;
        }
    }
}

int main(int argc, char **argv)
{
    long structures = argc > 1 ? atol(argv[1]) : DEFAULT_STRUCTURES;
    int trials = argc > 2 ? atoi(argv[2]) : DEFAULT_TRIALS, threads = argc > 3 ? atoi(argv[3]) : DEFAULT_THREADS;

    if (structures < 0 || trials < 1 || threads < 1) {
        fprintf(stderr, "Invalid arguments\n");
        return 1;
    }
    if (!kat()) {
        fprintf(stderr, "CRAFT 32-round KAT FAILED\n");
        return 2;
    }
    logf_ = fopen(RESULT_FILE, "a");
    if (!logf_) {
        perror(RESULT_FILE);
        return 1;
    }
    time_t now = time(NULL);
    char date[32];
    strftime(date, sizeof date, "%Y-%m-%d %H:%M:%S", localtime(&now));

    const double q = pow(2, -32) * pow(15. / 16, 8), pr = 1. / 3375, pa = pr * pow(2, -31.547054667322714) / q;
    const double lb = (LOG2_INV_BETA + 1) * log(2);
    const double req = 3 * pow((sqrt(pa * LN_INV_ALPHA) + sqrt(pr * lb)) / (pa - pr), 2);
    const double per = pow(2, 39) * pow(15. / 16, 5) * 14 / 225 * q;
    if (!structures)
        structures = (long)ceil(req / per);

    out("\n######## RUN %s ########\n", date);
    out("CRAFT %d-round key recovery, procedure 1: 2-round prefix + 11-round 2C00 -> EC4C%s\n", ROUNDS,
        ROUNDS == 14 ? " + 1 free round" : "");
    out("Structures=%ld (data 2^%.3f); required by Chernoff=%.0f; trials=%d; threads=%d\n",
        structures, log2(structures) + 20, ceil(req / per), trials, threads);
    out("Pr=%.10f; theoretical Pa=%.10f; Pa/Pr=%.6f; expected N=%.1f\n", pr, pa, pa / pr, structures * per);

    worker **w = calloc((size_t)threads, sizeof *w);
    uint32_t *count = malloc(KEYS * sizeof *count);
    if (!w || !count)
        return 3;
    for (int i = 0; i < threads; i++)
        if (!(w[i] = malloc(sizeof **w))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 3;
        }

    int hit = 0, uniq = 0, top = 0;
    double sn = 0, st = 0, sp = 0, sp2 = 0;
    for (int tr = 1; tr <= trials; tr++) {
        uint64_t K[2] = {random64(), random64()}, seed = random64(), filtered = 0, bad = 0;
        long done = 0;
        __m128i rk[ROUNDS][16];
        for (int r = 0; r < ROUNDS; r++)
            for (int i = 0; i < 16; i++) {
                int v = nib(K[r & 1], i);
                if (i == 4)
                    v ^= RC[r] >> 4;
                if (i == 5)
                    v ^= RC[r] & 15;
                rk[r][i] = _mm_set1_epi8((char)v);
            }
        /* RC[0] is absorbed into the guessed nibbles of cells 4 and 5. */
        unsigned truth = (unsigned)(nib(K[0], 2) << 16 | (nib(K[0], 4) ^ (RC[0] >> 4)) << 12 | (nib(K[0], 5) ^ (RC[0] & 15)) << 8 | nib(K[0], 9) << 4 | nib(K[0], 13));
        double t0 = omp_get_wtime();
        for (int i = 0; i < threads; i++)
            memset(w[i]->count, 0, sizeof w[i]->count);

#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) reduction(+ : filtered, bad)
        for (long s = 0; s < structures; s++) {
            run_structure(w[omp_get_thread_num()], mix64(seed + (uint64_t)s * UINT64_C(0xd1342543de82ef95)), K, rk,
                          &filtered, &bad);
            long dn;
#pragma omp atomic capture
            dn = ++done;
            if (dn % 16384 == 0)
                fprintf(stderr, "Trial %d: %ld/%ld structures; %.1f s\n", tr, dn, structures, omp_get_wtime() - t0);
        }
        if (bad) {
            out("FATAL: vector and reference encryption disagree\n");
            return 5;
        }

        memset(count, 0, KEYS * sizeof *count);
        for (int i = 0; i < threads; i++)
            for (unsigned k = 0; k < KEYS; k++)
                count[k] += w[i]->count[k];
        double n = (double)filtered, T = count[truth], thr = sqrt(3 * n * pr * lb), score = T - n * pr;
        unsigned rank = 1, ties = 0, surv = 0;
        for (unsigned k = 0; k < KEYS; k++) {
            rank += count[k] > count[truth];
            ties += count[k] == count[truth];
            surv += count[k] - n * pr > thr;
        }
        int pass = score > thr;
        hit += pass;
        uniq += pass && surv == 1;
        top += rank == 1 && ties == 1;
        double e = n > 0 ? T / n : 0;
        sn += n;
        st += T;
        sp += e;
        sp2 += e * e;

        out("\nTRIAL %d: true TK0 [2,4,5,9,13]=%05X\n", tr, truth);
        out("N=%.0f; true count=%.0f; experimental Pa=%.10f (theoretical %.10f)\n", n, T, e, pa);
        out("Score=%.3f; threshold=%.3f; survivors=%u; true key passes=%s; rank=%u, ties=%u\n",
            score, thr, surv, pass ? "YES" : "NO", rank, ties);
        if (pass && surv > 1 && surv <= 20)
            for (unsigned k = 0; k < KEYS; k++)
                if (k != truth && count[k] - n * pr > thr)
                    out("false survivor %05X (xor true=%05X) score=%.1f\n", k, k ^ truth, count[k] - n * pr);
        out("Wall seconds=%.1f\n", omp_get_wtime() - t0);
    }

    out("\n===== SUMMARY =====\nTrials: %d\n", trials);
    out("True key passed threshold: %d/%d\nUnique threshold recovery: %d/%d\nUnique rank-1 recovery: %d/%d\n",
        hit, trials, uniq, trials, top, trials);
    out("Average experimental Pa=%.10f (pooled %.10f); theoretical %.10f; random %.10f\n",
        sp / trials, sn > 0 ? st / sn : 0, pa, pr);
    if (trials > 1)
        out("Standard deviation of Pa across keys=%.10f\n", sqrt(fmax(0, (sp2 - sp * sp / trials) / (trials - 1))));
    out("Average N=%.1f\n", sn / trials);
    for (int i = 0; i < threads; i++)
        free(w[i]);
    free(w);
    free(count);
    fclose(logf_);
    return 0;
}
