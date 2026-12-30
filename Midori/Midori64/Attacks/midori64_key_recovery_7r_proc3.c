/*
 * Midori64: 7-round key recovery, procedure 3 of 4 (24 bits of the whitening key WK).
 * Round 1 guesses WK[0,5,10,6,9,12]; rounds 2-7 use the 6-round truncated
 * differential 0x1040 -> 0x1FF4 (ciphertext passive cells {0,1,2,12,14,15}).
 * Pa < Pr, so the correct key has the smallest counter.
 *
 * Build: gcc -O3 -fopenmp -std=c11 midori64_key_recovery_7r_proc3.c -o midori64_key_recovery_7r_proc3 -lm   (Windows: add -lbcrypt)
 * Run:   ./midori64_key_recovery_7r_proc3 [structures] [trials] [threads]   (structures 0 = minimum from the Chernoff bound)
 * Memory: about 300 MB per thread. Results are also appended to RESULT_FILE.
 *
 * The four procedures differ only in APOS, PASSIVE and the differential:
 *   proc1  0x0802 -> 0x4F8F : APOS {1,4,11,7,8,13}    PASSIVE {0,2,3,9,10,11}
 *   proc2  0x0021 -> 0xF14F : APOS {3,6,9,2,7,13}     PASSIVE {4,5,6,8,10,11}
 *   proc3  0x1040 -> 0x1FF4 : APOS {0,5,10,6,9,12}    PASSIVE {0,1,2,12,14,15}
 *   proc4  0x2100 -> 0x18FF : APOS {0,10,15,4,11,14}  PASSIVE {0,1,2,5,6,7}
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <inttypes.h>
#include <omp.h>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#define DEFAULT_STRUCTURES 0      /* 0 = minimum from the Chernoff bound */
#define DEFAULT_TRIALS 100
#define DEFAULT_THREADS 12
#define RESULT_FILE "midori64_key_recovery_7r_proc3_results.txt"
#define ALPHA 0.00625
#define LOG2_INV_BETA 24          /* beta = 2^-24 */
#define LOG2_PDIST (-25.030223393695378028)
#define REF_CHECK_EVERY 16        /* re-encrypt every 16th filtered pair with the reference cipher (1 = all) */

#define KEYS (1u << 24)
#define TEXTS (1u << 24)
#define CHUNK_PAIRS (1u << 18)
#define POOL_CAP (CHUNK_PAIRS * 24u + 8192u)
#define MAXBUCKET 65536

static const uint8_t SB[16] = {12, 10, 13, 3, 14, 11, 15, 7, 8, 9, 1, 5, 0, 2, 4, 6};
static const uint8_t SH[16] = {0, 10, 5, 15, 14, 4, 11, 1, 9, 3, 12, 6, 7, 13, 2, 8};
static const char *ALPHA_ROWS[6][4] = {
    {"0010", "0100", "0011", "1111"}, {"0110", "1010", "1000", "1000"},
    {"1000", "0101", "1010", "0011"}, {"0000", "1000", "1101", "0011"},
    {"0001", "0011", "0001", "1001"}, {"1000", "1010", "0010", "1110"}};
static const int APOS[6] = {0,5,10,6,9,12};
static const int PASSIVE[6] = {0,1,2,12,14,15};

static int is_passive(int q)
{
    return q == 0 || q == 1 || q == 2 || q == 12 || q == 14 || q == 15;
}

typedef struct {
    uint8_t wk[16], rk[6][16];
} keyctx;

typedef struct {
    uint8_t n, k[16];
} choices_t;

typedef struct {
    uint32_t *h;
    uint64_t *rec;
    uint32_t *count;
    uint16_t *apool, *bpool;
    uint32_t *aoff, *boff, *sorted;
    uint32_t np, ua, ub;
    int32_t first[4096], nxt[MAXBUCKET];
    uint32_t cnt[4097], pos[4097], bstart[4097], bpos[4097];
} worker;

static FILE *logf_;
static uint64_t T[8][256];
static uint8_t SBB[256];
static choices_t CH[16][16][16];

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

static inline int cell(uint64_t s, int i)
{
    return (int)((s >> (4 * i)) & 15);
}

static void encrypt_ref(uint8_t s[16], const keyctx *k)
{
    uint8_t t[16];

    for (int i = 0; i < 16; i++)
        s[i] ^= k->wk[i];
    for (int r = 0; r < 6; r++) {
        for (int i = 0; i < 16; i++)
            s[i] = SB[s[i]];
        for (int i = 0; i < 16; i++)
            t[i] = s[SH[i]];
        for (int c = 0; c < 16; c += 4) {
            uint8_t a = t[c], b = t[c + 1], d = t[c + 2], e = t[c + 3];
            s[c] = b ^ d ^ e;
            s[c + 1] = a ^ d ^ e;
            s[c + 2] = a ^ b ^ e;
            s[c + 3] = a ^ b ^ d;
        }
        for (int i = 0; i < 16; i++)
            s[i] ^= k->rk[r][i];
    }
    for (int i = 0; i < 16; i++)
        s[i] = SB[s[i]] ^ k->wk[i];
}

static void init_tables(void)
{
    for (int b = 0; b < 8; b++) {
        for (int v = 0; v < 256; v++) {
            uint8_t s[16] = {0}, t[16];
            s[2 * b] = SB[v & 15];
            s[2 * b + 1] = SB[v >> 4];
            for (int i = 0; i < 16; i++)
                t[i] = s[SH[i]];
            uint64_t o = 0;
            for (int c = 0; c < 16; c += 4) {
                int x = t[c] ^ t[c + 1] ^ t[c + 2] ^ t[c + 3];
                for (int j = 0; j < 4; j++)
                    o |= (uint64_t)(x ^ t[c + j]) << (4 * (c + j));
            }
            T[b][v] = o;
        }
    }
    for (int v = 0; v < 256; v++)
        SBB[v] = (uint8_t)(SB[v & 15] | SB[v >> 4] << 4);
}

static inline uint64_t encrypt_fast(uint64_t s, uint64_t wk, const uint64_t rk[6])
{
    s ^= wk;
    for (int r = 0; r < 6; r++)
        s = T[0][s & 255] ^ T[1][s >> 8 & 255] ^ T[2][s >> 16 & 255] ^ T[3][s >> 24 & 255] ^
            T[4][s >> 32 & 255] ^ T[5][s >> 40 & 255] ^ T[6][s >> 48 & 255] ^ T[7][s >> 56] ^ rk[r];
    uint64_t o = 0;
    for (int b = 0; b < 8; b++)
        o |= (uint64_t)SBB[s >> (8 * b) & 255] << (8 * b);
    return o ^ wk;
}

static inline uint64_t make_pt(uint64_t base, uint32_t x)
{
    uint64_t p = base;
    for (int j = 0; j < 6; j++)
        p |= (uint64_t)((x >> (4 * j)) & 15) << (4 * APOS[j]);
    return p;
}

static inline uint32_t passive_bits(uint64_t c)
{
    uint32_t h = 0;
    for (int j = 0; j < 6; j++)
        h |= (uint32_t)cell(c, PASSIVE[j]) << (4 * j);
    return h;
}

static int group_candidates(const uint8_t a[3], const uint8_t b[3], uint16_t *list)
{
    int n = 0;
    for (int dv = 1; dv < 16; dv++) {
        const choices_t *c0 = &CH[a[0]][b[0]][dv], *c1 = &CH[a[1]][b[1]][dv], *c2 = &CH[a[2]][b[2]][dv];
        for (int x0 = 0; x0 < c0->n; x0++)
            for (int x1 = 0; x1 < c1->n; x1++)
                for (int x2 = 0; x2 < c2->n; x2++)
                    list[n++] = (uint16_t)(c0->k[x0] << 8 | c1->k[x1] << 4 | c2->k[x2]);
    }
    return n;
}

static void flush(worker *w)
{
    if (!w->np)
        return;
    memset(w->cnt, 0, sizeof w->cnt);
    for (uint32_t t = 0; t < w->ua; t++)
        w->cnt[w->apool[t] + 1]++;
    for (int a = 0; a < 4096; a++)
        w->cnt[a + 1] += w->cnt[a];
    memcpy(w->pos, w->cnt, sizeof w->pos);
    for (uint32_t p = 0; p < w->np; p++)
        for (uint32_t t = w->aoff[p]; t < w->aoff[p + 1]; t++)
            w->sorted[w->pos[w->apool[t]]++] = p;
    for (int a = 0; a < 4096; a++) {
        uint32_t *row = w->count + ((uint32_t)a << 12);
        for (uint32_t e = w->cnt[a]; e < w->cnt[a + 1]; e++) {
            if (e + 8 < w->ua) {
                uint32_t pf = w->sorted[e + 8];
                __builtin_prefetch(w->bpool + w->boff[pf]);
                __builtin_prefetch(w->bpool + w->boff[pf] + 32);
            }
            if (e + 16 < w->ua)
                __builtin_prefetch(w->boff + w->sorted[e + 16]);
            uint32_t p = w->sorted[e];
            const uint16_t *b = w->bpool + w->boff[p], *be = w->bpool + w->boff[p + 1];
            while (b < be)
                row[*b++]++;
        }
    }
    w->np = w->ua = w->ub = 0;
    w->aoff[0] = w->boff[0] = 0;
}

static void process_pair(worker *w, uint32_t i, uint32_t j, const keyctx *ref, uint64_t base,
                         uint64_t *filtered, uint64_t *direct, uint64_t *bad)
{
    uint8_t s1[16], s2[16], pa[6], pb[6];
    uint64_t p1 = make_pt(base, i), p2 = make_pt(base, j);

    for (int q = 0; q < 16; q++) {
        s1[q] = (uint8_t)cell(p1, q);
        s2[q] = (uint8_t)cell(p2, q);
    }
    for (int q = 0; q < 6; q++) {
        pa[q] = s1[APOS[q]];
        pb[q] = s2[APOS[q]];
    }
    if (*filtered % REF_CHECK_EVERY == 0) {
        encrypt_ref(s1, ref);
        encrypt_ref(s2, ref);
        for (int q = 0; q < 16; q++)
            if ((s1[q] == s2[q]) != is_passive(q))
                (*bad)++;
    }
    (*filtered)++;

    int dd[6];
    for (int q = 0; q < 6; q++)
        dd[q] = SB[pa[q] ^ ref->wk[APOS[q]]] ^ SB[pb[q] ^ ref->wk[APOS[q]]];
    *direct += (dd[0] == dd[1] && dd[0] == dd[2] && dd[3] == dd[4] && dd[3] == dd[5]);

    if (w->ua + 4096 > POOL_CAP || w->ub + 4096 > POOL_CAP || w->np == CHUNK_PAIRS)
        flush(w);
    int na = group_candidates(pa, pb, w->apool + w->ua);
    if (!na)
        return;
    int nb = group_candidates(pa + 3, pb + 3, w->bpool + w->ub);
    if (!nb)
        return;
    w->ua += na;
    w->ub += nb;
    w->np++;
    w->aoff[w->np] = w->ua;
    w->boff[w->np] = w->ub;
}

static void run_structure(worker *w, uint64_t base, uint64_t wk, const uint64_t rk[6], const keyctx *ref,
                          uint64_t *filtered, uint64_t *direct, uint64_t *bad)
{
    memset(w->bstart, 0, sizeof w->bstart);
    for (uint32_t x = 0; x < TEXTS; x++) {
        uint32_t h = passive_bits(encrypt_fast(make_pt(base, x), wk, rk));
        w->h[x] = h;
        w->bstart[(h >> 12) + 1]++;
    }
    for (int a = 0; a < 4096; a++)
        w->bstart[a + 1] += w->bstart[a];
    memcpy(w->bpos, w->bstart, sizeof w->bpos);
    for (uint32_t x = 0; x < TEXTS; x++) {
        uint32_t h = w->h[x];
        w->rec[w->bpos[h >> 12]++] = (uint64_t)(h & 4095) << 24 | x;
    }

    memset(w->first, 0xff, sizeof w->first);
    for (int bk = 0; bk < 4096; bk++) {
        uint32_t s0 = w->bstart[bk], n = w->bstart[bk + 1] - s0;
        if (n > MAXBUCKET) {
            fprintf(stderr, "bucket overflow\n");
            exit(4);
        }
        const uint64_t *r = w->rec + s0;
        for (uint32_t k = 0; k < n; k++) {
            int l = (int)(r[k] >> 24);
            w->nxt[k] = w->first[l];
            w->first[l] = (int32_t)k;
        }
        for (uint32_t k = 0; k < n; k++) {
            int l = (int)(r[k] >> 24);
            int32_t f = w->first[l];
            if (f < 0)
                continue;
            w->first[l] = -1;
            if (w->nxt[f] < 0)
                continue;

            uint32_t xs[64];
            uint64_t cs[64];
            int m = 0;
            for (int32_t t = f; t >= 0 && m < 64; t = w->nxt[t]) {
                xs[m] = (uint32_t)(r[t] & 0xFFFFFF);
                cs[m] = encrypt_fast(make_pt(base, xs[m]), wk, rk);
                m++;
            }
            for (int a = 0; a < m; a++) {
                for (int b = a + 1; b < m; b++) {
                    uint32_t d = xs[a] ^ xs[b];
                    int ok = 1;
                    for (int q = 0; q < 6; q++)
                        if (!((d >> (4 * q)) & 15)) {
                            ok = 0;
                            break;
                        }
                    if (!ok)
                        continue;
                    uint64_t e = cs[a] ^ cs[b];
                    for (int q = 0; q < 16; q++)
                        if (!is_passive(q) && !cell(e, q)) {
                            ok = 0;
                            break;
                        }
                    if (!ok)
                        continue;
                    process_pair(w, xs[a] < xs[b] ? xs[a] : xs[b], xs[a] < xs[b] ? xs[b] : xs[a],
                                 ref, base, filtered, direct, bad);
                }
            }
        }
    }
    flush(w);
}

int main(int argc, char **argv)
{
    long structures = argc > 1 ? atol(argv[1]) : DEFAULT_STRUCTURES;
    int trials = argc > 2 ? atoi(argv[2]) : DEFAULT_TRIALS;
    int threads = argc > 3 ? atoi(argv[3]) : DEFAULT_THREADS;

    if (structures < 0 || trials < 1 || threads < 1) {
        fprintf(stderr, "Invalid arguments\n");
        return 1;
    }

    init_tables();
    for (int a = 0; a < 16; a++)
        for (int b = 0; b < 16; b++)
            for (int k = 0; k < 16; k++) {
                int d = SB[a ^ k] ^ SB[b ^ k];
                choices_t *c = &CH[a][b][d];
                c->k[c->n++] = (uint8_t)k;
            }

    logf_ = fopen(RESULT_FILE, "a");
    if (!logf_) {
        perror(RESULT_FILE);
        return 1;
    }
    time_t now = time(NULL);
    char date[32];
    strftime(date, sizeof date, "%Y-%m-%d %H:%M:%S", localtime(&now));

    const double q = pow(16, -6) * pow(15. / 16, 10);
    const double pdist = pow(2, LOG2_PDIST), pr = 1. / (225.0 * 225.0), pa = pdist * pr / q;
    const double lb = (LOG2_INV_BETA + 1) * log(2);
    const double req = 3 * pow((sqrt(pa * log(1 / ALPHA)) + sqrt(pr * lb)) / (pr - pa), 2);
    const double per = (double)TEXTS * pow(15, 6) / 2 * q;
    const long theory = (long)ceil(req / per);
    if (!structures)
        structures = theory;

    out("\n######## RUN %s ########\n", date);
    out("Midori-64 7-round key recovery: 1 key-guess round + 6-round 0x1040 -> 0x1FF4\n");
    out("Plaintext active {0,5,10,6,9,12}; guess WK{0,5,10,6,9,12} (24 bits); ciphertext passive {0,1,2,12,14,15}\n");
    out("Structures=%ld of 2^24 texts (theory=%ld; data 2^%.3f); trials=%d; threads=%d\n",
        structures, theory, log2((double)structures) + 24, trials, threads);
    out("Pdist=2^%.6f; Pr=1/225^2; theoretical Pa=%.12f; Pa/Pr=%.6f; required N=%.1f; expected N=%.1f\n",
        LOG2_PDIST, pa, pa / pr, req, structures * per);
    out("alpha=%.3f beta=2^-%d; expected threshold=%.3f\n",
        ALPHA, LOG2_INV_BETA, sqrt(3 * structures * per * pr * lb));

    worker *w = calloc((size_t)threads, sizeof *w);
    if (!w)
        return 3;
    for (int i = 0; i < threads; i++) {
        w[i].h = malloc(TEXTS * sizeof(uint32_t));
        w[i].rec = malloc(TEXTS * sizeof(uint64_t));
        w[i].count = malloc(KEYS * sizeof(uint32_t));
        w[i].apool = malloc(POOL_CAP * sizeof(uint16_t));
        w[i].bpool = malloc(POOL_CAP * sizeof(uint16_t));
        w[i].sorted = malloc(POOL_CAP * sizeof(uint32_t));
        w[i].aoff = malloc((CHUNK_PAIRS + 1) * sizeof(uint32_t));
        w[i].boff = malloc((CHUNK_PAIRS + 1) * sizeof(uint32_t));
        if (!w[i].h || !w[i].rec || !w[i].count || !w[i].apool || !w[i].bpool ||
            !w[i].sorted || !w[i].aoff || !w[i].boff) {
            fprintf(stderr, "Memory allocation failed (about 300 MB per thread)\n");
            return 3;
        }
        w[i].np = w[i].ua = w[i].ub = 0;
        w[i].aoff[0] = w[i].boff[0] = 0;
    }
    uint64_t *count = malloc(KEYS * sizeof(uint64_t));
    if (!count)
        return 3;

    int hit = 0, uniq = 0, top = 0;
    double sn = 0, st = 0, sp = 0, sp2 = 0, ssurv = 0;
    unsigned maxsurv = 0;

    for (int tr = 1; tr <= trials; tr++) {
        keyctx ref;
        uint8_t m[32];
        for (int i = 0; i < 32; i++)
            m[i] = random64() & 15;
        for (int i = 0; i < 16; i++)
            ref.wk[i] = m[i] ^ m[i + 16];
        for (int r = 0; r < 6; r++)
            for (int i = 0; i < 16; i++)
                ref.rk[r][i] = m[(r % 2) * 16 + i] ^ (uint8_t)(ALPHA_ROWS[r][i % 4][i / 4] - '0');

        uint64_t wk = 0, rk[6] = {0};
        for (int i = 0; i < 16; i++) {
            wk |= (uint64_t)ref.wk[i] << (4 * i);
            for (int r = 0; r < 6; r++)
                rk[r] |= (uint64_t)ref.rk[r][i] << (4 * i);
        }
        uint32_t truth = 0;
        for (int j = 0; j < 6; j++)
            truth = truth << 4 | ref.wk[APOS[j]];

        uint64_t seed = random64(), filtered = 0, direct = 0, bad = 0;
        long done = 0;
        double t0 = omp_get_wtime();
        for (int i = 0; i < threads; i++)
            memset(w[i].count, 0, KEYS * sizeof(uint32_t));

#pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(+ : filtered, direct, bad)
        for (long s = 0; s < structures; s++) {
            uint64_t base = mix64(seed + (uint64_t)s * UINT64_C(0xd1342543de82ef95));
            for (int j = 0; j < 6; j++)
                base &= ~(UINT64_C(15) << (4 * APOS[j]));
            run_structure(&w[omp_get_thread_num()], base, wk, rk, &ref, &filtered, &direct, &bad);
            long dn;
#pragma omp atomic capture
            dn = ++done;
            if (dn % 50 == 0)
                fprintf(stderr, "Trial %d: %ld/%ld structures; %.1f s\n", tr, dn, structures, omp_get_wtime() - t0);
        }

        memset(count, 0, KEYS * sizeof(uint64_t));
        for (int i = 0; i < threads; i++)
            for (uint32_t k = 0; k < KEYS; k++)
                count[k] += w[i].count[k];
        if (bad || count[truth] != direct) {
            out("FATAL: check failed (bad=%" PRIu64 ", count=%" PRIu64 ", direct=%" PRIu64 ")\n",
                bad, count[truth], direct);
            return 5;
        }

        double n = (double)filtered, Tc = (double)count[truth], thr = sqrt(3 * n * pr * lb), score = n * pr - Tc;
        unsigned rank = 1, ties = 0, surv = 0;
        for (uint32_t k = 0; k < KEYS; k++) {
            rank += count[k] < count[truth];
            ties += count[k] == count[truth];
            surv += n * pr - (double)count[k] > thr;
        }
        int pass = score > thr;
        hit += pass;
        uniq += pass && surv == 1;
        top += rank == 1 && ties == 1;
        double e = n > 0 ? Tc / n : 0;
        sn += n;
        st += Tc;
        sp += e;
        sp2 += e * e;
        ssurv += surv;
        if (surv > maxsurv)
            maxsurv = surv;

        out("\nTRIAL %d: true WK{0,5,10,6,9,12}=%06X\n", tr, truth);
        out("N=%.0f; true count=%.0f (direct check PASS); experimental Pa=%.12f (theoretical %.12f)\n", n, Tc, e, pa);
        out("Score=%.3f; threshold=%.3f; survivors=%u; true key passes=%s; rank=%u, ties=%u\n",
            score, thr, surv, pass ? "YES" : "NO", rank, ties);
        if (surv > 1 && surv <= 20)
            for (uint32_t k = 0; k < KEYS; k++)
                if (k != truth && n * pr - (double)count[k] > thr)
                    out("false survivor %06X (xor true=%06X) score=%.1f\n", k, k ^ truth, n * pr - (double)count[k]);
        out("Wall seconds=%.1f\n", omp_get_wtime() - t0);
    }

    out("\n===== SUMMARY =====\nTrials: %d\n", trials);
    out("True key passed threshold: %d/%d\nUnique threshold recovery: %d/%d\nUnique rank-1 recovery: %d/%d\n",
        hit, trials, uniq, trials, top, trials);
    out("Average survivors=%.2f; maximum=%u\n", ssurv / trials, maxsurv);
    out("Average experimental Pa=%.12f (pooled %.12f); theoretical %.12f; random %.12f\n",
        sp / trials, sn > 0 ? st / sn : 0, pa, pr);
    if (trials > 1)
        out("Standard deviation of Pa across keys=%.12f\n", sqrt(fmax(0, (sp2 - sp * sp / trials) / (trials - 1))));
    out("Deviation from Pr, experimental/theoretical=%.3f\n", sn > 0 ? (pr - st / sn) / (pr - pa) : 0);
    out("Average N=%.1f\n", sn / trials);

    for (int i = 0; i < threads; i++) {
        free(w[i].h);
        free(w[i].rec);
        free(w[i].count);
        free(w[i].apool);
        free(w[i].bpool);
        free(w[i].sorted);
        free(w[i].aoff);
        free(w[i].boff);
    }
    free(w);
    free(count);
    fclose(logf_);
    return 0;
}
