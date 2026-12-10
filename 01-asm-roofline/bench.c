/* =============================================================================
 * bench.c - Q4_0 GEMV roofline benchmark (C99, Win32 API only, no libraries)
 *
 *   Tier 1  Cache-hot    1024 x 4096 (2.6 MB) repeated   -> SIMD compute ceiling
 *   Tier 2  DRAM-bound 204800 x 4096 (524 MB) streamed   -> memory bandwidth wall
 *   Tier 3  NVMe        the same 524 MB read from a temp file with
 *                       FILE_FLAG_NO_BUFFERING (raw read, and read + GEMV)
 *
 * Bandwidth counts Q4 weight bytes only (x and y are tiny and cache resident),
 * so "GB/s / 1.9 GB" is directly the projected tokens/s for a model that must
 * stream 1.9 GB of 4-bit weights per token.
 * ===========================================================================*/
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00      /* Windows 10+ APIs (power throttling, CPU topology) */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif

/* ---- Q4_0 block: 32 weights = fp32 scale + 16 bytes of nibbles (20 B) ---- */
typedef struct { float d; uint8_t qs[16]; } BlockQ4;
typedef char assert_block_is_20_bytes[sizeof(BlockQ4) == 20 ? 1 : -1];

typedef void (*gemv_fn)(const BlockQ4 *W, const float *x, float *y, int rows, int cols);

void q4_gemv_avx2(const BlockQ4 *W, const float *x, float *y, int rows, int cols); /* q4_gemv.asm */

#define GB_PER_TOKEN 1.9      /* Qwen4-35B-A3B: ~3.5B active params at 4-bit */
#define ALIGN_BYTES  4096     /* VirtualAlloc gives page (>= 64 B) alignment   */

/* Scalar reference. Built with auto-vectorisation disabled (see build.ps1). */
static void q4_gemv_scalar(const BlockQ4 *W, const float *x, float *y, int rows, int cols)
{
    int nb = cols / 32;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < nb; b++) {
            const BlockQ4 *blk = &W[(size_t)r * nb + b];
            const float *xb = x + 32 * b;
            float dot = 0.0f;
            for (int j = 0; j < 16; j++) {
                dot += (float)((blk->qs[j] & 0x0F) - 8) * xb[j];
                dot += (float)((blk->qs[j] >> 4)   - 8) * xb[j + 16];
            }
            acc += blk->d * dot;
        }
        y[r] = acc;
    }
}

/* ---------------------------------------------------------------- helpers -- */
static double qpc_freq;
static double now_s(void)
{
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart / qpc_freq;
}

static void *big_alloc(size_t bytes)
{
    void *p = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!p) { fprintf(stderr, "VirtualAlloc(%llu) failed\n", (unsigned long long)bytes); exit(1); }
    return p;
}
static void big_free(void *p) { VirtualFree(p, 0, MEM_RELEASE); }

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t rnd64(void) { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 0x2545F4914F6CDD1Dull; }
static float rndf(void) { return (float)(rnd64() >> 40) / 16777216.0f; }   /* [0,1) */

static void fill_weights(BlockQ4 *W, size_t nblocks)
{
    for (size_t i = 0; i < nblocks; i++) {
        uint64_t a = rnd64(), b = rnd64();
        W[i].d = 0.001f + 0.009f * rndf();
        memcpy(W[i].qs, &a, 8); memcpy(W[i].qs + 8, &b, 8);
    }
}

static double max_abs_err(const float *a, const float *b, int n)
{
    double m = 0;
    for (int i = 0; i < n; i++) { double e = fabs((double)a[i] - b[i]); if (e > m) m = e; }
    return m;
}

/* ------------------------------------------------------------ CPU / topology */
static void cpuidex(int leaf, int sub, unsigned r[4])
{
#ifdef _MSC_VER
    __cpuidex((int *)r, leaf, sub);
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}

static int cpu_check(void)
{
    unsigned r[4], brand[12];
    for (int i = 0; i < 3; i++) cpuidex(0x80000002 + i, 0, brand + 4 * i);
    char *name = (char *)brand; while (*name == ' ') name++;
    cpuidex(1, 0, r);
    int fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    cpuidex(7, 0, r);  int avx2 = (r[1] >> 5) & 1;
    cpuidex(7, 1, r);  int vnni = (r[0] >> 4) & 1;
    int ymm_os = 0;
    if (osxsave) {
#ifdef _MSC_VER
        ymm_os = (_xgetbv(0) & 6) == 6;
#else
        unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); ymm_os = (lo & 6) == 6;
#endif
    }
    printf("CPU      : %.48s\n", name);
    printf("ISA      : AVX %s  AVX2 %s  FMA %s  AVX-VNNI %s  (OS YMM state %s)\n",
           avx ? "yes" : "no", avx2 ? "yes" : "no", fma ? "yes" : "no", vnni ? "yes" : "no", ymm_os ? "on" : "off");
    return avx && avx2 && fma && ymm_os;
}

/* Logical-processor masks, ordered so the first N entries make sense:
 *   one thread per P-core, then one per E-core, then P-core SMT siblings.   */
typedef struct { int n; DWORD_PTR m[64]; } CpuList;
static CpuList p_first, p_sib, e_core;

/* EfficiencyClass is the byte right after Flags (older MinGW headers call it
 * Reserved[0]); higher = faster core.  Read it by offset to support both.    */
static int eff_class(const PROCESSOR_RELATIONSHIP *pr) { return ((const BYTE *)&pr->Flags)[1]; }

static void topology(void)
{
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *buf = malloc(len), *p = buf;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        fprintf(stderr, "GetLogicalProcessorInformationEx failed\n"); exit(1);
    }
    int maxcls = 0;
    for (p = buf; p < buf + len; p += ((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p)->Size) {
        int c = eff_class(&((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p)->Processor);
        if (c > maxcls) maxcls = c;
    }
    for (p = buf; p < buf + len; p += ((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p)->Size) {
        PROCESSOR_RELATIONSHIP *pr = &((PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)p)->Processor;
        if (pr->GroupMask[0].Group != 0) continue;            /* < 64 CPUs: group 0 only */
        KAFFINITY m = pr->GroupMask[0].Mask;
        int first = 1;
        for (int b = 0; b < 64; b++) {
            if (!(m >> b & 1)) continue;
            DWORD_PTR bit = (DWORD_PTR)1 << b;
            if (eff_class(pr) == maxcls) {
                if (first) p_first.m[p_first.n++] = bit; else p_sib.m[p_sib.n++] = bit;
            } else {
                e_core.m[e_core.n++] = bit;
            }
            first = 0;
        }
    }
    free(buf);
    printf("Topology : %d P-cores (+%d SMT siblings), %d E-cores\n", p_first.n, p_sib.n, e_core.n);
}

/* Build a list: nP P-cores, nE E-cores, nS P-core SMT siblings. */
static CpuList cpus(int nP, int nE, int nS)
{
    CpuList l = {0};
    for (int i = 0; i < nP && i < p_first.n; i++) l.m[l.n++] = p_first.m[i];
    for (int i = 0; i < nE && i < e_core.n;  i++) l.m[l.n++] = e_core.m[i];
    for (int i = 0; i < nS && i < p_sib.n;   i++) l.m[l.n++] = p_sib.m[i];
    return l;
}

/* ------------------------------------------------------------ thread runner --
 * static  : thread t owns rows [t*R/T, (t+1)*R/T) for every pass (keeps its
 *           slice in its own L2 -> compute ceiling, symmetric cores only).
 * dynamic : threads grab 64-row chunks from an atomic counter, so fast P-cores
 *           and slow E-cores both stay busy (DRAM tier).                     */
typedef struct {
    gemv_fn fn; const BlockQ4 *W; const float *x; float *y;
    int rows, cols, passes, nthreads, dynamic;
    volatile LONG next;
} Job;
typedef struct { Job *job; int tid; } WorkerArg;

#define CHUNK_ROWS 64

static DWORD WINAPI worker(LPVOID arg)
{
    WorkerArg *a = arg; Job *j = a->job;
    int nb = j->cols / 32;
    if (!j->dynamic) {
        int r0 = (int)((long long)j->rows * a->tid / j->nthreads);
        int r1 = (int)((long long)j->rows * (a->tid + 1) / j->nthreads);
        for (int p = 0; p < j->passes; p++)
            j->fn(j->W + (size_t)r0 * nb, j->x, j->y + r0, r1 - r0, j->cols);
    } else {
        LONG per_pass = (j->rows + CHUNK_ROWS - 1) / CHUNK_ROWS, total = per_pass * j->passes;
        for (;;) {
            LONG c = InterlockedIncrement(&j->next) - 1;
            if (c >= total) break;
            int r0 = (int)(c % per_pass) * CHUNK_ROWS;
            int n  = j->rows - r0 < CHUNK_ROWS ? j->rows - r0 : CHUNK_ROWS;
            j->fn(j->W + (size_t)r0 * nb, j->x, j->y + r0, n, j->cols);
        }
    }
    return 0;
}

/* Runs `passes` full GEMVs on the given CPUs; returns wall seconds. */
static double run_job(gemv_fn fn, const BlockQ4 *W, const float *x, float *y,
                      int rows, int cols, int passes, const CpuList *cl, int dynamic)
{
    Job job = { fn, W, x, y, rows, cols, passes, cl->n, dynamic, 0 };
    HANDLE h[64]; WorkerArg wa[64];
    for (int t = 0; t < cl->n; t++) {
        wa[t].job = &job; wa[t].tid = t;
        h[t] = CreateThread(NULL, 0, worker, &wa[t], CREATE_SUSPENDED, NULL);
        SetThreadAffinityMask(h[t], cl->m[t]);
    }
    double t0 = now_s();
    for (int t = 0; t < cl->n; t++) ResumeThread(h[t]);
    WaitForMultipleObjects(cl->n, h, TRUE, INFINITE);
    double t1 = now_s();
    for (int t = 0; t < cl->n; t++) CloseHandle(h[t]);
    return t1 - t0;
}

/* -------------------------------------------------------------- result table */
typedef struct { const char *tier, *cfg; int thr; double ms, gbs, gflops; } Row;
static Row table[32]; static int nrows;

static void record(const char *tier, const char *cfg, int thr, double sec, double bytes, double flops)
{
    Row r = { tier, cfg, thr, sec * 1e3, bytes / sec / 1e9, flops / sec / 1e9 };
    table[nrows++] = r;
    printf("  %-26s %2d thr  %9.3f ms/pass  %7.2f GB/s  %7.2f GFLOP/s\n", cfg, thr, r.ms, r.gbs, r.gflops);
}

/* Calibrate the pass count to ~0.4 s, then time it; returns seconds per pass. */
static double bench(gemv_fn fn, const BlockQ4 *W, const float *x, float *y,
                    int rows, int cols, const CpuList *cl, int dynamic)
{
    run_job(fn, W, x, y, rows, cols, 1, cl, dynamic);                  /* warm-up */
    int passes = 1; double t;
    while ((t = run_job(fn, W, x, y, rows, cols, passes, cl, dynamic)) < 0.05) passes *= 2;
    int final_passes = (int)(passes * 0.4 / t); if (final_passes < 1) final_passes = 1;
    if (final_passes != passes) t = run_job(fn, W, x, y, rows, cols, final_passes, cl, dynamic);
    return t / final_passes;
}

/* ------------------------------------------------------------- 1) accuracy */
static void verify(void)
{
    static const int shapes[][2] = { {1, 32}, {3, 64}, {37, 256}, {7, 11008}, {1024, 4096} };
    printf("\n[verify] ASM AVX2 vs scalar C reference (pass: max_abs_err < 1e-4)\n");
    for (int s = 0; s < 5; s++) {
        int rows = shapes[s][0], cols = shapes[s][1];
        BlockQ4 *W = big_alloc((size_t)rows * cols / 32 * sizeof(BlockQ4));
        float *x = big_alloc(cols * 4), *y0 = big_alloc(rows * 4), *y1 = big_alloc(rows * 4);
        fill_weights(W, (size_t)rows * cols / 32);
        for (int i = 0; i < cols; i++) x[i] = 2.0f * rndf() - 1.0f;
        q4_gemv_scalar(W, x, y0, rows, cols);
        q4_gemv_avx2(W, x, y1, rows, cols);
        double e = max_abs_err(y0, y1, rows);
        printf("  %5d x %-5d  max_abs_err = %.3e  %s\n", rows, cols, e, e < 1e-4 ? "OK" : "FAIL");
        if (!(e < 1e-4)) { fprintf(stderr, "accuracy check failed\n"); exit(1); }
        big_free(W); big_free(x); big_free(y0); big_free(y1);
    }
}

/* ------------------------------------------------------------- 3) NVMe tier */
#define IO_CHUNK (400 * 20480)   /* 8,192,000 B: multiple of 4096 and of a 2560 B row */
#define IO_QD    4               /* reads kept in flight                             */

/* Reads the file with unbuffered overlapped I/O; if fn != NULL, runs the GEMV on
 * each chunk as it lands (the other IO_QD-1 reads keep streaming meanwhile). */
static double nvme_pass(const char *path, size_t bytes, gemv_fn fn, const float *x, float *y, int cols)
{
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OVERLAPPED, NULL);
    if (f == INVALID_HANDLE_VALUE) { fprintf(stderr, "open %s failed (%lu)\n", path, GetLastError()); exit(1); }
    int nchunks = (int)(bytes / IO_CHUNK), rows_per_chunk = IO_CHUNK / (cols / 32 * (int)sizeof(BlockQ4));
    uint8_t *buf[IO_QD]; OVERLAPPED ov[IO_QD];
    for (int i = 0; i < IO_QD; i++) {
        buf[i] = big_alloc(IO_CHUNK);                       /* 4 KB aligned: required */
        memset(&ov[i], 0, sizeof ov[i]);
        ov[i].hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
    }
    #define ISSUE(k, s) do { ULONGLONG off = (ULONGLONG)(k) * IO_CHUNK;                         \
        ov[s].Offset = (DWORD)off; ov[s].OffsetHigh = (DWORD)(off >> 32); ResetEvent(ov[s].hEvent);  \
        if (!ReadFile(f, buf[s], IO_CHUNK, NULL, &ov[s]) && GetLastError() != ERROR_IO_PENDING) {   \
            fprintf(stderr, "ReadFile failed (%lu)\n", GetLastError()); exit(1); } } while (0)

    double t0 = now_s();
    for (int k = 0; k < IO_QD && k < nchunks; k++) ISSUE(k, k);
    for (int k = 0; k < nchunks; k++) {
        int s = k % IO_QD; DWORD got = 0;
        if (!GetOverlappedResult(f, &ov[s], &got, TRUE) || got != IO_CHUNK) {
            fprintf(stderr, "read failed (%lu)\n", GetLastError()); exit(1);
        }
        if (fn) fn((const BlockQ4 *)buf[s], x, y + (size_t)k * rows_per_chunk, rows_per_chunk, cols);
        if (k + IO_QD < nchunks) ISSUE(k + IO_QD, s);
    }
    double t = now_s() - t0;
    #undef ISSUE
    for (int i = 0; i < IO_QD; i++) { CloseHandle(ov[i].hEvent); big_free(buf[i]); }
    CloseHandle(f);
    return t;
}

/* ===================================================================== main */
int main(void)
{
    LARGE_INTEGER fq; QueryPerformanceFrequency(&fq); qpc_freq = (double)fq.QuadPart;
    setvbuf(stdout, NULL, _IONBF, 0);
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
#ifdef PROCESS_POWER_THROTTLING_CURRENT_VERSION
    {   /* opt out of EcoQoS so Windows does not down-clock our threads */
        PROCESS_POWER_THROTTLING_STATE s = { PROCESS_POWER_THROTTLING_CURRENT_VERSION,
                                             PROCESS_POWER_THROTTLING_EXECUTION_SPEED, 0 };
        SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s);
    }
#endif

    printf("Q4_0 GEMV roofline benchmark  (block = 32 weights, %d B, %.3f B/weight)\n",
           (int)sizeof(BlockQ4), sizeof(BlockQ4) / 32.0);
    if (!cpu_check()) { fprintf(stderr, "AVX2/FMA not available - cannot run the ASM kernel\n"); return 1; }
    topology();
    verify();

    const int COLS = 4096, NB = COLS / 32;
    float *x = big_alloc(COLS * sizeof(float));
    for (int i = 0; i < COLS; i++) x[i] = 2.0f * rndf() - 1.0f;

    CpuList one = cpus(1, 0, 0), p6 = cpus(6, 0, 0), p12 = cpus(6, 0, 6);
    CpuList c14 = cpus(64, 64, 0), all = cpus(64, 64, 64);
    char lbl[8][40];

    /* ---- Tier 1: cache-hot ------------------------------------------------ */
    {
        const int R = 1024; size_t bytes = (size_t)R * NB * sizeof(BlockQ4); double fl = 2.0 * R * COLS;
        BlockQ4 *W = big_alloc(bytes); float *y = big_alloc(R * sizeof(float));
        fill_weights(W, (size_t)R * NB);
        printf("\n[tier 1] cache-hot  %d x %d  (%.2f MB of Q4 weights, static row split)\n", R, COLS, bytes / 1e6);
        record("1 Cache-hot", "Scalar C",          1, bench(q4_gemv_scalar, W, x, y, R, COLS, &one, 0), bytes, fl);
        record("1 Cache-hot", "ASM AVX2",          1, bench(q4_gemv_avx2,   W, x, y, R, COLS, &one, 0), bytes, fl);
        sprintf(lbl[0], "ASM AVX2 %dP", p6.n);
        record("1 Cache-hot", lbl[0],           p6.n, bench(q4_gemv_avx2,   W, x, y, R, COLS, &p6,  0), bytes, fl);
        sprintf(lbl[1], "ASM AVX2 %dP+HT", p6.n);
        record("1 Cache-hot", lbl[1],          p12.n, bench(q4_gemv_avx2,   W, x, y, R, COLS, &p12, 0), bytes, fl);
        big_free(W); big_free(y);
    }

    /* ---- Tier 2: DRAM-bound (also the NVMe file contents) ------------------ */
    const int R2 = 204800; size_t bytes2 = (size_t)R2 * NB * sizeof(BlockQ4); double fl2 = 2.0 * R2 * COLS;
    BlockQ4 *W2 = big_alloc(bytes2);
    float *yref = big_alloc(R2 * sizeof(float)), *y2 = big_alloc(R2 * sizeof(float));
    fill_weights(W2, (size_t)R2 * NB);
    printf("\n[tier 2] DRAM-bound  %d x %d  (%.0f MB of Q4 weights >> 24 MB L3, dynamic 64-row chunks)\n",
           R2, COLS, bytes2 / 1e6);
    record("2 DRAM", "Scalar C", 1, bench(q4_gemv_scalar, W2, x, yref, R2, COLS, &one, 1), bytes2, fl2);
    {
        const CpuList *cfg[5] = { &one, &p6, &p12, &c14, &all };
        const char *name[5]   = { "ASM AVX2", "ASM AVX2 %dP", "ASM AVX2 %dP+HT", "ASM AVX2 P+E cores", "ASM AVX2 all threads" };
        for (int i = 0; i < 5; i++) {
            sprintf(lbl[2 + i], name[i], p6.n);
            record("2 DRAM", lbl[2 + i], cfg[i]->n, bench(q4_gemv_avx2, W2, x, y2, R2, COLS, cfg[i], 1), bytes2, fl2);
            double e = max_abs_err(yref, y2, R2);
            if (!(e < 1e-4)) { fprintf(stderr, "  multithreaded result mismatch: %.3e\n", e); return 1; }
        }
        printf("  (every ASM run above matched the scalar result for all %d rows)\n", R2);
    }

    /* ---- Tier 3: NVMe direct-IO streaming ---------------------------------- */
    {
        char path[MAX_PATH];
        GetFullPathNameA("q4_stream.tmp", MAX_PATH, path, NULL);
        printf("\n[tier 3] NVMe direct I/O  %s  (%.0f MB, %d x %.1f MB reads in flight)\n",
               path, bytes2 / 1e6, IO_QD, IO_CHUNK / 1e6);
        /* The write handle stays open with DELETE_ON_CLOSE for the whole tier, so
         * the file disappears when we close it - or when the process dies.      */
        HANDLE wf = CreateFileA(path, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                                CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (wf == INVALID_HANDLE_VALUE) { fprintf(stderr, "create %s failed (%lu)\n", path, GetLastError()); return 1; }
        double t0 = now_s();
        for (size_t off = 0; off < bytes2; off += IO_CHUNK) {
            DWORD wr = 0;
            if (!WriteFile(wf, (uint8_t *)W2 + off, IO_CHUNK, &wr, NULL) || wr != IO_CHUNK) {
                fprintf(stderr, "WriteFile failed (%lu)\n", GetLastError()); return 1;
            }
        }
        FlushFileBuffers(wf);
        printf("  wrote temp file at %.2f GB/s (unbuffered, write-through)\n", bytes2 / (now_s() - t0) / 1e9);

        const int N = 3; double traw = 1e30, tgemv = 1e30;    /* best of 3 */
        for (int i = 0; i < N; i++) { double t = nvme_pass(path, bytes2, NULL, x, y2, COLS); if (t < traw) traw = t; }
        record("3 NVMe", "Raw read (no compute)", 1, traw, bytes2, 0);
        for (int i = 0; i < N; i++) { double t = nvme_pass(path, bytes2, q4_gemv_avx2, x, y2, COLS); if (t < tgemv) tgemv = t; }
        record("3 NVMe", "Read + ASM AVX2 GEMV", 1, tgemv, bytes2, fl2);
        double e = max_abs_err(yref, y2, R2);
        printf("  streamed GEMV vs in-RAM scalar result: max_abs_err = %.3e %s\n", e, e < 1e-4 ? "OK" : "FAIL");
        CloseHandle(wf);                                    /* -> temp file deleted */
        printf("  temp file deleted: %s\n", GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES ? "yes" : "NO");
    }
    big_free(W2); big_free(yref); big_free(y2); big_free(x);

    /* ---- Summary ----------------------------------------------------------- */
    printf("\n=============================================================================================\n");
    printf(" ROOFLINE SUMMARY   GB/s = Q4 weight bytes / time;  tok/s = GB/s / %.1f GB per token\n", GB_PER_TOKEN);
    printf("                    (Qwen4-35B-A3B, ~3.5B active params at 4-bit)\n");
    printf("---------------------------------------------------------------------------------------------\n");
    printf(" %-12s %-24s %4s %11s %9s %10s %12s\n", "Tier", "Kernel / config", "Thr", "ms/pass", "GB/s", "GFLOP/s", "tok/s (proj)");
    printf("---------------------------------------------------------------------------------------------\n");
    const char *prev = "";
    for (int i = 0; i < nrows; i++) {
        Row *r = &table[i];
        if (strcmp(prev, r->tier)) { if (i) printf("\n"); prev = r->tier; }
        char gf[16]; if (r->gflops > 0) sprintf(gf, "%10.2f", r->gflops); else sprintf(gf, "%10s", "-");
        printf(" %-12s %-24s %4d %11.3f %9.2f %s %12.2f\n", r->tier, r->cfg, r->thr, r->ms, r->gbs, gf, r->gbs / GB_PER_TOKEN);
    }
    printf("=============================================================================================\n");
    printf(" Arithmetic intensity of Q4_0 GEMV = 64 FLOP / 20 B = 3.2 FLOP/byte.\n");
    return 0;
}
