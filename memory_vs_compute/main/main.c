// SRAM and PSRAM speed next to a compute-only loop, with one or both cores active.
// "compute" runs the same loop shape without data accesses. Its speed is in MB/s-equivalents.
//
// One worker task is pinned to each core. Both start at the same moment and run for the same time.
// Each worker times itself with its own core's cycle counter.
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_app_desc.h"
#include "esp_attr.h"
#include "esp_chip_info.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_memory_utils.h"
#include "esp_psram.h"
#include "esp_timer.h"

// ---- Parameters you may change ----
#define ROUNDS      20                  // repeats of every condition (one CSV row each)
#define WINDOW_MS   100                 // length of one measurement
#define SRAM_BYTES  (64 * 1024)         // per-core SRAM buffer
#define PSRAM_BYTES (1024 * 1024)       // per-core PSRAM buffer, 16x a 64 KB cache
// -----------------------------------

#define CPU_MHZ     CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ
#define BLOCK       4096                // the clock is checked once per 4 KB
#define WARM_BYTES  (256 * 1024)        // 4x the largest cache is enough to fill it

typedef enum { OP_NONE, OP_READ, OP_WRITE, OP_COMPUTE } op_t;
typedef enum { SRAM, PSRAM } region_t;
typedef struct { op_t op; region_t region; size_t bytes; } load_t;
typedef struct { load_t core1, core0; const char *group; } cond_t;

static const char *OPN[] = { "none", "read", "write", "compute" };
static const char *RGN[] = { "sram", "psram" };

#define NONE     { OP_NONE,  SRAM,  0 }
#define SR       { OP_READ,  SRAM,  SRAM_BYTES }
#define SW       { OP_WRITE, SRAM,  SRAM_BYTES }
#define PR       { OP_READ,  PSRAM, PSRAM_BYTES }
#define PW       { OP_WRITE, PSRAM, PSRAM_BYTES }
#define CO       { OP_COMPUTE, SRAM, SRAM_BYTES }
#define PRK(kb)  { OP_READ,  PSRAM, (kb) * 1024 }

static const cond_t CONDS[] = {
    { CO, NONE, "pair" }, { CO, CO, "pair" }, { CO, SR, "pair" }, { CO, PR, "pair" }, { CO, PW, "pair" },
    { SR, NONE, "pair" }, { SR, CO, "pair" }, { SR, SR, "pair" }, { SR, PR, "pair" }, { SR, PW, "pair" },
    { SW, NONE, "pair" }, { SW, CO, "pair" }, { SW, SR, "pair" }, { SW, PR, "pair" }, { SW, PW, "pair" },
    { PRK(8), NONE, "pair" }, { PRK(8), CO, "pair" }, { PRK(8), SR, "pair" }, { PRK(8), PR, "pair" }, { PRK(8), PW, "pair" },
    { PR, NONE, "pair" }, { PR, CO, "pair" }, { PR, SR, "pair" }, { PR, PR, "pair" }, { PR, PW, "pair" },
};
#define N_CONDS (sizeof(CONDS) / sizeof(CONDS[0]))

typedef struct {
    load_t load;
    uint8_t *buf[2];                    // [SRAM], [PSRAM]
    uint64_t bytes;                     // result: bytes moved
    uint32_t cycles;                    // result: cycles taken
    bool late;                          // result: missed the common start
    TaskHandle_t task;
} worker_t;

static worker_t W[2];                   // index = core number
static TaskHandle_t s_main;
static volatile int64_t s_start_us;

// 32 bytes (one default cache line) per loop. In IRAM, so instruction fetch never uses the
// external bus. Assembly, so the compiler cannot remove or reorder the accesses.
static IRAM_ATTR __attribute__((noinline)) void read_block(const uint8_t *p, size_t n) {
    uint32_t t;
    for (const uint8_t *end = p + n; p < end; p += 32)
        __asm__ volatile("l32i %0,%1,0\n  l32i %0,%1,4\n  l32i %0,%1,8\n  l32i %0,%1,12\n"
                         "l32i %0,%1,16\n l32i %0,%1,20\n l32i %0,%1,24\n l32i %0,%1,28\n"
                         : "=&r"(t) : "r"(p) : "memory");
}

static IRAM_ATTR __attribute__((noinline)) void write_block(uint8_t *p, size_t n) {
    uint32_t v = 0x5A5A5A5A;
    for (uint8_t *end = p + n; p < end; p += 32)
        __asm__ volatile("s32i %0,%1,0\n  s32i %0,%1,4\n  s32i %0,%1,8\n  s32i %0,%1,12\n"
                         "s32i %0,%1,16\n s32i %0,%1,20\n s32i %0,%1,24\n s32i %0,%1,28\n"
                         : : "r"(v), "r"(p) : "memory");
}

static IRAM_ATTR __attribute__((noinline)) void compute_block(const uint8_t *p, size_t n) {
    uint32_t t = 0;
    for (const uint8_t *end = p + n; p < end; p += 32)
        __asm__ volatile("addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n"
                         "addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n" : "+r"(t));
}

static inline __attribute__((always_inline)) void block(op_t op, uint8_t *p) {
    if (op == OP_READ) read_block(p, BLOCK);
    else if (op == OP_WRITE) write_block(p, BLOCK);
    else compute_block(p, BLOCK);
}

static IRAM_ATTR void worker(void *arg) {
    worker_t *w = arg;
    const uint32_t window = (uint32_t)WINDOW_MS * 1000 * CPU_MHZ;
    while (1) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        uint8_t *b = w->buf[w->load.region];
        const size_t size = w->load.bytes;
        const op_t op = w->load.op;
        const size_t warm = size < WARM_BYTES ? size : WARM_BYTES;
        for (size_t o = 0; o < warm; o += BLOCK)            // untimed pass warms the cache
            block(op, b + o);

        w->late = esp_timer_get_time() >= s_start_us;       // must be false, or overlap is broken
        while (esp_timer_get_time() < s_start_us) { }       // common start for both cores
        uint64_t n = 0;
        size_t o = 0;
        uint32_t t0 = esp_cpu_get_cycle_count(), dt;
        do {
            block(op, b + o);
            n += BLOCK;
            o += BLOCK;
            if (o >= size) o = 0;
            dt = esp_cpu_get_cycle_count() - t0;
        } while (dt < window);
        w->bytes = n;
        w->cycles = dt;
        xTaskNotifyGive(s_main);
    }
}

static double mbps(const worker_t *w) {                     // bytes per microsecond = MB/s
    return w->load.op == OP_NONE ? 0.0 : (double)w->bytes * CPU_MHZ / (double)w->cycles;
}

static void run(const cond_t *c) {
    W[1].load = c->core1;
    W[0].load = c->core0;
    s_start_us = esp_timer_get_time() + 60000;              // 60 ms: enough for the warm-up
    int active = 0;
    for (int i = 1; i >= 0; --i)
        if (W[i].load.op != OP_NONE) { xTaskNotifyGive(W[i].task); ++active; }
    while (active--) ulTaskNotifyTake(pdFALSE, portMAX_DELAY);
}

void app_main(void) {
    vTaskDelay(pdMS_TO_TICKS(1500));                        // let the PC start listening
    s_main = xTaskGetCurrentTaskHandle();
    for (int i = 0; i < 2; ++i) {
        W[i].buf[SRAM]  = heap_caps_aligned_alloc(64, SRAM_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        W[i].buf[PSRAM] = heap_caps_aligned_alloc(64, PSRAM_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (!W[i].buf[SRAM] || !W[i].buf[PSRAM] ||
            !esp_ptr_internal(W[i].buf[SRAM]) || !esp_ptr_external_ram(W[i].buf[PSRAM])) {
            printf("ERROR,buffer allocation or placement failed\n");
            return;
        }
        memset(W[i].buf[SRAM], i + 1, SRAM_BYTES);
        memset(W[i].buf[PSRAM], i + 1, PSRAM_BYTES);
        xTaskCreatePinnedToCore(worker, i ? "core1" : "core0", 4096, &W[i], 5, &W[i].task, i);
    }

    esp_chip_info_t chip;
    esp_chip_info(&chip);
    printf("\nMETA,exp,memory_vs_compute\n");
    printf("META,idf,%s\n", esp_get_idf_version());
    printf("META,elf_sha,%s\n", esp_app_get_elf_sha256_str());
    printf("META,chip_rev,%d\n", chip.revision);
    printf("META,cpu_mhz,%d\n", CPU_MHZ);
    printf("META,dcache_kb,%d\n", CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024);
    printf("META,dcache_line_b,%d\n", CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE);
    printf("META,dcache_ways,%d\n", CONFIG_ESP32S3_DCACHE_ASSOCIATED_WAYS);
    printf("META,psram_mb,%u\n", (unsigned)(esp_psram_get_size() >> 20));
    printf("META,psram_mhz,%d\n", CONFIG_SPIRAM_SPEED);
    printf("META,free_internal_b,%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf("META,window_ms,%d\n", WINDOW_MS);
    printf("META,rounds,%d\n", ROUNDS);
    printf("META,conditions,%d\n", (int)N_CONDS);
    printf("HEAD,round,group,c1_region,c1_op,c1_kb,c0_region,c0_op,c0_kb,c1_mbps,c0_mbps\n");
    for (int r = 0; r < ROUNDS; ++r)                        // rounds outside: slow drift hits all equally
        for (size_t i = 0; i < N_CONDS; ++i) {
            const cond_t *c = &CONDS[i];
            run(c);
            if ((c->core1.op && W[1].late) || (c->core0.op && W[0].late))
                printf("ERROR,late start in round %d condition %u\n", r, (unsigned)i);
            printf("DATA,%d,%s,%s,%s,%u,%s,%s,%u,%.3f,%.3f\n", r, c->group,
                   RGN[c->core1.region], OPN[c->core1.op], (unsigned)(c->core1.bytes / 1024),
                   RGN[c->core0.region], OPN[c->core0.op], (unsigned)(c->core0.bytes / 1024),
                   mbps(&W[1]), mbps(&W[0]));
        }
    printf("DONE\n");
}
