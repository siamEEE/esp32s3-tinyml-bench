// Reads the ESP32-S3's hardware cache-miss counters around TensorFlow Lite Micro inference.
// The counters are first checked against accesses with a known number of misses.
// They count both cores together. Order and start times are random, so rounds are independent.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "bootloader_random.h"
#include "esp_app_desc.h"
#include "esp_attr.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_memory_utils.h"
#include "esp_random.h"
#include "esp_rom_sys.h"
#include "soc/extmem_reg.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "models.h"

// ---- Parameters ----
#ifndef ROUNDS
#define ROUNDS 10                                       // set with run.ps1 -Rounds N
#endif
static const int RUNS[N_MODELS] = {5, 3, 1};            // timed inferences per condition and round
static const size_t ARENA[N_MODELS] = {64 * 1024, 160 * 1024, 600 * 1024};
#define LOAD_BYTES (1024 * 1024)
#define BLOCK     4096
#define LINE      32
#define CPU_MHZ   CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ
// --------------------

enum mem_t { FLASH, SRAM, PSRAM };
enum load_t { A_IDLE, A_RD, A_WR, A_WR10, A_WR2, N_LOAD };
static const char *MEM[] = {"flash", "sram", "psram"};
static const char *LOAD[] = {"idle", "psram_read", "psram_write", "write_10MBps", "write_2MBps"};
static const uint32_t PERIOD[N_LOAD] = {0, 0, 0, BLOCK * CPU_MHZ / 10, BLOCK * CPU_MHZ / 2};  // cycles per 4 KB

struct cfg_t { int model; mem_t arena, weights; };
static const cfg_t CFGS[] = {
    {0, SRAM, SRAM},  {0, SRAM, FLASH},  {0, SRAM, PSRAM}, {0, PSRAM, FLASH}, {0, PSRAM, PSRAM},
    {1, SRAM, FLASH}, {1, SRAM, PSRAM},  {1, PSRAM, FLASH}, {1, PSRAM, PSRAM},
    {2, PSRAM, FLASH}, {2, PSRAM, PSRAM},
};
#define N_CFGS ((int)(sizeof(CFGS) / sizeof(CFGS[0])))

// ---------------------------------------------------------------- cache-miss counters
struct cnt_t { uint32_t psram, flash, ins; };
static inline __attribute__((always_inline)) cnt_t counters() {
    return { REG_READ(EXTMEM_DBUS_ACS_SPIRAM_MISS_CNT_REG), REG_READ(EXTMEM_DBUS_ACS_FLASH_MISS_CNT_REG),
             REG_READ(EXTMEM_IBUS_ACS_MISS_CNT_REG) };
}
extern "C" int _rodata_reserved_end;
static void counters_init() {                           // tell the counter which data addresses are flash
    REG_WRITE(EXTMEM_DBUS_TO_FLASH_START_VADDR_REG, 0x3C000000);
    REG_WRITE(EXTMEM_DBUS_TO_FLASH_END_VADDR_REG, (((uint32_t)&_rodata_reserved_end + 0xFFFF) & ~0xFFFFu) - 1);
    REG_WRITE(EXTMEM_CACHE_ACS_CNT_CLR_REG, EXTMEM_ICACHE_ACS_CNT_CLR | EXTMEM_DCACHE_ACS_CNT_CLR);
}

static IRAM_ATTR __attribute__((noinline)) void touch(const uint8_t *p, size_t n, bool wr) {
    uint32_t t = 0;                                     // one 32-byte line per step
    for (const uint8_t *end = p + n; p < end; p += LINE) {
        if (wr) __asm__ volatile("s32i %0,%1,0\n s32i %0,%1,4\n s32i %0,%1,8\n s32i %0,%1,12\n"
                                 "s32i %0,%1,16\n s32i %0,%1,20\n s32i %0,%1,24\n s32i %0,%1,28\n"
                                 : : "r"(t), "r"(p) : "memory");
        else    __asm__ volatile("l32i %0,%1,0\n l32i %0,%1,4\n l32i %0,%1,8\n l32i %0,%1,12\n"
                                 "l32i %0,%1,16\n l32i %0,%1,20\n l32i %0,%1,24\n l32i %0,%1,28\n"
                                 : "=&r"(t) : "r"(p) : "memory");
    }
}

// ---------------------------------------------------------------- core 0: the other workload
static uint8_t *s_load_buf;
static volatile load_t s_load = A_IDLE;
static volatile bool s_load_run = false, s_load_busy = false;
static volatile uint32_t s_load_blocks, s_load_first;
static TaskHandle_t s_load_task;

static IRAM_ATTR void load_task(void *) {
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const bool wr = s_load != A_RD;
        const uint32_t period = PERIOD[s_load];
        size_t o = s_load_first;                         // random start inside the buffer
        s_load_busy = true;
        uint32_t next = esp_cpu_get_cycle_count();
        while (s_load_run) {
            touch(s_load_buf + o, BLOCK, wr);
            s_load_blocks = s_load_blocks + 1;
            o = o + BLOCK >= LOAD_BYTES ? 0 : o + BLOCK;
            if (period) {                               // limited speed: wait for the next slot
                next += period;
                while ((int32_t)(esp_cpu_get_cycle_count() - next) < 0 && s_load_run) { }
            }
        }
        s_load_busy = false;
    }
}
static void load_start(load_t a) {
    s_load = a;
    s_load_blocks = 0;
    s_load_first = esp_random() % (LOAD_BYTES / BLOCK) * BLOCK;
    if (a == A_IDLE) return;
    s_load_run = true;
    xTaskNotifyGive(s_load_task);
    while (!s_load_busy) { }
}
static void load_stop() {
    s_load_run = false;
    while (s_load_busy) vTaskDelay(1);
}

// ---------------------------------------------------------------- core 1
static void *place(size_t n, mem_t m) {
    void *p = heap_caps_aligned_alloc(LINE, n, (m == PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT);
    if (p && (m == PSRAM ? !esp_ptr_external_ram(p) : !esp_ptr_internal(p))) { free(p); p = nullptr; }
    return p;
}

static void cal(const char *what, unsigned expect, cnt_t a, cnt_t b) {
    printf("CAL,%s,%u,%u,%u,%u\n", what, expect, (unsigned)(b.psram - a.psram), (unsigned)(b.flash - a.flash),
           (unsigned)(b.ins - a.ins));
}
// Accesses whose miss count is known in advance. If the counters disagree, they must not be used.
static void calibrate(const uint8_t *flash) {
    uint8_t *p = (uint8_t *)place(LOAD_BYTES, PSRAM);
    if (!p) { printf("ERROR,calibration buffer\n"); return; }
    flash = (const uint8_t *)(((uintptr_t)flash + LINE - 1) & ~(uintptr_t)(LINE - 1));
    for (int i = 0; i < 3; ++i) {
        touch(p, LOAD_BYTES, false);                     // leaves only this buffer's last part cached
        cnt_t a = counters(); touch(p, 512 * 1024, false); cnt_t b = counters();
        cal("core1_psram_read_512K", 512 * 1024 / LINE, a, b);
        a = counters(); touch(p + 512 * 1024, 512 * 1024, true); b = counters();
        cal("core1_psram_write_512K", 512 * 1024 / LINE, a, b);
        touch(p, 8192, false);
        a = counters(); touch(p, 8192, false); b = counters();
        cal("core1_cached_8K", 0, a, b);
        a = counters(); touch(flash, 128 * 1024, false); b = counters();
        cal("core1_flash_read_128K", 128 * 1024 / LINE, a, b);
        for (int k = A_RD; k <= A_WR; ++k) {            // is core 0 counted too?
            load_start((load_t)k);
            const uint32_t n0 = s_load_blocks; a = counters();
            esp_rom_delay_us(50000);
            const uint32_t n1 = s_load_blocks; b = counters();
            load_stop();
            cal(k == A_RD ? "core0_psram_read" : "core0_psram_write", (n1 - n0) * (BLOCK / LINE), a, b);
        }
    }
    heap_caps_free(p);
}

static void shuffle(int *v, int n) {
    for (int i = n - 1; i > 0; --i) { const int j = esp_random() % (i + 1), t = v[i]; v[i] = v[j]; v[j] = t; }
}

static void run_config(int round, const cfg_t &c) {
    const model_t &m = MODELS[c.model];
    const uint8_t *w = m.tflite;                        // in flash unless copied
    uint8_t *copy = nullptr;
    if (c.weights != FLASH) {
        copy = (uint8_t *)place(m.tflite_len, c.weights);
        if (copy) memcpy(copy, m.tflite, m.tflite_len);
        w = copy;
    }
    uint8_t *arena = (uint8_t *)place(ARENA[c.model], c.arena);
    static tflite::MicroMutableOpResolver<5> *res = nullptr;
    if (!res) {
        res = new tflite::MicroMutableOpResolver<5>();
        res->AddConv2D(); res->AddAveragePool2D(); res->AddReshape(); res->AddFullyConnected(); res->AddSoftmax();
    }
    if (!w || !arena) {
        printf("ERROR,no room for %s %s %s\n", m.name, MEM[c.arena], MEM[c.weights]);
    } else {
        tflite::MicroInterpreter in(tflite::GetModel(w), *res, arena, ARENA[c.model]);
        if (in.AllocateTensors() != kTfLiteOk || in.input(0)->bytes != m.in_len || in.output(0)->bytes != N_OUT) {
            printf("ERROR,setup failed for %s\n", m.name);
        } else {
            int order[N_LOAD];
            for (int i = 0; i < N_LOAD; ++i) order[i] = i;
            shuffle(order, N_LOAD);
            for (int a : order) {
                struct { uint32_t cyc, blocks; cnt_t n; } r[8];
                int maxdiff = 0;
                load_start((load_t)a);
                for (int i = -1; i < RUNS[c.model]; ++i) {          // i = -1 is an untimed warm-up
                    memcpy(in.input(0)->data.int8, m.in, m.in_len); // input shares the arena
                    esp_rom_delay_us(esp_random() % 1000);          // random start time
                    const uint32_t k0 = s_load_blocks;
                    const cnt_t n0 = counters();
                    const uint32_t t0 = esp_cpu_get_cycle_count();
                    const TfLiteStatus ok = in.Invoke();
                    const uint32_t t1 = esp_cpu_get_cycle_count();
                    const cnt_t n1 = counters();
                    const uint32_t k1 = s_load_blocks;
                    if (ok != kTfLiteOk) maxdiff = 999;
                    if (i >= 0) r[i] = { t1 - t0, k1 - k0, { n1.psram - n0.psram, n1.flash - n0.flash, n1.ins - n0.ins } };
                    for (int k = 0; k < N_OUT; ++k) {
                        const int d = abs(in.output(0)->data.int8[k] - m.golden[k]);
                        if (d > maxdiff) maxdiff = d;
                    }
                }
                load_stop();
                printf("DATA,%d,%s,%s,%s,%s,%d", round, m.name, MEM[c.arena], MEM[c.weights], LOAD[a], maxdiff);
                for (int i = 0; i < RUNS[c.model]; ++i)
                    printf(",%u:%u:%u:%u:%u", (unsigned)r[i].cyc, (unsigned)r[i].n.psram, (unsigned)r[i].n.flash,
                           (unsigned)r[i].n.ins, (unsigned)r[i].blocks);
                printf("\n");
                vTaskDelay(1 + esp_random() % 5);
            }
        }
    }
    heap_caps_free(arena);
    heap_caps_free(copy);
}

static void experiment(void *) {
    counters_init();
    printf("\nMETA,exp,cache_counters\n");
    printf("META,idf,%s\n", esp_get_idf_version());
    printf("META,elf_sha,%s\n", esp_app_get_elf_sha256_str());
    printf("META,cpu_mhz,%d\n", CPU_MHZ);
    printf("META,dcache_kb,%d\n", CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024);
    printf("META,dcache_line_b,%d\n", CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE);
    printf("META,icache_kb,%d\n", CONFIG_ESP32S3_INSTRUCTION_CACHE_SIZE / 1024);
    printf("META,psram_mhz,%d\n", CONFIG_SPIRAM_SPEED);
    printf("META,rounds,%d\n", ROUNDS);
    printf("META,conditions,%d\n", N_CFGS * N_LOAD);
    printf("HEAD,round,model,arena,weights,core0,maxdiff,cycles:psram_miss:flash_miss:instr_miss:core0_blocks...\n");
    calibrate(MODELS[1].tflite);
    int order[N_CFGS];
    for (int i = 0; i < N_CFGS; ++i) order[i] = i;
    for (int r = 0; r < ROUNDS; ++r) {
        shuffle(order, N_CFGS);
        for (int i : order) run_config(r, CFGS[i]);
    }
    printf("DONE\n");
    vTaskDelete(nullptr);
}

extern "C" void app_main() {
    vTaskDelay(pdMS_TO_TICKS(1500));                    // let the PC start listening
    s_load_buf = (uint8_t *)place(LOAD_BYTES, PSRAM);
    if (!s_load_buf) { printf("ERROR,buffer allocation\n"); return; }
    memset(s_load_buf, 1, LOAD_BYTES);
    bootloader_random_enable();                         // true random numbers without Wi-Fi
    xTaskCreatePinnedToCore(load_task, "core0_load", 4096, nullptr, 5, &s_load_task, 0);
    xTaskCreatePinnedToCore(experiment, "inference", 12288, nullptr, 5, nullptr, 1);
}
