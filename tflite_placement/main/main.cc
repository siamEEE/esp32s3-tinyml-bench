// INT8 CNN inference time with TensorFlow Lite Micro on core 1, for three model sizes,
// arena and weights in different memories, and different work on core 0.
// Input is fixed and every output is compared with desktop TFLite, so a fast wrong answer
// cannot pass unnoticed.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_app_desc.h"
#include "esp_attr.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "models.h"

// ---- Parameters ----
#ifndef ROUNDS
#define ROUNDS 3                                        // set with run.ps1 -Rounds N
#endif
static const int RUNS[N_MODELS] = {30, 10, 3};          // timed inferences per condition and round
static const size_t ARENA[N_MODELS] = {64 * 1024, 160 * 1024, 600 * 1024};
#define LOAD_SRAM_BYTES  (16 * 1024)
#define LOAD_PSRAM_BYTES (1024 * 1024)
// --------------------

enum mem_t { FLASH, SRAM, PSRAM };
enum load_t { A_IDLE, A_COMPUTE, A_SRAM_RD, A_PSRAM_RD, A_PSRAM_WR, N_LOAD };
static const char *MEM[] = {"flash", "sram", "psram"};
static const char *LOAD[] = {"idle", "compute", "sram_read", "psram_read", "psram_write"};

struct cfg_t { int model; mem_t arena, weights; };
static const cfg_t CFGS[] = {
    {0, SRAM, SRAM},  {0, SRAM, FLASH},  {0, SRAM, PSRAM}, {0, PSRAM, FLASH}, {0, PSRAM, PSRAM},
    {1, SRAM, FLASH}, {1, SRAM, PSRAM},  {1, PSRAM, FLASH}, {1, PSRAM, PSRAM},
    {2, PSRAM, FLASH}, {2, PSRAM, PSRAM},
};
#define N_CFGS ((int)(sizeof(CFGS) / sizeof(CFGS[0])))

// ---------------------------------------------------------------- core 0: the other workload
static uint8_t *s_load_sram, *s_load_psram;
static volatile load_t s_load = A_IDLE;
static volatile bool s_load_run = false, s_load_busy = false;
static volatile uint32_t s_load_blocks;                  // 4 KB blocks done, to prove it kept running
static TaskHandle_t s_load_task;

static IRAM_ATTR void load_block(load_t a, uint8_t *p) {  // 4 KB of work, same loop shape each time
    uint32_t t = 0;
    for (uint8_t *end = p + 4096; p < end; p += 32) {
        if (a == A_PSRAM_WR)
            __asm__ volatile("s32i %0,%1,0\n  s32i %0,%1,4\n  s32i %0,%1,8\n  s32i %0,%1,12\n"
                             "s32i %0,%1,16\n s32i %0,%1,20\n s32i %0,%1,24\n s32i %0,%1,28\n"
                             : : "r"(t), "r"(p) : "memory");
        else if (a == A_COMPUTE)
            __asm__ volatile("addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n"
                             "addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n addi %0,%0,1\n" : "+r"(t));
        else
            __asm__ volatile("l32i %0,%1,0\n  l32i %0,%1,4\n  l32i %0,%1,8\n  l32i %0,%1,12\n"
                             "l32i %0,%1,16\n l32i %0,%1,20\n l32i %0,%1,24\n l32i %0,%1,28\n"
                             : "=&r"(t) : "r"(p) : "memory");
    }
}

static IRAM_ATTR void load_task(void *) {
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const load_t a = s_load;
        uint8_t *b = a == A_SRAM_RD || a == A_COMPUTE ? s_load_sram : s_load_psram;
        const size_t size = a == A_SRAM_RD || a == A_COMPUTE ? LOAD_SRAM_BYTES : LOAD_PSRAM_BYTES;
        s_load_busy = true;
        for (size_t o = 0; s_load_run; o = o + 4096 >= size ? 0 : o + 4096) {
            load_block(a, b + o);
            s_load_blocks = s_load_blocks + 1;
        }
        s_load_busy = false;
    }
}

static void load_start(load_t a) {
    s_load = a;
    s_load_blocks = 0;
    if (a == A_IDLE) return;                            // core 0 sleeps in its idle task
    s_load_run = true;
    xTaskNotifyGive(s_load_task);
    while (!s_load_busy) { }
}

static void load_stop() {
    s_load_run = false;
    while (s_load_busy) vTaskDelay(1);
}

// ---------------------------------------------------------------- core 1: inference
static void *place(size_t n, mem_t m) {
    void *p = heap_caps_aligned_alloc(16, n, (m == PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT);
    if (p && (m == PSRAM ? !esp_ptr_external_ram(p) : !esp_ptr_internal(p))) { free(p); p = nullptr; }
    return p;
}

static void run_config(int round, const cfg_t &c) {
    static uint32_t cyc[64];
    const model_t &m = MODELS[c.model];
    const uint8_t *w = m.tflite;                        // in flash unless copied
    uint8_t *copy = nullptr;
    if (c.weights != FLASH) {
        copy = (uint8_t *)place(m.tflite_len, c.weights);
        if (copy) memcpy(copy, m.tflite, m.tflite_len);
        w = copy;
    }
    uint8_t *arena = (uint8_t *)place(ARENA[c.model], c.arena);
    if (!w || !arena) {
        if (round == 0) printf("NOFIT,%s,%s,%s,largest_internal=%u\n", m.name, MEM[c.arena], MEM[c.weights],
                               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        for (int a = 0; a < N_LOAD; ++a) printf("SKIP,%d,%s\n", round, m.name);
        heap_caps_free(copy); heap_caps_free(arena);
        return;
    }
    static tflite::MicroMutableOpResolver<5> *res = nullptr;
    if (!res) {
        res = new tflite::MicroMutableOpResolver<5>();
        res->AddConv2D(); res->AddAveragePool2D(); res->AddReshape(); res->AddFullyConnected(); res->AddSoftmax();
    }
    {
        tflite::MicroInterpreter in(tflite::GetModel(w), *res, arena, ARENA[c.model]);
        if (in.AllocateTensors() != kTfLiteOk || in.input(0)->bytes != m.in_len || in.output(0)->bytes != N_OUT) {
            printf("ERROR,setup failed for %s\n", m.name);
        } else {
            if (round == 0) printf("ARENA,%s,%s,%s,%u\n", m.name, MEM[c.arena], MEM[c.weights], (unsigned)in.arena_used_bytes());
            for (int a = 0; a < N_LOAD; ++a) {
                int maxdiff = 0;
                load_start((load_t)a);
                const int64_t t_us = esp_timer_get_time();
                for (int i = -1; i < RUNS[c.model]; ++i) {          // i = -1 is an untimed warm-up
                    memcpy(in.input(0)->data.int8, m.in, m.in_len); // the input is part of the arena
                    const uint32_t t0 = esp_cpu_get_cycle_count();
                    const TfLiteStatus ok = in.Invoke();
                    const uint32_t dt = esp_cpu_get_cycle_count() - t0;
                    if (ok != kTfLiteOk) maxdiff = 999;
                    if (i >= 0) cyc[i] = dt;
                    for (int k = 0; k < N_OUT; ++k) {
                        const int d = abs(in.output(0)->data.int8[k] - m.golden[k]);
                        if (d > maxdiff) maxdiff = d;
                    }
                }
                const uint32_t blocks = s_load_blocks;
                const float load_mbps = blocks * 4096.0f / (float)(esp_timer_get_time() - t_us);
                load_stop();
                printf("DATA,%d,%s,%s,%s,%s,%d,%.1f", round, m.name, MEM[c.arena], MEM[c.weights], LOAD[a], maxdiff, load_mbps);
                for (int i = 0; i < RUNS[c.model]; ++i) printf(",%u", (unsigned)cyc[i]);
                printf("\n");
                vTaskDelay(2);
            }
        }
    }
    heap_caps_free(arena);
    heap_caps_free(copy);
}

static void experiment(void *) {
    printf("\nMETA,exp,tflite_placement\n");
    printf("META,idf,%s\n", esp_get_idf_version());
    printf("META,elf_sha,%s\n", esp_app_get_elf_sha256_str());
    printf("META,cpu_mhz,%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("META,dcache_kb,%d\n", CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024);
    printf("META,icache_kb,%d\n", CONFIG_ESP32S3_INSTRUCTION_CACHE_SIZE / 1024);
    printf("META,psram_mhz,%d\n", CONFIG_SPIRAM_SPEED);
    printf("META,flash_mode,%s\n", CONFIG_ESPTOOLPY_FLASHMODE);
    printf("META,flash_freq,%s\n", CONFIG_ESPTOOLPY_FLASHFREQ);
    printf("META,free_internal_b,%u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    printf("META,rounds,%d\n", ROUNDS);
    printf("META,conditions,%d\n", N_CFGS * N_LOAD);
    printf("HEAD,round,model,arena,weights,core0,maxdiff,core0_mbps,cycles...\n");
    for (int r = 0; r < ROUNDS; ++r) {
        for (int i = 0; i < N_CFGS; ++i) run_config(r, CFGS[i]);
        printf("ROUND,%d\n", r);
    }
    printf("DONE\n");
    vTaskDelete(nullptr);
}

extern "C" void app_main() {
    vTaskDelay(pdMS_TO_TICKS(1500));                    // let the PC start listening
    s_load_sram = (uint8_t *)place(LOAD_SRAM_BYTES, SRAM);
    s_load_psram = (uint8_t *)place(LOAD_PSRAM_BYTES, PSRAM);
    if (!s_load_sram || !s_load_psram) { printf("ERROR,buffer allocation\n"); return; }
    memset(s_load_sram, 1, LOAD_SRAM_BYTES);
    memset(s_load_psram, 1, LOAD_PSRAM_BYTES);
    xTaskCreatePinnedToCore(load_task, "core0_load", 4096, nullptr, 5, &s_load_task, 0);
    xTaskCreatePinnedToCore(experiment, "inference", 12288, nullptr, 5, nullptr, 1);
}
