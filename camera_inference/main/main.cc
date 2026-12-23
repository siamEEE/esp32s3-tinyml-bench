// INT8 CNN inference on core 1 while a camera runs on core 0. Core 0 does one of:
//   off          camera driver stopped
//   jpeg         VGA JPEG stream, frames fetched and returned
//   jpeg_decode  the same, and every frame decoded to RGB888 in PSRAM
//   raw_qvga     QVGA RGB565 stream, uncompressed
// The CNN input is fixed, so its output can be checked. Pins match a common ESP32-S3-CAM layout.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "bootloader_random.h"
#include "esp_app_desc.h"
#include "esp_camera.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_log.h"
#include "esp_memory_utils.h"
#include "esp_random.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"
#include "img_converters.h"
#include "soc/extmem_reg.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "models.h"

// ---- Parameters ----
#ifndef ROUNDS
#define ROUNDS 10                                       // set with run.ps1 -Rounds N
#endif
static const int RUNS[N_MODELS] = {10, 5, 3};           // timed inferences per condition and round
static const size_t ARENA[N_MODELS] = {64 * 1024, 160 * 1024, 600 * 1024};
#define XCLK_HZ 15000000                              
// --------------------

enum mem_t { FLASH, SRAM, PSRAM };
enum mode_t_ { M_OFF, M_JPEG, M_DECODE, M_RAW, N_MODES };
static const char *MEM[] = {"flash", "sram", "psram"};
static const char *MODE[] = {"off", "jpeg", "jpeg_decode", "raw_qvga"};
struct cfg_t { int model; mem_t arena, weights; };
static const cfg_t CFGS[] = {
    {0, SRAM, FLASH}, {1, SRAM, PSRAM}, {1, SRAM, FLASH}, {1, PSRAM, PSRAM}, {1, PSRAM, FLASH}, {2, PSRAM, PSRAM},
};
#define N_CFGS ((int)(sizeof(CFGS) / sizeof(CFGS[0])))

static uint32_t s_rng;
static uint32_t rnd() { s_rng ^= s_rng << 13; s_rng ^= s_rng >> 17; s_rng ^= s_rng << 5; return s_rng; }
static void shuffle(int *v, int n) {
    for (int i = n - 1; i > 0; --i) { const int j = rnd() % (i + 1), t = v[i]; v[i] = v[j]; v[j] = t; }
}
static uint32_t data_misses() {                         // both cores, PSRAM and flash
    return REG_READ(EXTMEM_DBUS_ACS_SPIRAM_MISS_CNT_REG) + REG_READ(EXTMEM_DBUS_ACS_FLASH_MISS_CNT_REG);
}
static void *place(size_t n, mem_t m) {
    void *p = heap_caps_aligned_alloc(32, n, (m == PSRAM ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT);
    if (p && (m == PSRAM ? !esp_ptr_external_ram(p) : !esp_ptr_internal(p))) { free(p); p = nullptr; }
    return p;
}

// ---------------------------------------------------------------- core 0: camera
static TaskHandle_t s_cam_task;
static SemaphoreHandle_t s_ready;
static volatile int s_mode = M_OFF;
static volatile bool s_stream = false;
static volatile esp_err_t s_err;
static volatile uint32_t s_frames, s_bytes, s_bad;
static uint8_t *s_rgb;                                  // 640 x 480 x 3 in PSRAM
static uint8_t *s_sram;                                 // SRAM arena, reserved before the camera takes its share
static char s_line[N_CFGS][512];                        // results, printed while the camera is stopped

#ifdef FAKE_CAMERA                                      // emulator: copies a buffer at about 15 frames/s
static uint8_t *s_fake; static camera_fb_t s_fb;
static esp_err_t cam_start(int m) { s_fb.buf = s_fake; s_fb.len = m == M_RAW ? 153600 : 30000; return ESP_OK; }
static void cam_stop() {}
static camera_fb_t *cam_get() { vTaskDelay(pdMS_TO_TICKS(60)); memset(s_fake, 7, s_fb.len); return &s_fb; }
static void cam_return(camera_fb_t *) {}
static bool decode(camera_fb_t *) { memset(s_rgb, 7, 640 * 480 * 3); return true; }
#else
static esp_err_t cam_start(int m) {
    camera_config_t c = {};
    c.pin_pwdn = -1; c.pin_reset = -1; c.pin_xclk = 15; c.pin_sccb_sda = 4; c.pin_sccb_scl = 5;
    c.pin_d0 = 11; c.pin_d1 = 9; c.pin_d2 = 8; c.pin_d3 = 10; c.pin_d4 = 12; c.pin_d5 = 18; c.pin_d6 = 17; c.pin_d7 = 16;
    c.pin_vsync = 6; c.pin_href = 7; c.pin_pclk = 13;
    c.xclk_freq_hz = XCLK_HZ;
    c.ledc_timer = LEDC_TIMER_0; c.ledc_channel = LEDC_CHANNEL_0;
    c.pixel_format = m == M_RAW ? PIXFORMAT_RGB565 : PIXFORMAT_JPEG;
    c.frame_size = m == M_RAW ? FRAMESIZE_QVGA : FRAMESIZE_VGA;
    c.jpeg_quality = 12;
    c.fb_count = 2;                                     // continuous capture
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.grab_mode = CAMERA_GRAB_LATEST;
    return esp_camera_init(&c);
}
static void cam_stop() { esp_camera_deinit(); }
static camera_fb_t *cam_get() { return esp_camera_fb_get(); }
static void cam_return(camera_fb_t *fb) { esp_camera_fb_return(fb); }
static bool decode(camera_fb_t *fb) { return fmt2rgb888(fb->buf, fb->len, PIXFORMAT_JPEG, s_rgb); }
#endif

static void camera_task(void *) {                       // everything about the camera runs on core 0
    bool on = false;
    while (true) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        const int m = s_mode;
        if (on) { cam_stop(); on = false; }
        s_err = ESP_OK;
        if (m != M_OFF) {
            for (int t = 0; t < 3 && !on; ++t) {
                s_err = cam_start(m);
                on = s_err == ESP_OK;
                if (!on) vTaskDelay(pdMS_TO_TICKS(300));
            }
            for (int i = 0; on && i < 8; ++i) { camera_fb_t *f = cam_get(); if (f) cam_return(f); }  // exposure settles
        }
        s_stream = on;
        xSemaphoreGive(s_ready);
        while (s_stream) {
            camera_fb_t *f = cam_get();
            if (!f) { s_bad = s_bad + 1; vTaskDelay(1); continue; }
            const uint32_t len = f->len;
            const bool ok = m != M_DECODE || decode(f);
            cam_return(f);
            if (ok) { s_frames = s_frames + 1; s_bytes = s_bytes + len; } else s_bad = s_bad + 1;
        }
        xSemaphoreGive(s_ready);                        // stream loop has ended
    }
}
static void set_mode(int m) {
    static bool started = false;
    if (started) { s_stream = false; xSemaphoreTake(s_ready, portMAX_DELAY); }
    s_mode = m;
    xTaskNotifyGive(s_cam_task);
    xSemaphoreTake(s_ready, portMAX_DELAY);
    started = true;
}

// ---------------------------------------------------------------- core 1
static void run_config(int round, const cfg_t &c, char *line) {
    const model_t &m = MODELS[c.model];
    const uint8_t *w = m.tflite;
    uint8_t *copy = nullptr;
    if (c.weights != FLASH) {
        copy = (uint8_t *)place(m.tflite_len, c.weights);
        if (copy) memcpy(copy, m.tflite, m.tflite_len);
        w = copy;
    }
    uint8_t *arena = c.arena == SRAM ? s_sram : (uint8_t *)place(ARENA[c.model], c.arena);
    static tflite::MicroMutableOpResolver<5> *res = nullptr;
    if (!res) {
        res = new tflite::MicroMutableOpResolver<5>();
        res->AddConv2D(); res->AddAveragePool2D(); res->AddReshape(); res->AddFullyConnected(); res->AddSoftmax();
    }
    size_t n = 0;
    const size_t cap = sizeof(s_line[0]);
    if (!w || !arena) {
        snprintf(line, cap, "ERROR,no room for %s %s %s with camera %s", m.name, MEM[c.arena], MEM[c.weights], MODE[s_mode]);
    } else {
        tflite::MicroInterpreter in(tflite::GetModel(w), *res, arena, ARENA[c.model]);
        if (in.AllocateTensors() != kTfLiteOk || in.input(0)->bytes != m.in_len || in.output(0)->bytes != N_OUT) {
            snprintf(line, cap, "ERROR,setup failed for %s", m.name);
        } else {
            uint32_t cyc[16], mis[16], ins[16];
            int maxdiff = 0;
            const uint32_t f0 = s_frames, b0 = s_bytes, x0 = s_bad;
            const int64_t t = esp_timer_get_time();
            for (int i = -1; i < RUNS[c.model]; ++i) {              // i = -1 is an untimed warm-up
                memcpy(in.input(0)->data.int8, m.in, m.in_len);
                esp_rom_delay_us(rnd() % 20000);                    // any moment within a camera frame
                const uint32_t i0 = REG_READ(EXTMEM_IBUS_ACS_MISS_CNT_REG), n0 = data_misses(), t0 = esp_cpu_get_cycle_count();
                const TfLiteStatus ok = in.Invoke();
                const uint32_t t1 = esp_cpu_get_cycle_count(), n1 = data_misses(), i1 = REG_READ(EXTMEM_IBUS_ACS_MISS_CNT_REG);
                if (ok != kTfLiteOk) maxdiff = 999;
                if (i >= 0) { cyc[i] = t1 - t0; mis[i] = n1 - n0; ins[i] = i1 - i0; }
                for (int k = 0; k < N_OUT; ++k) {
                    const int d = abs(in.output(0)->data.int8[k] - m.golden[k]);
                    if (d > maxdiff) maxdiff = d;
                }
            }
            const unsigned us = (unsigned)(esp_timer_get_time() - t);
            n = snprintf(line, cap, "DATA,%d,%s,%s,%s,%s,%d,%u,%u,%u,%u", round, m.name, MEM[c.arena], MEM[c.weights], MODE[s_mode], maxdiff,
                   us, (unsigned)(s_frames - f0), (unsigned)(s_bytes - b0), (unsigned)(s_bad - x0));
            for (int i = 0; i < RUNS[c.model]; ++i) n += snprintf(line + n, cap - n, ",%u:%u:%u", (unsigned)cyc[i], (unsigned)mis[i], (unsigned)ins[i]);
        }
    }
    if (c.arena != SRAM) heap_caps_free(arena);
    heap_caps_free(copy);
}

static void experiment(void *) {
    REG_WRITE(EXTMEM_CACHE_ACS_CNT_CLR_REG, EXTMEM_ICACHE_ACS_CNT_CLR | EXTMEM_DCACHE_ACS_CNT_CLR);
    printf("\nMETA,exp,camera_inference\n");
    printf("META,idf,%s\n", esp_get_idf_version());
    printf("META,elf_sha,%s\n", esp_app_get_elf_sha256_str());
    printf("META,cpu_mhz,%d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("META,dcache_kb,%d\n", CONFIG_ESP32S3_DATA_CACHE_SIZE / 1024);
    printf("META,psram_mhz,%d\n", CONFIG_SPIRAM_SPEED);
    printf("META,xclk_hz,%d\n", XCLK_HZ);
    printf("META,seed,%u\n", (unsigned)s_rng);
    set_mode(M_JPEG);                                   // fail early if no camera answers
    if (s_err != ESP_OK) {
        printf("ERROR,camera did not start: %s. Check the ribbon cable and power, then run again.\n", esp_err_to_name(s_err));
        printf("META,rounds,0\nMETA,conditions,0\nDONE\n");
        vTaskDelete(nullptr);
    }
#ifdef FAKE_CAMERA
    printf("META,sensor,fake\n");
#else
    sensor_t *s = esp_camera_sensor_get();
    printf("META,sensor,0x%04x\n", s ? s->id.PID : 0);
#endif
    printf("META,free_internal_kb,%u\n", (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    printf("META,rounds,%d\nMETA,conditions,%d\n", ROUNDS, N_MODES * N_CFGS);
    printf("HEAD,round,model,arena,weights,core0,maxdiff,window_us,frames,frame_bytes,bad_frames,cycles:data_misses:instruction_misses (both cores)...\n");
    int modes[N_MODES], order[N_CFGS];
    for (int i = 0; i < N_MODES; ++i) modes[i] = i;
    for (int i = 0; i < N_CFGS; ++i) order[i] = i;
    for (int r = 0; r < ROUNDS; ++r) {
        shuffle(modes, N_MODES);
        for (int m : modes) {
            set_mode(m);
            if (s_err != ESP_OK) printf("ERROR,camera mode %s failed: %s\n", MODE[m], esp_err_to_name(s_err));
            shuffle(order, N_CFGS);
            for (int i : order) run_config(r, CFGS[i], s_line[i]);
            set_mode(M_OFF);
            for (int i : order) printf("%s\n", s_line[i]);
        }
    }
    set_mode(M_OFF);
    printf("DONE\n");
    vTaskDelete(nullptr);
}

extern "C" void app_main() {
    vTaskDelay(pdMS_TO_TICKS(1500));
    esp_log_level_set("*", ESP_LOG_ERROR);              // driver messages would mix with the data lines
    bootloader_random_enable();
    s_rng = esp_random() | 1;
    bootloader_random_disable();                        // must be off before the camera uses the peripherals
    s_rgb = (uint8_t *)place(640 * 480 * 3, PSRAM);
#ifdef FAKE_CAMERA
    s_fake = (uint8_t *)place(153600, PSRAM);
    void *dma = heap_caps_malloc(32768, MALLOC_CAP_DMA | MALLOC_CAP_INTERNAL);   // the driver's largest DMA buffer
    printf("DMA buffer beside the arena: %s\n", dma ? "fits" : "NO ROOM");
#endif
    s_ready = xSemaphoreCreateCounting(2, 0);          // two signals can arrive back to back
    s_sram = (uint8_t *)place(ARENA[1], SRAM);
    if (!s_rgb || !s_ready || !s_sram) { printf("ERROR,buffer allocation\n"); return; }
    xTaskCreatePinnedToCore(camera_task, "camera", 8192, nullptr, 5, &s_cam_task, 0);
    xTaskCreatePinnedToCore(experiment, "inference", 12288, nullptr, 5, nullptr, 1);
}
