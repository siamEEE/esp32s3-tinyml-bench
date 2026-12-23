#pragma once
#include <stddef.h>
#include <stdint.h>
#define N_MODELS 3
#define N_OUT 10
typedef struct {
    const char *name;
    const uint8_t *tflite; size_t tflite_len;
    const int8_t *in;      size_t in_len;       // fixed input
    const int8_t *golden;                       // output of desktop TFLite reference kernels
} model_t;
extern const model_t MODELS[N_MODELS];
