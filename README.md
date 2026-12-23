# ESP32-S3 TinyML benchmarks

Small ESP-IDF benchmarks for memory speed and TensorFlow Lite Micro inference on the ESP32-S3.

| Folder | What it measures |
|---|---|
| `memory_bandwidth` | SRAM and PSRAM read/write speed, one core or both |
| `memory_vs_compute` | The same loops next to a compute-only loop |
| `tflite_placement` | INT8 CNN inference time with arena and weights in SRAM, PSRAM or flash |
| `cache_counters` | Inference time together with the chip's cache-miss counters |
| `camera_inference` | Inference on one core with a camera running on the other |

## Hardware and tools

- ESP32-S3 N16R8 (16 MB flash, 8 MB octal PSRAM) at 240 MHz
- ESP-IDF 5.5.6
- `camera_inference` also needs a camera module supported by esp32-camera. Set your pins in `camera_inference/main/main.cc`.

`camera_inference` compiles but has not been tested on a board yet.

## Run

In the ESP-IDF PowerShell:

    .\run.ps1 -Bench memory_bandwidth
    .\run.ps1 -Bench tflite_placement -Cache 64 -Rounds 10

`-Cache` sets the data cache to 32 KB (the ESP-IDF default) or 64 KB, and `-Port` the serial port (default COM3).
Each run saves a CSV file and a Markdown table in the benchmark's `results/` folder.

## Models

Three sizes of one small grayscale CNN, made by `tflite_placement/make_models.py`. The weights are random because
only timing is measured, so the models do not classify anything. Every output is compared with TensorFlow Lite on a PC.

## Third-party code

`components/` and `components_camera/` contain Espressif libraries under their own licences, listed in the README of each folder.
