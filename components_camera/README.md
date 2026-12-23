used only by camera_inference, so the other benchmarks keep building exactly as before.
- esp32-camera v2.0.16 (Apache 2.0)
- esp_jpeg v1.3.2 (Apache 2.0; includes TJpgDec, see its licence)
Source code is unmodified. Examples, tests, docs and idf_component.yml were removed, and `esp_jpeg` was
added to the REQUIRES line of esp32-camera/CMakeLists.txt, which the removed manifest used to supply.
