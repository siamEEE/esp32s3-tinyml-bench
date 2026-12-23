Espressif libraries (Apache 2.0, see each LICENSE), bundled so every build uses the same kernels:
- esp-tflite-micro v1.4.4
- esp-nn v1.6.0
Source code is unmodified. Examples, tests, docs and idf_component.yml were removed, and one word was
added to esp-tflite-micro/CMakeLists.txt (`REQUIRES ... esp-nn`), which the removed manifest used to supply.
