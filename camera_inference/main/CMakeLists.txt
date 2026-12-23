idf_component_register(SRCS "main.cc" "../../tflite_placement/main/models.cc"
                       INCLUDE_DIRS "../../tflite_placement/main")
if(DEFINED EXP_ROUNDS)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ROUNDS=${EXP_ROUNDS})
endif()
if(FAKE_CAMERA)     # emulator test only: no sensor there
    target_compile_definitions(${COMPONENT_LIB} PRIVATE FAKE_CAMERA=1)
endif()
