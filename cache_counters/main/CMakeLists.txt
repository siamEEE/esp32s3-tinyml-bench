# Same models as tflite_placement, compiled from the same file.
idf_component_register(SRCS "main.cc" "../../tflite_placement/main/models.cc"
                       INCLUDE_DIRS "../../tflite_placement/main")
if(DEFINED EXP_ROUNDS)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ROUNDS=${EXP_ROUNDS})
endif()
