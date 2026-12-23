idf_component_register(SRCS "main.cc" "models.cc" INCLUDE_DIRS ".")
# run.ps1 -Rounds N sets this; more rounds = more timing samples
if(DEFINED EXP_ROUNDS)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE ROUNDS=${EXP_ROUNDS})
endif()
