if(NOT TARGET MetalRuntime::C)
  add_library(MetalRuntime::C SHARED IMPORTED)
  set_target_properties(MetalRuntime::C PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/../libmetal_runtime.dylib"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../include")
endif()
