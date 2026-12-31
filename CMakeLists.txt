cmake_minimum_required(VERSION 3.25 FATAL_ERROR)
project(autograd LANGUAGES C)

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)

# no fma: identical results across compilers
add_compile_options(-Wall -Wextra -Wconversion -Wsign-conversion -Werror -ffp-contract=off)

# keep asserts in release
add_compile_options(-UNDEBUG)

if(NOT DISABLE_SANITIZERS)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=address,undefined)
endif()

#
# dependencies
#

include(FetchContent)

FetchContent_Declare(unity GIT_REPOSITORY https://github.com/ThrowTheSwitch/Unity.git GIT_TAG v2.6.1 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(unity)
target_compile_definitions(unity PUBLIC UNITY_INCLUDE_DOUBLE)

# download only, skips its CMakeLists.txt
FetchContent_Declare(cjson GIT_REPOSITORY https://github.com/DaveGamble/cJSON.git GIT_TAG v1.7.18 GIT_SHALLOW TRUE SOURCE_SUBDIR none)
FetchContent_MakeAvailable(cjson)

#
# library
#

file(GLOB_RECURSE SRCS src/*.c)
list(FILTER SRCS EXCLUDE REGEX "src/parity\\.c$")

# third-party, no warnings
set_source_files_properties(${cjson_SOURCE_DIR}/cJSON.c PROPERTIES COMPILE_OPTIONS "-w")

add_library(lib ${SRCS} ${cjson_SOURCE_DIR}/cJSON.c)
target_include_directories(lib PUBLIC src ${cjson_SOURCE_DIR})
target_link_libraries(lib PUBLIC m)

#
# parity
#

add_executable(parity src/parity.c)
target_link_libraries(parity PRIVATE lib)

#
# tests
#

enable_testing()

include(CheckCCompilerFlag)
set(ENABLE_TEST_LAMBDA OFF)
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  check_c_compiler_flag(-ftrampoline-impl=heap HAS_TRAMPOLINE_IMPL_HEAP)
  if(HAS_TRAMPOLINE_IMPL_HEAP)
    set(ENABLE_TEST_LAMBDA ON)
  else()
    message(STATUS "Skipping test_lambda: -ftrampoline-impl=heap not supported")
  endif()
endif()

file(GLOB TEST_FILES test/*.c)
if(NOT ENABLE_TEST_LAMBDA)
  list(FILTER TEST_FILES EXCLUDE REGEX "test/test_lambda\\.c$")
endif()
foreach(TEST_FILE ${TEST_FILES})
  get_filename_component(TEST_NAME ${TEST_FILE} NAME_WE)
  add_executable(${TEST_NAME} ${TEST_FILE})
  target_link_libraries(${TEST_NAME} PRIVATE unity lib)
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

add_test(NAME parity COMMAND parity WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

if(TARGET test_defer AND CMAKE_C_COMPILER_ID MATCHES "Clang")
  target_compile_options(test_defer PRIVATE -fblocks)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(test_defer PRIVATE BlocksRuntime)
  endif()
endif()

if(TARGET test_lambda)
  target_compile_options(test_lambda PRIVATE -ftrampoline-impl=heap)
endif()

if(TARGET test_thread)
  find_package(Threads REQUIRED)
  target_link_libraries(test_thread PRIVATE Threads::Threads)
endif()
