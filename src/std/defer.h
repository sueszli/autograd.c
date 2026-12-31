// clang-format Language: Cpp
#pragma once

#include "types.h"
#include <assert.h>

//
// go-style scope exit in a single header, ported from sueszli/defer.c.
// runs synchronously on enclosing block exit; callback never escapes the frame.
// https://thephd.dev/c2y-the-defer-technical-specification-its-time-go-go-go
//
//     i32 fd = open(path, O_RDONLY);
//     defer({ close(fd); });
//
// tradeoffs:
// - gcc: gnu nested function + cleanup attribute (stays local, no trampoline)
// - clang: requires -fblocks (and -lBlocksRuntime on linux)
// - other compilers: unsupported (triggers runtime assert)
// - at most one defer(...) per source line
//

#define DEFER_CONCAT_(a, b) a##b
#define DEFER_EXPAND_(a, b) DEFER_CONCAT_(a, b)
#define DEFER_UNIQUE_(base) DEFER_EXPAND_(base, __LINE__)

// clang-format off
#if defined(__clang__)

static inline void defer_run_(void (^*b)(void)) { (*b)(); }

#define defer(block) \
    void (^DEFER_UNIQUE_(defer_var_))(void) __attribute__((cleanup(defer_run_))) = ^block

#elif defined(__GNUC__)

#define defer(block) \
    void DEFER_UNIQUE_(defer_fn_)(i32 *DEFER_UNIQUE_(defer_unused_) __attribute__((unused))) { block } \
    i32 DEFER_UNIQUE_(defer_var_) __attribute__((cleanup(DEFER_UNIQUE_(defer_fn_)))) = 0

#else

#define defer(block) \
    do { assert(false && "defer.h requires gcc or clang"); } while (0)

#endif
// clang-format on
