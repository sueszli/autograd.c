#pragma once

#include "types.h"

//
// inline anonymous functions in a single header, ported from sueszli/sheaf.c (src/lambda.h).
// uses gnu nested functions and statement expressions for synchronous local callbacks.
//
//     i32 (*add)(i32, i32) = lambda(i32, (i32 a, i32 b) { return a + b; });
//     i32 sum = add(2, 3);
//
// tradeoffs:
// - gcc only: fails on clang and other compilers
// - synchronous callbacks only: returned pointer must not outlive the enclosing stack frame
// - capturing local variables emits a trampoline; compile with -ftrampoline-impl=heap (gcc 14+) to keep a non-executable stack and full sanitizer support
//

// clang-format off
#if defined(__GNUC__) && !defined(__clang__)
#define lambda(return_type, function_body) ({ return_type lambda_fn_ function_body lambda_fn_; })
#else
#error "lambda.h requires gcc (gnu nested functions and statement expressions)"
#endif
// clang-format on
