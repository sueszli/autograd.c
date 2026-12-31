#pragma once

#ifdef COROUTINE_IMPLEMENTATION
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif

#include "types.h"

//
// single-threaded cooperative coroutines on a round-robin ucontext loop, ported from sueszli/sheaf.c (src/async.{h,c}).
// uses named callbacks + caller context instead of capturing nested functions.
//
//     #define COROUTINE_IMPLEMENTATION // in exactly one .c file
//     #include "std/coroutine.h"
//
//     static void ping(void *ctx) {
//         for (i64 i = 0; i < *(i64 *)ctx; i++) { coroutine.yield(); }
//     }
//
//     i64 n = 2;
//     coroutine.spawn(ping, &n);
//     coroutine.run();
//
// tradeoffs:
// - requires _GNU_SOURCE and <ucontext.h> (linux/posix; deprecated on macos)
// - fixed 256 kb non-executable mmap stack per coroutine
// - no non-blocking i/o polling: any blocking syscall stalls every coroutine
// - global single-threaded scheduler (up to 256 tasks); resets cleanly after coroutine.run()
// - coroutine.clear() discards queued tasks while idle and reclaims their stacks (asserts if called during run)
// - ctx must outlive coroutine.run()
//

typedef void (*CoroutineFn)(void *ctx);

typedef struct {
    void (*spawn)(CoroutineFn fn, void *ctx); // queues fn(ctx) with its own non-executable stack
    void (*yield)(void);                      // suspends current coroutine back to the scheduler
    void (*run)(void);                        // runs all queued coroutines round-robin, then cleans up and resets
    void (*clear)(void);                      // discards all queued coroutines while idle and reclaims stacks
} CoroutineNamespace;

extern const CoroutineNamespace coroutine;

#ifdef COROUTINE_IMPLEMENTATION

#include <assert.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#define CORO_ASAN_ 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/asan_interface.h>
#define CORO_ASAN_ 1
#endif
#endif

static constexpr usize CORO_MAX = 256;
static constexpr usize CORO_STACK_SIZE = 256 * 1024;

typedef enum {
    CORO_READY,
    CORO_RUNNING,
    CORO_YIELDED,
    CORO_FINISHED,
} CoroState;

typedef struct {
    ucontext_t ctx;
    u8 *stack;
    CoroutineFn fn;
    void *arg;
    CoroState state;
    void *fake_stack;
} CoroSlot;

static CoroSlot coro_slots[CORO_MAX];
static usize coro_count = 0;
static usize coro_current = 0;
static bool coro_running = false;
static bool coro_in_run = false;
static ucontext_t coro_main_ctx;

#ifdef CORO_ASAN_
static void *coro_main_fake_stack = NULL;
static const void *coro_main_stack_bottom = NULL;
static usize coro_main_stack_size = 0;
#endif

static void coro_entry(void) {
    CoroSlot *c = &coro_slots[coro_current];
#ifdef CORO_ASAN_
    __sanitizer_finish_switch_fiber(NULL, &coro_main_stack_bottom, &coro_main_stack_size);
#endif
    assert(c->fn != NULL && "coroutine: null callback");
    c->fn(c->arg);
    c->state = CORO_FINISHED;
#ifdef CORO_ASAN_
    __sanitizer_start_switch_fiber(NULL, coro_main_stack_bottom, coro_main_stack_size);
#endif
    i32 rc = swapcontext(&c->ctx, &coro_main_ctx);
    assert(rc == 0 && "coroutine: exit swapcontext failed");
    (void)rc;
}

static void coro_spawn(CoroutineFn fn, void *ctx) {
    assert(fn != NULL && "coroutine.spawn: null callback");
    assert(coro_count < CORO_MAX && "coroutine.spawn: max coroutines exceeded");

    void *stack = mmap(NULL, CORO_STACK_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(stack != MAP_FAILED && "coroutine.spawn: mmap failed");

    CoroSlot *c = &coro_slots[coro_count++];
    memset(c, 0, sizeof(*c));
    c->stack = stack;
    c->fn = fn;
    c->arg = ctx;
    c->state = CORO_READY;

    i32 rc = getcontext(&c->ctx);
    assert(rc == 0 && "coroutine.spawn: getcontext failed");
    (void)rc;

    c->ctx.uc_stack.ss_sp = c->stack;
    c->ctx.uc_stack.ss_size = CORO_STACK_SIZE;
    c->ctx.uc_link = NULL;
    makecontext(&c->ctx, coro_entry, 0);
}

static void coro_yield(void) {
    if (!coro_running) {
        return;
    }
    CoroSlot *c = &coro_slots[coro_current];
    assert(c->state == CORO_RUNNING && "coroutine.yield: current coroutine not running");
    c->state = CORO_YIELDED;
#ifdef CORO_ASAN_
    __sanitizer_start_switch_fiber(&c->fake_stack, coro_main_stack_bottom, coro_main_stack_size);
#endif
    i32 rc = swapcontext(&c->ctx, &coro_main_ctx);
    assert(rc == 0 && "coroutine.yield: swapcontext failed");
    (void)rc;
#ifdef CORO_ASAN_
    __sanitizer_finish_switch_fiber(c->fake_stack, &coro_main_stack_bottom, &coro_main_stack_size);
#endif
}

static void coro_reset_all(void) {
    for (usize i = 0; i < coro_count; i++) {
        if (coro_slots[i].stack != NULL) {
            i32 rc = munmap(coro_slots[i].stack, CORO_STACK_SIZE);
            assert(rc == 0 && "coroutine: munmap failed");
            (void)rc;
        }
        memset(&coro_slots[i], 0, sizeof(coro_slots[i]));
    }
    coro_count = 0;
    coro_current = 0;
    coro_running = false;
}

static void coro_clear(void) {
    assert(!coro_in_run && !coro_running && "coroutine.clear: cannot clear while running");
    coro_reset_all();
}

static void coro_run(void) {
    if (coro_count == 0) {
        return;
    }

    coro_in_run = true;
    for (;;) {
        bool all_finished = true;
        for (usize i = 0; i < coro_count; i++) {
            CoroSlot *c = &coro_slots[i];
            if (c->state == CORO_READY || c->state == CORO_YIELDED) {
                all_finished = false;
                coro_current = i;
                coro_running = true;
                c->state = CORO_RUNNING;
#ifdef CORO_ASAN_
                __sanitizer_start_switch_fiber(&coro_main_fake_stack, c->stack, CORO_STACK_SIZE);
#endif
                i32 rc = swapcontext(&coro_main_ctx, &c->ctx);
                assert(rc == 0 && "coroutine.run: swapcontext failed");
                (void)rc;
#ifdef CORO_ASAN_
                __sanitizer_finish_switch_fiber(coro_main_fake_stack, NULL, NULL);
#endif
                coro_running = false;
            }
        }
        if (all_finished) {
            break;
        }
    }
    coro_in_run = false;
    coro_reset_all();
}

const CoroutineNamespace coroutine = {.spawn = coro_spawn, .yield = coro_yield, .run = coro_run, .clear = coro_clear};

#endif
