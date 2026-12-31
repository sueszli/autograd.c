#pragma once

#include "types.h"

//
// minimal 1:1 pthread task launcher with a global wait barrier, ported from sueszli/sheaf.c (src/go.{h,c}).
// uses named callbacks + caller context instead of capturing nested functions.
//
//     #define THREAD_IMPLEMENTATION // in exactly one .c file
//     #include "std/thread.h"
//
//     static void work(void *ctx) { i64 *x = ctx; *x *= 2; }
//
//     i64 a = 1, b = 2;
//     thread.spawn(work, &a);
//     thread.spawn(work, &b);
//     thread.wait();
//
// tradeoffs:
// - requires -lpthread; spawns one os thread per task (high overhead for tiny work)
// - global task table (up to 256 live tasks per wait cycle)
// - supports nested thread.spawn(...) from worker threads while thread.wait() is active
// - ctx must outlive thread.wait(); caller synchronizes any shared state
//

typedef void (*ThreadFn)(void *ctx);

typedef struct {
    void (*spawn)(ThreadFn fn, void *ctx); // starts fn(ctx) on a new pthread, asserts if table is full
    void (*wait)(void);                    // joins and clears every spawned thread
} ThreadNamespace;

extern const ThreadNamespace thread;

#ifdef THREAD_IMPLEMENTATION

#include <assert.h>
#include <pthread.h>

static constexpr usize THREAD_MAX = 256;

typedef struct {
    pthread_t handle;
    ThreadFn fn;
    void *ctx;
} ThreadSlot;

static ThreadSlot thread_slots[THREAD_MAX];
static usize thread_count = 0;
static pthread_mutex_t thread_mutex = PTHREAD_MUTEX_INITIALIZER;

static void *thread_entry(void *arg) {
    ThreadSlot *s = arg;
    assert(s != NULL && s->fn != NULL && "thread: invalid slot");
    s->fn(s->ctx);
    return NULL;
}

static void thread_spawn(ThreadFn fn, void *ctx) {
    assert(fn != NULL && "thread.spawn: null callback");

    i32 rc = pthread_mutex_lock(&thread_mutex);
    assert(rc == 0 && "thread.spawn: lock failed");

    assert(thread_count < THREAD_MAX && "thread.spawn: max threads exceeded");
    usize idx = thread_count++;
    thread_slots[idx] = (ThreadSlot){.fn = fn, .ctx = ctx};

    rc = pthread_create(&thread_slots[idx].handle, NULL, thread_entry, &thread_slots[idx]);
    assert(rc == 0 && "thread.spawn: pthread_create failed");

    rc = pthread_mutex_unlock(&thread_mutex);
    assert(rc == 0 && "thread.spawn: unlock failed");
    (void)rc;
}

static void thread_wait(void) {
    usize joined = 0;
    for (;;) {
        i32 rc = pthread_mutex_lock(&thread_mutex);
        assert(rc == 0 && "thread.wait: lock failed");

        if (joined == thread_count) {
            thread_count = 0;
            rc = pthread_mutex_unlock(&thread_mutex);
            assert(rc == 0 && "thread.wait: unlock failed");
            (void)rc;
            return;
        }

        pthread_t handle = thread_slots[joined].handle;
        rc = pthread_mutex_unlock(&thread_mutex);
        assert(rc == 0 && "thread.wait: unlock failed");

        rc = pthread_join(handle, NULL);
        assert(rc == 0 && "thread.wait: pthread_join failed");
        (void)rc;
        joined++;
    }
}

const ThreadNamespace thread = {.spawn = thread_spawn, .wait = thread_wait};

#endif
