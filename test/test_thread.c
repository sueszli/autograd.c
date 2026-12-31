#define _POSIX_C_SOURCE 200809L
#define THREAD_IMPLEMENTATION
#include "std/thread.h"
#include "unity.h"
#include <stdatomic.h>
#include <time.h>

static _Atomic i32 test_counter = 0;
static _Atomic bool test_flag = false;
static _Atomic i32 execution_order[10];
static _Atomic i32 execution_index = 0;

static void sleep_ms(i64 ms) {
    struct timespec ts = {.tv_sec = ms / 1000, .tv_nsec = (ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
}

void setUp(void) {
    atomic_store(&test_counter, 0);
    atomic_store(&test_flag, false);
    atomic_store(&execution_index, 0);
    for (i32 i = 0; i < 10; i++) {
        atomic_store(&execution_order[i], -1);
    }
}

void tearDown(void) { thread.wait(); }

static void single_task(void *ctx) {
    (void)ctx;
    atomic_store(&test_flag, true);
    atomic_fetch_add(&test_counter, 1);
}

void test_thread_single(void) {
    thread.spawn(single_task, NULL);
    thread.wait();
    TEST_ASSERT_TRUE(atomic_load(&test_flag));
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));
}

static void inc_counter_task(void *ctx) {
    (void)ctx;
    atomic_fetch_add(&test_counter, 1);
}

void test_thread_multiple(void) {
    const i32 num_threads = 5;
    for (i32 i = 0; i < num_threads; i++) {
        thread.spawn(inc_counter_task, NULL);
    }
    thread.wait();
    TEST_ASSERT_EQUAL(num_threads, atomic_load(&test_counter));
}

typedef struct {
    i32 id;
    i64 delay_ms;
} ConcurrentTask;

static void concurrent_task(void *ctx) {
    const ConcurrentTask *t = ctx;
    sleep_ms(t->delay_ms);
    i32 idx = atomic_fetch_add(&execution_index, 1);
    atomic_store(&execution_order[idx], t->id);
}

void test_thread_concurrent_execution(void) {
    ConcurrentTask tasks[3] = {{.id = 1, .delay_ms = 50}, {.id = 2, .delay_ms = 50}, {.id = 3, .delay_ms = 50}};
    for (i32 i = 0; i < 3; i++) {
        thread.spawn(concurrent_task, &tasks[i]);
    }
    thread.wait();

    TEST_ASSERT_EQUAL(3, atomic_load(&execution_index));

    bool found[4] = {false};
    for (i32 i = 0; i < 3; i++) {
        i32 id = atomic_load(&execution_order[i]);
        TEST_ASSERT_TRUE(id >= 1 && id <= 3);
        found[id] = true;
    }
    TEST_ASSERT_TRUE(found[1]);
    TEST_ASSERT_TRUE(found[2]);
    TEST_ASSERT_TRUE(found[3]);
}

static void nested_child_task(void *ctx) {
    (void)ctx;
    atomic_fetch_add(&test_counter, 10);
}

static void nested_parent_task(void *ctx) {
    (void)ctx;
    atomic_fetch_add(&test_counter, 1);
    thread.spawn(nested_child_task, NULL);
}

void test_thread_nested_spawn(void) {
    thread.spawn(nested_parent_task, NULL);
    thread.wait();
    TEST_ASSERT_EQUAL(11, atomic_load(&test_counter));
}

static void noop_task(void *ctx) { (void)ctx; }

void test_thread_noop(void) {
    thread.spawn(noop_task, NULL);
    thread.wait();
    TEST_ASSERT_TRUE(true);
}

typedef struct {
    _Atomic i32 *out;
    i32 value;
} CaptureCtx;

static void capture_task(void *ctx) {
    const CaptureCtx *c = ctx;
    atomic_store(c->out, c->value);
}

void test_thread_context_passing(void) {
    _Atomic i32 captured_value = 0;
    CaptureCtx c = {.out = &captured_value, .value = 42};
    thread.spawn(capture_task, &c);
    thread.wait();
    TEST_ASSERT_EQUAL(42, atomic_load(&captured_value));
}

void test_thread_race_condition_safety(void) {
    const i32 num_increments = 100;
    for (i32 i = 0; i < num_increments; i++) {
        thread.spawn(inc_counter_task, NULL);
    }
    thread.wait();
    TEST_ASSERT_EQUAL(num_increments, atomic_load(&test_counter));
}

static void add_delta_task(void *ctx) {
    const i32 *delta = ctx;
    atomic_fetch_add(&test_counter, *delta);
}

void test_thread_sequential_wait_calls(void) {
    i32 d1 = 1, d2 = 2, d3 = 3;

    thread.spawn(add_delta_task, &d1);
    thread.wait();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));

    thread.spawn(add_delta_task, &d2);
    thread.wait();
    TEST_ASSERT_EQUAL(3, atomic_load(&test_counter));

    thread.spawn(add_delta_task, &d3);
    thread.wait();
    TEST_ASSERT_EQUAL(6, atomic_load(&test_counter));
}

typedef struct {
    _Atomic i32 *counter;
    i32 iters;
} IsolationCtx;

static void isolation_task(void *ctx) {
    const IsolationCtx *c = ctx;
    for (i32 i = 0; i < c->iters; i++) {
        atomic_fetch_add(c->counter, 1);
        sleep_ms(1);
    }
}

void test_thread_isolation(void) {
    _Atomic i32 counter1 = 0;
    _Atomic i32 counter2 = 0;
    IsolationCtx c1 = {.counter = &counter1, .iters = 10};
    IsolationCtx c2 = {.counter = &counter2, .iters = 15};

    thread.spawn(isolation_task, &c1);
    thread.spawn(isolation_task, &c2);
    thread.wait();

    TEST_ASSERT_EQUAL(10, atomic_load(&counter1));
    TEST_ASSERT_EQUAL(15, atomic_load(&counter2));
}

static void sleep_inc_task(void *ctx) {
    (void)ctx;
    atomic_fetch_add(&test_counter, 1);
    sleep_ms(1);
}

void test_thread_large_batch(void) {
    const i32 num_threads = 50;
    for (i32 i = 0; i < num_threads; i++) {
        thread.spawn(sleep_inc_task, NULL);
    }
    thread.wait();
    TEST_ASSERT_EQUAL(num_threads, atomic_load(&test_counter));
}

i32 main(void) {
    UNITY_BEGIN();

    RUN_TEST(test_thread_single);
    RUN_TEST(test_thread_multiple);
    RUN_TEST(test_thread_concurrent_execution);
    RUN_TEST(test_thread_nested_spawn);
    RUN_TEST(test_thread_noop);
    RUN_TEST(test_thread_context_passing);
    RUN_TEST(test_thread_race_condition_safety);
    RUN_TEST(test_thread_sequential_wait_calls);
    RUN_TEST(test_thread_isolation);
    RUN_TEST(test_thread_large_batch);

    return UNITY_END();
}
