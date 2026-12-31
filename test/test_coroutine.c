#define COROUTINE_IMPLEMENTATION
#include "std/coroutine.h"
#include "unity.h"
#include <stdatomic.h>

static _Atomic i32 test_counter = 0;
static _Atomic bool flags[10] = {false};

void setUp(void) {
    atomic_store(&test_counter, 0);
    for (i32 i = 0; i < 10; i++) {
        atomic_store(&flags[i], false);
    }
}

void tearDown(void) { coroutine.clear(); }

static void simple_task(void *ctx) {
    (void)ctx;
    atomic_fetch_add(&test_counter, 1);
}

static void yield_task(void *ctx) {
    (void)ctx;
    atomic_store(&flags[0], true);
    coroutine.yield();
    atomic_store(&flags[1], true);
}

static void interaction_task_1(void *ctx) {
    (void)ctx;
    while (!atomic_load(&flags[0])) {
        coroutine.yield();
    }
    atomic_store(&flags[1], true);
}

static void interaction_task_2(void *ctx) {
    (void)ctx;
    atomic_store(&flags[0], true);
}

static void recursive_task(i32 depth) {
    if (depth > 0) {
        recursive_task(depth - 1);
    }
    if (depth == 0) {
        atomic_fetch_add(&test_counter, 1);
    }
}

static void deep_recursion_task(void *ctx) {
    (void)ctx;
    recursive_task(1000);
}

void test_coroutine_single(void) {
    coroutine.spawn(simple_task, NULL);
    coroutine.run();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));
}

void test_coroutine_multiple(void) {
    const i32 num_coroutines = 5;
    for (i32 i = 0; i < num_coroutines; i++) {
        coroutine.spawn(simple_task, NULL);
    }
    coroutine.run();
    TEST_ASSERT_EQUAL(num_coroutines, atomic_load(&test_counter));
}

void test_coroutine_yield(void) {
    coroutine.spawn(yield_task, NULL);
    coroutine.run();
    TEST_ASSERT_TRUE(atomic_load(&flags[0]));
    TEST_ASSERT_TRUE(atomic_load(&flags[1]));
}

void test_coroutine_interaction(void) {
    coroutine.spawn(interaction_task_1, NULL);
    coroutine.spawn(interaction_task_2, NULL);
    coroutine.run();
    TEST_ASSERT_TRUE(atomic_load(&flags[0]));
    TEST_ASSERT_TRUE(atomic_load(&flags[1]));
}

void test_coroutine_deep_recursion(void) {
    coroutine.spawn(deep_recursion_task, NULL);
    coroutine.run();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));
}

void test_coroutine_reset_after_run(void) {
    coroutine.run();
    TEST_ASSERT_EQUAL(0, atomic_load(&test_counter));

    coroutine.spawn(simple_task, NULL);
    coroutine.run();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));

    coroutine.run();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));

    coroutine.spawn(simple_task, NULL);
    coroutine.run();
    TEST_ASSERT_EQUAL(2, atomic_load(&test_counter));
}

void test_coroutine_clear_before_run(void) {
    coroutine.spawn(simple_task, NULL);
    coroutine.clear();
    coroutine.run();
    TEST_ASSERT_EQUAL(0, atomic_load(&test_counter));

    coroutine.spawn(simple_task, NULL);
    coroutine.run();
    TEST_ASSERT_EQUAL(1, atomic_load(&test_counter));
}

i32 main(void) {
    UNITY_BEGIN();

    RUN_TEST(test_coroutine_single);
    RUN_TEST(test_coroutine_multiple);
    RUN_TEST(test_coroutine_yield);
    RUN_TEST(test_coroutine_interaction);
    RUN_TEST(test_coroutine_deep_recursion);
    RUN_TEST(test_coroutine_reset_after_run);
    RUN_TEST(test_coroutine_clear_before_run);

    return UNITY_END();
}
