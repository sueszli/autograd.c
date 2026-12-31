#include "std/defer.h"
#include "unity.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__clang__) && !defined(__block)
#define __block
#endif

static i32 cleanup_order = 0;
static i32 cleanup_results[10];

void setUp(void) {
    cleanup_order = 0;
    memset(cleanup_results, 0, sizeof(cleanup_results));
}

void tearDown(void) {}

//
// 20 tests adapted from sueszli/defer.c
//

void test_defer_basic(void) {
    __block i32 executed = 0;
    {
        defer({ executed = 1; });
    }
    TEST_ASSERT_EQUAL(1, executed);
}

void test_defer_reverse_order(void) {
    __block i32 a = 0;
    __block i32 b = 0;
    __block i32 c = 0;
    {
        defer({ a = 1; });
        defer({ b = 2; });
        defer({ c = 3; });
    }
    TEST_ASSERT_EQUAL(1, a);
    TEST_ASSERT_EQUAL(2, b);
    TEST_ASSERT_EQUAL(3, c);
}

static void test_defer_early_return_helper(i32 *counter) {
    defer({ (*counter)++; });
    if (true) {
        return;
    }
    (*counter) += 100;
}

void test_defer_early_return(void) {
    i32 counter = 0;
    test_defer_early_return_helper(&counter);
    TEST_ASSERT_EQUAL(1, counter);
}

void test_defer_nested_scopes(void) {
    __block i32 order = 0;
    __block i32 first = 0;
    __block i32 second = 0;
    __block i32 third = 0;
    {
        defer({ first = ++order; });
        {
            defer({ second = ++order; });
        }
        defer({ third = ++order; });
    }
    TEST_ASSERT_EQUAL(1, second);
    TEST_ASSERT_EQUAL(2, third);
    TEST_ASSERT_EQUAL(3, first);
}

void test_defer_resource_cleanup(void) {
    i32 *resource = malloc(sizeof(i32));
    TEST_ASSERT_NOT_NULL(resource);
    __block i32 cleanup_called = 0;
    {
        defer({
            free(resource);
            cleanup_called = 1;
        });
        *resource = 42;
        TEST_ASSERT_EQUAL(42, *resource);
    }
    TEST_ASSERT_EQUAL(1, cleanup_called);
}

void test_defer_conditional(void) {
    __block i32 cleanup_a = 0;
    __block i32 cleanup_b = 0;
    {
        i32 condition = 1;
        if (condition) {
            defer({ cleanup_a = 1; });
        } else {
            defer({ cleanup_b = 1; });
        }
    }
    TEST_ASSERT_EQUAL(1, cleanup_a);
    TEST_ASSERT_EQUAL(0, cleanup_b);
}

void test_defer_variable_capture(void) {
    __block i32 value = 10;
    {
        defer({ value = value * 2; });
        value = 20;
    }
    TEST_ASSERT_EQUAL(40, value);
}

void test_defer_multiple_statements(void) {
    __block i32 a = 0;
    __block i32 b = 0;
    __block i32 c = 0;
    {
        defer({
            a = 1;
            b = 2;
            c = 3;
        });
    }
    TEST_ASSERT_EQUAL(1, a);
    TEST_ASSERT_EQUAL(2, b);
    TEST_ASSERT_EQUAL(3, c);
}

void test_defer_in_loop(void) {
    __block i32 counter = 0;
    for (i32 i = 0; i < 3; i++) {
        defer({ counter++; });
    }
    TEST_ASSERT_EQUAL(3, counter);
}

void test_defer_with_goto_before(void) {
    __block i32 executed = 0;
    goto skip;
    {
        defer({ executed = 1; });
    }
skip:
    TEST_ASSERT_EQUAL(0, executed);
}

void test_defer_pointer_access(void) {
    __block i32 value = 100;
    __block i32 result = 0;
    {
        i32 *ptr = &value;
        defer({ result = value; });
        *ptr = 200;
    }
    TEST_ASSERT_EQUAL(200, result);
}

void test_defer_same_variable_multiple_times(void) {
    __block i32 counter = 0;
    {
        defer({ counter += 1; });
        defer({ counter += 10; });
        defer({ counter += 100; });
    }
    TEST_ASSERT_EQUAL(111, counter);
}

void test_defer_array_manipulation(void) {
    i32 arr[3] = {1, 2, 3};
    i32 *arr_ptr = arr;
    {
        defer({
            arr_ptr[0] = 10;
            arr_ptr[1] = 20;
            arr_ptr[2] = 30;
        });
    }
    TEST_ASSERT_EQUAL(10, arr[0]);
    TEST_ASSERT_EQUAL(20, arr[1]);
    TEST_ASSERT_EQUAL(30, arr[2]);
}

static i32 helper_increment(i32 *val) {
    (*val)++;
    return *val;
}

void test_defer_function_call(void) {
    __block i32 value = 0;
    {
        defer({ helper_increment(&value); });
    }
    TEST_ASSERT_EQUAL(1, value);
}

void test_defer_in_switch(void) {
    __block i32 executed = 0;
    i32 choice = 1;
    switch (choice) {
    case 1: {
        defer({ executed = 1; });
        break;
    }
    case 2: {
        defer({ executed = 2; });
        break;
    }
    }
    TEST_ASSERT_EQUAL(1, executed);
}

void test_defer_scope_not_entered(void) {
    __block i32 executed = 0;
    if (false) {
        defer({ executed = 1; });
    }
    TEST_ASSERT_EQUAL(0, executed);
}

void test_defer_complex_nesting(void) {
    __block i32 outer = 0;
    __block i32 inner = 0;
    {
        defer({ outer = 1; });
        {
            defer({ inner = 1; });
        }
        TEST_ASSERT_EQUAL(1, inner);
        TEST_ASSERT_EQUAL(0, outer);
    }
    TEST_ASSERT_EQUAL(1, outer);
}

void test_defer_string_operations(void) {
    char *str = malloc(20);
    TEST_ASSERT_NOT_NULL(str);
    __block i32 freed = 0;
    {
        defer({
            free(str);
            freed = 1;
        });
        strcpy(str, "test");
        TEST_ASSERT_EQUAL_STRING("test", str);
    }
    TEST_ASSERT_EQUAL(1, freed);
}

static i32 global_counter = 0;

void test_defer_global_variable(void) {
    global_counter = 0;
    {
        defer({ global_counter = 99; });
    }
    TEST_ASSERT_EQUAL(99, global_counter);
}

void test_defer_semicolon_separator(void) {
    __block i32 a = 0;
    __block i32 b = 0;
    {
        defer({
            a = 1;
            b = 2;
        });
    }
    TEST_ASSERT_EQUAL(1, a);
    TEST_ASSERT_EQUAL(2, b);
}

//
// 7 tests adapted from sueszli/sheaf.c
//

void test_sheaf_basic_defer(void) {
    __block i32 cleaned_up = 0;
    {
        defer({ cleaned_up = 1; });
        TEST_ASSERT_EQUAL(0, cleaned_up);
    }
    TEST_ASSERT_EQUAL(1, cleaned_up);
}

void test_sheaf_multiple_defers(void) {
    {
        defer({ cleanup_results[cleanup_order++] = 1; });
        defer({ cleanup_results[cleanup_order++] = 2; });
        defer({ cleanup_results[cleanup_order++] = 3; });
    }
    TEST_ASSERT_EQUAL(3, cleanup_order);
    TEST_ASSERT_EQUAL(3, cleanup_results[0]);
    TEST_ASSERT_EQUAL(2, cleanup_results[1]);
    TEST_ASSERT_EQUAL(1, cleanup_results[2]);
}

void test_sheaf_defer_with_variables(void) {
    char *buffer = malloc(100);
    TEST_ASSERT_NOT_NULL(buffer);
    __block i32 freed = 0;
    {
        defer({
            free(buffer);
            freed = 1;
        });
        strcpy(buffer, "test string");
        TEST_ASSERT_EQUAL_STRING("test string", buffer);
        TEST_ASSERT_EQUAL(0, freed);
    }
    TEST_ASSERT_EQUAL(1, freed);
}

static void defer_in_function_helper(void) {
    defer({ cleanup_results[cleanup_order++] = 42; });
    TEST_ASSERT_EQUAL(0, cleanup_order);
}

void test_sheaf_defer_in_function(void) {
    defer_in_function_helper();
    TEST_ASSERT_EQUAL(1, cleanup_order);
    TEST_ASSERT_EQUAL(42, cleanup_results[0]);
}

void test_sheaf_nested_scopes(void) {
    {
        defer({ cleanup_results[cleanup_order++] = 1; });
        {
            defer({ cleanup_results[cleanup_order++] = 2; });
            {
                defer({ cleanup_results[cleanup_order++] = 3; });
            }
            TEST_ASSERT_EQUAL(1, cleanup_order);
            TEST_ASSERT_EQUAL(3, cleanup_results[0]);
        }
        TEST_ASSERT_EQUAL(2, cleanup_order);
        TEST_ASSERT_EQUAL(2, cleanup_results[1]);
    }
    TEST_ASSERT_EQUAL(3, cleanup_order);
    TEST_ASSERT_EQUAL(1, cleanup_results[2]);
}

void test_sheaf_defer_with_complex_block(void) {
    __block FILE *file = NULL;
    __block i32 *array = NULL;
    __block i32 success = 0;
    {
        defer({
            if (file) {
                fclose(file);
            }
            if (array) {
                free(array);
            }
            success = 1;
        });
        array = malloc(sizeof(i32) * 10);
        TEST_ASSERT_NOT_NULL(array);
        for (i32 i = 0; i < 10; i++) {
            array[i] = i * i;
        }
        TEST_ASSERT_EQUAL(0, success);
    }
    TEST_ASSERT_EQUAL(1, success);
}

void test_sheaf_defer_unique_names(void) {
    __block i32 result1 = 0;
    __block i32 result2 = 0;
    {
        defer({ result1 = 1; });
        defer({ result2 = 2; });
        TEST_ASSERT_EQUAL(0, result1);
        TEST_ASSERT_EQUAL(0, result2);
    }
    TEST_ASSERT_EQUAL(1, result1);
    TEST_ASSERT_EQUAL(2, result2);
}

i32 main(void) {
    UNITY_BEGIN();

    RUN_TEST(test_defer_basic);
    RUN_TEST(test_defer_reverse_order);
    RUN_TEST(test_defer_early_return);
    RUN_TEST(test_defer_nested_scopes);
    RUN_TEST(test_defer_resource_cleanup);
    RUN_TEST(test_defer_conditional);
    RUN_TEST(test_defer_variable_capture);
    RUN_TEST(test_defer_multiple_statements);
    RUN_TEST(test_defer_in_loop);
    RUN_TEST(test_defer_with_goto_before);
    RUN_TEST(test_defer_pointer_access);
    RUN_TEST(test_defer_same_variable_multiple_times);
    RUN_TEST(test_defer_array_manipulation);
    RUN_TEST(test_defer_function_call);
    RUN_TEST(test_defer_in_switch);
    RUN_TEST(test_defer_scope_not_entered);
    RUN_TEST(test_defer_complex_nesting);
    RUN_TEST(test_defer_string_operations);
    RUN_TEST(test_defer_global_variable);
    RUN_TEST(test_defer_semicolon_separator);

    RUN_TEST(test_sheaf_basic_defer);
    RUN_TEST(test_sheaf_multiple_defers);
    RUN_TEST(test_sheaf_defer_with_variables);
    RUN_TEST(test_sheaf_defer_in_function);
    RUN_TEST(test_sheaf_nested_scopes);
    RUN_TEST(test_sheaf_defer_with_complex_block);
    RUN_TEST(test_sheaf_defer_unique_names);

    return UNITY_END();
}
