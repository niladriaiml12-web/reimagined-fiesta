def countdown_with_skip(n: int) -> list:
    """
    Count down from n to 1 using a while loop, skipping
    multiples of 3 with continue.
    """
    result = []
    while n > 0:
        if n % 3 == 0:
            n -= 1
            continue
        result.append(n)
        n -= 1
    return result


def find_first_negative(numbers: list) -> int | None:
    """
    Using a while loop with an index variable, find and return
    the first negative number in `numbers`. Use break once found.
    If no negative number exists, use the loop's else clause to
    return None after the loop completes normally.
    """
    i = 0
    result = None
    while i < len(numbers):
        if numbers[i] < 0:
            result = numbers[i]
            break
        i += 1
    else:
        return None
    return result


def sum_with_index(numbers: list) -> dict:
    """
    Using a for loop with enumerate(), build and return a
    dictionary mapping each index to the running sum of all
    numbers up to and including that index.
    Example: sum_with_index([10, 20, 30]) -> {0: 10, 1: 30, 2: 60}
    """
    running_sum = 0
    result = {}
    for index, num in enumerate(numbers):
        running_sum += num
        result[index] = running_sum
    return result


def manual_iteration_trace(items: list) -> list:
    """
    Without using a for loop, replicate what a for loop does
    internally: use iter() to get an iterator from `items`, then
    repeatedly call next() on it inside a while loop, catching
    StopIteration to know when to stop. Return a list of all
    elements retrieved this way, in order (it should exactly
    match the original `items` list).
    """
    iterator = iter(items)
    result = []
    while True:
        try:
            result.append(next(iterator))
        except StopIteration:
            break
    return result
