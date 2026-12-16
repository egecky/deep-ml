def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    

    # a is (M, N)
    # b is (N,)

    if not a or len(a[0]) != len(b): return -1

    return [sum(i*j for i, j in zip(row, b)) for row in a]