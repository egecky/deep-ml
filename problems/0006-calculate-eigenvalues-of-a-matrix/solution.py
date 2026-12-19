from math import sqrt

def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:

    a = matrix[0][0]
    b = matrix[0][1]
    c = matrix[1][0]
    d = matrix[1][1]

    B = -(a+d)
    C = (a*d - b*c)

    disc = sqrt(B**2 - 4*C)

    return [(-B + disc)/2, (-B - disc)/2]