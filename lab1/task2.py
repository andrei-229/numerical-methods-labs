def thomas_algorithm(a, b, c, d):
    n = len(d)
    P = [0.0] * n
    Q = [0.0] * n
    x = [0.0] * n

    P[0] = -c[0] / b[0]
    Q[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denominator = b[i] + a[i] * P[i - 1]
        P[i] = -c[i] / denominator
        Q[i] = (d[i] - a[i] * Q[i - 1]) / denominator

    denominator = b[n - 1] + a[n - 1] * P[n - 2]
    Q[n - 1] = (d[n - 1] - a[n - 1] * Q[n - 2]) / denominator

    x[n - 1] = Q[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = P[i] * x[i + 1] + Q[i]

    return x



a = [0, -6, 9, 8, 6]
b = [6, 16, -17, 22, -13]
c = [-5, 9, -3, -8, 0]
d = [-58, 161, -114, -90, -55]

# Решение системы
solutions = thomas_algorithm(a, b, c, d)

print("Результаты решения системы:")
for i, val in enumerate(solutions, 1):
    print(f"x_{i} = {round(val, 2)}")
