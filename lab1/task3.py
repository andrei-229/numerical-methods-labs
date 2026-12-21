import numpy as np


def jacobi_method(A, b, eps, max_iterations=1000):
    n = len(b)
    x = np.zeros(n)  # Начальное приближение (нулевой вектор)

    for it in range(1, max_iterations + 1):
        x_new = np.zeros(n)
        
        for i in range(n):
            s = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i][i]

        # Проверка условия окончания по норме разности (max-норма)
        if np.max(np.abs(x_new - x)) < eps:
            return x_new, it
        x = x_new

    return x, max_iterations


def gauss_seidel_method(A, b, eps, max_iterations=1000):
    
    
    n = len(b)
    x = np.zeros(n)  # Начальное приближение

    for it in range(1, max_iterations + 1):
        x_old = np.copy(x)
        for i in range(n):
            s1 = sum(A[i][j] * x[j] for j in range(i))
            s2 = sum(A[i][j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i][i]

        if np.max(np.abs(x - x_old)) < eps:
            return x, it

    return x, max_iterations


# Данные СЛАУ из условия задачи
A = np.array([
    [23.0, -6.0, -5.0,  9.0],
    [8.0, 22.0, -2.0,  5.0],
    [7.0, -6.0, 18.0, -1.0],
    [3.0,  5.0,  5.0, -19.0]
])

b = np.array([232.0, -82.0, 202.0, -57.0])

# Заданная точность
eps = 1e-4

# Решение методами
x_jac, it_jac = jacobi_method(A, b, eps)
x_seidel, it_seidel = gauss_seidel_method(A, b, eps)

print("--- Метод простых итераций (Якоби) ---")
print(f"Решение: {np.round(x_jac, 4)}")
print(f"Количество итераций: {it_jac}\n")

print("--- Метод Зейделя ---")
print(f"Решение: {np.round(x_seidel, 4)}")
print(f"Количество итераций: {it_seidel}")
