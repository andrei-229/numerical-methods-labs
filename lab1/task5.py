# import numpy as np


# def qr_decomposition(A):
#     """
#     Реализация QR-разложения матрицы A методом отражений Хаусхолдера.
#     A = Q * R, где Q - ортогональная матрица, R - верхняя треугольная.
#     """
#     m, n = A.shape
#     R = A.astype(float).copy()
#     Q = np.eye(m)

#     for i in range(min(m, n)):
#         # Выделяем подвектор для преобразования Хаусхолдера
#         x = R[i:, i]
#         norm_x = np.linalg.norm(x)
#         if norm_x == 0:
#             continue

#         # Формируем вектор отражения v
#         v = x.copy()
#         v[0] += np.sign(x[0] if x[0] != 0 else 1) * norm_x
#         norm_v = np.linalg.norm(v)
#         if norm_v == 0:
#             continue
#         v /= norm_v

#         # Обновляем матрицу R (умножение слева на матрицу отражения)
#         R[i:, i:] -= 2.0 * np.outer(v, np.dot(v, R[i:, i:]))

#         # Обновляем матрицу Q (умножение справа на матрицу отражения)
#         Q[:, i:] -= 2.0 * np.dot(Q[:, i:], np.outer(v, v))

#     return Q, R


# def qr_algorithm(A, epsilon=1e-6, max_iter=1000):
#     """
#     Реализация базового QR-алгоритма для поиска собственных значений.
#     """
#     A_k = A.astype(float).copy()
#     n = A_k.shape[0]

#     for iteration in range(max_iter):
#         # Шаг 1: Нахождение QR-разложения текущей матрицы
#         Q, R = qr_decomposition(A_k)

#         # Шаг 2: Формирование новой матрицы на следующей итерации
#         A_next = np.dot(R, Q)

#         # Проверка сходимости по поддиагональным элементам
#         subdiag_max = 0.0
#         for i in range(n - 1):
#             subdiag_max = max(subdiag_max, abs(A_next[i + 1, i]))

#         A_k = A_next
#         if subdiag_max < epsilon:
#             break

#     # Собственные значения находятся на главной диагонали получившейся матрицы
#     eigenvalues = np.diag(A_k)
#     return eigenvalues


# # Заданная по условию матрица
# A = np.array([
#     [8, -1, -3],
#     [-5,  9, -8],
#     [4, -5,  7]
# ])

# # Точность вычислений
# epsilon = 1e-7

# # Вычисление собственных значений
# eigenvalues = qr_algorithm(A, epsilon=epsilon)

# print("Собственные значения матрицы:")
# for i, val in enumerate(sorted(eigenvalues, reverse=True), start=1):
#     print(f"λ{i} = {val:.6f}")

import numpy as np


def qr_decomposition(A):
    """
    Реализация алгоритма QR-разложения матрицы (модифицированный метод Грама-Шмидта).
    """
    n, m = A.shape
    Q = np.zeros((n, m))
    R = np.zeros((m, m))

    for j in range(m):
        v = A[:, j]
        for i in range(j):
            R[i, j] = np.dot(Q[:, i], A[:, j])
            v = v - R[i, j] * Q[:, i]
        R[j, j] = np.linalg.norm(v)
        Q[:, j] = v / R[j, j]

    return Q, R


def eigenvalues_qr(A, tol=1e-6, max_iter=1000):
    """
    QR-алгоритм для нахождения собственных значений матрицы.
    """
    A_k = np.copy(A)
    n = A.shape[0]

    for k in range(max_iter):
        Q, R = qr_decomposition(A_k)
        A_k = R @ Q

        # Проверка условия сходимости: элементы под главной диагональю стремятся к 0
        # Для простоты проверяем сумму модулей поддиагональных элементов
        off_diag_sum = np.sum(np.abs(np.tril(A_k, -1)))
        if off_diag_sum < tol:
            break

    # Собственные значения находятся на главной диагонали
    eigenvalues = np.diag(A_k)
    return eigenvalues, k+1


# Исходная матрица из задания
A = np.array([
    [8.0, -1.0, -3.0],
    [-5.0, 9.0, -8.0],
    [4.0, -5.0, 7.0]
])

# Заданная точность вычислений
tolerance = 1e-6

# Нахождение собственных значений
eigenvals, iterations = eigenvalues_qr(A, tol=tolerance)

print("Исходная матрица A:")
print(A)
print(f"\nТочность вычислений: {tolerance}")
print(f"Количество итераций: {iterations}")
print("\nНайденные собственные значения:")
for i, val in enumerate(eigenvals):
    print(f"lambda_{i+1} = {val:.6f}")

# Проверка с помощью встроенной функции numpy для сравнения
print("\nПроверка через numpy.linalg.eigvals:")
print(np.linalg.eigvals(A))
