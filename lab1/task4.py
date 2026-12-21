import math


def print_matrix(matrix):
    for row in matrix:
        print("[" + ", ".join(f"{val:10.6f}" for val in row) + "]")


def jacobi_method(A_init, eps=1e-6, max_iterations=1000):
    n = len(A_init)
    # Создаем копию матрицы для преобразований
    A = [row[:] for row in A_init]
    # Инициализируем матрицу собственных векторов как единичную
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    iteration = 0
    history = []  # Для анализа погрешности

    while iteration < max_iterations:
        # 1. Поиск максимального по модулю внедиагонального элемента
        max_val = 0.0
        p, q = -1, -1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(A[i][j]) > max_val:
                    max_val = abs(A[i][j])
                    p, q = i, j

        # Вычисляем текущую внедиагональную норму (погрешность)
        off_diag_norm = math.sqrt(
            sum(A[i][j]**2 for i in range(n) for j in range(n) if i != j))
        history.append((iteration, off_diag_norm))

        # Используем условие малости сумм
        if off_diag_norm < eps:
            break

        # 2. Вычисление угла поворота phi
        if A[p][p] == A[q][q]:
            phi = math.pi / 4
        else:
            phi = 0.5 * math.atan(2 * A[p][q] / (A[p][p] - A[q][q]))

        c = math.cos(phi)
        s = math.sin(phi)

        # 3. Пересчет элементов матрицы A (поворот)
        A_new = [row[:] for row in A]

        A_new[p][p] = c**2 * A[p][p] + 2 * c * s * A[p][q] + s**2 * A[q][q]
        A_new[q][q] = s**2 * A[p][p] - 2 * c * s * A[p][q] + c**2 * A[q][q]
        A_new[p][q] = 0.0
        A_new[q][p] = 0.0

        for k in range(n):
            if k != p and k != q:
                A_new[k][p] = c * A[k][p] + s * A[k][q]
                A_new[p][k] = A_new[k][p]
                A_new[k][q] = -s * A[k][p] + c * A[k][q]
                A_new[q][k] = A_new[k][q]

        A = A_new

        # 4. Пересчет матрицы собственных векторов V
        for i in range(n):
            v_ip = V[i][p]
            v_iq = V[i][q]
            V[i][p] = c * v_ip + s * v_iq
            V[i][q] = -s * v_ip + c * v_iq

        iteration += 1

    eigenvalues = [A[i][i] for i in range(n)]
    return eigenvalues, V, history


# Входная матрица из задания
A = [
    [9.0,  2.0, -7.0],
    [2.0, -4.0, -1.0],
    [-7.0, -1.0,  1.0]
]
epsilon = 1e-7

eigenvalues, eigenvectors, history = jacobi_method(A, eps=epsilon)

print("=== СОБСТВЕННЫЕ ЗНАЧЕНИЯ ===")
for i, lam in enumerate(eigenvalues):
    print(f"lambda_{i+1} = {lam:.6f}")

print("\n=== СОБСТВЕННЫЕ ВЕКТОРЫ (столбцы) ===")
print_matrix(eigenvectors)

print("\n=== ХОД ИТЕРАЦИЙ И ПОГРЕШНОСТЬ ===")
print(f"{'Итерация':<10}{'Внедиагональная норма (погрешность)':<35}")
for iter_num, err in history[:15]:  # Показываем первые шаги и финал
    print(f"{iter_num:<10}{err:<35.1e}")
print(f"Всего выполнено итераций: {len(history)-1}")
