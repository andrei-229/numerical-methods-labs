import numpy as np

def lu_decomposition(A):
    n = A.shape[0]
    L = np.zeros((n, n))
    U = A.copy().astype(float)
    P = np.eye(n)
    pivots_count = 0
    
    for i in range(n):
        pivot_row = np.argmax(np.abs(U[i:, i])) + i
        if U[pivot_row, i] == 0:
            raise ValueError("Матрица вырождена!")
            
        if pivot_row != i:
            U[[i, pivot_row]] = U[[pivot_row, i]]
            P[[i, pivot_row]] = P[[pivot_row, i]]
            if i > 0:
                L[[i, pivot_row], :i] = L[[pivot_row, i], :i]
            pivots_count += 1
            
        L[i, i] = 1.0
        for j in range(i + 1, n):
            factor = U[j, i] / U[i, i]
            L[j, i] = factor
            U[j, i:] -= factor * U[i, i:]
            
    return P, L, U, pivots_count

def solve_lu(P, L, U, b):
    # Lz = Pb (Прямой ход)
    Pb = np.dot(P, b)
    n = len(b)
    z = np.zeros(n)
    for i in range(n):
        z[i] = Pb[i] - np.dot(L[i, :i], z[:i])
        
    # Ux = z (Обратный ход)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (z[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
    return x

A = np.array([
    [1,  2, -1, -7],
    [8,  0, -9, -3],
    [2, -3,  7,  1],
    [1, -5, -6,  8]
], dtype=float)

b = np.array([-23, 39, -7, 30], dtype=float)

# 1. LU-разложение
P, L, U, pivots = lu_decomposition(A)

# 2. Решение СЛАУ
x = solve_lu(P, L, U, b)

# 3. Вычисление определителя
det_A = ((-1) ** pivots) * np.prod(np.diagonal(U))

# 4. Нахождение обратной матрицы (решаем AX = I)
n = A.shape[0]
A_inv = np.zeros((n, n))
I = np.eye(n)
for i in range(n):
    A_inv[:, i] = solve_lu(P, L, U, I[:, i])

print("1. Решение СЛАУ x:")
print(np.round(x, 4))
print(f"\n2. Определитель матрицы det(A): {det_A:.4f}")
print("\n3. Обратная матрица A^(-1):")
print(np.round(A_inv, 4))
