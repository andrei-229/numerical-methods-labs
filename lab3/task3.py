import numpy as np
import matplotlib.pyplot as plt

# Исходные табличные данные
x = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])
y = np.array([0.04979, 0.13534, 0.36788, 1.0, 2.7183, 7.3891])


def solve_mnk(x, y, degree):
    """Формирование и решение нормальной системы МНК (формула 3.17)"""
    n = degree
    A = np.zeros((n + 1, n + 1))
    B = np.zeros(n + 1)

    for k in range(n + 1):
        for i in range(n + 1):
            A[k, i] = np.sum(x ** (k + i))
        B[k] = np.sum(y * (x ** k))

    coeffs = np.linalg.solve(A, B)
    return A, B, coeffs


def evaluate_poly(coeffs, x_vals):
    """Вычисление значений многочлена F_n(x) = sum(a_i * x^i)"""
    res = np.zeros_like(x_vals, dtype=float)
    for i, a in enumerate(coeffs):
        res += a * (x_vals ** i)
    return res


# а) Многочлен 1-й степени
A1, B1, a_deg1 = solve_mnk(x, y, degree=1)
F1_nodes = evaluate_poly(a_deg1, x)
phi_1 = np.sum((F1_nodes - y) ** 2)  # сумма квадратов ошибок (формула 3.15)

# б) Многочлен 2-й степени
A2, B2, a_deg2 = solve_mnk(x, y, degree=2)
F2_nodes = evaluate_poly(a_deg2, x)
phi_2 = np.sum((F2_nodes - y) ** 2)  # сумма квадратов ошибок (формула 3.15)

# Вывод результатов в консоль
print("а) Многочлен 1-й степени:")
print(f"F_1(x) = {a_deg1[0]:.4f} + ({a_deg1[1]:.4f}) * x")
print(f"Сумма квадратов ошибок Phi_1 = {phi_1:.4f}\n")

print("б) Многочлен 2-й степени:")
print(
    f"F_2(x) = {a_deg2[0]:.4f} + ({a_deg2[1]:.4f}) * x + ({a_deg2[2]:.4f}) * x^2")
print(f"Сумма квадратов ошибок Phi_2 = {phi_2:.4f}\n")

print(f"{'i':<3} {'x_i':<7} {'y_i':<10} {'F_1(x_i)':<10} {'F_2(x_i)':<10}")
for i in range(len(x)):
    print(
        f"{i:<3} {x[i]:<7.1f} {y[i]:<10.5f} {F1_nodes[i]:<10.4f} {F2_nodes[i]:<10.4f}")

# Построение графиков (аналогично Рис. 3.1 из методички)
x_smooth = np.linspace(min(x), max(x), 200)
plt.figure(figsize=(8, 5))
plt.plot(x, y, 'ko', label='Табличные данные')
plt.plot(x_smooth, evaluate_poly(a_deg1, x_smooth),
         'k-', label='Многочлен 1-й степени $F_1(x)$')
plt.plot(x_smooth, evaluate_poly(a_deg2, x_smooth),
         'k--', label='Многочлен 2-й степени $F_2(x)$')

plt.xlabel('x')
plt.ylabel('y')
plt.grid(True, linestyle=':')
plt.legend()
plt.title('Аппроксимация функции методом наименьших квадратов')
plt.show()
