import math


def f(x):
    return x / ((2 * x + 7) * (3 * x + 4))

# Аналитическое решение для проверки:
# x / ((2x+7)(3x+4)) = 1/13 * (7 / (2x+7) - 4 / (3x+4))
# Первообразная: (7/26)*ln|2x+7| - (4/39)*ln|3x+4|


def exact_integral(a, b):
    def F(t): return (7 / 26) * math.log(abs(2 * t + 7)) - \
        (4 / 39) * math.log(abs(3 * t + 4))
    return F(b) - F(a)


def integrate_with_steps(X0, Xk, h):
    N = int(round((Xk - X0) / h))
    x = [X0 + i * h for i in range(N + 1)]
    y = [f(xi) for xi in x]

    print(f"=== Шаг h = {h} (N = {N}) ===")
    print(f"{'i':>2} | {'x_i':>6} | {'y_i':>9} | {'Прямоуг.':>10} | {'Трапеций':>10} | {'Симпсона':>10}")
    print("-" * 60)

    rect_sum = 0.0
    trap_sum = 0.0
    simp_sum = 0.0

    for i in range(N + 1):
        if i > 0:
            rect_sum += h * f((x[i - 1] + x[i]) / 2)
            trap_sum += h * (y[i - 1] + y[i]) / 2

        if i % 2 == 0 and i > 0:
            simp_sum += (h / 3) * (y[i - 2] + 4 * y[i - 1] + y[i])

        r_str = f"{rect_sum:10.5f}"
        t_str = f"{trap_sum:10.5f}"
        s_str = f"{simp_sum:10.5f}" if i % 2 == 0 else ""
        print(
            f"{i:2d} | {x[i]:6.2f} | {y[i]:9.5f} | {r_str} | {t_str} | {s_str}")

    print()
    return rect_sum, trap_sum, simp_sum


X0, Xk = -1.0, 1.0
h1, h2 = 0.5, 0.25

F_rect_h1, F_trap_h1, F_simp_h1 = integrate_with_steps(X0, Xk, h1)
F_rect_h2, F_trap_h2, F_simp_h2 = integrate_with_steps(X0, Xk, h2)

# Метод Рунге-Ромберга-Ричардсона (k = h1 / h2 = 2)
k = h1 / h2
F_rect_rrr = F_rect_h2 + (F_rect_h2 - F_rect_h1) / (k**2 - 1)
F_trap_rrr = F_trap_h2 + (F_trap_h2 - F_trap_h1) / (k**2 - 1)
F_simp_rrr = F_simp_h2 + (F_simp_h2 - F_simp_h1) / (k**4 - 1)

F_exact = exact_integral(X0, Xk)

print("=== Итоговая таблица (Рунге-Ромберг-Ричардсон) ===")
print(f"Точное значение: {F_exact:.5f}\n")
print(f"{'Метод':<18} | {'Уточн. значение':>15} | {'Абс. погрешность':>16}")
print("-" * 55)
print(f"{'Прямоугольников':<18} | {F_rect_rrr:15.5f} | {abs(F_exact - F_rect_rrr):16.5f}")
print(f"{'Трапеций':<18} | {F_trap_rrr:15.5f} | {abs(F_exact - F_trap_rrr):16.5f}")
print(f"{'Симпсона':<18} | {F_simp_rrr:15.5f} | {abs(F_exact - F_simp_rrr):16.5f}")
