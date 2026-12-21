import math
import numpy as np
import matplotlib.pyplot as plt

# 1. Определение функций


def f(x):
    return math.exp(x) - 2 * x - 2


def df(x):
    return math.exp(x) - 2


def phi(x):
    return math.log(2 * x + 2)

# 2. Метод простой итерации


def simple_iteration(x0, eps, max_iter=1000):
    errors = []
    x_curr = x0
    for i in range(1, max_iter + 1):
        x_next = phi(x_curr)
        err = abs(x_next - x_curr)
        errors.append(err)
        if err < eps:
            return x_next, i, errors
        x_curr = x_next
    return x_curr, max_iter, errors

# 3. Метод Ньютона


def newton_method(x0, eps, max_iter=1000):
    errors = []
    x_curr = x0
    for i in range(1, max_iter + 1):
        x_next = x_curr - f(x_curr) / df(x_curr)
        err = abs(x_next - x_curr)
        errors.append(err)
        if err < eps:
            return x_next, i, errors
        x_curr = x_next
    return x_curr, max_iter, errors


# --- Основной блок программы ---
if __name__ == "__main__":
    # Ввод точности (по умолчанию 1e-6 при нажатии Enter)
    eps_input = input("Введите точность вычислений eps (например, 1e-6): ")
    eps = float(eps_input) if eps_input.strip() else 1e-6

    # Начальное приближение (определено графически из отрезка [1, 2])
    x0 = 1.7

    # Вычисления
    root_si, iter_si, err_si = simple_iteration(x0, eps)
    root_nm, iter_nm, err_nm = newton_method(x0, eps)

    # Вывод результатов в консоль
    print("\n" + "="*55)
    print(f"Заданная точность: {eps}")
    print(f"Начальное приближение x0: {x0}")
    print("="*55)
    print(f"Метод простой итерации:")
    print(f"  Корень: x = {root_si:.10f}")
    print(f"  Значение f(x): {f(root_si):.2e}")
    print(f"  Количество итераций: {iter_si}")
    print("-" * 55)
    print(f"Метод Ньютона:")
    print(f"  Корень: x = {root_nm:.10f}")
    print(f"  Значение f(x): {f(root_nm):.2e}")
    print(f"  Количество итераций: {iter_nm}")
    print("="*55)

    # 4. Построение графиков
    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # # График 1: Графическое отделение корня
    # x_vals = np.linspace(-1.5, 2.5, 400)
    # y_vals = np.exp(x_vals) - 2 * x_vals - 2
    # ax1.plot(x_vals, y_vals, label=r'$f(x) = e^x - 2x - 2$', color='blue', lw=2)
    # ax1.axhline(0, color='black', linewidth=1, linestyle='--')
    # ax1.axvline(0, color='black', linewidth=0.5)
    # ax1.scatter([root_nm], [0], color='red', zorder=5,
    #             label=f'Положительный корень x ≈ {root_nm:.4f}')
    # ax1.set_title('Графическое определение начального приближения')
    # ax1.set_xlabel('x')
    # ax1.set_ylabel('f(x)')
    # ax1.grid(True, linestyle=':', alpha=0.7)
    # ax1.legend()

    # # График 2: Зависимость погрешности от количества итераций
    # ax2.plot(range(1, iter_si + 1), err_si, marker='o',
    #          label='Метод простой итерации')
    # ax2.plot(range(1, iter_nm + 1), err_nm, marker='s',
    #          label='Метод Ньютона', color='red')
    # ax2.axhline(eps, color='green', linestyle='--',
    #             label=f'Точность eps = {eps}')
    # ax2.set_yscale('log')  # Логарифмическая шкала для наглядности
    # ax2.set_title('Зависимость погрешности от количества итераций')
    # ax2.set_xlabel('Номер итерации (n)')
    # ax2.set_ylabel(r'Погрешность $|x_n - x_{n-1}|$ (лог. шкала)')
    # ax2.set_xticks(range(1, max(iter_si, iter_nm) + 1))
    # ax2.grid(True, which="both", linestyle=':', alpha=0.7)
    # ax2.legend()

    # plt.tight_layout()
    # plt.show()
