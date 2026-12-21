import math


def f(x):
    return math.exp(x)


def format_factor(xi):
    """Форматирует множитель (x - x_i) с учётом знака."""
    if xi == 0:
        return "x"
    elif xi > 0:
        return f"(x - {xi})"
    else:
        return f"(x + {abs(xi)})"


def solve_lagrange(case_name, x_nodes, x_star):
    n = len(x_nodes)
    y_nodes = [f(x) for x in x_nodes]

    w_prime = []
    coeffs = []
    dx_star = []

    for i in range(n):
        # Вычисляем w'_4(x_i) по формуле из Примера 3.1
        wp = 1.0
        for j in range(n):
            if i != j:
                wp *= (x_nodes[i] - x_nodes[j])
        w_prime.append(wp)
        coeffs.append(y_nodes[i] / wp)
        dx_star.append(x_star - x_nodes[i])

    # Вывод таблицы как в Примере 3.1
    print(f"--- Вариант {case_name}: Многочлен Лагранжа (по Примеру 3.1) ---")
    print(f"{'i':>2} | {'x_i':>6} | {'f_i':>10} | {'w\'_4(x_i)':>10} | {'f_i/w\'_4(x_i)':>13} | {'X* - x_i':>8}")
    print("-" * 62)
    for i in range(n):
        print(
            f"{i:>2} | {x_nodes[i]:>6.1f} | {y_nodes[i]:>10.5f} | {w_prime[i]:>10.4f} | {coeffs[i]:>13.5f} | {dx_star[i]:>8.2f}")

    # Формирование строки многочлена без раскрытия скобок
    terms = []
    for i in range(n):
        factors = "".join(format_factor(x_nodes[j])
                          for j in range(n) if i != j)
        sign = " + " if (coeffs[i] >= 0 and i >
                         0) else (" - " if coeffs[i] < 0 else "")
        val = abs(coeffs[i]) if i > 0 else coeffs[i]
        terms.append(f"{sign}{val:.5f}{factors}")
    print("\nИскомый многочлен Лагранжа:")
    print(f"L_3(x) = {''.join(terms)}")

    # Расчёт значения в точке X* и погрешности
    L_val = 0.0
    for i in range(n):
        prod = 1.0
        for j in range(n):
            if i != j:
                prod *= (x_star - x_nodes[j])
        L_val += coeffs[i] * prod

    y_exact = f(x_star)
    error = abs(y_exact - L_val)
    print(f"L_3({x_star}) = {L_val:.5f},   y({x_star}) = {y_exact:.5f}")
    print(f"Абсолютная погрешность: abs(L_3({x_star})) = {error:.5f}\n")


def solve_newton(case_name, x_nodes, x_star):
    n = len(x_nodes)
    # Таблица разделённых разностей: dd[order][i]
    dd = [[0.0] * n for _ in range(n)]
    for i in range(n):
        dd[0][i] = f(x_nodes[i])

    for order in range(1, n):
        for i in range(n - order):
            dd[order][i] = (dd[order - 1][i + 1] - dd[order - 1]
                            [i]) / (x_nodes[i + order] - x_nodes[i])

    # Вывод таблицы разделённых разностей как в Примере 3.2
    print(f"--- Вариант {case_name}: Многочлен Ньютона (по Примеру 3.2) ---")
    print(f"{'i':>2} | {'x_i':>6} | {'f_i':>9} | {'f(x_i,x_i+1)':>12} | {'f(x_i..x_i+2)':>13} | {'f(x_0..x_3)':>11}")
    print("-" * 68)
    for i in range(n):
        c1 = f"{dd[1][i]:>12.5f}" if i < n - 1 else " " * 12
        c2 = f"{dd[2][i]:>13.5f}" if i < n - 2 else " " * 13
        c3 = f"{dd[3][i]:>11.5f}" if i < n - 3 else " " * 11
        print(
            f"{i:>2} | {x_nodes[i]:>6.1f} | {dd[0][i]:>9.5f} | {c1} | {c2} | {c3}")

    # Формирование строки многочлена без раскрытия скобок
    terms = [f"{dd[0][0]:.5f}"]
    factors = ""
    for order in range(1, n):
        factors += format_factor(x_nodes[order - 1])
        coef = dd[order][0]
        sign = " + " if coef >= 0 else " - "
        terms.append(f"{sign}{abs(coef):.5f}{factors}")
    print("\nИскомый многочлен Ньютона:")
    print(f"P_3(x) = {''.join(terms)}")

    # Расчёт значения в точке X* и погрешности
    P_val = dd[0][0]
    prod = 1.0
    for order in range(1, n):
        prod *= (x_star - x_nodes[order - 1])
        P_val += dd[order][0] * prod

    y_exact = f(x_star)
    error = abs(y_exact - P_val)
    print(f"P_3({x_star}) = {P_val:.5f},   y({x_star}) = {y_exact:.5f}")
    print(f"Абсолютная погрешность: abs(P_3({x_star})) = {error:.5f}\n")


if __name__ == "__main__":
    X_star = -0.5

    # Пункт а)
    nodes_a = [-2.0, -1.0, 0.0, 1.0]
    solve_lagrange("а", nodes_a, X_star)
    solve_newton("а", nodes_a, X_star)

    print("=" * 68 + "\n")

    # Пункт б)
    nodes_b = [-2.0, -1.0, 0.2, 1.0]
    solve_lagrange("б", nodes_b, X_star)
    solve_newton("б", nodes_b, X_star)
