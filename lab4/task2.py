import math
import numpy as np
import pandas as pd

# 1. Исходные данные (Вариант 6)
a = 0.0
b = math.pi / 6.0
ya = 0.0
yb = -math.sqrt(3.0) / 3.0


def exact_solution(x):
    return -math.tan(x)


def q_func(x):
    return -2.0 * (1.0 + math.tan(x)**2)

# Правая часть ОДУ: y'' = f(x, y, y') = 2*(1 + tg^2(x))*y


def rhs_ode(x, y, z):
    return 2.0 * (1.0 + math.tan(x)**2) * y


# 2. Метод стрельбы (РК-4 + метод секущих)
def rk4_cauchy(a, b, N, y0, eta):
    """Решение задачи Коши методом Рунге-Кутты 4-го порядка (формула 4.16)"""
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    z = np.zeros(N + 1)
    y[0], z[0] = y0, eta

    for k in range(N):
        xk, yk, zk = x[k], y[k], z[k]

        K1 = h * zk
        L1 = h * rhs_ode(xk, yk, zk)

        K2 = h * (zk + 0.5 * L1)
        L2 = h * rhs_ode(xk + 0.5 * h, yk + 0.5 * K1, zk + 0.5 * L1)

        K3 = h * (zk + 0.5 * L2)
        L3 = h * rhs_ode(xk + 0.5 * h, yk + 0.5 * K2, zk + 0.5 * L2)

        K4 = h * (zk + L3)
        L4 = h * rhs_ode(xk + h, yk + K3, zk + L3)

        y[k + 1] = yk + (K1 + 2 * K2 + 2 * K3 + K4) / 6.0
        z[k + 1] = zk + (L1 + 2 * L2 + 2 * L3 + L4) / 6.0

    return x, y


def shooting_method(a, b, ya, yb, N, eps=1e-10):
    """Метод стрельбы с подбором параметра методом секущих (формула 4.34)"""
    eta0, eta1 = 0.0, -2.0  # Два начальных приближения для y'(a)

    _, y_arr0 = rk4_cauchy(a, b, N, ya, eta0)
    phi0 = y_arr0[-1] - yb

    _, y_arr1 = rk4_cauchy(a, b, N, ya, eta1)
    phi1 = y_arr1[-1] - yb

    while abs(phi1) > eps:
        eta2 = eta1 - ((eta1 - eta0) / (phi1 - phi0)) * phi1
        eta0, phi0 = eta1, phi1
        eta1 = eta2
        x, y_arr1 = rk4_cauchy(a, b, N, ya, eta1)
        phi1 = y_arr1[-1] - yb

    return x, y_arr1, eta1


# 3. Конечно-разностный метод (Метод прогонки)
def thomas_algorithm(lower, main, upper, rhs):
    """Метод прогонки для трехдиагональной матрицы"""
    n = len(main)
    alpha = np.zeros(n)
    beta = np.zeros(n)
    x = np.zeros(n)

    # Прямой ход
    alpha[0] = -upper[0] / main[0]
    beta[0] = rhs[0] / main[0]
    for i in range(1, n):
        denom = main[i] + lower[i] * alpha[i - 1]
        if i < n - 1:
            alpha[i] = -upper[i] / denom
        beta[i] = (rhs[i] - lower[i] * beta[i - 1]) / denom

    # Обратный ход
    x[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        x[i] = alpha[i] * x[i + 1] + beta[i]
    return x


def finite_difference_method(a, b, ya, yb, N):
    """Конечно-разностный метод (формула 4.39, здесь p(x)=0, f(x)=0)"""
    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    y[0], y[-1] = ya, yb

    # Внутренние узлы: k = 1, ..., N-1 (всего N-1 неизвестных)
    n_inner = N - 1
    lower = np.ones(n_inner)
    main = np.array([-2.0 + (h**2) * q_func(x[k]) for k in range(1, N)])
    upper = np.ones(n_inner)
    rhs = np.zeros(n_inner)

    # Учет граничных условий 1-го рода
    rhs[0] = -ya
    rhs[-1] = -yb

    y[1:N] = thomas_algorithm(lower, main, upper, rhs)
    return x, y


# 4. Расчеты и оценка погрешности по Рунге - Ромбергу (формула 4.11)
N_coarse = 10      # Шаг 2h
N_fine = 20        # Шаг h

# --- Метод стрельбы (p = 4) ---
x_2h, y_shoot_2h, _ = shooting_method(a, b, ya, yb, N_coarse)
x_h, y_shoot_h, eta_opt = shooting_method(a, b, ya, yb, N_fine)
y_shoot_common = y_shoot_h[::2]  # Значения на сетке шага 2h
runge_shoot = np.abs(y_shoot_common - y_shoot_2h) / (2**4 - 1)

# --- Конечно-разностный метод (p = 2) ---
_, y_fdm_2h = finite_difference_method(a, b, ya, yb, N_coarse)
_, y_fdm_h = finite_difference_method(a, b, ya, yb, N_fine)
y_fdm_common = y_fdm_h[::2]
runge_fdm = np.abs(y_fdm_common - y_fdm_2h) / (2**2 - 1)

# --- Точное решение и истинные погрешности ---
y_exact = np.array([exact_solution(xi) for xi in x_2h])
err_exact_shoot = np.abs(y_exact - y_shoot_common)
err_exact_fdm = np.abs(y_exact - y_fdm_common)

# Формирование итоговой таблицы
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.8f}'.format)

df = pd.DataFrame({
    'x_k': x_2h,
    'y_ист': y_exact,
    'y_стрельба': y_shoot_common,
    'R_Рунге(стрельба)': runge_shoot,
    'eps_ist(strelba)': err_exact_shoot,
    'y_разностн': y_fdm_common,
    'R_Рунге(разностн)': runge_fdm,
    'eps_ist(raznostn)': err_exact_fdm
})

print(
    f"Найденный параметр пристрелки y'(0) = {eta_opt:.8f} (точное значение: -1.0)\n")
print(df.to_string(index=False))
print("\nМаксимальные погрешности на отрезке:")
print(
    f"Метод стрельбы:         Рунге = {np.max(runge_shoot):.2e}, Истинная = {np.max(err_exact_shoot):.2e}")
print(
    f"Конечно-разностный:     Рунге = {np.max(runge_fdm):.2e}, Истинная = {np.max(err_exact_fdm):.2e}")
