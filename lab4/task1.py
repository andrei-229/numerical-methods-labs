import math
import numpy as np

# Правые части системы ОДУ: y' = f(x, y, z), z' = g(x, y, z)


def f(x, y, z):
    return z


def g(x, y, z):
    return -4 * x * z - (4 * x**2 + 2) * y

# Точное решение


def exact_y(x):
    return (1 + x) * math.exp(-x**2)

# 1. Явный метод Эйлера (формула 4.2)


def euler(a, b, y0, z0, h):
    N = round((b - a) / h)
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    z = np.zeros(N + 1)
    y[0], z[0] = y0, z0

    for k in range(N):
        y[k + 1] = y[k] + h * f(x[k], y[k], z[k])
        z[k + 1] = z[k] + h * g(x[k], y[k], z[k])

    return x, y, z

# 2. Метод Рунге-Кутты 4-го порядка для системы (формула 4.16)


def rk4(a, b, y0, z0, h):
    N = round((b - a) / h)
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    z = np.zeros(N + 1)
    y[0], z[0] = y0, z0

    for k in range(N):
        K1 = h * f(x[k], y[k], z[k])
        L1 = h * g(x[k], y[k], z[k])

        # В середине шага(первое приближение)
        K2 = h * f(x[k] + h/2, y[k] + K1/2, z[k] + L1/2)
        L2 = h * g(x[k] + h/2, y[k] + K1/2, z[k] + L1/2)

        # В середине шага(уточненное приближение)
        K3 = h * f(x[k] + h/2, y[k] + K2/2, z[k] + L2/2)
        L3 = h * g(x[k] + h/2, y[k] + K2/2, z[k] + L2/2)

        K4 = h * f(x[k] + h, y[k] + K3, z[k] + L3)
        L4 = h * g(x[k] + h, y[k] + K3, z[k] + L3)

        y[k + 1] = y[k] + (K1 + 2*K2 + 2*K3 + K4) / 6
        z[k + 1] = z[k] + (L1 + 2*L2 + 2*L3 + L4) / 6

    return x, y, z

# 3. Метод Адамса 4-го порядка (формула 4.25)


def adams4(a, b, y0, z0, h):
    N = round((b - a) / h)
    x = np.linspace(a, b, N + 1)
    y = np.zeros(N + 1)
    z = np.zeros(N + 1)

    # Первые 4 точки (k = 0, 1, 2, 3) разгоняем методом Рунге-Кутты 4-го порядка
    _, y_rk, z_rk = rk4(a, a + 3*h, y0, z0, h)
    y[:4] = y_rk[:4]
    z[:4] = z_rk[:4]

    # Вычисляем значения правых частей в первых узлах
    F = [f(x[i], y[i], z[i]) for i in range(4)]
    G = [g(x[i], y[i], z[i]) for i in range(4)]

    for k in range(3, N):
        y[k + 1] = y[k] + (h / 24) * (55*F[k] - 59 *
                                      F[k-1] + 37*F[k-2] - 9*F[k-3])
        z[k + 1] = z[k] + (h / 24) * (55*G[k] - 59 *
                                      G[k-1] + 37*G[k-2] - 9*G[k-3])

        F.append(f(x[k + 1], y[k + 1], z[k + 1]))
        G.append(g(x[k + 1], y[k + 1], z[k + 1]))

    return x, y, z


# --- Основной блок расчетов ---
a, b = 0.0, 1.0
y0, z0 = 1.0, 1.0
h = 0.1

# Расчет с шагом h = 0.1
x_h, y_eu_h, _ = euler(a, b, y0, z0, h)
_,   y_rk_h, _ = rk4(a, b, y0, z0, h)
_,   y_ad_h, _ = adams4(a, b, y0, z0, h)

# Расчет с шагом 2h = 0.2 для оценки погрешности по Рунге-Ромбергу
_, y_eu_2h, _ = euler(a, b, y0, z0, 2*h)
_, y_rk_2h, _ = rk4(a, b, y0, z0, 2*h)
_, y_ad_2h, _ = adams4(a, b, y0, z0, 2*h)

# Вывод таблицы результатов
print(f"{'x':^5} | {'y_точн':^10} | {'Эйлер':^10} | {'Рунге-Кутта':^11} | {'Адамс':^10}")
print("-" * 58)
for k in range(len(x_h)):
    yt = exact_y(x_h[k])
    print(
        f"{x_h[k]:5.1f} | {yt:10.6f} | {y_eu_h[k]:10.6f} | {y_rk_h[k]:11.6f} | {y_ad_h[k]:10.6f}")

# Оценка погрешности в узлах с шагом 2h (k = 0, 2, 4, 6, 8, 10)
print("\n--- Максимальная погрешность на отрезке [0, 1] ---")

# 1. Истинная погрешность |y_точн - y_h|
err_exact_eu = max(abs(exact_y(x_h[k]) - y_eu_h[k]) for k in range(len(x_h)))
err_exact_rk = max(abs(exact_y(x_h[k]) - y_rk_h[k]) for k in range(len(x_h)))
err_exact_ad = max(abs(exact_y(x_h[k]) - y_ad_h[k]) for k in range(len(x_h)))

# 2. Погрешность по Рунге-Ромбергу: |y^h - y^{2h}| / (2^p - 1)
# Для Эйлера p = 1 (делитель 2^1 - 1 = 1), для РК4 и Адамса p = 4 (делитель 2^4 - 1 = 15)
err_rr_eu = max(abs(y_eu_h[2*i] - y_eu_2h[i]) / (2**1 - 1)
                for i in range(len(y_eu_2h)))
err_rr_rk = max(abs(y_rk_h[2*i] - y_rk_2h[i]) / (2**4 - 1)
                for i in range(len(y_rk_2h)))
err_rr_ad = max(abs(y_ad_h[2*i] - y_ad_2h[i]) / (2**4 - 1)
                for i in range(len(y_ad_2h)))

print(
    f"Метод Эйлера (p=1):       Истинная = {err_exact_eu:.2e} | Рунге-Ромберг = {err_rr_eu:.2e}")
print(
    f"Метод Рунге-Кутты (p=4):  Истинная = {err_exact_rk:.2e} | Рунге-Ромберг = {err_rr_rk:.2e}")
print(
    f"Метод Адамса (p=4):       Истинная = {err_exact_ad:.2e} | Рунге-Ромберг = {err_rr_ad:.2e}")
