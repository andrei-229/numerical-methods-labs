import numpy as np
import matplotlib.pyplot as plt

# Параметр системы
a = 3.0

# 1. Функции для метода простой итерации (в виде x = phi(x))
def phi1(x1, x2):
    return 1 + np.cos(x2)

def phi2(x1, x2):
    return a + np.log10(x1 + 1)

# 2. Функции для метода Ньютона (в виде F(x) = 0)
def F(x):
    x1, x2 = x[0], x[1]
    return np.array([
        x1 - np.cos(x2) - 1,
        x2 - np.log10(x1 + 1) - a
    ])

def jacobian(x):
    x1, x2 = x[0], x[1]
    return np.array([
        [1.0, np.sin(x2)],
        [-1.0 / ((x1 + 1) * np.log(10)), 1.0]
    ])

# --- Метод простой итерации ---
def simple_iteration(x0, tol=1e-6, max_iter=100):
    x1, x2 = x0[0], x0[1]
    errors = []
    
    for i in range(max_iter):
        x1_new = phi1(x1, x2)
        x2_new = phi2(x1, x2)
        
        # Погрешность как евклидово расстояние между итерациями
        err = np.sqrt((x1_new - x1)**2 + (x2_new - x2)**2)
        errors.append(err)
        
        x1, x2 = x1_new, x2_new
        if err < tol:
            break
            
    return np.array([x1, x2]), errors

# --- Метод Ньютона ---
def newton_method(x0, tol=1e-6, max_iter=100):
    x = np.array(x0, dtype=float)
    errors = []
    
    for i in range(max_iter):
        fx = F(x)
        j = jacobian(x)
        
        # Решаем линейную систему J * delta_x = -F(x)
        delta_x = np.linalg.solve(j, -fx)
        x_new = x + delta_x
        
        err = np.linalg.norm(delta_x)
        errors.append(err)
        
        x = x_new
        if err < tol:
            break
            
    return x, errors

# --- Основной блок выполнения ---
x0 = [0.5, 3.0] # Начальное приближение
tol = 1e-10     # Высокая точность для наглядности анализа погрешности

sol_si, err_si = simple_iteration(x0, tol)
sol_n, err_n = newton_method(x0, tol)

print("=== РЕЗУЛЬТАТЫ ВЫЧИСЛЕНИЙ ===")
print(f"Начальное приближение: x1 = {x0[0]}, x2 = {x0[1]}\n")
print(f"Метод простой итерации (за {len(err_si)} итераций):")
print(f"  x1 = {sol_si[0]:.10f}, x2 = {sol_si[1]:.10f}")
print(f"Метод Ньютона (за {len(err_n)} итераций):")
print(f"  x1 = {sol_n[0]:.10f}, x2 = {sol_n[1]:.10f}\n")

# --- Визуализация анализа погрешности ---
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(err_si) + 1), err_si, 'o-', label='Метод простой итерации')
plt.plot(range(1, len(err_n) + 1), err_n, 's-', label='Метод Ньютона')
plt.yscale('log') # Логарифмический масштаб для наглядности скорости сходимости
plt.xlabel('Количество итераций')
plt.ylabel('Погрешность (log масштаб)')
plt.title('Зависимость погрешности вычислений от количества итераций')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.show()
