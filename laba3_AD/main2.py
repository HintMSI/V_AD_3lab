import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve

data = np.loadtxt('data2.csv', delimiter=';', encoding='utf-8-sig')
x_data = data[:, 0]  # первый столбец - скидка
y_data = data[:, 1]  # второй столбец - прибыль


# Функция для вычисления RSS
def calculate_rss(y_true, y_pred):
    return np.sum((y_true - y_pred)**2)

print("\n" + "=" * 50)
print("ПОЛИНОМ 2-Й СТЕПЕНИ")

# Выбираем 3 точки: начало, середина, конец
n_points = len(x_data)
indices_2 = [0, n_points//2, -1]
x_selected_2 = x_data[indices_2]
y_selected_2 = y_data[indices_2]

print("Выбранные точки для полинома 2-й степени:")
for i, (x, y) in enumerate(zip(x_selected_2, y_selected_2)):
    print(f"Точка {i+1}: x = {x:.1f}, y = {y:.6f}")

# Формируем систему уравнений для полинома 2-й степени: f(x) = a*x^2 + b*x + c
A_2 = np.column_stack([x_selected_2**2, x_selected_2, np.ones(3)])
print(f"\nМатрица коэффициентов A:\n{A_2}")
print(f"Вектор правой части b: {y_selected_2}")

# Решаем систему
coefficients_2 = solve(A_2, y_selected_2)
a2, b2, c2 = coefficients_2
print(f"\nКоэффициенты полинома 2-й степени:")
print(f"a = {a2:.6f}, b = {b2:.6f}, c = {c2:.6f}")

# Вычисляем значения полинома
y_poly_2 = a2 * x_data**2 + b2 * x_data + c2

# Вычисляем RSS
rss_2 = calculate_rss(y_data, y_poly_2)
print(f"RSS для полинома 2-й степени: {rss_2:.6f}")

print("\n" + "=" * 50)
print("ПОЛИНОМ 3-Й СТЕПЕНИ")

# Выбираем 4 точки равномерно распределенные
indices_3 = [0, n_points//3, 2*n_points//3, -1]
x_selected_3 = x_data[indices_3]
y_selected_3 = y_data[indices_3]

print("Выбранные точки для полинома 3-й степени:")
for i, (x, y) in enumerate(zip(x_selected_3, y_selected_3)):
    print(f"Точка {i+1}: x = {x:.1f}, y = {y:.6f}")

# Формируем систему уравнений для полинома 3-й степени: f(x) = a*x^3 + b*x^2 + c*x + d
A_3 = np.column_stack([x_selected_3**3, x_selected_3**2, x_selected_3, np.ones(4)])
print(f"\nМатрица коэффициентов A:\n{A_3}")
print(f"Вектор правой части b: {y_selected_3}")

# Решаем систему
coefficients_3 = solve(A_3, y_selected_3)
a3, b3, c3, d3 = coefficients_3
print(f"\nКоэффициенты полинома 3-й степени:")
print(f"a = {a3:.6f}, b = {b3:.6f}, c = {c3:.6f}, d = {d3:.6f}")

# Вычисляем значения полинома
y_poly_3 = a3 * x_data**3 + b3 * x_data**2 + c3 * x_data + d3

# Вычисляем RSS
rss_3 = calculate_rss(y_data, y_poly_3)
print(f"RSS для полинома 3-й степени: {rss_3:.6f}")

# Построение графиков
plt.figure(figsize=(12, 8))

# Исходные данные
plt.scatter(x_data, y_data, color='blue', label='Исходные данные', alpha=0.7, s=50)

# Полином 2-й степени
plt.plot(x_data, y_poly_2, color='red', linewidth=2, label=f'Полином 2-й степени (RSS={rss_2:.2f})')

# Полином 3-й степени
plt.plot(x_data, y_poly_3, color='green', linewidth=2, label=f'Полином 3-й степени (RSS={rss_3:.2f})')

plt.xlabel('Скидка (%)')
plt.ylabel('Прибыль')
plt.title('Зависимость прибыли от скидки')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Сравнение RSS и выбор лучшей модели
print("\n" + "=" * 50)
print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
print(f"RSS полинома 2-й степени: {rss_2:.6f}")
print(f"RSS полинома 3-й степени: {rss_3:.6f}")

if rss_2 < rss_3:
    best_poly = "2-й степени"
    best_coeff = coefficients_2
    best_rss = rss_2
    best_degree = 2
else:
    best_poly = "3-й степени"
    best_coeff = coefficients_3
    best_rss = rss_3
    best_degree = 3

print(f"\nЛучшая модель: полином {best_poly} (RSS = {best_rss:.6f})")

# Прогноз для лучшей модели
print("\n" + "=" * 50)
print("ПРОГНОЗ ДЛЯ ЛУЧШЕЙ МОДЕЛИ")

# Функция для вычисления значения полинома
def poly_value(x, coeff, degree):
    if degree == 2:
        a, b, c = coeff
        return a*x**2 + b*x + c
    else:  # degree == 3
        a, b, c, d = coeff
        return a*x**3 + b*x**2 + c*x + d

# Прогноз для x = 6 и x = 8
x_pred_6 = 6.0
x_pred_8 = 8.0

profit_6 = poly_value(x_pred_6, best_coeff, best_degree)
profit_8 = poly_value(x_pred_8, best_coeff, best_degree)

print(f"Ожидаемая прибыль при скидке {x_pred_6}%: {profit_6:.6f}")
print(f"Ожидаемая прибыль при скидке {x_pred_8}%: {profit_8:.6f}")

