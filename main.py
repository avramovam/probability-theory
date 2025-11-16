"""
===============================================================================
РАСЧЕТНО-ГРАФИЧЕСКАЯ РАБОТА ПО ТЕОРИИ ВЕРОЯТНОСТЕЙ
Вариант 4, ИСУ: 464926, Аврамов Андрей, Университет ИТМО
===============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom, poisson
import seaborn as sns


# =============================================================================
# НАСТРОЙКИ И ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def setup_plotting():
    """Настройка параметров графиков"""
    plt.rcParams['font.size'] = 12
    sns.set_style("whitegrid")
    print("=" * 70)
    print("РАСЧЕТНО-ГРАФИЧЕСКАЯ РАБОТА ПО ТЕОРИИ ВЕРОЯТНОСТЕЙ")
    print("Вариант 4, ИСУ: 464926, Аврамов Андрей")
    print("Университет ИТМО")
    print("=" * 70)


# =============================================================================
# ЗАДАЧА 1: МОНТЕ-КАРЛО - БРОСАНИЕ МОНЕТЫ
# =============================================================================

def task1_monte_carlo_coin():
    """Задача 1: Моделирование бросания монеты и проверка закона больших чисел"""

    # Параметры
    variant = 4
    N = 50000 + 1000 * variant  # 54000 испытаний
    n0 = 20 + 10 * (variant % 20)  # 60 испытаний для начального участка
    p_theoretical = 0.5  # Теоретическая вероятность

    print("\n" + "=" * 60)
    print("ЗАДАЧА 1: МОНТЕ-КАРЛО - БРОСАНИЕ МОНЕТЫ")
    print("=" * 60)
    print(f"Количество испытаний: {N}")
    print(f"Начальный участок: {n0} испытаний")
    print(f"Теоретическая вероятность: {p_theoretical}")

    # Генерация случайных бросков монеты
    np.random.seed(464926)  # Для воспроизводимости
    results = np.random.randint(0, 2, N)

    # Вычисление относительной частоты
    relative_frequency = np.cumsum(results) / np.arange(1, N + 1)

    # Построение графиков
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # График 1: Полная траектория
    ax1.plot(relative_frequency, linewidth=0.5, alpha=0.7, color='blue')
    ax1.axhline(y=p_theoretical, color='red', linestyle='--',
                label='Теоретическая вероятность', linewidth=2)
    ax1.set_xlabel('Номер испытания')
    ax1.set_ylabel('Относительная частота')
    ax1.set_title('Полная траектория (54000 испытаний)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # График 2: Начальный участок
    ax2.plot(relative_frequency[:n0], linewidth=2, marker='o',
             markersize=4, color='green')
    ax2.axhline(y=p_theoretical, color='red', linestyle='--',
                label='Теоретическая вероятность', linewidth=2)
    ax2.set_xlabel('Номер испытания')
    ax2.set_ylabel('Относительная частота')
    ax2.set_title(f'Начальный участок ({n0} испытаний)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('monte_carlo_coin.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Статистический анализ
    final_freq = relative_frequency[-1]
    deviation = abs(final_freq - p_theoretical)
    relative_error = (deviation / p_theoretical) * 100

    print(f"\nРЕЗУЛЬТАТЫ:")
    print(f"Финальная относительная частота: {final_freq:.6f}")
    print(f"Теоретическая вероятность: {p_theoretical:.6f}")
    print(f"Абсолютное отклонение: {deviation:.6f}")
    print(f"Относительная ошибка: {relative_error:.4f}%")

    # Анализ сходимости
    convergence_threshold = 0.01
    convergence_point = np.argmax(np.abs(relative_frequency - p_theoretical) < convergence_threshold)
    print(f"Сходимость к {convergence_threshold} достигнута на испытании: {convergence_point}")

    return final_freq, deviation


# =============================================================================
# ЗАДАЧА 2: ФОРМУЛА БАЙЕСА
# =============================================================================

def task2_bayes_formula():
    """Задача 2: Моделирование медицинского тестирования и проверка формулы Байеса"""

    # Параметры
    variant = 4
    p_disease = 0.01 + 0.001 * variant  # 0.014
    sensitivity = 0.9  # P(положительный | болен)
    specificity = 0.95  # P(отрицательный | здоров)
    M = 100000  # Количество пациентов

    print("\n" + "=" * 60)
    print("ЗАДАЧА 2: ФОРМУЛА БАЙЕСА")
    print("=" * 60)
    print(f"Вероятность заболевания: {p_disease}")
    print(f"Чувствительность теста: {sensitivity}")
    print(f"Специфичность теста: {specificity}")
    print(f"Количество пациентов: {M}")

    # Теоретический расчет по формуле Байеса
    numerator = sensitivity * p_disease
    denominator = sensitivity * p_disease + (1 - specificity) * (1 - p_disease)
    P_sick_plus_theoretical = numerator / denominator

    print(f"\nТЕОРЕТИЧЕСКИЙ РАСЧЕТ:")
    print(f"P(болен|+) = ({sensitivity} × {p_disease}) / "
          f"({sensitivity} × {p_disease} + (1 - {specificity}) × (1 - {p_disease}))")
    print(f"P(болен|+) = {P_sick_plus_theoretical:.6f}")

    # Моделирование
    np.random.seed(464926)

    # Генерация больных/здоровых пациентов
    has_disease = np.random.rand(M) < p_disease

    # Генерация результатов тестов
    test_positive = np.zeros(M, dtype=bool)

    # Для больных пациентов
    sick_mask = has_disease == True
    num_sick = sick_mask.sum()
    test_positive[sick_mask] = np.random.rand(num_sick) < sensitivity

    # Для здоровых пациентов
    healthy_mask = has_disease == False
    num_healthy = healthy_mask.sum()
    test_positive[healthy_mask] = np.random.rand(num_healthy) < (1 - specificity)

    # Статистика
    sick_and_positive = np.sum(has_disease & test_positive)
    healthy_and_positive = np.sum(~has_disease & test_positive)
    total_positive = np.sum(test_positive)
    total_sick = np.sum(has_disease)
    total_healthy = M - total_sick

    # Эмпирическая вероятность
    P_sick_plus_empirical = sick_and_positive / total_positive if total_positive > 0 else 0

    # Визуализация результатов
    categories = ['Больные', 'Здоровые']
    positive_counts = [sick_and_positive, healthy_and_positive]
    negative_counts = [total_sick - sick_and_positive, total_healthy - healthy_and_positive]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Круговая диаграмма
    ax1.pie([total_sick, total_healthy], labels=categories, autopct='%1.1f%%',
            colors=['lightcoral', 'lightblue'])
    ax1.set_title('Распределение пациентов по состоянию здоровья')

    # Столбчатая диаграмма
    x = np.arange(len(categories))
    width = 0.35

    ax2.bar(x - width / 2, positive_counts, width, label='Положительный тест',
            color='lightcoral', alpha=0.8)
    ax2.bar(x + width / 2, negative_counts, width, label='Отрицательный тест',
            color='lightblue', alpha=0.8)

    ax2.set_xlabel('Группа пациентов')
    ax2.set_ylabel('Количество')
    ax2.set_title('Результаты тестирования по группам')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('bayes_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Вывод результатов
    print(f"\nРЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ:")
    print(f"Всего пациентов: {M}")
    print(f"Больных: {total_sick} ({total_sick / M * 100:.2f}%)")
    print(f"Здоровых: {total_healthy} ({total_healthy / M * 100:.2f}%)")
    print(f"Всего положительных тестов: {total_positive}")
    print(f"Больных с положительным тестом: {sick_and_positive}")
    print(f"Здоровых с положительным тестом: {healthy_and_positive}")
    print(f"Эмпирическая P(болен|+): {P_sick_plus_empirical:.6f}")
    print(f"Отклонение от теоретического: {abs(P_sick_plus_empirical - P_sick_plus_theoretical):.6f}")

    return P_sick_plus_theoretical, P_sick_plus_empirical


# =============================================================================
# ЗАДАЧА 3: СХЕМА БЕРНУЛЛИ И АППРОКСИМАЦИЯ ПУАССОНА
# =============================================================================

def task3_binomial_poisson():
    """Задача 3: Сравнение биномиального распределения и аппроксимации Пуассона"""

    # Параметры
    variant = 4
    n = 20 + (variant % 30)  # 24 испытания
    p = 0.05 + 0.01 * (variant % 10)  # 0.09 вероятность успеха
    lambda_poisson = n * p  # 2.16 параметр Пуассона
    num_series = 10000  # Количество серий

    print("\n" + "=" * 60)
    print("ЗАДАЧА 3: СХЕМА БЕРНУЛЛИ И АППРОКСИМАЦИЯ ПУАССОНА")
    print("=" * 60)
    print(f"Испытаний в серии: {n}")
    print(f"Вероятность успеха: {p}")
    print(f"Параметр Пуассона λ = np = {lambda_poisson:.4f}")
    print(f"Количество серий: {num_series}")

    # Проверка условий применимости аппроксимации Пуассона
    print(f"\nУСЛОВИЯ АППРОКСИМАЦИИ ПУАССОНА:")
    conditions = [
        (f"n = {n} {'≥ 20' if n >= 20 else '< 20'}", n >= 20),
        (f"p = {p} {'≤ 0.1' if p <= 0.1 else '> 0.1'}", p <= 0.1),
        (f"λ = {lambda_poisson:.2f} {'≤ 10' if lambda_poisson <= 10 else '> 10'}", lambda_poisson <= 10)
    ]

    for condition, satisfied in conditions:
        status = "ВЫПОЛНЕНО" if satisfied else "НЕ ВЫПОЛНЕНО"
        print(f"{condition} - {status}")

    # Моделирование
    np.random.seed(464926)
    successes = np.random.binomial(n, p, num_series)

    # Теоретические распределения
    k_values = np.arange(0, n + 1)
    binomial_probs = binom.pmf(k_values, n, p)
    poisson_probs = poisson.pmf(k_values, lambda_poisson)

    # Построение графиков
    plt.figure(figsize=(14, 10))

    # График 1: Сравнение распределений
    plt.subplot(2, 2, 1)
    hist_values, bins, patches = plt.hist(successes, bins=np.arange(-0.5, n + 1.5, 1),
                                          density=True, alpha=0.7, label='Эксперимент',
                                          color='lightblue', edgecolor='black')

    plt.plot(k_values, binomial_probs, 'ro-', label='Биномиальное',
             markersize=6, linewidth=2)
    plt.plot(k_values, poisson_probs, 'g^--', label='Пуассон',
             markersize=6, linewidth=2)

    plt.xlabel('Число успехов')
    plt.ylabel('Вероятность')
    plt.title('Сравнение распределений')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # График 2: Отклонения
    plt.subplot(2, 2, 2)
    deviations_binomial = hist_values - binomial_probs[:len(hist_values)]
    deviations_poisson = hist_values - poisson_probs[:len(hist_values)]

    x_pos = bins[:-1] + 0.5
    plt.bar(x_pos - 0.2, deviations_binomial, width=0.4,
            alpha=0.7, label='Отклонение от биномиального')
    plt.bar(x_pos + 0.2, deviations_poisson, width=0.4,
            alpha=0.7, label='Отклонение от Пуассона')

    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Число успехов')
    plt.ylabel('Отклонение')
    plt.title('Отклонения эксперимента от теоретических распределений')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # График 3: Распределение успехов
    plt.subplot(2, 2, 3)
    success_counts = np.bincount(successes, minlength=n + 1)
    plt.bar(range(len(success_counts)), success_counts, color='orange', alpha=0.7)
    plt.xlabel('Число успехов')
    plt.ylabel('Частота')
    plt.title('Распределение числа успехов по сериям')
    plt.grid(True, alpha=0.3)

    # График 4: Кумулятивные распределения
    plt.subplot(2, 2, 4)
    empirical_cdf = np.cumsum(hist_values)
    binomial_cdf = np.cumsum(binomial_probs[:len(hist_values)])
    poisson_cdf = np.cumsum(poisson_probs[:len(hist_values)])

    plt.plot(bins[:-1] + 0.5, empirical_cdf, 'b-', label='Эксперимент', linewidth=2)
    plt.plot(k_values[:len(hist_values)], binomial_cdf, 'r--', label='Биномиальное', linewidth=2)
    plt.plot(k_values[:len(hist_values)], poisson_cdf, 'g:', label='Пуассон', linewidth=2)

    plt.xlabel('Число успехов')
    plt.ylabel('Кумулятивная вероятность')
    plt.title('Кумулятивные функции распределения')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('binomial_poisson.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Статистический анализ
    mean_successes = np.mean(successes)
    var_successes = np.var(successes)
    most_frequent = np.argmax(np.bincount(successes))

    max_dev_binomial = np.max(np.abs(deviations_binomial))
    max_dev_poisson = np.max(np.abs(deviations_poisson))

    rmse_binomial = np.sqrt(np.mean(deviations_binomial ** 2))
    rmse_poisson = np.sqrt(np.mean(deviations_poisson ** 2))

    print(f"\nСТАТИСТИЧЕСКИЙ АНАЛИЗ:")
    print(f"Среднее число успехов: {mean_successes:.4f} (теоретическое: {n * p:.4f})")
    print(f"Дисперсия: {var_successes:.4f} (теоретическая: {n * p * (1 - p):.4f})")
    print(f"Наиболее частое число успехов: {most_frequent}")
    print(f"Макс. отклонение от биномиального: {max_dev_binomial:.6f}")
    print(f"Макс. отклонение от Пуассона: {max_dev_poisson:.6f}")
    print(f"СКО отклонение от биномиального: {rmse_binomial:.6f}")
    print(f"СКО отклонение от Пуассона: {rmse_poisson:.6f}")

    return max_dev_binomial, max_dev_poisson


# =============================================================================
# ЗАДАЧА 4: ИГЛА БЮФФОНА
# =============================================================================

def task4_buffon_needle():
    """Задача 4: Моделирование задачи Бюффона для приближения числа π"""

    # Параметры
    variant = 4
    d = 4  # Расстояние между линиями
    l = 2 + (variant % 3)  # 3 - длина иглы
    T = 100000  # Количество бросков

    print("\n" + "=" * 60)
    print("ЗАДАЧА 4: ИГЛА БЮФФОНА")
    print("=" * 60)
    print(f"Расстояние между линиями: {d}")
    print(f"Длина иглы: {l}")
    print(f"Количество бросков: {T}")

    # Теоретическая вероятность
    P_theoretical = (2 * l) / (np.pi * d)
    print(f"\nТЕОРЕТИЧЕСКАЯ ВЕРОЯТНОСТЬ:")
    print(f"P = 2l / (πd) = {P_theoretical:.6f}")

    # Моделирование
    np.random.seed(464926)

    # Случайное положение центра и угол
    center_positions = np.random.uniform(0, d, T)
    angles = np.random.uniform(0, np.pi, T)

    # Расстояние до ближайшей линии
    distance_to_line = np.minimum(center_positions, d - center_positions)

    # Проекция иглы
    projection = (l / 2) * np.sin(angles)

    # Определение пересечений
    intersections = projection > distance_to_line

    # Эмпирическая вероятность
    P_empirical = np.mean(intersections)

    # Приближение числа π
    pi_approx = (2 * l) / (d * P_empirical)

    # Анализ сходимости
    cumulative_intersections = np.cumsum(intersections)
    trial_numbers = np.arange(1, T + 1)
    cumulative_prob = cumulative_intersections / trial_numbers

    # Безопасное вычисление π
    cumulative_pi = np.zeros(T)
    for i in range(T):
        if cumulative_prob[i] > 0:
            cumulative_pi[i] = (2 * l) / (d * cumulative_prob[i])
        else:
            cumulative_pi[i] = 0

    # Начало графиков с первого пересечения
    start_index = np.argmax(cumulative_prob > 0)
    x_values = np.arange(start_index, T)
    y_values = cumulative_pi[start_index:]
    prob_values = cumulative_prob[start_index:]

    # Построение графиков
    plt.figure(figsize=(15, 10))

    # График 1: Сходимость π
    plt.subplot(2, 2, 1)
    plt.plot(x_values, y_values, linewidth=1, alpha=0.8, color='blue')
    plt.axhline(y=np.pi, color='red', linestyle='--', label='Истинное π', linewidth=2)
    plt.xlabel('Номер броска')
    plt.ylabel('Приближённое значение π')
    plt.title('Сходимость приближения числа π')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(2.5, 4.0)

    # График 2: Сходимость вероятности
    plt.subplot(2, 2, 2)
    plt.plot(x_values, prob_values, linewidth=1, alpha=0.8, color='green')
    plt.axhline(y=P_theoretical, color='red', linestyle='--',
                label='Теоретическая вероятность', linewidth=2)
    plt.xlabel('Номер броска')
    plt.ylabel('Вероятность пересечения')
    plt.title('Сходимость вероятности пересечения')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # График 3: Распределение положений
    plt.subplot(2, 2, 3)
    plt.hist(center_positions, bins=50, alpha=0.7, color='orange', edgecolor='black')
    plt.axvline(x=d / 2, color='red', linestyle='--', label='Середина между линиями', linewidth=2)
    plt.xlabel('Положение центра иглы')
    plt.ylabel('Частота')
    plt.title('Распределение положений центра иглы')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # График 4: Распределение углов
    plt.subplot(2, 2, 4)
    plt.hist(angles, bins=50, alpha=0.7, color='purple', edgecolor='black')
    plt.xlabel('Угол (радианы)')
    plt.ylabel('Частота')
    plt.title('Распределение углов броска')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('buffon_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Детальная статистика
    total_intersections = np.sum(intersections)
    final_pi_estimate = cumulative_pi[-1]
    absolute_error = abs(pi_approx - np.pi)
    relative_error = absolute_error / np.pi * 100

    # Анализ сходимости по сегментам
    segments = [1000, 5000, 10000, 50000, T]
    segment_results = []

    for segment in segments:
        if segment <= T:
            seg_intersections = np.sum(intersections[:segment])
            seg_prob = seg_intersections / segment
            seg_pi = (2 * l) / (d * seg_prob) if seg_prob > 0 else 0
            segment_results.append((segment, seg_pi, abs(seg_pi - np.pi)))

    print(f"\nРЕЗУЛЬТАТЫ МОДЕЛИРОВАНИЯ:")
    print(f"Теоретическая вероятность: {P_theoretical:.6f}")
    print(f"Эмпирическая вероятность: {P_empirical:.6f}")
    print(f"Истинное π: {np.pi:.6f}")
    print(f"Приближённое π: {pi_approx:.6f}")
    print(f"Абсолютная ошибка: {absolute_error:.6f}")
    print(f"Относительная ошибка: {relative_error:.4f}%")
    print(f"Пересечений: {total_intersections} из {T}")
    print(f"Доля пересечений: {total_intersections / T:.6f}")

    print(f"\nАНАЛИЗ СХОДИМОСТИ:")
    print("Бросков   | Приближение π | Ошибка")
    print("-" * 35)
    for segment, pi_est, error in segment_results:
        print(f"{segment:7d} | {pi_est:11.6f} | {error:.6f}")

    return pi_approx, absolute_error


# =============================================================================
# ОСНОВНАЯ ПРОГРАММА
# =============================================================================

def main():
    """Основная функция программы"""
    setup_plotting()

    # Выполнение всех задач
    print("Запуск всех задач...")

    # Задача 1
    final_freq1, deviation1 = task1_monte_carlo_coin()

    # Задача 2
    P_theoretical2, P_empirical2 = task2_bayes_formula()

    # Задача 3
    dev_binomial3, dev_poisson3 = task3_binomial_poisson()

    # Задача 4
    pi_approx4, error4 = task4_buffon_needle()

    # Сводные результаты
    print_summary(deviation1, P_theoretical2, P_empirical2,
                  dev_binomial3, dev_poisson3, error4)


def print_summary(dev1, P_th2, P_emp2, dev_bin3, dev_pois3, err4):
    """Вывод сводных результатов всех задач"""
    print("\n" + "=" * 70)
    print("СВОДНЫЕ РЕЗУЛЬТАТЫ ВСЕХ ЗАДАЧ")
    print("=" * 70)

    print(f"\nЗАДАЧА 1 - Закон больших чисел:")
    print(f"  Отклонение относительной частоты: {dev1:.6f}")

    print(f"\nЗАДАЧА 2 - Формула Байеса:")
    print(f"  Теоретическая P(болен|+): {P_th2:.6f}")
    print(f"  Эмпирическая P(болен|+): {P_emp2:.6f}")
    print(f"  Отклонение: {abs(P_emp2 - P_th2):.6f}")

    print(f"\nЗАДАЧА 3 - Аппроксимация Пуассона:")
    print(f"  Отклонение от биномиального: {dev_bin3:.6f}")
    print(f"  Отклонение от Пуассона: {dev_pois3:.6f}")

    print(f"\nЗАДАЧА 4 - Игла Бюффона:")
    print(f"  Ошибка приближения π: {err4:.6f}")
    print(f"  Относительная ошибка: {err4 / np.pi * 100:.4f}%")

    # Расчет средней точности
    average_error = (dev1 + abs(P_emp2 - P_th2) +
                     (dev_bin3 + dev_pois3) / 2 + err4) / 4
    accuracy = 1 - average_error

    print(f"\nОБЩИЕ РЕЗУЛЬТАТЫ:")
    print(f"Средняя ошибка моделирования: {average_error:.6f}")
    print(f"Общая точность: {accuracy:.6f} ({accuracy * 100:.4f}%)")

    print(f"\nСозданные графики:")
    print("- monte_carlo_coin.png")
    print("- bayes_analysis.png")
    print("- binomial_poisson.png")
    print("- buffon_convergence.png")

    print("\n" + "=" * 70)
    print("ВЫЧИСЛЕНИЯ УСПЕШНО ЗАВЕРШЕНЫ!")
    print("=" * 70)


if __name__ == "__main__":
    main()