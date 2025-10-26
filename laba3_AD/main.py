import numpy as np

def load_data_safe():
    try:
        with open('global-electricity-consumption.csv', 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()

        # Пропускаем заголовок и обрабатываем данные
        countries = []
        consumption_values = []

        for line in lines[1:]:  # пропускаем заголовок
            parts = line.strip().split(',')
            country = parts[0].strip()
            countries.append(country)

            # Обрабатываем числовые значения
            values = []
            for val in parts[1:]:
                try:
                    # Заменяем '--' и другие нечисловые значения на NaN
                    if val.strip() in ['--', '', 'NaN', 'nan']:
                        values.append(np.nan)
                    else:
                        values.append(float(val))
                except ValueError:
                    values.append(np.nan)

            consumption_values.append(values)

        # Аналогично для файла производства
        with open('global-electricity-generation.csv', 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()

        production_values = []

        for line in lines[1:]:  # пропускаем заголовок
            parts = line.strip().split(',')
            values = []
            for val in parts[1:]:
                try:
                    if val.strip() in ['--', '', 'NaN', 'nan']:
                        values.append(np.nan)
                    else:
                        values.append(float(val))
                except ValueError:
                    values.append(np.nan)

            production_values.append(values)

        return (np.array(countries),
                np.array(production_values, dtype=float),
                np.array(consumption_values, dtype=float))

    except Exception as e:
        print(f"Ошибка при загрузке данных: {e}")
        return None, None, None


# Загрузка данных
countries, production_values, consumption_values = load_data_safe()

if countries is not None:
    print("Данные успешно загружены!")
    print(f"Форма массива производства: {production_values.shape}")
    print(f"Форма массива потребления: {consumption_values.shape}")
    print(f"Количество стран: {len(countries)}")
    print(f"Годы: 1992-2021 ({consumption_values.shape[1]} лет)")

    # Выведем первые 5 стран для проверки
    print("\nПервые 5 стран:")
    for i in range(5):
        print(f"{countries[i]}")
else:
    print("Не удалось загрузить данные")
    exit()

# 2. Среднее производство и потребление за последние 5 лет
last_5_years_production = np.nanmean(production_values[:, -5:], axis=1)
last_5_years_consumption = np.nanmean(consumption_values[:, -5:], axis=1)

print(f"\n2. Среднее производство и потребление за последние 5 лет")
print("Пример для первых 25 стран:")
print("Страна | Производство | Потребление")
print("-" * 50)
for i in range(min(25,len(countries))):
    prod = last_5_years_production[i]
    cons = last_5_years_consumption[i]
    print(f"{countries[i]:<20} | {prod:>8.2f} | {cons:>8.2f}")

print(f"\n{'=' * 60}")
print("3 задания")

# 3.1 Суммарное потребление за каждый год
total_consumption_per_year = np.nansum(consumption_values, axis=0)
years = np.arange(1992, 1992 + consumption_values.shape[1])

print(f"\n3.1 Суммарное потребление по годам (млрд. кВт•ч):")
for i, (year, consumption) in enumerate(zip(years, total_consumption_per_year)):
    print(f"{year}: {consumption:>10.2f}")

# 3.2 Максимальное производство одной страной за один год
max_production = np.nanmax(production_values)

print(f"\n3.2 Максимальное производство одной страной за один год:")
print(f"{max_production:.2f} млрд. кВт•ч")

# 3.3 Страны с производством >500 млрд. кВт•ч в среднем за последние 5 лет
high_production_mask = last_5_years_production > 500
#берется буллев массив и там,где значения >500,то выводится True,иначе - False
high_production_countries = countries[high_production_mask]
#тут применяется маска,тоесть берется массив countries(все страны) и применяется фильтр high_production_mask
#в итоге вернуться те эл-ты,которые в булевом массиве были True
# тут вернуться страны
high_production_values = last_5_years_production[high_production_mask]
#тут вернуться значения производства электроэнергии этих стран

print(f"\n3.3 Страны с производством >500 млрд. кВт•ч:")
print(f"Количество стран: {len(high_production_countries)}")
for country, production in zip(high_production_countries, high_production_values):
    print(f"  {country}: {production:.2f} млрд. кВт•ч")

# 3.4 10% стран с наибольшим потреблением
quantile_90 = np.nanquantile(last_5_years_consumption, 0.9)
#взяли квантиль 0.9 ,тк значения,которые будут лежать выше или равны как раз отберут 10% стран с наиб. потреб.
top_10_percent_mask = last_5_years_consumption >= quantile_90
top_10_percent_consumption = countries[top_10_percent_mask]
top_10_consumption_values = last_5_years_consumption[top_10_percent_mask]

print(f"\n3.4 10% стран с наибольшим ежегодным потреблением:")
print(f"Пороговое значение: {quantile_90:.2f} млрд. кВт•ч")
print(f"Количество стран: {len(top_10_percent_consumption)}")
for country, consumption in zip(top_10_percent_consumption, top_10_consumption_values):
    print(f"  {country}: {consumption:.2f} млрд. кВт•ч")

# 3.5 Страны с увеличением производства >10 раз с 1992 по 2021
production_1992 = production_values[:, 0]
production_2021 = production_values[:, -1]

# Избегаем деления на ноль и обрабатываем NaN
with np.errstate(divide='ignore', invalid='ignore'): #для временного отключения ошибок питона для деления на 0
    increase_ratio = np.where(production_1992 > 0, production_2021 / production_1992, np.nan)

high_increase_mask = increase_ratio > 10
high_increase_countries = countries[high_increase_mask]
high_increase_ratios = increase_ratio[high_increase_mask]

print(f"\n3.5 Страны с увеличением производства >10 раз (1992-2021):")
print(f"Количество стран: {len(high_increase_countries)}")
for country, ratio in zip(high_increase_countries, high_increase_ratios):
    print(f"  {country}: увеличение в {ratio:.2f} раз")

# 3.6 Страны с суммарным потреблением >100 млрд. кВт•ч и дефицитом
total_consumption_all_years = np.nansum(consumption_values, axis=1)
total_production_all_years = np.nansum(production_values, axis=1)

deficit_mask = (total_consumption_all_years > 100) & (total_production_all_years < total_consumption_all_years)
deficit_countries = countries[deficit_mask]
deficit_consumption = total_consumption_all_years[deficit_mask]
deficit_production = total_production_all_years[deficit_mask]

print(f"\n3.6 Страны с потреблением >100 млрд. кВт•ч и дефицитом:")
print(f"Количество стран: {len(deficit_countries)}")
for country, cons, prod in zip(deficit_countries, deficit_consumption, deficit_production):
    deficit = cons - prod
    print(f"  {country}: потребление {cons:.2f}, производство {prod:.2f}, дефицит {deficit:.2f}")

# 3.7 Страна с наибольшим потреблением в 2020 году
consumption_2020 = consumption_values[:, -2]  # 2020 - предпоследний
max_consumption_2020_idx = np.nanargmax(consumption_2020)
max_consumption_country_2020 = countries[max_consumption_2020_idx]
max_consumption_value_2020 = consumption_2020[max_consumption_2020_idx]

print(f"\n3.7 Страна с наибольшим потреблением в 2020 году:")
print(f"Страна: {max_consumption_country_2020}")
print(f"Потребление: {max_consumption_value_2020:.2f} млрд. кВт•ч")


# Сохранение основных результатов в файл
results = {
    'countries': countries,
    'last_5_years_production': last_5_years_production,
    'last_5_years_consumption': last_5_years_consumption,
    'total_consumption_per_year': total_consumption_per_year,
    'high_production_countries': high_production_countries,
    'top_10_percent_consumption': top_10_percent_consumption,
    'high_increase_countries': high_increase_countries,
    'deficit_countries': deficit_countries,
    'max_consumption_2020_country': max_consumption_country_2020,
    'max_consumption_2020_value': max_consumption_value_2020
}

print(f"\nАнализ завершен успешно!")