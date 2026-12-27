# app.py
import streamlit as st
import sys
import os

# Добавляем корень проекта в sys.path для корректного импорта из папки utils
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from utils.ml_pipeline import load_and_preprocess_data, create_efficiency_classes

# Настройка страницы
st.set_page_config(
    page_title="Витрина данных ML",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏭 Витрина данных: Нефтехимическое производство")
st.markdown("""
Добро пожаловать! Данное приложение демонстрирует результаты исследования данных 
нефтехимического производства с использованием алгоритмов машинного обучения.

### 📋 О данных
- **Объем:** 10 000 записей, 16 исходных признаков.
- **Задача регрессии:** Предсказание производительности (`Product_Yield_Tons`) с учетом структурных сдвигов.
- **Задача классификации:** Оценка эффективности работы установки (Ideal / Acceptable / Unacceptable) на основе квартилей энергопотребления и производительности для каждой установки.
- **Задача кластеризации:** Выявление скрытых паттернов работы оборудования без использования целевых меток.

👉 **Используйте боковое меню слева** для перехода к детальным результатам конкретных моделей.
""")

# Загрузка данных
with st.spinner("⏳ Загрузка и подготовка данных с GitHub..."):
    df = load_and_preprocess_data()

if df is not None:
    st.success("✅ Данные успешно загружены и обработаны!")
    
    # Сводная информация
    st.subheader("📊 Сводная информация о датасете")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Всего записей", f"{df.shape[0]:,}")
    col2.metric("Количество признаков", df.shape[1])
    col3.metric("Уникальных установок", df['Unit_Name'].nunique())
    col4.metric("Классов эффективности", df['Efficiency_Class'].nunique())
    
    # Распределение классов
    st.subheader("📈 Распределение классов эффективности")
    class_counts = df['Efficiency_Class'].value_counts().reset_index()
    class_counts.columns = ['Класс', 'Количество']
    
    # Визуализация распределения
    st.bar_chart(class_counts.set_index('Класс'))
    
    # Пример данных
    with st.expander("👁️ Просмотреть первые 10 строк данных"):
        st.dataframe(df.head(10), use_container_width=True)
else:
    st.error("❌ Не удалось загрузить данные. Проверьте подключение к интернету или ссылку на GitHub.")