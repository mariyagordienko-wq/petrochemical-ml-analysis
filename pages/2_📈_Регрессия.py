# pages/1_📈_Регрессия.py
import streamlit as st
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.ml_pipeline import load_and_preprocess_data, apply_linear_regression_with_interactions, apply_ridge_model

st.set_page_config(page_title="Регрессия", page_icon="📈", layout="wide")
st.title("📈 Модели регрессии")
st.markdown("Прогнозирование производительности (`Product_Yield_Tons`).")

# Загрузка данных
with st.spinner("⏳ Загрузка данных..."):
    df = load_and_preprocess_data()

if df is not None:
    st.info("💡 *Модели обучаются на данных установки `Methanol_Complex_03` с использованием 4 ключевых признаков и трансформера взаимодействий.*")
    
    tab1, tab2 = st.tabs(["Линейная регрессия с взаимодействиями", "Ridge регрессия"])
    
    with tab1:
        st.subheader("Линейная регрессия с взаимодействиями (LR.ipynb)")
        try:
            metrics_df, fig = apply_linear_regression_with_interactions(df)
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("#### Метрики качества (Test)")
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                st.markdown("""
                **Особенности модели:**
                - Нормировка на медиану обучающей выборки.
                - Введение квадратичного признака энергии (`E_sq`).
                - Бинарный флаг структурного сдвига при вибрации > 1.45.
                - Члены взаимодействия базовых признаков с флагом сдвига.
                """)
            with col2:
                st.markdown("#### Визуализация")
                st.pyplot(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка при выполнении модели: {e}")

    with tab2:
        st.subheader("Ridge регрессия (Lasso_Ridge.ipynb)")
        try:
            # Используем alpha=0.1 как в ноутбуке
            metrics_df, fig = apply_ridge_model(df, alpha=0.1)
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("#### Метрики качества (Test)")
                st.dataframe(metrics_df, use_container_width=True, hide_index=True)
                st.markdown("**Особенности:** L2-регуляризация для борьбы с мультиколлинеарностью.")
            with col2:
                st.markdown("#### Визуализация")
                st.pyplot(fig, use_container_width=True)
        except Exception as e:
            st.error(f"Ошибка при выполнении модели: {e}")