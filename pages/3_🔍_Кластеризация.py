# pages/3_🔍_Кластеризация.py
import streamlit as st
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.ml_pipeline import load_and_preprocess_data, apply_kmeans_clustering, apply_hierarchical_clustering

st.set_page_config(page_title="Кластеризация", page_icon="🔍", layout="wide")
st.title("🔍 Модели кластеризации")
st.markdown("Поиск скрытых паттернов в данных без использования целевых меток (Unsupervised Learning).")

with st.spinner("⏳ Загрузка данных..."):
    df = load_and_preprocess_data()

if df is not None:
    st.info("💡 *Используются 7 физических признаков, нормированных с помощью StandardScaler. Бинарные признаки исключены.*")
    
    tab1, tab2 = st.tabs(["K-Means", "Иерархическая кластеризация"])
    
    with tab1:
        st.subheader("Метод K-Means")
        try:
            with st.spinner("⏳ Выполнение кластеризации K-Means..."):
                results = apply_kmeans_clustering(df, k_range=range(2, 6))
            
            col1, col2 = st.columns(2)
            col1.metric("Оптимальное число кластеров (k)", results['optimal_k'])
            col2.metric("Silhouette Score", f"{results['optimal_silhouette']:.4f}")
            
            st.markdown("#### Профили кластеров (средние значения)")
            st.dataframe(results['cluster_profiles'].round(3), use_container_width=True)
            
            st.markdown("#### Визуализация")
            st.pyplot(results['figures']['metrics'], use_container_width=True)
            st.pyplot(results['figures']['distribution'], use_container_width=True)
            
        except Exception as e:
            st.error(f"Ошибка при выполнении K-Means: {e}")
            st.exception(e)

    with tab2:
        st.subheader("Иерархическая кластеризация")
        try:
            with st.spinner("⏳ Выполнение иерархической кластеризации..."):
                results = apply_hierarchical_clustering(df, n_clusters=4)
            
            st.markdown(f"#### Лучшая метрика: **{results['best_metric'].capitalize()}** (Silhouette: {results['best_silhouette']:.4f})")
            
            st.markdown("#### Сравнение метрик расстояния")
            st.dataframe(results['comparison_df'].round(4), use_container_width=True, hide_index=True)
            
            st.markdown("#### Профили кластеров (средние значения)")
            st.dataframe(results['cluster_profiles'].round(3), use_container_width=True)
            
            st.markdown("#### Визуализация")
            st.pyplot(results['figures']['heatmap'], use_container_width=True)
            st.pyplot(results['figures']['distribution'], use_container_width=True)
            
        except Exception as e:
            st.error(f"Ошибка при выполнении иерархической кластеризации: {e}")
            st.exception(e)