# pages/2_📊_Классификация.py
import streamlit as st
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.ml_pipeline import (
    load_and_preprocess_data,
    apply_logistic_regression,
    apply_svm_classifier,
    apply_decision_tree_classifier,
    apply_xgboost_classifier,
    apply_knn_classifier,
    compare_classification_models
)

st.set_page_config(page_title="Классификация", page_icon="📊", layout="wide")
st.title("📊 Модели классификации")
st.markdown("Оценка эффективности работы установки: **Ideal**, **Acceptable**, **Unacceptable**.")

with st.spinner("⏳ Загрузка данных..."):
    df = load_and_preprocess_data()

if df is not None:
    st.info("💡 *Используются 7 физических признаков. Для XGBoost, SVM, DT и KNN применяется GridSearchCV для подбора гиперпараметров.*")
    
    # Выбор модели в боковой панели
    st.sidebar.header("Выбор модели")
    model_choice = st.sidebar.selectbox(
        "Выберите алгоритм:",
        ["Логистическая регрессия", "SVM (One-vs-Rest)", "Decision Tree", "XGBoost", "KNN"]
    )
    
    # Словарь соответствия выбора и функции
    model_functions = {
        "Логистическая регрессия": apply_logistic_regression,
        "SVM (One-vs-Rest)": apply_svm_classifier,
        "Decision Tree": apply_decision_tree_classifier,
        "XGBoost": apply_xgboost_classifier,
        "KNN": apply_knn_classifier
    }
    
    selected_func = model_functions[model_choice]
    
    try:
        with st.spinner(f"⏳ Обучение и оценка модели: {model_choice}..."):
            results = selected_func(df)
        
        st.subheader(f"Результаты: {results['model_name']}")
        
        # Метрики
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{results['accuracy']:.4f}")
        col2.metric("Precision (macro)", f"{results['precision_macro']:.4f}")
        col3.metric("Recall (macro)", f"{results['recall_macro']:.4f}" if 'recall_macro' in results else "N/A")
        col4.metric("F1-score (macro)", f"{results['f1_macro']:.4f}")
        
        # Визуализации
        st.markdown("#### 📉 Визуализация результатов")
        
        if 'confusion_matrix' in results['figures']:
            st.pyplot(results['figures']['confusion_matrix'], use_container_width=True)
        
        # Дополнительные графики в зависимости от модели
        if model_choice == "XGBoost" and 'comparison' in results['figures']:
            st.markdown("#### Сравнение с одиночным Decision Tree")
            st.pyplot(results['figures']['comparison'], use_container_width=True)
            
        if model_choice == "KNN" and 'k_analysis' in results['figures']:
            st.markdown("#### Анализ влияния числа соседей (k)")
            st.pyplot(results['ações']['k_analysis'], use_container_width=True)
            
        if model_choice in ["SVM (One-vs-Rest)", "Decision Tree", "KNN"] and 'decision_boundaries' in results['figures']:
            st.markdown("#### Границы решений в PCA-пространстве (2D)")
            st.pyplot(results['figures']['decision_boundaries'], use_container_width=True)
            
    except Exception as e:
        st.error(f"❌ Ошибка при выполнении модели: {e}")
        st.exception(e) # Показывает полный traceback для отладки