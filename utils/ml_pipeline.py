import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline  # ← ДОБАВЛЕНО
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,  # ← ДОБАВЛЕН mean_absolute_error
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.svm import SVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats
from itertools import cycle
from matplotlib.colors import ListedColormap
from xgboost import XGBClassifier
import streamlit as st
import warnings
warnings.filterwarnings('ignore')


# ==============================================================================
# КОНСТАНТЫ И КОНФИГУРАЦИЯ
# ==============================================================================

DATA_URL = "https://raw.githubusercontent.com/mariyagordienko-wq/AI-HW_Git/main/petrochemical_advanced_data.csv"

# Единый набор признаков для всех моделей классификации и кластеризации
CLASSIFICATION_FEATURES = [
    'Sensor_Health_Index',
    'Vibration_Level_mm_s',
    'Electricity_MWh',
    'Feedstock_Flow_m3h',
    'Product_Yield_Tons',
    'Energy_Intensity',
    'Natural_Gas_m3h'
]

# Признаки для линейной регрессии с взаимодействиями (из LR.ipynb)
REGRESSION_FEATURES = [
    'Energy_Intensity',
    'Sensor_Health_Index',
    'Feedstock_Flow_m3h',
    'Vibration_Level_mm_s'
]

# Цветовая схема для классов
CLASS_COLORS = {
    'Ideal': '#2ecc71',
    'Acceptable': '#f39c12',
    'Unacceptable': '#e74c3c'
}


# ==============================================================================
# ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==============================================================================

@st.cache_data
def load_and_preprocess_data():
    """
    Загружает данные с GitHub и выполняет базовую подготовку.
    Создает целевую переменную Efficiency_Class по правилу с квартилями для каждой установки.
    
    Returns:
    --------
    pd.DataFrame : DataFrame с добавленной колонкой Efficiency_Class
    """
    try:
        df = pd.read_csv(DATA_URL)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        
        # Создание целевой переменной классификации
        df = create_efficiency_classes(df)
        
        return df
        
    except Exception as e:
        st.error(f"Ошибка загрузки данных с GitHub: {e}")
        return None


def create_efficiency_classes(df):
    """
    Создает целевую переменную классификации по правилу с квартилями для каждой установки.
    
    Правило:
    - Ideal: низкое энергопотребление (≤ Q1) + высокая производительность (≥ Q3)
    - Acceptable: среднее энергопотребление (> Q1 и ≤ Q2) + высокая производительность (≥ Q3)
    - Unacceptable: все остальные случаи
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame с данными
        
    Returns:
    --------
    pd.DataFrame : DataFrame с добавленной колонкой Efficiency_Class
    """
    df_result = df.copy()
    
    # Расчет квартилей для каждой установки
    quartiles_by_unit = {}
    for unit in df_result['Unit_Name'].unique():
        unit_data = df_result[df_result['Unit_Name'] == unit]
        quartiles_by_unit[unit] = {
            'Energy_Q1': unit_data['Energy_Intensity'].quantile(0.25),
            'Energy_Q2': unit_data['Energy_Intensity'].quantile(0.50),
            'Yield_Q3': unit_data['Product_Yield_Tons'].quantile(0.75)
        }
    
    # Функция классификации
    def classify_efficiency(row):
        unit_name = row['Unit_Name']
        energy = row['Energy_Intensity']
        yield_val = row['Product_Yield_Tons']
        
        unit_q = quartiles_by_unit[unit_name]
        energy_q1 = unit_q['Energy_Q1']
        energy_q2 = unit_q['Energy_Q2']
        yield_q3 = unit_q['Yield_Q3']
        
        if energy <= energy_q1 and yield_val >= yield_q3:
            return 'Ideal'
        elif (energy_q1 < energy <= energy_q2) and (yield_val >= yield_q3):
            return 'Acceptable'
        else:
            return 'Unacceptable'
    
    df_result['Efficiency_Class'] = df_result.apply(classify_efficiency, axis=1)
    
    return df_result


# ==============================================================================
# ТРАНСФОРМЕР ДЛЯ ЛИНЕЙНОЙ РЕГРЕССИИ С ВЗАИМОДЕЙСТВИЯМИ
# ==============================================================================

class InteractionTransformer(BaseEstimator, TransformerMixin):
    """
    Кастомный трансформер для линейной регрессии с взаимодействиями (из LR.ipynb).
    """
    def __init__(self, threshold=1.45):
        self.threshold = threshold
        self.base_features = REGRESSION_FEATURES
        self.medians_ = None

    def fit(self, X, y=None):
        self.medians_ = X[self.base_features].median()
        return self

    def transform(self, X):
        X_out = pd.DataFrame(index=X.index)
        
        # Нормировка признаков
        for col in self.base_features:
            med = self.medians_[col] if self.medians_[col] != 0 else 1.0
            X_out[f"{col}_norm"] = X[col] / med
            
        energy_norm = X_out['Energy_Intensity_norm']
        shi_norm = X_out['Sensor_Health_Index_norm']
        flow_norm = X_out['Feedstock_Flow_m3h_norm']
        vib_norm = X_out['Vibration_Level_mm_s_norm']
        
        # Базовые признаки
        X_out['E_sq'] = energy_norm ** 2
        X_out['SHI'] = shi_norm
        X_out['Flow'] = flow_norm
        
        # Переменная структурного сдвига
        D = (vib_norm > self.threshold).astype(int)
        
        # Члены взаимодействия
        X_out['D'] = D
        X_out['E_sq_x_D'] = X_out['E_sq'] * D
        X_out['SHI_x_D'] = X_out['SHI'] * D
        X_out['Flow_x_D'] = X_out['Flow'] * D
        
        return X_out


# ==============================================================================
# МОДЕЛИ РЕГРЕССИИ
# ==============================================================================

@st.cache_resource
def apply_linear_regression_with_interactions(df):
    """
    Линейная регрессия с взаимодействиями (из LR.ipynb).
    Использует данные только по установке Methanol_Complex_03.
    """
    # Фильтрация по установке
    df_model = df[df['Unit_Name'] == 'Methanol_Complex_03'].copy()
    
    X = df_model[REGRESSION_FEATURES].copy()
    y = df_model['Product_Yield_Tons'].copy()
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    
    pipeline = Pipeline(steps=[
        ('feature_engineer', InteractionTransformer(threshold=1.45)),
        ('model', LinearRegression())
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    metrics = {
        "Метрика": ["MAE", "MSE", "RMSE", "R²"],
        "Значение": [
            round(mean_absolute_error(y_test, y_pred), 4),
            round(mean_squared_error(y_test, y_pred), 4),
            round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            round(r2_score(y_test, y_pred), 4)
        ]
    }
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.6, color='#1f77b4', s=30)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Идеальное предсказание')
    ax.set_xlabel('Фактическое значение', fontsize=12)
    ax.set_ylabel('Предсказанное значение', fontsize=12)
    ax.set_title('Линейная регрессия с взаимодействиями\n(Установка: Methanol_Complex_03)', 
                fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    return pd.DataFrame(metrics), fig


@st.cache_resource
def apply_ridge_model(df, alpha=0.1):
    """Модель Ridge регрессии."""
    df_model = df[df['Unit_Name'] == 'Methanol_Complex_03'].copy()
    
    X = df_model[REGRESSION_FEATURES]
    y = df_model['Product_Yield_Tons']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    
    ridge_model = Ridge(alpha=alpha, random_state=42, max_iter=10000)
    ridge_model.fit(X_train, y_train)
    
    y_pred = ridge_model.predict(X_test)
    
    metrics = {
        "Метрика": ["MAE", "MSE", "RMSE", "R²"],
        "Значение": [
            round(mean_absolute_error(y_test, y_pred), 4),
            round(mean_squared_error(y_test, y_pred), 4),
            round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
            round(r2_score(y_test, y_pred), 4)
        ]
    }
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.6, color='#ff7f0e', s=30)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    ax.set_xlabel('Фактическое значение')
    ax.set_ylabel('Предсказанное значение')
    ax.set_title('Ridge регрессия', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.6)
    plt.tight_layout()
    
    return pd.DataFrame(metrics), fig


# ==============================================================================
# МОДЕЛИ КЛАССИФИКАЦИИ
# ==============================================================================

@st.cache_resource
def apply_logistic_regression(df):
    """Многоклассовая логистическая регрессия."""
    X = df[CLASSIFICATION_FEATURES]
    y = df['Efficiency_Class']
    
    classes = np.array(sorted(y.unique()))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    return _calculate_classification_metrics(
        model, y_test, y_pred, y_proba, classes, 
        'LogisticRegression', X_train_scaled, X_test_scaled
    )


@st.cache_resource
def apply_svm_classifier(df):
    """SVM с One-vs-Rest."""
    X = df[CLASSIFICATION_FEATURES]
    y = df['Efficiency_Class']
    
    classes = np.array(sorted(y.unique()))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {
        'estimator__C': [0.1, 1.0, 10.0],
        'estimator__kernel': ['rbf', 'linear'],
        'estimator__gamma': ['scale', 'auto']
    }
    
    grid_search = GridSearchCV(
        OneVsRestClassifier(SVC(probability=True, random_state=42)),
        param_grid, cv=3, scoring='f1_macro', n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train)
    model = grid_search.best_estimator_
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    return _calculate_classification_metrics(
        model, y_test, y_pred, y_proba, classes,
        'SVM (One-vs-Rest)', X_train_scaled, X_test_scaled
    )


@st.cache_resource
def apply_decision_tree_classifier(df):
    """Многоклассовое дерево решений."""
    X = df[CLASSIFICATION_FEATURES]
    y = df['Efficiency_Class']
    
    classes = np.array(sorted(y.unique()))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    param_grid = {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'criterion': ['gini', 'entropy']
    }
    
    grid_search = GridSearchCV(
        DecisionTreeClassifier(class_weight='balanced', random_state=42),
        param_grid, cv=3, scoring='f1_macro', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    return _calculate_classification_metrics(
        model, y_test, y_pred, y_proba, classes,
        'DecisionTree', X_train, X_test
    )


@st.cache_resource
def apply_xgboost_classifier(df):
    """XGBoost для многоклассовой классификации."""
    X = df[CLASSIFICATION_FEATURES]
    y = df['Efficiency_Class']
    
    classes = np.array(sorted(y.unique()))
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    
    grid_search = GridSearchCV(
        XGBClassifier(objective='multi:softprob', num_class=len(classes),
                     use_label_encoder=False, eval_metric='mlogloss',
                     random_state=42, tree_method='hist', n_jobs=-1),
        param_grid, cv=3, scoring='f1_macro', n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train)
    model = grid_search.best_estimator_
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    # Декодирование меток
    y_test_decoded = label_encoder.inverse_transform(y_test)
    y_pred_decoded = label_encoder.inverse_transform(y_pred)
    classes_decoded = label_encoder.classes_
    
    return _calculate_classification_metrics(
        model, y_test_decoded, y_pred_decoded, y_proba, classes_decoded,
        'XGBoost', X_train_scaled, X_test_scaled
    )


@st.cache_resource
def apply_knn_classifier(df):
    """Метод k-ближайших соседей."""
    X = df[CLASSIFICATION_FEATURES]
    y = df['Efficiency_Class']
    
    classes = np.array(sorted(y.unique()))
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {
        'n_neighbors': [3, 5, 7, 10],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }
    
    grid_search = GridSearchCV(
        KNeighborsClassifier(),
        param_grid, cv=3, scoring='f1_macro', n_jobs=-1
    )
    grid_search.fit(X_train_scaled, y_train)
    model = grid_search.best_estimator_
    
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)
    
    return _calculate_classification_metrics(
        model, y_test, y_pred, y_proba, classes,
        'KNN', X_train_scaled, X_test_scaled
    )


# ==============================================================================
# КЛАСТЕРИЗАЦИЯ
# ==============================================================================

@st.cache_resource
def apply_kmeans_clustering(df, k_range=range(2, 6)):
    """K-Means кластеризация с полной визуализацией."""
    X_cluster = df[CLASSIFICATION_FEATURES].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    results = []
    clusterings = {}
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        inertia = kmeans.inertia_
        silhouette = silhouette_score(X_scaled, cluster_labels)
        
        results.append({
            'k': k,
            'Inertia': inertia,
            'Silhouette Score': silhouette
        })
        
        clusterings[k] = {
            'labels': cluster_labels,
            'model': kmeans,
            'inertia': inertia,
            'silhouette': silhouette
        }
    
    results_df = pd.DataFrame(results)
    
    optimal_k_idx = results_df['Silhouette Score'].idxmax()
    optimal_k = results_df.loc[optimal_k_idx, 'k']
    optimal_silhouette = results_df.loc[optimal_k_idx, 'Silhouette Score']
    
    kmeans_final = KMeans(n_clusters=int(optimal_k), random_state=42, n_init=10, max_iter=300)
    final_clusters = kmeans_final.fit_predict(X_scaled)
    
    df_result = df.copy()
    df_result['KMeans_Cluster'] = final_clusters
    
    cluster_profiles = df_result.groupby('KMeans_Cluster')[CLASSIFICATION_FEATURES].mean()
    
    # Визуализация 1: Метод локтя и Silhouette Score
    fig_metrics, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(results_df['k'], results_df['Inertia'], marker='o', linewidth=2, markersize=8)
    axes[0].set_xlabel('Число кластеров (k)', fontsize=12)
    axes[0].set_ylabel('Inertia (WCSS)', fontsize=12)
    axes[0].set_title('Метод локтя (Elbow Method)', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(results_df['k'])
    
    axes[1].plot(results_df['k'], results_df['Silhouette Score'], marker='s', linewidth=2,
                markersize=8, color='green')
    axes[1].set_xlabel('Число кластеров (k)', fontsize=12)
    axes[1].set_ylabel('Silhouette Score', fontsize=12)
    axes[1].set_title('Silhouette Analysis', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(results_df['k'])
    
    plt.tight_layout()
    
    # Визуализация 2: Распределение кластеров
    cluster_sizes = pd.Series(final_clusters).value_counts().sort_index()
    
    fig_dist, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors_pie = plt.cm.Set2(np.linspace(0, 1, len(cluster_sizes)))
    axes[0].pie(
        cluster_sizes,
        labels=[f'Кластер {i}' for i in cluster_sizes.index],
        autopct='%1.1f%%',
        colors=colors_pie,
        startangle=90,
        textprops={'fontsize': 11}
    )
    axes[0].set_title('Распределение кластеров', fontsize=13, fontweight='bold')
    
    bars = axes[1].bar(cluster_sizes.index, cluster_sizes.values, color=colors_pie)
    axes[1].set_xlabel('Кластер K-Means', fontsize=11)
    axes[1].set_ylabel('Количество наблюдений', fontsize=11)
    axes[1].set_title('Размеры кластеров', fontsize=13, fontweight='bold')
    axes[1].set_xticks(cluster_sizes.index)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    for bar, value in zip(bars, cluster_sizes.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(cluster_sizes.values)*0.02),
                    str(value), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    return {
        'model_name': 'KMeans',
        'optimal_k': int(optimal_k),
        'optimal_silhouette': optimal_silhouette,  # ← ДОБАВЛЕНО
        'results_df': results_df,
        'cluster_profiles': cluster_profiles,  # ← ДОБАВЛЕНО
        'cluster_sizes': cluster_sizes,  # ← ДОБАВЛЕНО
        'final_clusters': final_clusters,  # ← ДОБАВЛЕНО
        'scaler': scaler,  # ← ДОБАВЛЕНО
        'feature_cols': CLASSIFICATION_FEATURES,  # ← ДОБАВЛЕНО
        'df_with_clusters': df_result,
        'figures': {  # ← ДОБАВЛЕНО
            'metrics': fig_metrics,
            'distribution': fig_dist
        }
    }


@st.cache_resource
def apply_hierarchical_clustering(df, n_clusters=4):
    """Иерархическая кластеризация с полной визуализацией."""
    X_cluster = df[CLASSIFICATION_FEATURES].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    
    metrics_config = {
        'euclidean': {
            'metric': 'euclidean',
            'method': 'ward',
            'title': 'Евклидово расстояние (Ward linkage)',
            'color': '#2ecc71',
            'description': 'Минимизирует дисперсию внутри кластеров'
        },
        'manhattan': {
            'metric': 'cityblock',
            'method': 'average',
            'title': 'Манхэттенское расстояние (Average linkage)',
            'color': '#f39c12',
            'description': 'Устойчиво к выбросам'
        },
        'cosine': {
            'metric': 'cosine',
            'method': 'average',
            'title': 'Косинусное расстояние (Average linkage)',
            'color': '#3498db',
            'description': 'Фокусируется на форме профиля'
        }
    }
    
    comparison_results = {}
    
    for metric_name, config in metrics_config.items():
        distance_matrix = pdist(X_scaled, metric=config['metric'])
        Z = linkage(distance_matrix, method=config['method'])
        
        cluster_labels = fcluster(Z, t=n_clusters, criterion='maxclust')
        silhouette = silhouette_score(X_scaled, cluster_labels)
        
        comparison_results[metric_name] = {
            'labels': cluster_labels,
            'silhouette': silhouette,
            'linkage': Z
        }
    
    best_metric = max(comparison_results, key=lambda x: comparison_results[x]['silhouette'])
    best_silhouette = comparison_results[best_metric]['silhouette']
    
    df_result = df.copy()
    df_result['Hierarchical_Cluster'] = comparison_results[best_metric]['labels']
    
    cluster_profiles = df_result.groupby('Hierarchical_Cluster')[CLASSIFICATION_FEATURES].mean()
    
    # Визуализация: Heatmap профилей
    fig_heatmap, ax = plt.subplots(figsize=(12, max(4, n_clusters * 0.8)))
    
    sns.heatmap(
        cluster_profiles,
        annot=True,
        fmt='.3f',
        cmap='RdYlGn',
        center=cluster_profiles.median().median(),
        cbar_kws={'label': 'Среднее значение признака'},
        ax=ax,
        linewidths=1,
        linecolor='white',
        annot_kws={'size': 11, 'weight': 'bold'}
    )
    
    ax.set_title(f'Профили кластеров иерархической кластеризации\nЛучшая метрика: {best_metric} (Silhouette = {best_silhouette:.3f})',
                fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('Признак', fontsize=11, fontweight='bold')
    ax.set_ylabel('Кластер', fontsize=11, fontweight='bold')
    ax.tick_params(axis='x', rotation=30)
    
    plt.tight_layout()
    
    # Визуализация: Распределение кластеров
    cluster_sizes = pd.Series(comparison_results[best_metric]['labels']).value_counts().sort_index()
    
    fig_dist, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors_pie = plt.cm.Set2(np.linspace(0, 1, len(cluster_sizes)))
    axes[0].pie(
        cluster_sizes,
        labels=[f'Кластер {i}' for i in cluster_sizes.index],
        autopct='%1.1f%%',
        colors=colors_pie,
        startangle=90,
        textprops={'fontsize': 11}
    )
    axes[0].set_title(f'Распределение кластеров ({best_metric})', fontsize=13, fontweight='bold')
    
    bars = axes[1].bar(cluster_sizes.index, cluster_sizes.values, color=colors_pie)
    axes[1].set_xlabel('Кластер', fontsize=11)
    axes[1].set_ylabel('Количество наблюдений', fontsize=11)
    axes[1].set_title(f'Размеры кластеров ({best_metric})', fontsize=13, fontweight='bold')
    axes[1].set_xticks(cluster_sizes.index)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    for bar, value in zip(bars, cluster_sizes.values):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + (max(cluster_sizes.values)*0.02),
                    str(value), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    comparison_df = pd.DataFrame({
        'Метрика': list(metrics_config.keys()),
        'Метод связи': [metrics_config[m]['method'] for m in metrics_config.keys()],
        'Silhouette Score': [comparison_results[m]['silhouette'] for m in metrics_config.keys()],
        'Описание': [metrics_config[m]['description'] for m in metrics_config.keys()]
    }).sort_values(by='Silhouette Score', ascending=False)
    
    return {
        'model_name': 'Hierarchical',
        'best_metric': best_metric,  # ← ДОБАВЛЕНО
        'best_silhouette': best_silhouette,  # ← ДОБАВЛЕНО
        'n_clusters': n_clusters,  # ← ДОБАВЛЕНО
        'comparison_results': comparison_results,  # ← ДОБАВЛЕНО
        'comparison_df': comparison_df,  # ← ДОБАВЛЕНО
        'cluster_profiles': cluster_profiles,  # ← ДОБАВЛЕНО
        'cluster_sizes': cluster_sizes,  # ← ДОБАВЛЕНО
        'metrics_config': metrics_config,  # ← ДОБАВЛЕНО
        'df_with_clusters': df_result,
        'figures': {  # ← ДОБАВЛЕНО
            'heatmap': fig_heatmap,
            'distribution': fig_dist
        }
    }


# ==============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==============================================================================

def _calculate_classification_metrics(model, y_test, y_pred, y_proba, classes, 
                                      model_name, X_train, X_test):
    """Унифицированная функция расчета метрик классификации."""
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    
    # Матрица ошибок
    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=classes, yticklabels=classes, ax=ax_cm)
    ax_cm.set_xlabel('Predicted')
    ax_cm.set_ylabel('True')
    ax_cm.set_title(f'Confusion Matrix - {model_name}', fontweight='bold')
    plt.tight_layout()
    
    return {
        'model': model,
        'model_name': model_name,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'confusion_matrix': cm,
        'classes': classes,
        'figures': {'confusion_matrix': fig_cm}
    }


def compare_classification_models(models_results):
    """Сравнение моделей классификации."""
    comparison_data = []
    for result in models_results:
        comparison_data.append({
            'Model': result['model_name'],
            'Accuracy': result['accuracy'],
            'Precision': result['precision_macro'],
            'Recall': result['recall_macro'],
            'F1': result['f1_macro']
        })
    return pd.DataFrame(comparison_data).set_index('Model')