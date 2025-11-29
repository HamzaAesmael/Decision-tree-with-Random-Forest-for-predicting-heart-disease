import os 
import pandas as pd 
import numpy as np 
import wfdb 
import ast 
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# Конфигурация
PATH = '/Users/hamza/Desktop/ЭКГ/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/Needit/'
SAMPLING_RATE=100

# Загрузка данных
print("--- Шаг 1: Загрузка и подготовка ---")
Y = pd.read_csv(PATH + 'ptbxl_database.csv',  index_col='ecg_id')
Y.scp_codes = Y.scp_codes.apply(lambda x: ast.literal_eval(x))
agg_df = pd.read_csv(PATH + 'scp_statements.csv', index_col=0)
agg_df = agg_df[agg_df.diagnostic_class.notnull()]

selected_classes = ['NORM', 'MI', 'STTC']
def aggregate_diagnostic(y_dic):
    tmp = []
    for key in y_dic.keys():
        if key in agg_df.index:
            diagnostic_class = agg_df.loc[key].diagnostic_class
            if diagnostic_class in selected_classes:
                tmp.append(diagnostic_class)
    return list(set(tmp))

Y['diagnostic_superclass'] = Y.scp_codes.apply(aggregate_diagnostic)
Y['counts'] = Y.diagnostic_superclass.apply(len)
df_clean = Y[Y.counts == 1].copy()
df_clean['label'] = df_clean.diagnostic_superclass.apply(lambda x: x[0])

le = LabelEncoder()
y_indices = le.fit_transform(df_clean['label']) # Преобразуем текстовые метки в числовые
classes= le.classes_
print("Классы:", classes)

def load_raw_data(df, sampling_rate, path):
    if sampling_rate == 100:
        data = [wfdb.rdsamp(path + f)[0] for f in df.filename_lr]
    else:
        data = [wfdb.rdsamp(path + f)[0] for f in df.filename_hr]
    return np.array(data)

print("Загрузка сигналов...")
X = load_raw_data(df_clean, SAMPLING_RATE, PATH)



# Разделение и Балансировка
print("--- Шаг 2: Разделение и балансировка данных ---")
X_train_raw,X_test,y_train_raw,y_test = train_test_split(X, y_indices, 
                                                         test_size=0.15, random_state=42, 
                                                         stratify=y_indices)
# Балансировка (Upsampling)
# Создаем таблицу
train_df = pd.DataFrame({'label_idx':y_train_raw}) # label_idx - его диагноз (0, 1, 2)
train_df['original_idx'] = range(len(train_df)) # original_idx - его номер в исходном списке
max_size = 4000 # Ограничим размер, чтобы дерево не было слишком огромным
print(f"Балансировка до размера: {max_size}")


balanced_indices = []
for class_idx in range(len(classes)):
    class_data = train_df[train_df['label_idx'] == class_idx]
    data_resampled = resample(class_data, replace=True, n_samples=max_size, random_state=42)
    balanced_indices.extend(data_resampled['original_idx'].values) # balanced_indices содержит 12000 индексов (3 класса × 4000)

X_train_balanced = X_train_raw[balanced_indices] # Берем ЭКГ сигналы по новым индексам
y_train = y_train_raw[balanced_indices] # Берем диагнозы по новым индексам

# Перемешиваем
shuffle_idx = np.random.permutation(len(X_train_balanced))
X_train = X_train_balanced[shuffle_idx]
y_train = y_train[shuffle_idx]

print(f"Размер Train: {X_train.shape}")
print(f"Размер Test:  {X_test.shape}")

# Подготовка к Дерева
print("\n--- Шаг 3: Преобразование формы данных (Flattening) ---")
# берет 12 каналов по 1000 точек и делает из них одну строку длиной 12,000 чисел. Теперь каждая точка сигнала 
# .reshape(количество_образцов, -1) автоматически вытягивает всё остальное в линию
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)
print(f"Форма ДО (3D): {X_train.shape}")
print(f"Форма ПОСЛЕ (2D): {X_train_flat.shape} -> 12000 признаков на пациента")
# Нормализация (Для дерева это не критично, но полезно для стабильности)
scaler = StandardScaler()
X_train_flat = scaler.fit_transform(X_train_flat)
X_test_flat = scaler.transform(X_test_flat)

# Создание Дерева Решений
clf = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
print("Начинаю обучение (это может занять минуту)...")
clf.fit(X_train_flat, y_train)
print("Обучение завершено!")


# Оценка и метрики
print("\n--- Шаг 5: Оценка результатов ---")
# Предсказание классов (0, 1, 2)
y_pred  = clf.predict(X_test_flat)
y_prob = clf.predict_proba(X_test_flat)
# Classification Report
print(classification_report(y_test , y_pred , target_names=classes ))
# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title('Confusion Matrix (Random Forest)')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# 3. ROC-AUC Curves (Multi-class)
print("\nСтроим ROC-кривые...")
# Нам нужно бинаризовать метки теста для ROC (One-Hot формат для sklearn)
y_test_bin = label_binarize(y_test, classes=range(len(classes)))
n_classes = y_test_bin.shape[1]
# Считаем ROC для каждого класса отдельно
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'ROC curve for {classes[i]} (area = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2) # Линия случайного угадывания
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) - Multi-Class')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()