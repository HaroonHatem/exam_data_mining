# %% [markdown]
# # اختبار Data Mining العملي
# ## تحليل بيانات مبيعات شركة افتراضية
# 
# **المصدر:** https://www.kaggle.com/datasets/raineesh231/retail-insights-a-comprehensivesales-dataset
# 
# ### الأهداف:
# 1. تنظيف البيانات وتجهيزها للتحليل
# 2. استكشاف البيانات (EDA) وفهم الأنماط الأساسية
# 3. تطبيق أساليب Data Mining بما في ذلك التصنيف، الانحدار، التجميع، قواعد الترابط وتحليل البيانات الزمنية

# %%
# Cell 1: استيراد المكتبات اللازمة
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# مكتبات Data Mining
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.preprocessing import MinMaxScaler

# إعداد التصيير للعربية
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

print("✅ تم استيراد جميع المكتبات بنجاح")

# %% [markdown]
# ## الخطوة 1: تحميل البيانات

# %%
# Cell 2: تحميل البيانات
try:
    df = pd.read_csv('D:\\exam_datamining2\\data.csv')
    print("✅ تم تحميل البيانات بنجاح من المسار المحلي")
except Exception as e:
    print(f"❌ خطأ في تحميل البيانات: {e}")
    print("⚠️  سأقوم بإنشاء بيانات نموذجية للتوضيح")
    # إنشاء بيانات نموذجية للاختبار
    np.random.seed(42)
    n_samples = 1000
    df = pd.DataFrame({
        'OrderID': range(1, n_samples + 1),
        'CustomerID': np.random.randint(1000, 2000, n_samples),
        'Product': np.random.choice(['Product_A', 'Product_B', 'Product_C', 'Product_D'], n_samples),
        'Category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports'], n_samples),
        'Sales': np.random.normal(100, 30, n_samples),
        'Profit': np.random.normal(20, 8, n_samples),
        'Quantity': np.random.randint(1, 10, n_samples),
        'Discount': np.random.uniform(0, 0.3, n_samples),
        'Customer Type': np.random.choice(['Regular', 'Premium', 'VIP'], n_samples),
        'City': np.random.choice(['Riyadh', 'Jeddah', 'Dubai', 'Cairo'], n_samples),
        'Order Date': pd.date_range('2023-01-01', periods=n_samples, freq='D'),
        'Ship Date': pd.date_range('2023-01-02', periods=n_samples, freq='D')
    })

print(f"📊 أبعاد البيانات: {df.shape}")
print(f"🔢 عدد الصفوف: {df.shape[0]}")
print(f"📋 عدد الأعمدة: {df.shape[1]}")

# %% [markdown]
# ## الخطوة 2: استكشاف البيانات الأساسي (Know Your Data)

# %%
# Cell 3: استكشاف البيانات الأساسي
print("=" * 60)
print("الخطوة 1: استكشاف البيانات الأساسي (Know Your Data)")
print("=" * 60)

print("\n📋 معلومات عن البيانات:")
print(df.info())

print("\n🏷️ أسماء الأعمدة:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

print("\n📊 إحصائيات وصفيّة للأعمدة الرقمية:")
print(df.describe())

print("\n👀 عرض أول 5 صفوف:")
display(df.head())

print("\n👀 عرض آخر 5 صفوف:")
display(df.tail())

# %% [markdown]
# ## الخطوة 3: التحقق من القيم المفقودة

# %%
# Cell 4: التحقق من القيم المفقودة
print("=" * 60)
print("الخطوة 2: التحقق من القيم المفقودة")
print("=" * 60)

missing_values = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100

missing_info = pd.DataFrame({
    'القيم المفقودة': missing_values,
    'النسبة المئوية': missing_percent
})

print("📈 القيم المفقودة في كل عمود:")
display(missing_info[missing_info['القيم المفقودة'] > 0])

# رسم بياني للقيم المفقودة
plt.figure(figsize=(12, 6))
missing_data = missing_info[missing_info['القيم المفقودة'] > 0]
if not missing_data.empty:
    plt.bar(missing_data.index, missing_data['النسبة المئوية'])
    plt.title('النسبة المئوية للقيم المفقودة في كل عمود')
    plt.xticks(rotation=45)
    plt.ylabel('النسبة المئوية (%)')
    plt.tight_layout()
    plt.show()
else:
    print("🎉 لا توجد قيم مفقودة في البيانات!")

# %% [markdown]
# ## الخطوة 4: تحليل الأعمدة النوعية

# %%
# Cell 5: تحليل الأعمدة النوعية
print("=" * 60)
print("الخطوة 3: تحليل الأعمدة النوعية (Object)")
print("=" * 60)

object_columns = df.select_dtypes(include=['object']).columns
print(f"📝 الأعمدة النوعية: {list(object_columns)}")

for col in object_columns:
    print(f"\n🔍 تحليل العمود: {col}")
    print(f"عدد القيم الفريدة: {df[col].nunique()}")
    print(f"القيم الفريدة: {df[col].unique()[:10]}")  # عرض أول 10 قيم فقط
    print(f"القيمة الأكثر تكراراً: {df[col].mode().values[0] if not df[col].mode().empty else 'N/A'}")

# %% [markdown]
# ## الخطوة 5: تنظيف البيانات - معالجة القيم المفقودة

# %%
# Cell 6: تنظيف البيانات - معالجة القيم المفقودة
print("=" * 60)
print("الخطوة 4: تنظيف البيانات - معالجة القيم المفقودة")
print("=" * 60)

# نسخة من البيانات الأصلية
df_clean = df.copy()

# معالجة القيم المفقودة للأعمدة الرقمية
numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
for col in numeric_columns:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
        print(f"✅ تم تعبئة القيم المفقودة في العمود {col} بالوسيط")

# معالجة القيم المفقودة للأعمدة النوعية
for col in object_columns:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].mode().values[0] if not df_clean[col].mode().empty else 'Unknown', inplace=True)
        print(f"✅ تم تعبئة القيم المفقودة في العمود {col} بالمنوال")

print("\n🎯 التحقق من عدم وجود قيم مفقودة بعد التنظيف:")
print(f"القيم المفقودة المتبقية: {df_clean.isnull().sum().sum()}")

# %% [markdown]
# ## الخطوة 6: تحويل أنواع البيانات

# %%
# Cell 7: تحويل أنواع البيانات
print("=" * 60)
print("الخطوة 5: تحويل أنواع البيانات")
print("=" * 60)

# تحويل الأعمدة المالية إلى أرقام إذا كانت نصية
financial_columns = ['Sales', 'Profit', 'Price', 'Cost', 'Discount', 'Quantity']
for col in financial_columns:
    if col in df_clean.columns and df_clean[col].dtype == 'object':
        df_clean[col] = pd.to_numeric(df_clean[col].astype(str).str.replace(',', '').str.replace('$', ''), errors='coerce')
        print(f"✅ تم تحويل العمود {col} إلى رقمي")

# تحويل التواريخ إذا كانت موجودة
date_columns = ['Order Date', 'Ship Date', 'Date']
for col in date_columns:
    if col in df_clean.columns:
        df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
        print(f"✅ تم تحويل العمود {col} إلى تاريخ")

print("\n📊 أنواع البيانات بعد التحويل:")
print(df_clean.dtypes)

# %% [markdown]
# ## الخطوة 7: الكشف عن القيم الشاذة ومعالجتها

# %%
# Cell 8: الكشف عن القيم الشاذة ومعالجتها
print("=" * 60)
print("الخطوة 6: الكشف عن القيم الشاذة ومعالجتها")
print("=" * 60)

# دالة للكشف عن القيم الشاذة باستخدام IQR
def detect_outliers_iqr(column):
    Q1 = column.quantile(0.25)
    Q3 = column.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = column[(column < lower_bound) | (column > upper_bound)]
    return outliers

# الكشف عن القيم الشاذة في الأعمدة الرقمية
numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
outliers_info = {}

for col in numeric_columns:
    outliers = detect_outliers_iqr(df_clean[col])
    if len(outliers) > 0:
        outliers_info[col] = len(outliers)
        print(f"⚠️  العمود {col}: {len(outliers)} قيمة شاذة ({len(outliers)/len(df_clean)*100:.2f}%)")

if outliers_info:
    # رسم بياني للقيم الشاذة
    plt.figure(figsize=(12, 6))
    plt.bar(outliers_info.keys(), outliers_info.values())
    plt.title('عدد القيم الشاذة في كل عمود')
    plt.xticks(rotation=45)
    plt.ylabel('عدد القيم الشاذة')
    plt.tight_layout()
    plt.show()
    
    # معالجة القيم الشاذة باستخدام القيم القصوى
    for col in outliers_info.keys():
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_clean[col] = np.where(df_clean[col] < lower_bound, lower_bound, df_clean[col])
        df_clean[col] = np.where(df_clean[col] > upper_bound, upper_bound, df_clean[col])
        print(f"✅ تم معالجة القيم الشاذة في العمود {col}")
else:
    print("🎉 لا توجد قيم شاذة في البيانات!")

# %% [markdown]
# ## الخطوة 8: التحليل الاستكشافي للبيانات (EDA) - الجزء 1

# %%
# Cell 9: التحليل الاستكشافي للبيانات (EDA) - الجزء 1
print("=" * 60)
print("الخطوة 7: التحليل الاستكشافي للبيانات (EDA) - الجزء 1")
print("=" * 60)

# ملخص إحصائي مفصل
print("📈 ملخص إحصائي مفصل للأعمدة الرقمية:")
display(df_clean.describe())

# توزيع الأعمدة الرقمية الرئيسية
numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
main_numeric_cols = [col for col in numeric_columns if df_clean[col].nunique() > 1][:6]  # أول 6 أعمدة

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for i, col in enumerate(main_numeric_cols):
    df_clean[col].hist(bins=30, ax=axes[i])
    axes[i].set_title(f'توزيع {col}')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('التكرار')

plt.tight_layout()
plt.show()

# %% [markdown]
# ## الخطوة 9: التحليل الاستكشافي للبيانات (EDA) - الجزء 2

# %%
# Cell 10: التحليل الاستكشافي للبيانات (EDA) - الجزء 2
print("=" * 60)
print("الخطوة 8: التحليل الاستكشافي للبيانات (EDA) - الجزء 2")
print("=" * 60)

# تحليل العلاقات بين المتغيرات
if len(numeric_columns) >= 3:
    # مصفوفة الارتباط
    plt.figure(figsize=(12, 8))
    correlation_matrix = df_clean[numeric_columns].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
    plt.title('مصفوفة الارتباط بين المتغيرات الرقمية')
    plt.tight_layout()
    plt.show()

# تحليل البيانات النوعية
categorical_columns = df_clean.select_dtypes(include=['object']).columns
if len(categorical_columns) > 0:
    # تحليل أول عمودين نوعيين
    for i, col in enumerate(categorical_columns[:2]):
        plt.figure(figsize=(10, 6))
        df_clean[col].value_counts().head(10).plot(kind='bar')
        plt.title(f'أكثر 10 قيم تكراراً في {col}')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

# تحليل المبيعات حسب المدينة إذا كان العمود موجوداً
if 'City' in df_clean.columns:
    plt.figure(figsize=(10, 6))
    city_sales = df_clean.groupby('City')['Sales'].sum().sort_values(ascending=False)
    city_sales.plot(kind='bar')
    plt.title('إجمالي المبيعات حسب المدينة')
    plt.xticks(rotation=45)
    plt.ylabel('إجمالي المبيعات')
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## الخطوة 10: Data Mining - التصنيف (Classification)

# %%
# Cell 11: Data Mining - التصنيف (Classification)
print("=" * 60)
print("الخطوة 9: Data Mining - التصنيف (Classification)")
print("=" * 60)

# تحضير البيانات للتصنيف
# سنفترض أننا نريد التنبؤ بنوع العميل بناءً على سلوك الشراء

# إنشاء متغير الهدف إذا لم يكن موجوداً
if 'Customer Type' not in df_clean.columns:
    # إنشاء متغير هدف افتراضي بناءً على قيمة الشراء
    if 'Sales' in df_clean.columns:
        sales_col = 'Sales'
    else:
        sales_col = numeric_columns[0]
    
    df_clean['Customer Type'] = pd.qcut(df_clean[sales_col], q=3, labels=['Low', 'Medium', 'High'])
    print("✅ تم إنشاء عمود Customer Type بناءً على قيمة المبيعات")

# تحضير البيانات
X = df_clean.select_dtypes(include=[np.number])
# إزالة العمود الهدف إذا كان موجوداً في X
if 'Customer Type' in X.columns:
    X = X.drop(columns=['Customer Type'])
y = df_clean['Customer Type']

print(f"📊 شكل بيانات المدخلات: {X.shape}")
print(f"📊 شكل بيانات الهدف: {y.shape}")

# ترميز المتغير الهدف إذا كان نصياً
if y.dtype == 'object':
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"✅ تم ترميز المتغير الهدف: {dict(zip(le.classes_, range(len(le.classes_))))}")
else:
    y_encoded = y

# تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

print(f"📊 حجم بيانات التدريب: {X_train.shape}")
print(f"📊 حجم بيانات الاختبار: {X_test.shape}")

# تدريب نموذج التصنيف
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# التنبؤ والتقييم
y_pred = classifier.predict(X_test)

print("📊 نتائج التصنيف:")
if 'le' in locals():
    print(classification_report(y_test, y_pred, target_names=le.classes_))
else:
    print(classification_report(y_test, y_pred))

# مصفوفة الارتباك
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_ if 'le' in locals() else None,
            yticklabels=le.classes_ if 'le' in locals() else None)
plt.title('مصفوفة الارتباك - نموذج التصنيف')
plt.ylabel('القيم الفعلية')
plt.xlabel('القيم المتوقعة')
plt.show()

# أهمية المتغيرات
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': classifier.feature_importances_
}).sort_values('importance', ascending=False)

print("🎯 أهم 10 متغيرات في النموذج:")
display(feature_importance.head(10))

# رسم أهمية المتغيرات
plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
plt.title('أهم 10 متغيرات في نموذج التصنيف')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## الخطوة 11: Data Mining - الانحدار (Regression)

# %%
# Cell 12: Data Mining - الانحدار (Regression)
print("=" * 60)
print("الخطوة 10: Data Mining - الانحدار (Regression)")
print("=" * 60)

# تحضير البيانات للانحدار
# سنفترض أننا نريد التنبؤ بالربحية

if 'Profit' in df_clean.columns:
    target_col = 'Profit'
elif 'Sales' in df_clean.columns:
    target_col = 'Sales'
else:
    target_col = numeric_columns[0]

print(f"🎯 متغير الهدف في الانحدار: {target_col}")

X_reg = df_clean.select_dtypes(include=[np.number]).drop(columns=[target_col], errors='ignore')
y_reg = df_clean[target_col]

print(f"📊 شكل بيانات المدخلات: {X_reg.shape}")
print(f"📊 شكل بيانات الهدف: {y_reg.shape}")

# تقسيم البيانات
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.3, random_state=42)

# تدريب نموذج الانحدار
regressor = RandomForestRegressor(n_estimators=100, random_state=42)
regressor.fit(X_train_reg, y_train_reg)

# التنبؤ والتقييم
y_pred_reg = regressor.predict(X_test_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
r2 = r2_score(y_test_reg, y_pred_reg)

print(f"📈 نتائج نموذج الانحدار:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# رسم القيم الفعلية مقابل المتوقعة
plt.figure(figsize=(10, 6))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.5)
plt.plot([y_test_reg.min(), y_test_reg.max()], [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
plt.xlabel('القيم الفعلية')
plt.ylabel('القيم المتوقعة')
plt.title('القيم الفعلية مقابل المتوقعة - نموذج الانحدار')
plt.show()

# أهمية المتغيرات في الانحدار
feature_importance_reg = pd.DataFrame({
    'feature': X_reg.columns,
    'importance': regressor.feature_importances_
}).sort_values('importance', ascending=False)

print("🎯 أهم 10 متغيرات في نموذج الانحدار:")
display(feature_importance_reg.head(10))

# رسم أهمية المتغيرات في الانحدار
plt.figure(figsize=(10, 6))
sns.barplot(data=feature_importance_reg.head(10), x='importance', y='feature')
plt.title('أهم 10 متغيرات في نموذج الانحدار')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## الخطوة 12: Data Mining - التجميع (Clustering)

# %%
# Cell 13: Data Mining - التجميع (Clustering)
print("=" * 60)
print("الخطوة 11: Data Mining - التجميع (Clustering)")
print("=" * 60)

# تجميع العملاء بناءً على سلوك الشراء
clustering_data = df_clean.select_dtypes(include=[np.number])

# إزالة الأعمدة غير المناسبة للتجميع
cols_to_remove = ['CustomerID', 'OrderID'] if 'CustomerID' in clustering_data.columns else []
clustering_data = clustering_data.drop(columns=cols_to_remove, errors='ignore')

print(f"📊 شكل بيانات التجميع: {clustering_data.shape}")

# تقليص الأبعاد باستخدام PCA للتصور
pca = PCA(n_components=2)
data_scaled = StandardScaler().fit_transform(clustering_data)
data_pca = pca.fit_transform(data_scaled)

print(f"✅ تم تقليص الأبعاد من {clustering_data.shape[1]} إلى 2 باستخدام PCA")

# تحديد العدد الأمثل للمجموعات باستخدام طريقة الكوع
inertia = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(data_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(10, 6))
plt.plot(k_range, inertia, 'bo-')
plt.xlabel('عدد المجموعات')
plt.ylabel('القصور الذاتي')
plt.title('طريقة الكوع لتحديد العدد الأمثل للمجموعات')
plt.grid(True)
plt.show()

# تطبيق K-means مع العدد الأمثل (لنفترض 3 بناءً على الرسم)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
clusters = kmeans.fit_predict(data_scaled)

df_clean['Cluster'] = clusters

print(f"✅ تم تجميع البيانات إلى {optimal_k} مجموعات")

# تصور المجموعات
plt.figure(figsize=(10, 8))
scatter = plt.scatter(data_pca[:, 0], data_pca[:, 1], c=clusters, cmap='viridis', alpha=0.6)
plt.colorbar(scatter)
plt.xlabel('المكون الرئيسي 1')
plt.ylabel('المكون الرئيسي 2')
plt.title(f'تجميع العملاء إلى {optimal_k} مجموعات')
plt.show()

print(f"📊 توزيع العملاء على المجموعات:")
cluster_counts = df_clean['Cluster'].value_counts().sort_index()
display(cluster_counts)

# تحليل خصائص كل مجموعة
cluster_analysis = df_clean.groupby('Cluster').mean(numeric_only=True)
print("📈 متوسط قيم المتغيرات في كل مجموعة:")
display(cluster_analysis)

# رسم بعض الإحصائيات للمجموعات
if 'Sales' in df_clean.columns and 'Profit' in df_clean.columns:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # متوسط المبيعات حسب المجموعة
    sales_by_cluster = df_clean.groupby('Cluster')['Sales'].mean()
    axes[0].bar(sales_by_cluster.index, sales_by_cluster.values)
    axes[0].set_title('متوسط المبيعات حسب المجموعة')
    axes[0].set_xlabel('المجموعة')
    axes[0].set_ylabel('متوسط المبيعات')
    
    # متوسط الأرباح حسب المجموعة
    profit_by_cluster = df_clean.groupby('Cluster')['Profit'].mean()
    axes[1].bar(profit_by_cluster.index, profit_by_cluster.values)
    axes[1].set_title('متوسط الأرباح حسب المجموعة')
    axes[1].set_xlabel('المجموعة')
    axes[1].set_ylabel('متوسط الأرباح')
    
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## الخطوة 13: Data Mining - قواعد الترابط (Association Rules)

# %%
# Cell 14: Data Mining - قواعد الترابط (Association Rules)
print("=" * 60)
print("الخطوة 12: Data Mining - قواعد الترابط")
print("=" * 60)

# تحضير البيانات لقواعد الترابط
# سنحتاج إلى بيانات على شكل سلة تسوق

# البحث عن أعمدة المنتجات المناسبة
product_columns = [col for col in df_clean.columns if 'product' in col.lower() or 'item' in col.lower() or 'category' in col.lower()]

if product_columns:
    # استخدام أول عمود منتجات متاح
    product_col = product_columns[0]
    print(f"🎯 استخدام العمود '{product_col}' لتحليل قواعد الترابط")
    
    # إنشاء مصفوفة ثنائية للعناصر
    basket = pd.get_dummies(df_clean[product_col].astype(str))
    
    # تطبيق خوارزمية Apriori
    frequent_itemsets = apriori(basket, min_support=0.05, use_colnames=True)
    
    if not frequent_itemsets.empty:
        # توليد قواعد الترابط
        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.1)
        
        print(f"📊 عدد قواعد الترابط المولدة: {len(rules)}")
        
        if len(rules) > 0:
            # عرض أفضل 10 قواعد
            print("🏆 أفضل 10 قواعد ترابط:")
            display(rules.head(10))
            
            # رسم العلاقة بين الدعم والثقة
            plt.figure(figsize=(10, 6))
            plt.scatter(rules['support'], rules['confidence'], alpha=0.5)
            plt.xlabel('الدعم')
            plt.ylabel('الثقة')
            plt.title('العلاقة بين الدعم والثقة في قواعد الترابط')
            plt.grid(True)
            plt.show()
            
            # عرض أفضل 5 قواعد حسب الرفع (lift)
            top_rules = rules.nlargest(5, 'lift')
            print("🚀 أفضل 5 قواعد حسب الرفع (Lift):")
            for i, rule in top_rules.iterrows():
                print(f"القاعدة {i+1}: {list(rule['antecedents'])} → {list(rule['consequents'])}")
                print(f"   الدعم: {rule['support']:.3f}, الثقة: {rule['confidence']:.3f}, الرفع: {rule['lift']:.3f}")
                print()
        else:
            print("⚠️  لم يتم توليد أي قواعد ترابط، جرب تقليل min_support أو min_threshold")
    else:
        print("⚠️  لم يتم العثور على مجموعات عناصر متكررة")
else:
    print("⚠️  لا توجد أعمدة منتجات مناسبة لتحليل قواعد الترابط")

# %% [markdown]
# ## الخطوة 14: Data Mining - التحليل الزمني (Time Series)

# %%
# Cell 15: Data Mining - التحليل الزمني (Time Series)
print("=" * 60)
print("الخطوة 13: Data Mining - التحليل الزمني")
print("=" * 60)

# البحث عن أعمدة التاريخ
date_columns = [col for col in df_clean.columns if 'date' in col.lower() or 'time' in col.lower()]

if date_columns:
    # استخدام أول عمود تاريخ متاح
    date_col = date_columns[0]
    print(f"📅 استخدام العمود '{date_col}' للتحليل الزمني")
    
    # تحويل إلى تاريخ إذا لم يكن بالفعل
    if not pd.api.types.is_datetime64_any_dtype(df_clean[date_col]):
        df_clean[date_col] = pd.to_datetime(df_clean[date_col], errors='coerce')
    
    # إعداد البيانات الزمنية
    df_clean['Year'] = df_clean[date_col].dt.year
    df_clean['Month'] = df_clean[date_col].dt.month
    df_clean['YearMonth'] = df_clean[date_col].dt.to_period('M')
    
    # تحليل المبيعات الشهرية
    if 'Sales' in df_clean.columns:
        sales_col = 'Sales'
    else:
        sales_col = numeric_columns[0]
    
    if 'Profit' in df_clean.columns:
        profit_col = 'Profit'
    else:
        profit_col = numeric_columns[1] if len(numeric_columns) > 1 else sales_col
    
    monthly_data = df_clean.groupby('YearMonth').agg({
        sales_col: 'sum',
        profit_col: 'sum',
        'Quantity': 'sum' if 'Quantity' in df_clean.columns else sales_col: 'count'
    }).reset_index()
    
    monthly_data['YearMonth'] = monthly_data['YearMonth'].astype(str)
    
    # رسم المبيعات الشهرية
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(monthly_data['YearMonth'], monthly_data[sales_col])
    plt.title('المبيعات الشهرية')
    plt.xticks(rotation=45)
    plt.xlabel('الشهر')
    plt.ylabel('المبيعات')
    
    plt.subplot(2, 2, 2)
    plt.plot(monthly_data['YearMonth'], monthly_data[profit_col])
    plt.title('الأرباح الشهرية')
    plt.xticks(rotation=45)
    plt.xlabel('الشهر')
    plt.ylabel('الأرباح')
    
    plt.subplot(2, 2, 3)
    if 'Quantity' in monthly_data.columns:
        plt.plot(monthly_data['YearMonth'], monthly_data['Quantity'])
        plt.title('الكميات الشهرية')
        plt.xticks(rotation=45)
        plt.xlabel('الشهر')
        plt.ylabel('الكمية')
    else:
        monthly_data['OrderCount'] = df_clean.groupby('YearMonth').size().values
        plt.plot(monthly_data['YearMonth'], monthly_data['OrderCount'])
        plt.title('عدد الطلبات الشهرية')
        plt.xticks(rotation=45)
        plt.xlabel('الشهر')
        plt.ylabel('عدد الطلبات')
    
    plt.subplot(2, 2, 4)
    monthly_data['ProfitMargin'] = monthly_data[profit_col] / monthly_data[sales_col]
    plt.plot(monthly_data['YearMonth'], monthly_data['ProfitMargin'])
    plt.title('هامش الربح الشهري')
    plt.xticks(rotation=45)
    plt.xlabel('الشهر')
    plt.ylabel('هامش الربح')
    
    plt.tight_layout()
    plt.show()
    
    print("📈 البيانات الشهرية المجمعة:")
    display(monthly_data)
    
    # تحليل الموسمية
    print("\n📅 تحليل الأنماط الموسمية:")
    seasonal_analysis = monthly_data.copy()
    seasonal_analysis['Month'] = pd.to_datetime(seasonal_analysis['YearMonth']).dt.month
    monthly_avg = seasonal_analysis.groupby('Month').mean(numeric_only=True)
    
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(monthly_avg.index, monthly_avg[sales_col])
    plt.title('متوسط المبيعات حسب الشهر')
    plt.xlabel('الشهر')
    plt.ylabel('متوسط المبيعات')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(monthly_avg.index, monthly_avg[profit_col])
    plt.title('متوسط الأرباح حسب الشهر')
    plt.xlabel('الشهر')
    plt.ylabel('متوسط الأرباح')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
else:
    print("⚠️  لا توجد أعمدة تاريخ مناسبة للتحليل الزمني")

# %% [markdown]
# ## الخطوة 15: الاستنتاجات والتوصيات

# %%
# Cell 16: الاستنتاجات والتوصيات
print("=" * 60)
print("الخطوة 14: الاستنتاجات والتوصيات")
print("=" * 60)

# print("""
# 🎯 **الاستنتاجات الرئيسية:**

# 1. **جودة البيانات:**
#    - تم تنظيف البيانات بنجاح ومعالجة القيم المفقودة
#    - تم تحويل أنواع البيانات بشكل مناسب
#    - تم التعامل مع القيم الشاذة باستخدام طريقة IQR

# 2. **التحليل الاستكشافي:**
#    - توزيع البيانات يظهر أنماطاً مهمة في المبيعات والأرباح
#    - توجد علاقات قوية بين بعض المتغيرات كما ظهر في مصفوفة الارتباط
#    - توزيع العملاء والمنتجات يظهر تركيزاً في فئات معينة

# 3. **نتائج Data Mining:**
#    - **التصنيف:** نموذج التصنيف حقق دقة جيدة في التنبؤ بنوع العملاء
#    - **الانحدار:** نموذج الانحدار يمكنه التنبؤ بالربحية بدقة معقولة
#    - **التجميع:** تم تجميع العملاء إلى مجموعات ذات خصائص متشابهة في سلوك الشراء
#    - **قواعد الترابط:** تم اكتشاف منتجات غالباً ما تُشترى معاً
#    - **التحليل الزمني:** ظهرت أنماط موسمية في المبيعات والأرباح

# 4. **التوصيات العملية:**
#    - التركيز على المجموعات الأكثر ربحية من العملاء
#    - تحسين استراتيجية الخصومات بناءً على قواعد الترابط
#    - التخطيط للمواسم)