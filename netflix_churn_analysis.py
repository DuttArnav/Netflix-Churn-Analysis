"""
Netflix Customer Churn Analysis
Comprehensive analysis including EDA, data cleaning, visualizations, 
statistical analysis, and predictive modeling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 80)
print("NETFLIX CUSTOMER CHURN ANALYSIS")
print("=" * 80)

# ============================================================================
# 1. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================
print("\n1. LOADING DATA...")
df = pd.read_csv('netflix_customer_churn.csv')
print(f"Dataset shape: {df.shape}")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n" + "=" * 80)
print("2. EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# Basic information
print("\n2.1 Dataset Info:")
print(df.info())

print("\n2.2 First few rows:")
print(df.head())

print("\n2.3 Summary Statistics:")
print(df.describe())

print("\n2.4 Data Types:")
print(df.dtypes)

print("\n2.5 Missing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing Count'] > 0])
if missing_df[missing_df['Missing Count'] > 0].empty:
    print("No missing values found!")

print("\n2.6 Duplicate Records:")
print(f"Number of duplicates: {df.duplicated().sum()}")

print("\n2.7 Target Variable Distribution (Churned):")
churn_counts = df['churned'].value_counts()
churn_pct = df['churned'].value_counts(normalize=True) * 100
print(f"Not Churned (0): {churn_counts[0]} ({churn_pct[0]:.2f}%)")
print(f"Churned (1): {churn_counts[1]} ({churn_pct[1]:.2f}%)")

print("\n2.8 Categorical Variables:")
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
if 'customer_id' in categorical_cols:
    categorical_cols.remove('customer_id')
print(f"Categorical columns: {categorical_cols}")

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

print("\n2.9 Numerical Variables Summary:")
numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'churned' in numerical_cols:
    numerical_cols.remove('churned')
print(f"Numerical columns: {numerical_cols}")

# ============================================================================
# 3. DATA CLEANING AND PREPROCESSING
# ============================================================================
print("\n" + "=" * 80)
print("3. DATA CLEANING AND PREPROCESSING")
print("=" * 80)

# Create a copy for preprocessing
df_clean = df.copy()

# Remove customer_id as it's not useful for modeling
df_clean = df_clean.drop('customer_id', axis=1)

# Check for any outliers or anomalies
print("\n3.1 Checking for outliers in numerical columns:")
for col in numerical_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df_clean[(df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)]
    print(f"{col}: {len(outliers)} outliers ({len(outliers)/len(df_clean)*100:.2f}%)")

# Encode categorical variables
print("\n3.2 Encoding categorical variables...")
label_encoders = {}
df_encoded = df_clean.copy()

for col in categorical_cols:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_clean[col])
    label_encoders[col] = le
    print(f"Encoded {col}: {len(le.classes_)} unique values")

# Prepare features and target
X = df_encoded.drop('churned', axis=1)
y = df_encoded['churned']

print(f"\n3.3 Final dataset shape: {df_encoded.shape}")
print(f"Features: {X.shape[1]}, Target: {y.shape[0]}")

# ============================================================================
# 4. VISUALIZATIONS
# ============================================================================
print("\n" + "=" * 80)
print("4. CREATING VISUALIZATIONS")
print("=" * 80)

# Create a figure with multiple subplots
fig = plt.figure(figsize=(20, 15))

# 4.1 Churn distribution
ax1 = plt.subplot(3, 3, 1)
churn_counts.plot(kind='bar', ax=ax1, color=['#2ecc71', '#e74c3c'])
ax1.set_title('Churn Distribution', fontsize=14, fontweight='bold')
ax1.set_xlabel('Churned')
ax1.set_ylabel('Count')
ax1.set_xticklabels(['Not Churned', 'Churned'], rotation=0)
for i, v in enumerate(churn_counts):
    ax1.text(i, v, str(v), ha='center', va='bottom')

# 4.2 Age distribution by churn
ax2 = plt.subplot(3, 3, 2)
df.groupby('churned')['age'].plot(kind='hist', alpha=0.6, ax=ax2, bins=20)
ax2.set_title('Age Distribution by Churn Status', fontsize=14, fontweight='bold')
ax2.set_xlabel('Age')
ax2.set_ylabel('Frequency')
ax2.legend(['Not Churned', 'Churned'])

# 4.3 Subscription type vs churn
ax3 = plt.subplot(3, 3, 3)
subscription_churn = pd.crosstab(df['subscription_type'], df['churned'])
subscription_churn.plot(kind='bar', ax=ax3, color=['#3498db', '#e74c3c'])
ax3.set_title('Churn by Subscription Type', fontsize=14, fontweight='bold')
ax3.set_xlabel('Subscription Type')
ax3.set_ylabel('Count')
ax3.legend(['Not Churned', 'Churned'])
ax3.tick_params(axis='x', rotation=45)

# 4.4 Region vs churn
ax4 = plt.subplot(3, 3, 4)
region_churn = pd.crosstab(df['region'], df['churned'])
region_churn.plot(kind='bar', ax=ax4, color=['#3498db', '#e74c3c'])
ax4.set_title('Churn by Region', fontsize=14, fontweight='bold')
ax4.set_xlabel('Region')
ax4.set_ylabel('Count')
ax4.legend(['Not Churned', 'Churned'])
ax4.tick_params(axis='x', rotation=45)

# 4.5 Payment method vs churn
ax5 = plt.subplot(3, 3, 5)
payment_churn = pd.crosstab(df['payment_method'], df['churned'])
payment_churn.plot(kind='bar', ax=ax5, color=['#3498db', '#e74c3c'])
ax5.set_title('Churn by Payment Method', fontsize=14, fontweight='bold')
ax5.set_xlabel('Payment Method')
ax5.set_ylabel('Count')
ax5.legend(['Not Churned', 'Churned'])
ax5.tick_params(axis='x', rotation=45)

# 4.6 Watch hours distribution
ax6 = plt.subplot(3, 3, 6)
df.groupby('churned')['watch_hours'].plot(kind='hist', alpha=0.6, ax=ax6, bins=30)
ax6.set_title('Watch Hours Distribution by Churn', fontsize=14, fontweight='bold')
ax6.set_xlabel('Watch Hours')
ax6.set_ylabel('Frequency')
ax6.legend(['Not Churned', 'Churned'])

# 4.7 Last login days vs churn
ax7 = plt.subplot(3, 3, 7)
df.groupby('churned')['last_login_days'].plot(kind='hist', alpha=0.6, ax=ax7, bins=30)
ax7.set_title('Last Login Days Distribution by Churn', fontsize=14, fontweight='bold')
ax7.set_xlabel('Last Login Days')
ax7.set_ylabel('Frequency')
ax7.legend(['Not Churned', 'Churned'])

# 4.8 Correlation heatmap
ax8 = plt.subplot(3, 3, 8)
correlation_matrix = df_encoded.corr()
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, ax=ax8, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
ax8.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')

# 4.9 Monthly fee vs churn
ax9 = plt.subplot(3, 3, 9)
df.groupby('churned')['monthly_fee'].plot(kind='hist', alpha=0.6, ax=ax9, bins=20)
ax9.set_title('Monthly Fee Distribution by Churn', fontsize=14, fontweight='bold')
ax9.set_xlabel('Monthly Fee')
ax9.set_ylabel('Frequency')
ax9.legend(['Not Churned', 'Churned'])

plt.tight_layout()
plt.savefig('netflix_churn_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()  # Display the plot
print("Visualizations saved to 'netflix_churn_visualizations.png'")

# Additional detailed visualizations
fig2, axes = plt.subplots(2, 2, figsize=(16, 12))

# Device vs churn
device_churn = pd.crosstab(df['device'], df['churned'])
device_churn.plot(kind='bar', ax=axes[0, 0], color=['#3498db', '#e74c3c'])
axes[0, 0].set_title('Churn by Device Type', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Device')
axes[0, 0].set_ylabel('Count')
axes[0, 0].legend(['Not Churned', 'Churned'])
axes[0, 0].tick_params(axis='x', rotation=45)

# Gender vs churn
gender_churn = pd.crosstab(df['gender'], df['churned'])
gender_churn.plot(kind='bar', ax=axes[0, 1], color=['#3498db', '#e74c3c'])
axes[0, 1].set_title('Churn by Gender', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Gender')
axes[0, 1].set_ylabel('Count')
axes[0, 1].legend(['Not Churned', 'Churned'])
axes[0, 1].tick_params(axis='x', rotation=0)

# Favorite genre vs churn
genre_churn = pd.crosstab(df['favorite_genre'], df['churned'])
genre_churn.plot(kind='bar', ax=axes[1, 0], color=['#3498db', '#e74c3c'])
axes[1, 0].set_title('Churn by Favorite Genre', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Favorite Genre')
axes[1, 0].set_ylabel('Count')
axes[1, 0].legend(['Not Churned', 'Churned'])
axes[1, 0].tick_params(axis='x', rotation=45)

# Number of profiles vs churn
profiles_churn = pd.crosstab(df['number_of_profiles'], df['churned'])
profiles_churn.plot(kind='bar', ax=axes[1, 1], color=['#3498db', '#e74c3c'])
axes[1, 1].set_title('Churn by Number of Profiles', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Number of Profiles')
axes[1, 1].set_ylabel('Count')
axes[1, 1].legend(['Not Churned', 'Churned'])
axes[1, 1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('netflix_churn_detailed_visualizations.png', dpi=300, bbox_inches='tight')
plt.show()  # Display the plot
print("Detailed visualizations saved to 'netflix_churn_detailed_visualizations.png'")

# ============================================================================
# 5. STATISTICAL ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("5. STATISTICAL ANALYSIS")
print("=" * 80)

print("\n5.1 Churn Rate by Categories:")

# Churn rate by subscription type
print("\nChurn Rate by Subscription Type:")
subscription_churn_rate = df.groupby('subscription_type')['churned'].agg(['mean', 'count'])
subscription_churn_rate.columns = ['Churn Rate', 'Count']
print(subscription_churn_rate)

# Churn rate by region
print("\nChurn Rate by Region:")
region_churn_rate = df.groupby('region')['churned'].agg(['mean', 'count'])
region_churn_rate.columns = ['Churn Rate', 'Count']
print(region_churn_rate.sort_values('Churn Rate', ascending=False))

# Churn rate by payment method
print("\nChurn Rate by Payment Method:")
payment_churn_rate = df.groupby('payment_method')['churned'].agg(['mean', 'count'])
payment_churn_rate.columns = ['Churn Rate', 'Count']
print(payment_churn_rate.sort_values('Churn Rate', ascending=False))

# Churn rate by device
print("\nChurn Rate by Device:")
device_churn_rate = df.groupby('device')['churned'].agg(['mean', 'count'])
device_churn_rate.columns = ['Churn Rate', 'Count']
print(device_churn_rate.sort_values('Churn Rate', ascending=False))

print("\n5.2 Statistical Comparison (Churned vs Not Churned):")
churned = df[df['churned'] == 1]
not_churned = df[df['churned'] == 0]

comparison_stats = pd.DataFrame({
    'Not Churned Mean': not_churned[numerical_cols].mean(),
    'Churned Mean': churned[numerical_cols].mean(),
    'Difference': churned[numerical_cols].mean() - not_churned[numerical_cols].mean(),
    'Pct Difference': ((churned[numerical_cols].mean() - not_churned[numerical_cols].mean()) / 
                       not_churned[numerical_cols].mean() * 100)
})
print(comparison_stats.round(2))

print("\n5.3 Feature Correlation with Churn:")
churn_corr = df_encoded.corr()['churned'].sort_values(ascending=False)
print(churn_corr)

print("\n5.4 Key Insights:")
print(f"- Average age (Churned): {churned['age'].mean():.2f} vs (Not Churned): {not_churned['age'].mean():.2f}")
print(f"- Average watch hours (Churned): {churned['watch_hours'].mean():.2f} vs (Not Churned): {not_churned['watch_hours'].mean():.2f}")
print(f"- Average last login days (Churned): {churned['last_login_days'].mean():.2f} vs (Not Churned): {not_churned['last_login_days'].mean():.2f}")
print(f"- Average monthly fee (Churned): {churned['monthly_fee'].mean():.2f} vs (Not Churned): {not_churned['monthly_fee'].mean():.2f}")

# ============================================================================
# 6. BUILDING CHURN PREDICTION MODEL
# ============================================================================
print("\n" + "=" * 80)
print("6. BUILDING CHURN PREDICTION MODEL")
print("=" * 80)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n6.1 Train/Test Split:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train multiple models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}

print("\n6.2 Training Models...")
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = (y_pred == y_test).mean()
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': accuracy,
        'auc_score': auc_score
    }
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc_score:.4f}")

# Find best model
best_model_name = max(results, key=lambda x: results[x]['auc_score'])
best_model = results[best_model_name]

print(f"\n6.3 Best Model: {best_model_name}")
print(f"   Accuracy: {best_model['accuracy']:.4f}")
print(f"   AUC Score: {best_model['auc_score']:.4f}")

# Detailed classification report for best model
print(f"\n6.4 Classification Report for {best_model_name}:")
print(classification_report(y_test, best_model['y_pred'], 
                          target_names=['Not Churned', 'Churned']))

# Confusion matrix
print(f"\n6.5 Confusion Matrix for {best_model_name}:")
cm = confusion_matrix(y_test, best_model['y_pred'])
print(cm)
print(f"True Negatives: {cm[0][0]}")
print(f"False Positives: {cm[0][1]}")
print(f"False Negatives: {cm[1][0]}")
print(f"True Positives: {cm[1][1]}")

# Feature importance (for tree-based models)
if best_model_name in ['Random Forest', 'Gradient Boosting']:
    print(f"\n6.6 Feature Importance (Top 10):")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model['model'].feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.head(10))

# ROC Curve visualization
fig3, ax = plt.subplots(figsize=(10, 8))
for name, result in results.items():
    fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
    ax.plot(fpr, tpr, label=f'{name} (AUC = {result["auc_score"]:.3f})', linewidth=2)

ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
plt.show()  # Display the plot
print("\nROC curves saved to 'roc_curves.png'")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print("\nGenerated files:")
print("1. netflix_churn_visualizations.png - Main visualizations")
print("2. netflix_churn_detailed_visualizations.png - Detailed visualizations")
print("3. roc_curves.png - Model comparison ROC curves")

