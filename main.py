import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

train = pd.read_csv("customer_churn_dataset-training-master.csv")
test = pd.read_csv("customer_churn_dataset-testing-master.csv")

pd.set_option('display.max_columns', None)
#print(train.head())
#print(train.info())
columns = ['Age','Tenure','Usage Frequency','Support Calls','Payment Delay',"Total Spend","Last Interaction","Churn"]
print(train[columns].describe())
#print(train.isnull().sum())
#print(train[train.isnull().all(axis=1)])

train = train.dropna()
test = test.dropna()
#print(train.isnull().sum())
#print(train.duplicated().sum())

print(train['Gender'].unique())
print(train['Subscription Type'].unique())

print(train['Churn'].value_counts())
print(train['Churn'].value_counts(normalize=True))

#1. Data Visualization
plt.figure(figsize=(6,4))
sns.boxplot(x="Churn", y="Usage Frequency",data=train)
plt.title('Difference in Usage Frequency Between Churned and Retained Customers')
plt.xlabel('Churn')
plt.ylabel('Usage Frequency')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Churn',y='Payment Delay',data=train)
plt.title("Impact of Payment Delay on Customer Churn")
plt.xlabel('Churn')
plt.ylabel('Payment Delay')
plt.show()

print(train.groupby('Subscription Type')['Churn'].mean())
print(train.groupby('Churn')[['Usage Frequency','Payment Delay']].mean())

# 2. Modeling
X = train[['Usage Frequency','Payment Delay','Support Calls']]
y = train['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
print(model.score(X_test, y_test))

# 3. Model Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", model.score(X_test, y_test))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 4. Prediction on Test Data
X_test_real = test[['Usage Frequency','Payment Delay','Support Calls']]
predictions = model.predict(X_test_real)
print(predictions)

test_result = test.copy()
test_result['Predicted_churn'] = predictions

print(test_result[['CustomerID','Predicted_churn']].head(10))

# 5. Feature Importance Analysis
coef_df = pd.DataFrame({
    'Feature': X.columns,
    "Coefficient": model.coef_[0]
})

print(coef_df)