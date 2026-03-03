
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load dataset
df = pd.read_csv("D:\Downloads/archive (1)/bmw_global_sales_2018_2025.csv")

# Select only continuous numerical features
features_to_normalize = [
    "Units_Sold",
    "Avg_Price_EUR",
    "Revenue_EUR",
    "BEV_Share",
    "Premium_Share",
    "GDP_Growth",
    "Fuel_Price_Index"
]

# Initialize scaler
scaler = MinMaxScaler()

# Apply normalization
df[features_to_normalize] = scaler.fit_transform(df[features_to_normalize])

# Preview results
print(df.head())




# Step 3: Create High_Sales target
median_units = df['Units_Sold'].median()
df['High_Sales'] = df['Units_Sold'].apply(lambda x: 1 if x > median_units else 0)

# Drop Units_Sold from features
df = df.drop('Units_Sold', axis=1)


# Step 4: Encode categorical features
from sklearn.preprocessing import LabelEncoder

le_region = LabelEncoder()
df['Region_encoded'] = le_region.fit_transform(df['Region'])

le_model = LabelEncoder()
df['Model_encoded'] = le_model.fit_transform(df['Model'])

# Preview results
print(df[['High_Sales', 'Region', 'Region_encoded', 'Model', 'Model_encoded']].head())



# Define features (X) and target (y)
X = df[['Avg_Price_EUR', 'Revenue_EUR', 'BEV_Share', 'Premium_Share', 
        'GDP_Growth', 'Fuel_Price_Index', 'Region_encoded', 'Model_encoded']]
y = df['High_Sales']

# Preview
print(X.head())
print(y.head())




from sklearn.model_selection import train_test_split

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Preview shapes
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)




from sklearn.neighbors import KNeighborsClassifier

# Create KNN classifier with k neighbors
k = 5
knn = KNeighborsClassifier(n_neighbors=k)

# Train the model
knn.fit(X_train, y_train)

print(f"KNN model trained with k={k}")





# Step 8: Predict on the test set
y_pred = knn.predict(X_test)

# Step 9: Evaluate the model
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Precision, Recall, F1-score
print("Classification Report:\n", classification_report(y_test, y_pred))




import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

# Test k values from 1 to 20
accuracies = []
for k in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred_k = knn.predict(X_test)
    accuracies.append(accuracy_score(y_test, y_pred_k))

# Plot accuracy vs k
plt.plot(range(1, 21), accuracies, marker='o')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy for Different k')
plt.show()


import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

sns.countplot(x=y_pred)
plt.title("Predicted High vs Low Sales")
plt.show()

from sklearn.metrics import roc_curve, auc

y_prob = knn.predict_proba(X_test)[:,1]  # probability for class 1
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


# -----------------------------
# Feature Correlation Heatmap
# -----------------------------
import matplotlib.pyplot as plt
import numpy as np

# Select only numerical columns for correlation
numerical_df = df[['Avg_Price_EUR', 'Revenue_EUR', 'BEV_Share',
                   'Premium_Share', 'GDP_Growth', 'Fuel_Price_Index',
                   'Region_encoded', 'Model_encoded', 'High_Sales']]

# Compute correlation matrix
correlation_matrix = numerical_df.corr()

# Create heatmap
plt.figure()
plt.imshow(correlation_matrix)
plt.colorbar()

# Add feature names on axes
plt.xticks(np.arange(len(correlation_matrix.columns)),
           correlation_matrix.columns, rotation=90)
plt.yticks(np.arange(len(correlation_matrix.columns)),
           correlation_matrix.columns)

plt.title("Feature Correlation Heatmap")
plt.show()