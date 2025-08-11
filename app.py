# --- 1. IMPORT NECESSARY LIBRARIES ---
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 2. LOAD THE DATASET ---
# Load the California Housing dataset from scikit-learn
housing = fetch_california_housing()

# Convert it into a pandas DataFrame
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['PRICE'] = housing.target

# --- 3. PREPARE DATA FOR CLASSIFICATION ---
# Logistic regression needs a categorical target. We will create one.
# Goal: Predict if a house price is 'High' or 'Not High'.

# First, find the median price to use as our threshold.
price_median = df['PRICE'].median()
print(f"The median house price is: ${price_median * 100:.2f}k")

# Create a new column 'High_Price'.
# If the price is above the median, it gets a 1 (True).
# Otherwise, it gets a 0 (False).
df['High_Price'] = (df['PRICE'] > price_median).astype(int)

print("\nFirst 5 rows with the new 'High_Price' target column:")
print(df[['PRICE', 'High_Price']].head())


# --- 4. DEFINE FEATURES (X) AND TARGET (y) ---
# The features are all columns except our original and new target variables.
X = df.drop(['PRICE', 'High_Price'], axis=1)

# The target is our new binary 'High_Price' column.
y = df['High_Price']

# Split the data into training (80%) and testing (20%) sets.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# --- 5. BUILD AND TRAIN THE LOGISTIC REGRESSION MODEL ---
print("\n--- Training Logistic Regression Model ---")

# Create an instance of the model.
# `max_iter` is increased to ensure the model has enough iterations to find the best solution.
log_model = LogisticRegression(max_iter=2000)

# Train the model using the training data.
log_model.fit(X_train, y_train)
print("Model training complete.")


# --- 6. EVALUATE THE MODEL ---
print("\n--- Evaluating Model Performance ---")

# Make predictions on the unseen test data.
y_pred = log_model.predict(X_test)

# Calculate the model's accuracy.
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.4f}")
print(f"This means the model correctly classified {accuracy:.2%} of the houses in the test set.")

# Display a more detailed performance report.
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not High Price', 'High Price']))


# --- 7. VISUALIZE THE CONFUSION MATRIX ---
print("\n--- Generating Visualization ---")

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Create a heatmap for visualization using seaborn
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not High Price', 'High Price'],
            yticklabels=['Not High Price', 'High Price'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix for Logistic Regression')
plt.show()
