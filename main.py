# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# Step 2: Load dataset
data = pd.read_csv("weather.csv")

print("First 5 rows:")
print(data.head())

print("\nDataset Info:")
print(data.info())

# Step 3: Preprocessing

# Remove missing values
data = data.dropna()

# Convert yes/no to 1/0
data['rainfall'] = data['rainfall'].map({'yes': 1, 'no': 0})

# Drop unnecessary column
data = data.drop('day', axis=1)

# Step 4: Define X and y
X = data.drop('rainfall', axis=1)
y = data['rainfall']

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Step 7: Test model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

# Step 8: Save model
pickle.dump(model, open("rain_model.pkl", "wb"))

print("\nModel saved successfully as rain_model.pkl")