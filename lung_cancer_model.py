import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("lungcancer.csv")

# Encode categorical columns
le = LabelEncoder()

data["GENDER"] = le.fit_transform(data["GENDER"])
data["LUNG_CANCER"] = le.fit_transform(data["LUNG_CANCER"])

# Features and Target
X = data.drop("LUNG_CANCER", axis=1)
y = data["LUNG_CANCER"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=50
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)
