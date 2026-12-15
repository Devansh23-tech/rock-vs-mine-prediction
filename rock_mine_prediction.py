
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Sonar dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv"

data = pd.read_csv(url, header=None)

# Separate input and output
X = data.iloc[:, :-1]
Y = data.iloc[:, -1]

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

# Train machine learning model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, Y_train)

# Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(Y_test, predictions)

print("Rock vs Mine Prediction System")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Predict a sample
sample = X_test.iloc[[0]]
result = model.predict(sample)

if result[0] == "R":
    print("Prediction: ROCK")
else:
    print("Prediction: MINE")
