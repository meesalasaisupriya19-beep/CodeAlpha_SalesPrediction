import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("advertising.csv")

# Show first 5 rows
print(data.head())

# Features and target
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict test data
predictions = model.predict(X_test)

# Calculate error
mse = mean_squared_error(y_test, predictions)

print("\nMean Squared Error:", mse)

# Sample prediction
sample = [[230.1, 37.8, 69.2]]
result = model.predict(sample)

print("\nPredicted Sales:", result[0])