import joblib

# Load saved model
model = joblib.load("model.pkl")

# Example flower data
# [sepal length, sepal width, petal length, petal width]

sample = [[5.1, 3.5, 1.4, 0.2]]

# Predict
prediction = model.predict(sample)

# Flower names
flowers = ["Setosa", "Versicolor", "Virginica"]

print("Predicted Flower:", flowers[prediction[0]])