import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.DataFrame({
    "study_hours": [2, 3, 5, 1, 4,5,6,7,8,9],
    "attendance": [80, 90, 85, 70, 95, 88, 92, 75, 90,100],
    "result": [0, 1, 1, 0, 1, 1, 1, 0, 1, 1]
})

X = data[["study_hours", "attendance"]]
y = data["result"]

model = DecisionTreeClassifier(
    criterion = "gini",
    max_depth = 3,
    random_state = 42
)

model.fit(X, y)
predictions = model.predict([[2, 80]])
print("Predictions:", "pass" if predictions[0] == 1 else "fail")
print("feature importances:", model.feature_importances_)
