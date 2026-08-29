import os
import pickle
import pandas as pd


def test_model_file_exists():
    assert os.path.exists("student_placement_model.pkl")


def test_model_accuracy():
    data = pd.read_csv("data/student_placement.csv")

    X = data.drop("Placement", axis=1)
    y = data["Placement"]

    with open("student_placement_model.pkl", "rb") as file:
        model = pickle.load(file)

    predictions = model.predict(X)

    accuracy = (predictions == y).mean()

    print("Model Accuracy:", accuracy)

    assert accuracy >= 0.80