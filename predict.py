import joblib
from sklearn.datasets import load_breast_cancer


def main():
    # Load saved model
    artifact = joblib.load("artifacts/breast_cancer_model.joblib")

    model = artifact["model"]
    target_names = artifact["target_names"]

    # Load sample data (just to test prediction)
    data = load_breast_cancer()
    sample = data.data[0].reshape(1, -1)  # take first patient

    prediction = model.predict(sample)[0]

    print(" Prediction result:")
    print(f"Class: {prediction} ({target_names[prediction]})")


if __name__ == "__main__":
    main()
