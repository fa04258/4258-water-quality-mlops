
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def test_preprocessed_data():
    X_train, X_test, y_train, y_test = joblib.load(
        "artifacts/processed_data.joblib"
    )

    assert len(X_train) > 0
    assert len(X_test) > 0
    assert X_train.shape[1] == 9


def test_model_performance():
    X_train, X_test, y_train, y_test = joblib.load(
        "artifacts/processed_data.joblib"
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Model Accuracy:", accuracy)

    assert accuracy >= 0.60
