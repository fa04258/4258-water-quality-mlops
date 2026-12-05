
import joblib
import mlflow
import mlflow.sklearn

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load preprocessed dataset
X_train, X_test, y_train, y_test = joblib.load(
    "artifacts/processed_data.joblib"
)

# Create MLflow experiment
mlflow.set_experiment("Water_Quality_Classification")

# Define two classification models
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train and track both models
for name, model in models.items():

    with mlflow.start_run(run_name=name):

        print("\nTraining:", name)

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation metrics
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Log parameters
        mlflow.log_param("model_name", name)

        if name == "Random_Forest":
            mlflow.log_param("n_estimators", 100)
            mlflow.log_param("random_state", 42)

        if name == "Logistic_Regression":
            mlflow.log_param("max_iter", 1000)

        # Log evaluation metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Log confusion matrix
        cm = confusion_matrix(y_test, predictions)
        print("Confusion Matrix:\n", cm)

        # Save model in MLflow
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1 Score:", round(f1, 4))

print("\nMLflow tracking completed successfully!")
