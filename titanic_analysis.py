from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "train.csv"
PLOT_DIR = BASE_DIR / "titanic_plots"
CLEAN_FILE = BASE_DIR / "cleaned_titanic.csv"
def main():
    print("=" * 65)
    print("TITANIC DATA ANALYSIS AND SURVIVAL PREDICTION")
    print("=" * 65)
    # Part 1: Load and inspect the original training data.
    data = pd.read_csv(DATA_FILE)
    print("\nPART 1 - DATASET OVERVIEW")
    print("\nFirst 10 records:")
    print(data.head(10).to_string(index=False))
    print("\nLast 5 records:")
    print(data.tail().to_string(index=False))
    print(f"\nRows: {data.shape[0]} | Columns: {data.shape[1]}")
    print("\nColumn data types:")
    print(data.dtypes.to_string())
    print("\nStatistical summary:")
    print(data.describe(include="all").transpose().to_string())
    numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = data.select_dtypes(exclude=np.number).columns.tolist()
    print(f"\nNumerical columns: {numeric_columns}")
    print(f"Categorical columns: {categorical_columns}")
    print(
        "\nSurvived is the target: 1 means the passenger survived, "
        "and 0 means they did not."
    )
    print(
        "Passenger information includes class, name, sex, age, family aboard, "
        "ticket, fare, cabin, and port of embarkation."
    )
    print("Class, sex, age, family aboard, fare, and embarkation may help predict survival.")
    # Part 2: Clean a copy for analysis and save a readable cleaned CSV.
    print("\nPART 2 - DATA CLEANING")
    missing_count = data.isna().sum()
    missing_percent = data.isna().mean().mul(100)
    missing_report = pd.DataFrame(
        {"Missing values": missing_count, "Missing percent": missing_percent.round(2)}
    )
    print("\nMissing values before cleaning:")
    print(missing_report.to_string())
    cleaned = data.copy()
    duplicate_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()
    print(f"\nDuplicate rows removed: {duplicate_count}")
    # Remove accidental spaces and make text categories consistent.
    for column in cleaned.columns:
        if pd.api.types.is_string_dtype(cleaned[column]):
            cleaned[column] = cleaned[column].str.strip()
    cleaned["Sex"] = cleaned["Sex"].str.lower()
    cleaned["Embarked"] = cleaned["Embarked"].str.upper()
    # Fill missing values for the cleaned CSV; the model uses its own
    # training-only imputers below to prevent data leakage.
    cleaned["Age"] = cleaned["Age"].fillna(cleaned["Age"].median())
    cleaned["Fare"] = cleaned["Fare"].fillna(cleaned["Fare"].median())
    cleaned["Embarked"] = cleaned["Embarked"].fillna(cleaned["Embarked"].mode()[0])
    cleaned["Cabin"] = cleaned["Cabin"].fillna("Unknown")
    cleaned.to_csv(CLEAN_FILE, index=False)
    print(f"Saved cleaned data to: {CLEAN_FILE}")
    print("\nMissing values after cleaning:")
    print(cleaned.isna().sum().to_string())
    print("\nPotential outliers using the IQR rule (before imputation):")
    for column in ("Age", "Fare"):
        values = data[column].dropna()
        lower = values.quantile(0.25) - 1.5 * (values.quantile(0.75) - values.quantile(0.25))
        upper = values.quantile(0.75) + 1.5 * (values.quantile(0.75) - values.quantile(0.25))
        count = int(((values < lower) | (values > upper)).sum())
        print(f"{column}: {count} possible outliers (kept; unusual values can be real passengers).")
    print(
        "\nModel columns left out: PassengerId is only an identifier; Name and Ticket "
        "are high-cardinality text; Cabin is mostly missing. They are excluded to "
        "keep this beginner model simple."
    )
    # Part 3: Explore survival patterns.
    print("\nPART 3 - EXPLORATORY DATA ANALYSIS")
    survivor_counts = cleaned["Survived"].value_counts().reindex([0, 1], fill_value=0)
    survival_rate = cleaned["Survived"].mean() * 100
    print(f"Did not survive: {survivor_counts[0]}")
    print(f"Survived: {survivor_counts[1]}")
    print(f"Overall survival percentage: {survival_rate:.1f}%")
    gender_rates = cleaned.groupby("Sex", observed=False)["Survived"].mean().mul(100)
    class_rates = cleaned.groupby("Pclass", observed=False)["Survived"].mean().mul(100)
    age_averages = cleaned.groupby("Survived")["Age"].mean()
    fare_averages = cleaned.groupby("Survived")["Fare"].mean()
    print("\nSurvival rate by gender (%):")
    print(gender_rates.round(1).to_string())
    print("\nSurvival rate by passenger class (%):")
    print(class_rates.round(1).to_string())
    print("\nAverage age by outcome:")
    print(age_averages.rename(index={0: "Did not survive", 1: "Survived"}).round(1).to_string())
    print("\nAverage fare by outcome:")
    print(fare_averages.rename(index={0: "Did not survive", 1: "Survived"}).round(2).to_string())
    print("\nSurvival rate by gender and class (%):")
    print((cleaned.pivot_table(index="Sex", columns="Pclass", values="Survived", observed=False) * 100).round(1).to_string())
    correlations = cleaned[numeric_columns].corr()
    print("\nCorrelations between numerical columns:")
    print(correlations.round(2).to_string())
    top_gender = gender_rates.idxmax()
    top_class = class_rates.idxmax()
    print(f"\nFinding: {top_gender} passengers had the higher survival rate.")
    print(f"Finding: passenger class {top_class} had the higher survival rate.")
    print("Age and fare are compared by outcome above; these features may carry useful signal.")
    # Part 4: Make the required charts in one image.
    print("\nPART 4 - VISUALIZATIONS")
    PLOT_DIR.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Titanic Passengers: Survival Patterns", fontsize=16)
    survivor_counts.rename(index={0: "Did not survive", 1: "Survived"}).plot(
        kind="bar", ax=axes[0, 0], color=["#c96b6b", "#5a9b78"]
    )
    axes[0, 0].set_title("Survivors and non-survivors")
    axes[0, 0].set_ylabel("Passengers")
    axes[0, 0].tick_params(axis="x", rotation=15)
    axes[0, 0].text(
        0.02, -0.34, "Observation: The chart shows the size of each outcome group.",
        transform=axes[0, 0].transAxes, fontsize=8,
    )
    (gender_rates / 100).plot(kind="bar", ax=axes[0, 1], color="#668bb3")
    axes[0, 1].set_title("Survival rate by gender")
    axes[0, 1].set_ylabel("Survival rate")
    axes[0, 1].set_ylim(0, 1)
    axes[0, 1].text(
        0.02, -0.34, f"Observation: {top_gender} passengers had a higher rate.",
        transform=axes[0, 1].transAxes, fontsize=8,
    )
    (class_rates / 100).sort_index().plot(kind="bar", ax=axes[0, 2], color="#d39a55")
    axes[0, 2].set_title("Survival rate by passenger class")
    axes[0, 2].set_ylabel("Survival rate")
    axes[0, 2].set_ylim(0, 1)
    axes[0, 2].text(
        0.02, -0.34, f"Observation: Class {top_class} had a higher rate.",
        transform=axes[0, 2].transAxes, fontsize=8,
    )
    axes[1, 0].hist(cleaned["Age"], bins=25, color="#779c7d", edgecolor="white")
    axes[1, 0].set_title("Passenger age distribution")
    axes[1, 0].set_xlabel("Age")
    axes[1, 0].set_ylabel("Passengers")
    axes[1, 0].text(
        0.02, -0.34, "Observation: Most passengers were young or middle-aged.",
        transform=axes[1, 0].transAxes, fontsize=8,
    )
    axes[1, 1].boxplot(cleaned["Fare"], patch_artist=True, boxprops={"facecolor": "#e6bc76"})
    axes[1, 1].set_title("Fare distribution")
    axes[1, 1].set_ylabel("Fare")
    axes[1, 1].text(
        0.02, -0.34, "Observation: A few high fares stretch the distribution.",
        transform=axes[1, 1].transAxes, fontsize=8,
    )
    image = axes[1, 2].imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1, 2].set_title("Numerical feature correlations")
    axes[1, 2].set_xticks(range(len(correlations.columns)), correlations.columns, rotation=45, ha="right")
    axes[1, 2].set_yticks(range(len(correlations.index)), correlations.index)
    for row in range(len(correlations.index)):
        for column in range(len(correlations.columns)):
            axes[1, 2].text(column, row, f"{correlations.iloc[row, column]:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=axes[1, 2], fraction=0.046, pad=0.04)
    axes[1, 2].text(
        0.02, -0.34, "Observation: Color shows positive or negative relationships.",
        transform=axes[1, 2].transAxes, fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    plot_file = PLOT_DIR / "titanic_eda.png"
    fig.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved all six charts, with observations, to: {plot_file}")
    # Part 5: Split first. All imputing, encoding, and scaling are fitted only
    # on the training rows through the pipelines.
    print("\nPART 5 - PREPARING MODEL DATA")
    feature_columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = data[feature_columns].copy()
    y = data["Survived"].copy()
    categorical_features = ["Sex", "Embarked"]
    numerical_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Features (X): {feature_columns}")
    print("Target (y): Survived")
    print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)} (80:20 split)")
    print(
        "A feature is information used to make a prediction; the target is what we "
        "want to predict. The test set checks performance on unseen records. "
        "Categories are encoded because the models work with numbers."
    )
    numeric_preprocessing = Pipeline(
        steps=[
            ("fill_missing", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    category_preprocessing = Pipeline(
        steps=[
            ("fill_missing", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numbers", numeric_preprocessing, numerical_features),
            ("categories", category_preprocessing, categorical_features),
        ]
    )
    # Part 6 and 7: Train and compare the two requested classifiers.
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    }
    results = {}
    print("\nPART 6 & 7 - MODEL TRAINING AND EVALUATION")
    for name, classifier in models.items():
        model = Pipeline(
            steps=[("prepare_data", preprocessing), ("classifier", classifier)]
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results[name] = {
            "model": model,
            "predictions": predictions,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "confusion": confusion_matrix(y_test, predictions),
        }
        print(f"\n{name}")
        print(f"Accuracy:  {results[name]['accuracy']:.3f}")
        print(f"Precision: {results[name]['precision']:.3f}")
        print(f"Recall:    {results[name]['recall']:.3f}")
        print(f"F1-score:  {results[name]['f1']:.3f}")
        print("Confusion matrix [ [true 0 predicted 0, true 0 predicted 1],")
        print("                  [true 1 predicted 0, true 1 predicted 1] ]:")
        print(results[name]["confusion"])
    # A second depth demonstrates the requested decision-tree experiment.
    deeper_tree = Pipeline(
        steps=[
            ("prepare_data", preprocessing),
            ("classifier", DecisionTreeClassifier(random_state=42)),
        ]
    )
    deeper_tree.fit(X_train, y_train)
    deeper_predictions = deeper_tree.predict(X_test)
    print(
        "\nDecision Tree (no depth limit) accuracy: "
        f"{accuracy_score(y_test, deeper_predictions):.3f} "
        "(compare with depth 3 above)."
    )
    best_name = max(results, key=lambda name: results[name]["accuracy"])
    print(f"\nHigher test accuracy in this split: {best_name}")
    print(
        "Precision: of passengers predicted to survive, how many really survived. "
        "Recall: of actual survivors, how many the model found. The confusion "
        "matrix counts correct and incorrect predictions by class. Accuracy alone "
        "is not always enough, especially when classes are imbalanced."
    )
    for name, result in results.items():
        print(f"\nFirst 10 actual vs predicted values for {name}:")
        print(
            pd.DataFrame(
                {"Actual": y_test.iloc[:10].to_numpy(), "Predicted": result["predictions"][:10]}
            ).to_string(index=False)
        )
    # Part 8: Predict one new example with the same fitted preprocessing.
    new_passenger = pd.DataFrame(
        [
            {
                "Pclass": 1,
                "Sex": "female",
                "Age": 30,
                "SibSp": 0,
                "Parch": 0,
                "Fare": 80.0,
                "Embarked": "C",
            }
        ]
    )
    prediction = results[best_name]["model"].predict(new_passenger)[0]
    readable_result = "Survived" if prediction == 1 else "Did not survive"
    print("\nPART 8 - NEW PASSENGER PREDICTION")
    print(f"Example passenger prediction ({best_name}): {readable_result}")
    print("\nFINAL CONCLUSION")
    print(
        f"The training data contains {len(data)} passengers. Based on this train/test "
        f"split, {best_name} performed best by accuracy. Gender and passenger class "
        "show clear survival-rate differences in the exploratory results. "
        "The model is a learning exercise and its prediction is not a historical fact."
    )
if __name__ == "__main__":
    main()
