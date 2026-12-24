import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix

def SelectTrainingChoices(X_train, X_test):
    # let user pick how many rows to model on
    max_rows = len(X_train) + len(X_test)
    if max_rows < 5000:
        selected_rows = max_rows
        st.write(f"Using all {max_rows:,} available rows.")
    else:
        selected_rows = st.slider(
            "Number of rows to use:",
            min_value=5000,
            max_value=max_rows,
            value=max_rows,
            step=1000
        )

    # models users can pick from
    default_models = [
        "K Nearest Neighbours",
        "Random Forest",
        "Support Vector Machine",
        "Gradient Boosting"
    ]

    selected_models = st.multiselect(
        "Select models to train and compare:",
        options=default_models,
        default = list(st.session_state.get("trained_models", {}).keys()) or default_models
    )

    # allow users to sort by metric
    sort_metric = st.selectbox(
        "Sort models by:",
        options=[
            "F1-score",
            "Accuracy",
            "Precision",
            "Recall", 
            "ROC AUC",
            "PR AUC"
        ]
    )
    return selected_rows, selected_models, sort_metric

def SelectTrainingData(X_train, X_test, y_train, y_test, selected_rows):
    # selects data from the dataset depending on how many rows the user has chosen
    # uses a 80-20 training-testing split
    max_rows = len(X_train) + len(X_test)
    if selected_rows == max_rows:
        return X_train, X_test, y_train, y_test
    
    train_rows = round(selected_rows * 0.8)
    test_rows = selected_rows - train_rows

    # selects the training data for the models from the training data from the cleaning and transfformations
    X_train_selected, _, y_train_selected, _ = train_test_split(
        X_train,
        y_train,
        train_size=train_rows,
        stratify=y_train,
        random_state=42
    )

    # selects the testing data for the models from the testing data from the cleaning and transfformations
    X_test_selected, _, y_test_selected, _ = train_test_split(
        X_test,
        y_test,
        train_size=test_rows,
        stratify=y_test,
        random_state=42
    )

    # this allows user to keep class proportions while reducing the dataset
    return X_train_selected, X_test_selected, y_train_selected, y_test_selected

def TrainModels(selected_models, X_train, y_train):
    # train models on the reduced dataset on the models the user has selected
    trained_models = {}

    # trains and saves all models selected by the user on the best paramaters found by grid search on whole dataset
    if "K Nearest Neighbours" in selected_models:
        model = KNeighborsClassifier(
            n_neighbors=10,
            p=1,
            weights="distance"
        )
        model.fit(X_train, y_train)
        trained_models["K Nearest Neighbours"] = model

    if "Random Forest" in selected_models:
        model = RandomForestClassifier(
            max_depth=None,
            min_samples_leaf=1,
            min_samples_split=2,
            n_estimators=200,
            random_state=42
        )
        model.fit(X_train, y_train)
        trained_models["Random Forest"] = model

    if "Support Vector Machine" in selected_models:
        model = SVC(
            C=10,
            gamma="scale",
            kernel="rbf",
            probability=True,
            random_state=42
        )
        model.fit(X_train, y_train)
        trained_models["Support Vector Machine"] = model

    if "Gradient Boosting" in selected_models:
        model = GradientBoostingClassifier(
            learning_rate=0.1,
            max_depth=3,
            n_estimators=200,
            subsample=1.0,
            random_state=42
        )
        model.fit(X_train, y_train)
        trained_models["Gradient Boosting"] = model

    return trained_models

def EvaluateModels(trained_models, X_test, y_test):
    # evaluates trained models using test data
    results = {}

    # stores predictions and probablity metrics for all models
    for name, model in trained_models.items():
        predictions = model.predict(X_test)
        # gets probability of class 1 (phishing)
        probabilities = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, probabilities),
            "PR AUC": average_precision_score(y_test, probabilities),
            "Confusion Matrix": confusion_matrix(y_test, predictions)
        }
    return results

def DisplayMetricComparison(graph_df):
    st.subheader("Model Metric Comparison")
    # display barchart comparing metrics between models usign matplotlib
    fig, ax = plt.subplots(figsize=(12, 6))

    graph_df.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Model Performance Comparison")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

def DisplayConfusionMatrices(confusion_matrices):
    st.subheader("Confusion Matrix")
    # allow user to select model to view matrix of
    selected_model = st.selectbox(
        "Select model:",
        options=list(confusion_matrices.keys())
    )

    # gets selected matrix and uses matplotlib and seaborn to display it
    matrix = confusion_matrices[selected_model]
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
        ax=ax
    )
    ax.set_title(f"{selected_model} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


st.title("🛡️Supervised Learning")

# only alllow users past this point if they have run data transformation via clustering page
if "data_transformed" not in st.session_state:
    st.warning("Please complete the Clustering page before looking at Supervised Learning.")
    st.stop()

X_train = st.session_state["X_train_reduced"]
X_test = st.session_state["X_test_reduced"]
y_train = st.session_state["y_train"]
y_test = st.session_state["y_test"]

# select row number, model, and sort metric
selected_rows, selected_models, sort_metric = SelectTrainingChoices(X_train, X_test)

# # select data from whole dataset
X_train_selected, X_test_selected, y_train_selected, y_test_selected = SelectTrainingData(X_train,  X_test, y_train, y_test, selected_rows)

if st.button("Train and Compare"):

    if not selected_models:
        st.warning("Please select at least one model.")

    else:
        # train selected models
        trained_models = TrainModels(selected_models, X_train_selected, y_train_selected)

        # evaluate trained models
        results = EvaluateModels(trained_models, X_test_selected, y_test_selected)

        # save models and results for later use
        st.session_state["trained_models"] = trained_models
        st.session_state["model_results"] = results

        st.success("Models trained and evaluated successfully!")

if "model_results" in st.session_state:
    # if mdoels exists display metrics
    # gets metrics and seperate confusion matrices
    st.subheader("Model Performance Comparison")
    results = st.session_state["model_results"]
    comparison_df = pd.DataFrame(results).T
    confusion_matrices = comparison_df["Confusion Matrix"].to_dict()
    comparison_df = comparison_df.drop(columns=["Confusion Matrix"])

    # sort results according to user selected metric
    comparison_df = comparison_df.sort_values(
        by=sort_metric,
        ascending=False
    )

    # displaye metrics vslues for each model to 4 decimal places
    st.dataframe(
        comparison_df.style.format("{:.4f}"),
        use_container_width=True
    )

    tab1, tab2 = st.tabs([
        "Metric Comparison",
        "Confusion Matrices"
    ])

    with tab1:
        # display comparison graph
        DisplayMetricComparison(comparison_df.T)

    with tab2:
        # display matrices
        DisplayConfusionMatrices(confusion_matrices)