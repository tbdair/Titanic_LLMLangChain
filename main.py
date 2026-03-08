"""
Titanic AI Agent
================
A CLI tool that accepts natural-language instructions, uses a Groq LLM
(via LangChain) to parse them into a structured preprocessing and training
plan, then executes that plan on the Titanic dataset with scikit-learn.

Usage
-----
    python -m main
    python -m main --infile instructions.txt
    python -m main --infile instructions.txt --outfile results.txt

Dependencies
------------
    pip install langchain langchain-groq pandas numpy scikit-learn

Environment
-----------
    GROQ_API_KEY  — required, obtainable free at https://console.groq.com
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import json
import os
import sys

# ---------------------------------------------------------------------------
# Third-party: data & ML
# ---------------------------------------------------------------------------
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Third-party: LangChain
# ---------------------------------------------------------------------------
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
from langchain_groq import ChatGroq

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Groq API key read from environment — never hard-coded.
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
# or 
# GROQ_API_KEY = ""

# Groq model to use. llama-3.3-70b-versatile is free and follows JSON instructions well.
GROQ_MODEL: str = "llama-3.3-70b-versatile"

# Path to the dataset, located in the same directory as this file.
DATA_PATH: str = os.path.join(os.path.dirname(__file__), "titanic.csv")

# Columns that are identifiers with no predictive value — always removed.
NOISE_COLUMNS: set = {"PassengerId", "Name", "Ticket"}

# Test set proportion for the train/test split.
TEST_SIZE: float = 0.2

# Random seed for reproducibility across splitting and model training.
RANDOM_STATE: int = 42

# ---------------------------------------------------------------------------
# LLM prompt templates
# ---------------------------------------------------------------------------

# The system prompt instructs the LLM to act as a data science assistant
# and defines the exact JSON schema it must return. Double braces {{ }} are
# used to escape literal curly braces inside an f-string-style template.
SYSTEM_TEMPLATE: str = """
You are a data science assistant. Convert the user's plain-English instruction
into a JSON configuration for preprocessing and training a binary classifier
on the Titanic dataset.

Titanic columns:
  PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch,
  Ticket, Fare, Cabin, Embarked

Target column: Survived (never drop it).

Return ONLY valid JSON with exactly these keys — no markdown, no explanation:

{{
  "drop_columns":        ["col", ...],
  "keep_columns":        ["col", ...],
  "fill_missing":        "mean" | "median" | "mode" | "drop",
  "encode_categoricals": true | false,
  "scale_features":      true | false,
  "model":               "logistic_regression" | "random_forest" |
                         "decision_tree" | "gradient_boosting" |
                         "svm" | "knn" | "naive_bayes",
  "hyperparams":         {{}}
}}

Rules:
- drop_columns        : columns the user explicitly wants removed.
- keep_columns        : if the user says "only use X", list ONLY those feature
                        columns here — leave [] if not specified.
- fill_missing        : strategy for NaN values; default "mean".
- encode_categoricals : label-encode string columns; default true.
- scale_features      : apply StandardScaler; default true for svm/knn, else false.
- model               : map "xgboost"/"boosting" -> "gradient_boosting",
                        "rf"/"random forest"     -> "random_forest",
                        "lr"/"logistic"          -> "logistic_regression",
                        "naive bayes"/"nb"       -> "naive_bayes".
- hyperparams         : any numeric parameters mentioned by the user, e.g.
                        n_estimators, max_depth, C, n_neighbors, learning_rate.
"""

# Placeholder for the user's raw instruction — injected at runtime.
HUMAN_TEMPLATE: str = "{instruction}"

# ---------------------------------------------------------------------------
# Supported models and their default hyperparameters
# ---------------------------------------------------------------------------

# Maps the LLM's model name string to the corresponding sklearn class.
MODEL_MAP: dict = {
    "logistic_regression": LogisticRegression,
    "random_forest":       RandomForestClassifier,
    "decision_tree":       DecisionTreeClassifier,
    "gradient_boosting":   GradientBoostingClassifier,
    "svm":                 SVC,
    "knn":                 KNeighborsClassifier,
    "naive_bayes":         GaussianNB,
}

# Sensible defaults for each model so unspecified parameters still work well.
DEFAULT_PARAMS: dict = {
    "logistic_regression": {"max_iter": 1000, "random_state": RANDOM_STATE},
    "random_forest":       {"n_estimators": 100, "random_state": RANDOM_STATE},
    "decision_tree":       {"random_state": RANDOM_STATE},
    "gradient_boosting":   {"n_estimators": 100, "random_state": RANDOM_STATE},
    "svm":                 {},
    "knn":                 {"n_neighbors": 5},
    "naive_bayes":         {},
}


# ---------------------------------------------------------------------------
# LangChain chain builder
# ---------------------------------------------------------------------------

def build_chain() -> RunnableSequence:
    """Build and return a LangChain LCEL pipeline.

    The pipeline is composed of three stages connected with the | operator
    (LangChain Expression Language):

        ChatPromptTemplate  →  ChatGroq  →  JsonOutputParser

    - ChatPromptTemplate : Separates the prompt structure from runtime values.
                           Injects the user instruction into {instruction}.
    - ChatGroq           : Managed LLM client — handles auth, retries, and
                           serialisation automatically.
    - JsonOutputParser   : Parses the LLM's raw text response into a Python
                           dict, removing the need for manual regex/json.loads.

    Returns
    -------
    RunnableSequence
        A callable chain that accepts {"instruction": str} and returns dict.

    Raises
    ------
    SystemExit
        If GROQ_API_KEY is not set in the environment.
    """
    if not GROQ_API_KEY:
        print(
            "[ERROR] GROQ_API_KEY is not set.\n"
            "        Windows  : set GROQ_API_KEY=your_key\n"
            "        Mac/Linux: export GROQ_API_KEY=your_key"
        )
        sys.exit(1)

    # Initialise the Groq LLM client.
    # temperature=0 ensures deterministic, consistent JSON output.
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0,
        max_tokens=512,
    )

    # Build the prompt template with a system role and a human role.
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human",  HUMAN_TEMPLATE),
    ])

    # JsonOutputParser automatically converts the LLM's JSON text to a dict.
    parser = JsonOutputParser()

    # Compose the full pipeline using LCEL's pipe operator.
    return prompt | llm | parser


# ---------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------

def parse_instructions(chain: RunnableSequence, instruction: str) -> dict:
    """Invoke the LangChain chain to convert a natural-language instruction
    into a structured preprocessing and training plan.

    Parameters
    ----------
    chain : RunnableSequence
        The compiled LangChain pipeline returned by build_chain().
    instruction : str
        The raw user instruction, e.g. "Drop Age, train a random forest".

    Returns
    -------
    dict
        A plan dictionary with keys: drop_columns, keep_columns,
        fill_missing, encode_categoricals, scale_features, model, hyperparams.
    """
    print("\n[Agent] Interpreting instructions via LangChain + Groq ...")
    return chain.invoke({"instruction": instruction})


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, plan: dict) -> tuple:
    """Apply the preprocessing plan to the dataframe.

    Steps applied in order:
        1. Drop noise columns (PassengerId, Name, Ticket) and Cabin.
        2. Drop any user-requested columns.
        3. Keep only user-requested columns (if specified).
        4. Separate the target column (Survived) from features.
        5. Label-encode categorical (string) columns.
        6. Fill or drop missing values.
        7. Optionally scale features with StandardScaler.

    Parameters
    ----------
    df : pd.DataFrame
        The raw Titanic dataframe loaded from CSV.
    plan : dict
        The structured plan produced by parse_instructions().

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        X — feature matrix, y — target vector.
    """
    print("[Agent] Preprocessing data ...")

    # Step 1: Remove noise columns and Cabin (over 77 % missing values).
    cols_to_drop = [c for c in NOISE_COLUMNS | {"Cabin"} if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    # Step 2: Drop any columns explicitly requested by the user.
    # Guard against accidentally dropping the target column.
    user_drops = [
        c for c in plan.get("drop_columns", [])
        if c in df.columns and c != "Survived"
    ]
    if user_drops:
        print(f"  Dropping (user-requested): {user_drops}")
        df = df.drop(columns=user_drops)

    # Step 3: If the user specified keep_columns, discard everything else.
    keep = [c for c in plan.get("keep_columns", []) if c in df.columns]
    if keep:
        # Always retain the target column alongside the chosen features.
        df = df[[c for c in keep + ["Survived"] if c in df.columns]]
        print(f"  Keeping only: {keep}")

    # Step 4: Separate the binary target from the feature matrix.
    y = df["Survived"].values
    X = df.drop(columns=["Survived"])

    # Step 5: Label-encode any remaining string (object) columns.
    # LabelEncoder converts categories like "male"/"female" to 0/1.
    if plan.get("encode_categoricals", True):
        for col in X.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Step 6: Handle missing values using the chosen strategy.
    strategy = plan.get("fill_missing", "mean")
    if strategy == "drop":
        # Remove every row that has at least one NaN.
        mask = ~X.isnull().any(axis=1)
        X, y = X[mask], y[mask]
        print(f"  Dropped rows with NaNs — {len(X)} rows remain.")
    else:
        # Impute each column individually so columns without NaNs are untouched.
        for col in X.columns:
            if X[col].isnull().any():
                if strategy == "median":
                    X[col] = X[col].fillna(X[col].median())
                elif strategy == "mode":
                    X[col] = X[col].fillna(X[col].mode()[0])
                else:
                    # Default: fill with the column mean.
                    X[col] = X[col].fillna(X[col].mean())

    # Step 7: Standardise features if requested (required for SVM and KNN).
    if plan.get("scale_features", False):
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        print("  Applied StandardScaler.")

    print(f"  Features : {list(X.columns)}")
    print(f"  Shape    : {X.shape}")

    return X.values, y


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def build_model(plan: dict) -> tuple:
    """Instantiate the sklearn model specified in the plan.

    Merges the model's default hyperparameters with any values the user
    provided, so user overrides take precedence without breaking defaults.

    Parameters
    ----------
    plan : dict
        The structured plan produced by parse_instructions().

    Returns
    -------
    tuple[estimator, str]
        An untrained sklearn estimator and its name string.
    """
    name = plan.get("model", "random_forest")

    # Fall back gracefully if the LLM returns an unrecognised model name.
    if name not in MODEL_MAP:
        print(f"  [Warning] Unknown model '{name}' — defaulting to random_forest.")
        name = "random_forest"

    print(f"[Agent] Model selected: {name}")

    # Merge defaults with any user-specified hyperparameters.
    # User values override defaults where keys overlap.
    params = {**DEFAULT_PARAMS[name], **plan.get("hyperparams", {})}

    return MODEL_MAP[name](**params), name


# ---------------------------------------------------------------------------
# Results formatting
# ---------------------------------------------------------------------------

def format_results(y_test, y_pred, model_name: str) -> str:
    """Format the evaluation metrics and confusion matrix into a readable string.

    Parameters
    ----------
    y_test : array-like
        True labels from the test split.
    y_pred : array-like
        Predicted labels from the trained model.
    model_name : str
        Human-readable name of the model (used as a header).

    Returns
    -------
    str
        A multi-line string ready to print or write to a file.
    """
    # Compute all metrics.
    cm   = confusion_matrix(y_test, y_pred)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)

    # Build a right-aligned confusion matrix block.
    cm_lines = ["--"]
    for row in cm:
        cm_lines.append("  " + "  ".join(str(v).rjust(4) for v in row))
    cm_lines.append("--")

    lines = [
        "",
        f"Model     : {model_name}",
        "",
        "Confusion Matrix (rows = actual, cols = predicted):",
        *cm_lines,
        "",
        f"Accuracy  : {acc * 100:.1f}%",
        f"F1        : {f1:.4f}",
        f"Precision : {prec:.4f}",
        f"Recall    : {rec:.4f}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI arguments, orchestrate the agent pipeline, and output results.

    Pipeline
    --------
    1.  Read instructions from --infile or interactive prompt.
    2.  Load the Titanic CSV.
    3.  Send instructions to the LangChain + Groq chain → structured plan.
    4.  Preprocess the dataframe according to the plan.
    5.  Split into train (80 %) and test (20 %) sets.
    6.  Train the chosen sklearn model.
    7.  Evaluate and print/save results.
    """
    # --- CLI argument parsing ------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Titanic AI Agent — trains a binary classifier from "
                    "natural-language instructions using LangChain + Groq."
    )
    parser.add_argument(
        "--infile",
        type=str,
        default=None,
        help="Path to a .txt file containing instructions (skips interactive prompt).",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default=None,
        help="Path to a .txt file where results will be saved.",
    )
    args = parser.parse_args()

    # --- Read instructions ---------------------------------------------------
    if args.infile:
        # Load instructions from file — useful for scripting and automation.
        with open(args.infile, "r") as fh:
            instruction = fh.read().strip()
        print(f"[Agent] Instructions loaded from: {args.infile}")
        print(f'        "{instruction}"')
    else:
        # Fall back to interactive input when no file is provided.
        print("=" * 60)
        print("  Titanic AI Agent  (LangChain + Groq)")
        print('  Example: "Drop Cabin, train a random forest with 200 trees"')
        print("=" * 60)
        instruction = input("\n> Instructions: ").strip()
        if not instruction:
            print("[Error] No instructions provided.")
            sys.exit(1)

    # --- Load dataset --------------------------------------------------------
    print("\n[Agent] Loading dataset ...")
    df = pd.read_csv(DATA_PATH)
    print(f"  {len(df)} rows x {len(df.columns)} columns.")

    # --- Parse instructions via LLM ------------------------------------------
    chain = build_chain()
    plan = parse_instructions(chain, instruction)
    print(f"[Agent] Parsed plan:\n{json.dumps(plan, indent=4)}")

    # --- Preprocess ----------------------------------------------------------
    X, y = preprocess(df, plan)

    # --- Train / test split --------------------------------------------------
    # stratify=y ensures both splits have the same class ratio as the full set.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"[Agent] Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    # --- Train ---------------------------------------------------------------
    model, model_name = build_model(plan)
    print("[Agent] Training ...")
    model.fit(X_train, y_train)

    # --- Evaluate ------------------------------------------------------------
    print("[Agent] Evaluating ...")
    y_pred = model.predict(X_test)
    results = format_results(y_test, y_pred, model_name)

    # --- Print results -------------------------------------------------------
    print("\n" + "=" * 60)
    print(results)
    print("=" * 60)

    # --- Optionally save results to file -------------------------------------
    if args.outfile:
        with open(args.outfile, "w") as fh:
            fh.write(f"Instructions : {instruction}\n\n")
            fh.write(f"Plan         :\n{json.dumps(plan, indent=4)}\n")
            fh.write(results)
        print(f"[Agent] Results saved to: {args.outfile}")


if __name__ == "__main__":
    main()
