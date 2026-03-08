# Titanic AI Agent

A CLI tool that accepts natural-language instructions, uses a **Groq LLM (Llama 3)**
via **LangChain** to parse them into a structured preprocessing and training plan,
then executes that plan on the Titanic dataset with **scikit-learn**.

---

## Requirements

- Python 3.8+
- A free [Groq API key](https://console.groq.com/)

### Dependencies

```
langchain
langchain-groq
pandas
numpy
scikit-learn
```

Install all dependencies with:

```
pip install langchain langchain-groq pandas numpy scikit-learn
```

---

## Setup

### 1. Get a Groq API key

Sign up at [console.groq.com](https://console.groq.com) and create a free API key.

### 2. Set the API key as an environment variable

**Windows (Command Prompt):**
```
set GROQ_API_KEY=your_key_here
```

**Windows (PowerShell):**
```
$env:GROQ_API_KEY="your_key_here"
```

**Mac / Linux:**
```
export GROQ_API_KEY=your_key_here
```

### 3. Navigate to the project folder

```
cd Titanic_LLMLangChain
```

---

## Running

### Interactive mode
Type your instructions directly when prompted:
```
python -m main
```

### With an instruction file
Skips the interactive prompt and reads from a `.txt` file instead:
```
python -m main --infile instructions.txt
```

### Save results to a file
Results are printed to the console **and** written to the specified file:
```
python -m main --infile instructions.txt --outfile results.txt
```

---

## Example

**instructions.txt**
```
Drop all columns except Age, and train an xgboost model
```

**Output**
```
[Agent] Instructions loaded from: instructions.txt
[Agent] Loading dataset ...
  891 rows x 12 columns.

[Agent] Interpreting instructions via LangChain + Groq ...
[Agent] Parsed plan:
{
    "drop_columns": [],
    "keep_columns": ["Age"],
    "fill_missing": "mean",
    "encode_categoricals": true,
    "scale_features": false,
    "model": "gradient_boosting",
    "hyperparams": {}
}
[Agent] Preprocessing data ...
[Agent] Training ...
[Agent] Evaluating ...

============================================================

Model     : gradient_boosting

Confusion Matrix (rows = actual, cols = predicted):
--
    98    11
    16    54
--

Accuracy  : 84.4%
F1        : 0.7887
Precision : 0.8308
Recall    : 0.7714

============================================================
```

---

## More example instructions

```
Train a random forest using only Pclass, Sex and Age
```
```
Drop Embarked and SibSp, fill missing values with median, train logistic regression with C=0.5
```
```
Use all features, scale them, and train a SVM
```
```
Train a decision tree with max_depth 4 and drop Fare
```
```
Keep only Fare and Pclass, train a KNN with 7 neighbors
```

---

## Supported models

| Instruction keyword         | Model used                   |
|-----------------------------|------------------------------|
| `random forest` / `rf`      | RandomForestClassifier       |
| `xgboost` / `boosting`      | GradientBoostingClassifier   |
| `logistic` / `lr`           | LogisticRegression           |
| `decision tree`             | DecisionTreeClassifier       |
| `svm`                       | SVC                          |
| `knn`                       | KNeighborsClassifier         |
| `naive bayes` / `nb`        | GaussianNB                   |

---

## How it works

```
User instruction
      │
      ▼
LangChain pipeline
  ├── ChatPromptTemplate  →  formats system + user message
  ├── ChatGroq            →  sends to Groq LLM (Llama 3)
  └── JsonOutputParser    →  parses response into a Python dict (plan)
      │
      ▼
Preprocessing  (drop columns, encode, impute, scale)
      │
      ▼
Train / test split  (80% / 20%, stratified)
      │
      ▼
Train sklearn model
      │
      ▼
Evaluate  →  Confusion matrix, Accuracy, F1, Precision, Recall
```

**Why LangChain?**

- `ChatPromptTemplate` — separates prompt structure from runtime input
- `ChatGroq` — managed LLM client with retries and error handling built in
- `JsonOutputParser` — automatically converts the LLM's response to a Python dict

---

## Project structure

```
titanic-agent/
├── main.py           # Core logic: LangChain chain, preprocessing, training, evaluation
├── __main__.py       # Enables python -m main
├── titanic.csv       # Titanic dataset (891 rows)
├── instructions.txt  # Sample instruction file
├── assumptions.txt   # Assumptions made during implementation
├── questions.txt     # Answers to the three assignment questions
└── README.md         # This file
```

---

## Troubleshooting

| Error | Fix |
|-------|-----|
| `GROQ_API_KEY is not set` | Set the environment variable as shown in Setup |
| `ModuleNotFoundError: langchain_groq` | Run `pip install langchain langchain-groq` |
| `ModuleNotFoundError: langchain.prompts` | Upgrade LangChain: `pip install --upgrade langchain langchain-groq` |
| `No such file: titanic.csv` | Make sure you are running from inside the `titanic-agent/` folder |
