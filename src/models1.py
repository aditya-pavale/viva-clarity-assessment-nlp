import pandas as pd
import numpy as np
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# Optional: XGBoost
try:
    from xgboost import XGBClassifier
    xgb_available = True
except ImportError:  
    xgb_available = False

# Load your dataset
df = pd.read_excel("student_teacher_with_bert.xlsx")

# Define target and features
target_column = "Label"
embedding_columns = [col for col in df.columns if col.startswith('bert_')]
X = df[embedding_columns].values
y = df[target_column]
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# NCA dimensionality reduction
nca = NeighborhoodComponentsAnalysis(n_components=2, random_state=42)
X_nca = nca.fit_transform(X, y_encoded)

# Top contributing embedding features for each NCA component
nca_components = nca.components_
top_k = 10
for i in range(2):
    component = nca_components[i]
    top_indices = np.argsort(np.abs(component))[::-1][:top_k]
    print(f"\n🔍 Top {top_k} embedding features for NCA Component {i + 1}:")
    for idx in top_indices:
        print(f"{embedding_columns[idx]}: Weight = {component[idx]:.4f}")

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_nca)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# Parameter grids (unchanged)
param_grids = {
    "Logistic Regression": {'C': [0.01, 0.1, 1, 10, 100], 'solver': ['lbfgs', 'liblinear']},
    "SVM": {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']},
    "Random Forest": {'n_estimators': [50, 100, 200], 'max_depth': [None, 5, 10],
                      'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 5]},
    "Naive Bayes": {},
    "Decision Tree": {'max_depth': [None, 5, 10], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 5]},
    "AdaBoost": {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.1, 1.0]},
    "MLP": {'hidden_layer_sizes': [(50,), (100,), (100, 50)], 'activation': ['relu', 'tanh'], 'learning_rate': ['constant', 'adaptive']},
    "KNN": {'n_neighbors': list(range(1, 21)), 'weights': ['uniform', 'distance']}
}
if xgb_available:
    param_grids["XGBoost"] = {'n_estimators': [50, 100, 200], 'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.1, 0.3]}

# Base models (KNN improved, rest unchanged)
base_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "MLP": MLPClassifier(max_iter=500, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7, weights='distance')  # improved KNN params
}
if xgb_available:
    base_models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

# Hyperparameter tuning
best_models = {}
for name, model in base_models.items():
    if param_grids[name]:
        print(f"Tuning {name}...")
        grid_search = GridSearchCV(model, param_grids[name], cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_models[name] = grid_search.best_estimator_
        print(f"Best parameters for {name}: {grid_search.best_params_}")
    else:
        model.fit(X_train, y_train)
        best_models[name] = model
        print(f"No tuning required for {name}")

# Stacking classifier (RandomForest as meta-model for better results)
stacking_estimators = [(name.lower().replace(" ", "_"), model) for name, model in best_models.items()]
stacking_clf = StackingClassifier(
    estimators=stacking_estimators,
    final_estimator=RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),  # improved meta-model
    cv=5
)

models = best_models.copy()
models["Stacking (All Models)"] = stacking_clf

# Evaluate
for name, model in models.items():
    print(f"📌 {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, y_pred)

    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Testing Accuracy:  {test_acc:.4f}")
    print("Classification Report:")
    target_names = [str(label) for label in label_encoder.classes_]
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("-" * 60)

