import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

import os
root = Path(os.getcwd())
train_path = root / "train.csv"
test_path = root / "test.csv"



train = pd.read_csv(train_path)
test = pd.read_csv(test_path)






target = "class"
ignore_cols = ["id"]

feature_cols= []
for i in train.columns:
    if i not in ignore_cols + [target]:
        feature_cols.append(i)

X_train = train[feature_cols]
y_train = train[target].astype(str)



cat_cols = X_train.select_dtypes(include=["object", "string"]).columns.tolist()
num_cols = X_train.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

# Check for collinear numeric variables
print("Checking for collinear variables...")
correlation_threshold = 0.9
correlation_matrix = X_train[num_cols].corr().abs()

# Find pairs of variables with high correlation
high_corr_pairs = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):
        if correlation_matrix.iloc[i, j] > correlation_threshold:
            var1 = correlation_matrix.columns[i]
            var2 = correlation_matrix.columns[j]
            corr_value = correlation_matrix.iloc[i, j]
            high_corr_pairs.append((var1, var2, corr_value))
            print(f"High correlation found: {var1} and {var2} (r={corr_value:.3f})")

# For each high correlation pair, decide which one to remove
if high_corr_pairs:
    print("\nRemoving collinear variables...")
    label_encoder = LabelEncoder()
    y_train_numeric = label_encoder.fit_transform(y_train)
    
    for var1, var2, corr_value in high_corr_pairs:
        # Correlate each numeric variable with target
        corr_var1_target = X_train[num_cols][var1].corr(pd.Series(y_train_numeric))
        corr_var2_target = X_train[num_cols][var2].corr(pd.Series(y_train_numeric))
        
        print(f"\n{var1} correlation with target: {corr_var1_target:.3f}")
        print(f"{var2} correlation with target: {corr_var2_target:.3f}")
        
        # Keep the one more correlated with target, remove the other
        if abs(corr_var1_target) > abs(corr_var2_target):
            print(f"Removing {var2} (weaker target correlation)")
            ignore_cols.append(var2)
        else:
            print(f"Removing {var1} (weaker target correlation)")
            ignore_cols.append(var1)
    
    # Update feature_cols to exclude the removed variables
    feature_cols = [c for c in feature_cols if c not in ignore_cols]
    X_train = train[feature_cols]
    num_cols = X_train.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
else:
    print("No high correlations found.")

# Scale numeric features
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])

# Encode categorical features
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
cat_encoded = encoder.fit_transform(X_train[cat_cols])
cat_feature_names = encoder.get_feature_names_out(cat_cols)
X_train_encoded = pd.concat([
    X_train[num_cols].reset_index(drop=True),
    pd.DataFrame(cat_encoded, columns=cat_feature_names)
], axis=1)

# Train model
print(f"Training on {len(X_train)} rows with {X_train_encoded.shape[1]} features")
model = LogisticRegression(max_iter=200, solver="lbfgs")
model.fit(X_train_encoded, y_train)

# Evaluate
y_train_pred = model.predict(X_train_encoded)
acc = accuracy_score(y_train, y_train_pred)
print(f"Train accuracy: {acc:.4f}")
print("Classification report:\n")
print(classification_report(y_train, y_train_pred, digits=4))

# Predict on test set
print(f"Predicting {len(test)} rows from test.csv")
X_test = test[feature_cols]
X_test[num_cols] = scaler.transform(X_test[num_cols])
cat_encoded_test = encoder.transform(X_test[cat_cols])
X_test_encoded = pd.concat([
    X_test[num_cols].reset_index(drop=True),
    pd.DataFrame(cat_encoded_test, columns=cat_feature_names)
], axis=1)
test_pred = model.predict(X_test_encoded)
submission = test[["id"]].copy()
submission[target] = test_pred
submission_path = root / "test_predictions.csv"
submission.to_csv(submission_path, index=False)
print(f"Saved predictions to {submission_path}")



y_test = test[target].astype(str)
test_acc = accuracy_score(y_test, test_pred)
print(test_acc)