import pandas as pd

# Load Dataset
df = pd.read_csv("data.csv")

print(df.head())

# Features and Target
X = df.drop(["id", "diagnosis", "Unnamed: 32"], axis=1)
y = df["diagnosis"]

# Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

# Standardization
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Logistic Regression Model
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
from sklearn.metrics import confusion_matrix, precision_score, recall_score

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

precision = precision_score(y_test, y_pred, pos_label='M')
print("\nPrecision:", precision)

recall = recall_score(y_test, y_pred, pos_label='M')
print("Recall:", recall)

y_prob = model.predict_proba(X_test)[:, 1]

print(y_prob[:10])
