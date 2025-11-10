# stroke_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

# 1️⃣ Load the dataset (make sure stroke_data.csv is in the same folder)
data = pd.read_csv("stroke_data.csv")

# 2️⃣ Drop missing values
data = data.dropna()

# 3️⃣ Encode categorical columns
le = LabelEncoder()
for col in ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']:
    data[col] = le.fit_transform(data[col])

# 4️⃣ Split features (X) and target (y)
X = data.drop(['id', 'stroke'], axis=1)
y = data['stroke']

# 5️⃣ Split into training & testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Train the RandomForest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7️⃣ Evaluate model
y_pred = model.predict(X_test)
print("✅ Model Training Complete")
print("🎯 Accuracy:", accuracy_score(y_test, y_pred))

# 8️⃣ Save the trained model
joblib.dump(model, "model.pkl")
print("💾 Model saved successfully as model.pkl!")
