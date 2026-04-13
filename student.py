import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# STEP 1: Create Dataset

data = {
    "study_hours": [2,3,4,5,6,7,8,1,2,6],
    "sleep_hours": [6,7,6,7,8,7,8,5,6,7],
    "social_media_hours": [4,3,2,2,1,1,0,5,4,1],
    "marks": [40,50,55,65,75,80,90,30,35,78]
}

df = pd.DataFrame(data)

# STEP 2: Features & Target

X = df[['study_hours', 'sleep_hours', 'social_media_hours']]
y = df['marks']


# STEP 3: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# STEP 4: Model Training

model = LinearRegression()
model.fit(X_train, y_train)


# STEP 5: Prediction

prediction = model.predict([[5, 7, 2]])
print("Predicted Marks:", prediction[0])


# STEP 6: Model Evaluation

y_pred = model.predict(X_test)
error = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", error)


# STEP 7: Visualization

plt.scatter(df['study_hours'], df['marks'])
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.show()