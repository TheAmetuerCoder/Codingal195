import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("insurance_data.csv")
print("Dataset Preview:")
print(df.head())

plt.scatter(df.age, df.bought_insurance, color="red")
plt.xlabel("Age")
plt.ylabel("Bought Insurance (0 = No, 1 = Yes)")
plt.title("Age vs Insurance Purchase")
plt.show()

from sklearn.model_selection import train_test_split

X = df[['age']]
y = df['bought_insurance']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully")

y_pred = model.predict(X_test)
print("\nPredictions on Test Data:")
print(y_pred)

score = model.score(X_test, y_test)
print("\nModel Accuracy:", score)

print("\nModel Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

def prediction_function(age):
    import math
    z = model.intercept_[0] + model.coef_[0][0] * age
    probability = 1 / (1 + math.exp(-z))
    print(f"\nAge = {age}")
    print("Purchase Probability =", probability)

    if probability >= 0.5:
        print("Prediction: Person will BUY the insurance 🙂")
    else:
        print("Prediction: Person will NOT buy the insurance 🙁")

prediction_function(25)
prediction_function(50)