import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

import matplotlib.pyplot as plt

# Dataset
data = {
    'Area': [1000, 1500, 1800, 2400, 3000, 3500, 4000, 4500],
    'Bedrooms': [2, 3, 3, 4, 4, 5, 5, 6],
    'Age': [20, 15, 10, 8, 5, 3, 2, 1],
    'Price': [200000, 300000, 350000, 500000, 650000, 700000, 800000, 900000]
}

df = pd.DataFrame(data)

#Features & Target
X = df[['Area', 'Bedrooms', 'Age']]
y = df['Price']

#Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Train Model
model = LinearRegression()
model.fit(X_train, y_train)

#Prediction
y_pred = model.predict(X_test)

# ---- Evaluation ----
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error:", mae)

#Custom Prediction
# Format: [Area, Bedrooms, Age]
sample = pd.DataFrame([[2500, 4, 5]], columns=['Area', 'Bedrooms', 'Age'])
predicted_price = model.predict(sample)

print("Predicted House Price:", predicted_price[0])

#Visualization
plt.scatter(df['Area'], df['Price'])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.savefig("house_graph.png")
plt.show()