import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


data = pd.read_csv(r"C:\Users\DELL\Desktop\student_scores.csv")


X = data["Hours"].values.reshape(-1, 1)
y = data["Scores"].values.reshape(-1, 1)


m = 0
b = 0
learning_rate = 0.001
epochs = 1000


for epoch in range(epochs):
    for i in range(len(X)):
        xi = X[i]
        yi = y[i]
        
        y_pred = m * xi + b
        error = y_pred - yi
        
        m -= learning_rate * error * xi
        b -= learning_rate * error

m_value = float(m)
b_value = float(b)


print(f"Trained model: y = {m_value:.2f}x + {b_value:.2f}")

plt.scatter(X, y, color='blue', label='Data Points')
plt.plot(X, m_value * X + b_value, color='red', label='Fitted Line')
plt.xlabel('Hours Studied')
plt.ylabel('Scores')
plt.legend()
plt.title('Linear Regression using SGD')
plt.show()
