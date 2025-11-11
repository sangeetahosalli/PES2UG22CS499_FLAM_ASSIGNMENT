
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# ---- STEP 1: Load dataset ----


df = pd.read_csv("C:/Users/MY PC/Desktop/PARAMETRIC_CURVE_FIT/xy_data.csv")
x_data = df['x'].values
y_data = df['y'].values


t = np.linspace(0, 2*np.pi, len(x_data))

# ---- STEP 2: Parametric equation ----
def parametric_model(t, theta, M, X):
    x_pred = M * np.cos(t + theta) + X
    y_pred = M * np.sin(t + theta)
    return x_pred, y_pred

# ---- STEP 3: L1 Loss function ----
def loss(params):
    theta, M, X = params
    x_pred, y_pred = parametric_model(t, theta, M, X)
    return np.sum(np.abs(x_data - x_pred) + np.abs(y_data - y_pred))

# ---- STEP 4: Minimize loss ----
initial_guess = [0, 50, 50]  # θ, M, X

result = minimize(loss, initial_guess, bounds=[
    (-2*np.pi, 2*np.pi),  # theta
    (0, 200),             # M
    (0, 200)              # X
])

theta_opt, M_opt, X_opt = result.x

print("\n Estimated parameters:")
print("Theta (θ):", theta_opt)
print("M:", M_opt)
print("X:", X_opt)

# ---- STEP 5: Plot actual vs predicted ----
x_pred, y_pred = parametric_model(t, theta_opt, M_opt, X_opt)

plt.scatter(x_data, y_data, label="Actual Points")
plt.plot(x_pred, y_pred, label="Fitted Curve")
plt.legend()
plt.title("Parametric Curve Fit (L1 Minimization)")
plt.show()