import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams['font.family'] = 'Times New Roman'
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv("camelData.csv")
camel_df = df[df["Milk"] == "Camel Milk"]
X = camel_df[["Temperature (C)", "Time (min)"]].values
y = camel_df["d43"].values

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Normalize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# Train ANN
ann_model = MLPRegressor(hidden_layer_sizes=(16, 16), activation='relu', solver='adam',
                         max_iter=5000, random_state=42)
ann_model.fit(X_train_scaled, y_train)

# Predict
y_train_pred = ann_model.predict(X_train_scaled)
y_val_pred = ann_model.predict(X_val_scaled)
y_test_pred = ann_model.predict(X_test_scaled)

# R² scores
r2_train = r2_score(y_train, y_train_pred)
r2_val = r2_score(y_val, y_val_pred)
r2_test = r2_score(y_test, y_test_pred)

# Plot
fig, axs = plt.subplots(3, 1, figsize=(12,18), sharey=True)
font_title = 24
font_label = 24
font_tick = 24

axs[0].scatter(y_train, y_train_pred, alpha=0.7, color='blue', s=220, marker='s')
axs[0].plot([min(y), max(y)], [min(y), max(y)], 'k--')
axs[0].text(0.05, 0.85, f"Training (R² = {r2_train:.3f})", transform=axs[0].transAxes,
            fontsize=20, fontweight='normal', color='black', va='top')
#axs[0].set_xlabel("Actual d₄₃", fontsize=font_label+15, color='black')
axs[0].set_ylabel("Predicted d₄₃", fontsize=font_label+15, color='black')
axs[0].tick_params(axis='both', labelsize=font_tick)
axs[0].grid(True)
axs[0].text(0.05, 0.95, "(a)", transform=axs[0].transAxes, fontsize=font_title + 10, weight='normal', va='top')

axs[1].scatter(y_val, y_val_pred, alpha=0.7, color='red', s=220, marker ='^')
axs[1].plot([min(y), max(y)], [min(y), max(y)], 'k--')
axs[1].text(0.05, 0.85, f"Validation (R² = {r2_val:.3f})", transform=axs[1].transAxes,
            fontsize=20, fontweight='normal', color='black', va='top')
#axs[1].set_xlabel("Actual d₄₃", fontsize=font_label+15, color='black')
axs[1].set_ylabel("Predicted d₄₃", fontsize=font_label+15, color='black')
axs[1].tick_params(axis='both', labelsize=font_tick)
axs[1].grid(True)
axs[1].text(0.05, 0.95, "(b)", transform=axs[1].transAxes, fontsize=font_title + 10, weight='normal', va='top')

axs[2].scatter(y_test, y_test_pred, alpha=0.7, color='green', s=220, marker = "D")
axs[2].plot([min(y), max(y)], [min(y), max(y)], 'k--')
axs[2].text(0.05, 0.85, f"Testing (R² = {r2_test:.3f})", transform=axs[2].transAxes,
            fontsize=20, fontweight='normal', color='black', va='top')
axs[2].set_xlabel("Actual d₄₃", fontsize=font_label+25, color='black')
axs[2].set_ylabel("Predicted d₄₃", fontsize=font_label+15, color='black')
axs[2].tick_params(axis='both', labelsize=font_tick)
axs[2].grid(True)
axs[2].text(0.05, 0.95, "(c)", transform=axs[2].transAxes, fontsize=font_title + 10, weight='normal', va='top')

axs_list = [axs[0], axs[1], axs[2]]
for ax in axs_list:
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(2)

#plt.suptitle("ANN Performance: Actual vs Predicted d₄₃", fontsize=font_title + 4, weight='normal', y=1.02)
plt.tight_layout()
plt.savefig("ANN_Performance_Train_Val_Test_Grids_Labeled.png", dpi=300, bbox_inches='tight')
plt.show()
