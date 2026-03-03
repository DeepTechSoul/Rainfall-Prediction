import pickle
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn import metrics
import pandas as pd
import numpy as np

# Load data
data = pd.read_csv('mumbai-monthly-rains.csv')

# Prepare features and target
# Convert month names to numerical values
month_mapping = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'April': 4,
    'May': 5, 'June': 6, 'July': 7, 'Aug': 8,
    'Sept': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}

# Create a DataFrame with features and target
features = []
targets = []

for index, row in data.iterrows():
    year = row['Year']
    for month, month_num in month_mapping.items():
        features.append([year, month_num])
        targets.append(row[month])

features_df = pd.DataFrame(features, columns=['Year', 'Month'])
target_series = pd.Series(targets)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features_df, target_series, test_size=0.2, random_state=42)

# Define and train the XGBoost model
xgb_regressor = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=250,
    learning_rate=0.1,
    max_depth=6,
    min_child_weight=1,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1
)
xgb_regressor.fit(X_train, y_train)

# Save the trained model
with open('xgboost_model.pkl', 'wb') as file:
    pickle.dump(xgb_regressor, file)

# Predict on training and testing data
y_train_predict = xgb_regressor.predict(X_train)
y_test_predict = xgb_regressor.predict(X_test)

# Evaluate performance
print("-------Test Data--------")
print('MAE:', metrics.mean_absolute_error(y_test, y_test_predict))
print('MSE:', metrics.mean_squared_error(y_test, y_test_predict))
print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, y_test_predict)))

print("\n-------Train Data--------")
print('MAE:', metrics.mean_absolute_error(y_train, y_train_predict))
print('MSE:', metrics.mean_squared_error(y_train, y_train_predict))
print('RMSE:', np.sqrt(metrics.mean_squared_error(y_train, y_train_predict)))

print("\n-----Training Accuracy-------")
print(round(xgb_regressor.score(X_train, y_train) * 100, 2))
print("-----Testing Accuracy--------")
print(round(xgb_regressor.score(X_test, y_test) * 100, 2))
