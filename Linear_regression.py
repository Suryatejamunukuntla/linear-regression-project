import os
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import matplotlib.pyplot as plt
import seaborn as sns

# Creating data folder
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "data")

os.makedirs(data_dir, exist_ok=True)

# Streamlit setup
st.set_page_config(page_title="California Housing Prediction", layout="wide")

st.title("California Housing Price Prediction")
st.write("Machine Learning Regression Project")

# Loading dataset
@st.cache_data
def load_data():

    housing = fetch_california_housing(as_frame=True)

    dataset = housing.frame.copy()

    np.random.seed(10)

    for column in dataset.columns[:-1]:

        random_index = dataset.sample(frac=0.08).index

        dataset.loc[random_index, column] = np.nan

    return dataset

df = load_data()

# Saving dataset
dataset_path = os.path.join(data_dir, "housing_dataset.csv")

df.to_csv(dataset_path, index=False)

# Dataset preview
st.header("Dataset Preview")

st.dataframe(df.head())

# Shape
st.subheader("Dataset Shape")

st.write(df.shape)

# Columns
st.subheader("Dataset Columns")

st.write(df.columns.tolist())

# Missing values
st.header("Missing Values")

missing_values = df.isnull().sum()

st.write(missing_values)

# Filling missing values
cleaned_df = df.copy()

for column in cleaned_df.columns:

    cleaned_df[column] = cleaned_df[column].fillna(cleaned_df[column].median())

# Correlation heatmap
st.header("Correlation Heatmap")

figure_one, axis_one = plt.subplots(figsize=(10, 7))

sns.heatmap(
    cleaned_df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=axis_one
)

st.pyplot(figure_one)

# Feature selection
x = cleaned_df.drop("MedHouseVal", axis=1)

y = cleaned_df["MedHouseVal"]

# Train test split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Scaling
scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)

x_test_scaled = scaler.transform(x_test)

# Model
model = LinearRegression()

model.fit(x_train_scaled, y_train)

# Prediction
predictions = model.predict(x_test_scaled)

# Evaluation
mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

# Metrics
st.header("Model Evaluation")

st.write(f"MAE : {mae:.4f}")

st.write(f"MSE : {mse:.4f}")

st.write(f"RMSE : {rmse:.4f}")

st.write(f"R2 Score : {r2:.4f}")

# Actual vs predicted
st.header("Actual vs Predicted")

figure_two, axis_two = plt.subplots(figsize=(8, 6))

axis_two.scatter(y_test, predictions)

axis_two.set_xlabel("Actual Values")

axis_two.set_ylabel("Predicted Values")

axis_two.set_title("Actual vs Predicted")

st.pyplot(figure_two)

# User prediction
st.header("House Price Prediction")

median_income = st.number_input("Median Income", value=3.5)

house_age = st.number_input("House Age", value=25.0)

average_rooms = st.number_input("Average Rooms", value=5.0)

average_bedrooms = st.number_input("Average Bedrooms", value=1.0)

population = st.number_input("Population", value=1000.0)

average_occupancy = st.number_input("Average Occupancy", value=3.0)

latitude = st.number_input("Latitude", value=34.0)

longitude = st.number_input("Longitude", value=-118.0)

if st.button("Predict Price"):

    user_input = pd.DataFrame({
        "MedInc": [median_income],
        "HouseAge": [house_age],
        "AveRooms": [average_rooms],
        "AveBedrms": [average_bedrooms],
        "Population": [population],
        "AveOccup": [average_occupancy],
        "Latitude": [latitude],
        "Longitude": [longitude]
    })

    scaled_input = scaler.transform(user_input)

    result = model.predict(scaled_input)

    st.success(f"Predicted House Price : {result[0]:.2f}")