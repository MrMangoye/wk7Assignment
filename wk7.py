# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set plot style for better visuals
sns.set(style="whitegrid")

# Task 1: Load and Explore the Dataset
try:
    # Load the Iris dataset
    iris_raw = load_iris()
    iris_df = pd.DataFrame(data=iris_raw.data, columns=iris_raw.feature_names)
    iris_df['species'] = pd.Categorical.from_codes(iris_raw.target, iris_raw.target_names)

    # Display the first few rows
    print("🔍 First 5 rows of the dataset:")
    print(iris_df.head())

    # Check data types and missing values
    print("\n📋 Dataset Info:")
    print(iris_df.info())

    print("\n❓ Missing values per column:")
    print(iris_df.isnull().sum())

    # Clean the dataset (no missing values here, but here's how you'd handle them)
    iris_df.dropna(inplace=True)

except FileNotFoundError:
    print("❌ File not found. Please check the path and try again.")
except Exception as e:
    print(f"⚠️ An error occurred: {e}")

# Task 2: Basic Data Analysis
print("\n📊 Basic Statistics:")
print(iris_df.describe())

# Group by species and compute mean of numerical columns
grouped_means = iris_df.groupby('species').mean()
print("\n📈 Mean values grouped by species:")
print(grouped_means)

# Observations
print("\n🧠 Observations:")
print("- Setosa species has the smallest petal dimensions.")
print("- Virginica species has the largest petal length and width.")
print("- Petal length and width are strong indicators of species classification.")

# Task 3: Data Visualization

# Line Chart: Simulated time-series of petal length
plt.figure(figsize=(10, 5))
plt.plot(iris_df.index, iris_df['petal length (cm)'], color='purple', label='Petal Length')
plt.title("Simulated Time-Series of Petal Length")
plt.xlabel("Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Bar Chart: Average petal length per species
plt.figure(figsize=(8, 5))
sns.barplot(x=grouped_means.index, y=grouped_means['petal length (cm)'], palette='viridis')
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.tight_layout()
plt.show()

# Histogram: Distribution of sepal width
plt.figure(figsize=(8, 5))
sns.histplot(iris_df['sepal width (cm)'], bins=20, kde=True, color='teal')
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# Scatter Plot: Sepal length vs Petal length
plt.figure(figsize=(8, 5))
sns.scatterplot(data=iris_df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.tight_layout()
plt.show()