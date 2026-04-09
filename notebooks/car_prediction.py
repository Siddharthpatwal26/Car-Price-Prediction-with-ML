import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import os

# 1. SETUP PATHS
base_path = r"C:\Users\sidpa\OneDrive\Desktop\Car Price Prediction with ML"
data_path = os.path.join(base_path, "data", "car data.csv")
images_dir = os.path.join(base_path, "images")

os.makedirs(images_dir, exist_ok=True)

try:
    # 2. LOAD DATA
    df = pd.read_csv(data_path)
    
    # 3. DATA PREPROCESSING (Handling Column Naming Variations)
    # Convert 'Fuel_Type'
    df.replace({'Fuel_Type':{'Petrol':0,'Diesel':1,'CNG':2}}, inplace=True)
    
    # Convert 'Selling_type' or 'Seller_Type'
    if 'Selling_type' in df.columns:
        df.replace({'Selling_type':{'Dealer':0,'Individual':1}}, inplace=True)
    elif 'Seller_Type' in df.columns:
        df.replace({'Seller_Type':{'Dealer':0,'Individual':1}}, inplace=True)
        
    # Convert 'Transmission'
    df.replace({'Transmission':{'Manual':0,'Automatic':1}}, inplace=True)

    # --- VISUALIZATION 1: Selling Price Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Selling_Price'], kde=True, color='blue')
    plt.title('Distribution of Car Selling Prices')
    plt.savefig(os.path.join(images_dir, "1_price_distribution.png"))
    plt.close()

    # --- VISUALIZATION 2: Correlation Heatmap ---
    plt.figure(figsize=(10, 8))
    # Drop 'Car_Name' because it's text and cannot be used in a heatmap
    sns.heatmap(df.drop('Car_Name', axis=1).corr(), annot=True, cmap='RdBu', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(images_dir, "2_correlation_heatmap.png"))
    plt.close()

    # 4. MODEL TRAINING
    # Define Features (X) and Target (Y)
    X = df.drop(['Car_Name', 'Selling_Price'], axis=1)
    Y = df['Selling_Price']
    
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, random_state=2)
    
    model = LinearRegression()
    model.fit(X_train, Y_train)

    # 5. EVALUATION
    train_pred = model.predict(X_train)
    error_score = metrics.r2_score(Y_train, train_pred)

    # --- VISUALIZATION 3: Regression Plot (Actual vs Predicted) ---
    plt.figure(figsize=(10, 6))
    plt.scatter(Y_train, train_pred, alpha=0.5, color='darkgreen')
    plt.plot([Y_train.min(), Y_train.max()], [Y_train.min(), Y_train.max()], 'r--', lw=2)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"Model Accuracy (R² Score: {error_score:.2f})")
    plt.savefig(os.path.join(images_dir, "3_actual_vs_predicted.png"))
    plt.close()

    print("-" * 50)
    print(f"✅ SUCCESS! R Squared Error: {error_score:.4f}")
    print(f"✅ 3 Visualizations saved to: {images_dir}")
    print("-" * 50)

except Exception as e:
    print(f"❌ Error: {e}")