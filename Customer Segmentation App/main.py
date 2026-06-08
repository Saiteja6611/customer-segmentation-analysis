import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

st.set_page_config(
    page_title="Customer Segmentation Analysis",
    page_icon="📊",
)

# Title and Introduction
st.title("Customer Segmentation App")
st.success("""
        Welcome to the Customer Segmentation App. 
        This app helps you segment customers based on their data, such as annual income, spending score, and more. 
        Please upload a CSV or Excel file containing customer data to get started.
        """)

# File Upload
uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=['csv', 'xlsx'])

st.sidebar.header("Select a page")
sidebar = st.sidebar.radio("",["Home", "Univariate Analysis", "Bivariate Analysis", "Clustering"])

if uploaded_file is not None:
    # Load data
    if uploaded_file.name.endswith('csv'):
        data = pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith('xlsx'):
        data = pd.read_excel(uploaded_file, engine='openpyxl')
    if 'gender' in data.columns or 'customer_id' in data.columns:
        data.rename(columns = {"gender": "Gender"},  
          inplace = True)
        data.rename(columns = {"customer_id": "CustomerID"},  
          inplace = True)

    # Handling missing values
    st.subheader('Handling Missing Values')
    st.write("Original data shape:", data.shape)
    st.write("Number of missing values before handling:", data.isnull().sum().sum())
    
    # Drop rows with any NaN values
    data.dropna(inplace=True)

    # Verify data integrity post handling missing values
    st.write("Number of missing values after handling:", data.isnull().sum().sum())

    # Display Data
    if st.checkbox('Show raw data'):
        st.subheader('Raw data')
        st.write(data)
        
    
    if sidebar == "Home":
        # Home page content or introduction (can be empty or include basic information)
        st.warning("""
        This application uses KMeans clustering to analyze customer personality data.
        Navigate through the sections given on sidebar for detailed Analysis. 
        """)

    elif sidebar == "Univariate Analysis":
        if uploaded_file is not None:
            # Identify numeric columns in the dataset, excluding 'CustomerID' and 'Gender'
            excluded_columns = ['CustomerID', 'Gender']
            numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
            
            # Remove 'CustomerID' and 'Gender' from the numeric columns
            numeric_columns = [col for col in numeric_columns if col not in excluded_columns]

            # Check if 'Gender' column exists in the dataset
            has_gender = 'Gender' in data.columns
            
            # Handle gender encoding: map 0 to 'Male' and 1 to 'Female' if 'Gender' exists
            if has_gender:
                gender_encoder = LabelEncoder()
                data['Gender'] = gender_encoder.fit_transform(data['Gender'])
                data['Gender'] = data['Gender'].map({0: 'Female', 1: 'Male'})  # Map 0 -> 'Male', 1 -> 'Female'

            # 1. Distribution Plots for numeric columns
            st.write("### Distribution Plots")
            for col in numeric_columns:
                st.write(f"Distribution of {col}")
                plt.figure(figsize=(10, 6))
                sns.histplot(data[col], kde=True)
                st.pyplot(plt)

            # 2. KDE Plots with hue='Gender' if Gender is present
            if has_gender:
                st.write("### KDE Plots with Gender Hue")
                for col in numeric_columns:
                    st.write(f"KDE Plot of {col} with Gender Hue")
                    plt.figure(figsize=(10, 6))
                    sns.kdeplot(data=data, x=col, hue="Gender", shade=True)
                    st.pyplot(plt)
            else:
                # If no 'Gender' column, just plot KDE without hue
                st.write("### KDE Plots")
                for col in numeric_columns:
                    st.write(f"KDE Plot of {col}")
                    plt.figure(figsize=(10, 6))
                    sns.kdeplot(data[col], shade=True)
                    st.pyplot(plt)

            # 3. Box Plots only if 'Gender' column exists
            if has_gender:
                st.write("### Box Plots by Gender")
                gender_colors = {'Male': 'violet', 'Female': 'pink'}  # Define colors for Male and Female
                for col in numeric_columns:
                    st.write(f"Boxplot of {col} by Gender")
                    plt.figure(figsize=(10, 6))
                    sns.boxplot(data=data, x='Gender', y=col, palette=gender_colors)  # Apply custom colors
                    st.pyplot(plt)

            # 4. Display Gender Value Counts if 'Gender' column exists
            if has_gender:
                st.write("### Gender Distribution")
                st.write(data['Gender'].value_counts(normalize=True))
                
     # New code for bivariate analysis
    elif sidebar == "Bivariate Analysis":
        numeric_columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
        excluded_columns = ['CustomerID', 'Gender']
        numeric_columns = [col for col in numeric_columns if col not in excluded_columns]
        if uploaded_file is not None:
            has_gender = 'Gender' in data.columns
            # 1. Pairplot with hue='Gender' if Gender is present
            if has_gender:
                st.write("### Pairplot by Gender")
                if 'CustomerID' in data.columns:
                    df = data.drop('CustomerID', axis=1)
                else:
                    df = data
                sns.pairplot(df, hue='Gender')
                st.pyplot(plt)
            else:
                st.write("### Pairplot without Hue")
                if 'CustomerID' in data.columns:
                    df = data.drop('CustomerID', axis=1)
                else:
                    df = data
                sns.pairplot(df)
                st.pyplot(plt)

            # 2. Group by Gender and calculate means for specific columns
            if has_gender:
                st.write("### Mean of Columns by Gender")
                grouped_data = data.groupby('Gender')[numeric_columns].mean()
                st.write(grouped_data)

            # 3. Correlation Matrix
            st.write("### Correlation Matrix")
            numeric_data = data.select_dtypes(include=['float64', 'int64'])  # Only select numeric columns
            corr_matrix = numeric_data.corr()  # Calculate correlation on numeric data
            st.write(corr_matrix)

            # 4. Heatmap for the correlation matrix
            st.write("### Correlation Heatmap")
            plt.figure(figsize=(10, 6))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
            st.pyplot(plt)
            
    elif sidebar == "Clustering":
        # Data Preprocessing
        st.subheader('Data Preprocessing')
        # columns = data.columns.tolist()
        columns = data.select_dtypes(include=['float64', 'int64']).columns.tolist()
        excluded_columns = ['CustomerID', 'Gender']
        columns = [col for col in columns if col not in excluded_columns]
        # Dictionary to store encoders
        encoders = {}

        # Convert string columns to integers
        for col in columns:
            if data[col].dtype == 'object':  # Check if column dtype is object (string)
                encoder = LabelEncoder()
                data[col] = encoder.fit_transform(data[col])
                encoders[col] = encoder  # Save the encoder for decoding later

        selected_columns = st.multiselect('Select columns for clustering', columns)

        if selected_columns:
            st.write(f"Selected columns for clustering: {selected_columns}")
            if len(selected_columns) >= 2:
                
                # Ensure scaler is initialized
                if 'scaler' not in st.session_state:
                    st.session_state.scaler = StandardScaler()  # Initialize scaler here
                scaler = st.session_state.scaler

                # Elbow Method to find optimal clusters (only runs once)
                st.subheader("Determine Optimal Number of Clusters")
                if 'wcss' not in st.session_state:
                    wcss = []  
                    scaled_data = scaler.fit_transform(data[selected_columns])
                    st.session_state.scaler = scaler   
                    st.session_state.scaled_data = scaled_data
                    st.session_state.data = data
                    st.session_state.encoders = encoders
                    
                    for i in range(1, 11):
                        kmeans = KMeans(n_clusters=i, random_state=42)
                        kmeans.fit(scaled_data)
                        wcss.append(kmeans.inertia_)
                        
                    st.session_state.wcss = wcss

                # Plot Elbow Method
                if st.session_state.wcss:
                    fig, ax = plt.subplots()
                    ax.plot(range(1, 11), st.session_state.wcss, marker='o')
                    ax.set_xlabel("Number of Clusters")
                    ax.set_ylabel("WCSS (Within-Cluster Sum of Squares)")
                    ax.set_title("Elbow Method for Optimal Clusters")
                    st.pyplot(fig)

                # Optimal number of clusters (Elbow point)
                optimal_clusters = np.diff(st.session_state.wcss, 2).argmin() + 2  # Second derivative method
                st.write(f"Optimal number of clusters based on the Elbow Method: {optimal_clusters}")

                # Clustering
                st.subheader('Clustering')
                num_clusters = st.slider('Select number of clusters', 2, 10, optimal_clusters)
                
                # Run clustering only when the number of clusters changes
                if 'kmeans' not in st.session_state or st.session_state.num_clusters != num_clusters:
                    kmeans = KMeans(n_clusters=num_clusters)
                    clusters = kmeans.fit_predict(st.session_state.scaled_data)
                    st.session_state.kmeans = kmeans
                    st.session_state.data['Cluster'] = clusters
                    st.session_state.num_clusters = num_clusters

                # Visualize Clusters
                st.subheader('Cluster Visualization')
                if len(selected_columns) >= 2:
                    fig, ax = plt.subplots()
                    sns.scatterplot(x=st.session_state.data[selected_columns[0]], y=st.session_state.data[selected_columns[1]], hue=st.session_state.data['Cluster'], palette='viridis', ax=ax)
                    
                    # Transform centroids back to the original scale
                    centroids = st.session_state.scaler.inverse_transform(st.session_state.kmeans.cluster_centers_)
                    
                    # Plot centroids with stars
                    ax.scatter(centroids[:, 0], centroids[:, 1], marker='*', s=200, c='red', label='Centroids')
                    
                    # Add labels and legend
                    ax.set_xlabel(selected_columns[0])
                    ax.set_ylabel(selected_columns[1])
                    ax.set_title("Cluster Visualization with Centroids")
                    ax.legend()
                    
                    st.pyplot(fig)
                else:
                    st.write("Please select at least two columns for clustering visualization.")
                    
                
                # Dynamic Prediction Section
                st.subheader("Predict Cluster for New Data")
                user_input = []
                for col in selected_columns:
                    if col in st.session_state.encoders:  # Categorical feature
                        input_value = st.text_input(f"Enter {col}")
                        if input_value in st.session_state.encoders[col].classes_:
                            input_value_encoded = st.session_state.encoders[col].transform([input_value])[0]
                        else:
                            st.warning(f"Invalid entry for {col}. Please enter a valid category.")
                            input_value_encoded = 0  # Fallback in case of invalid input
                        user_input.append(input_value_encoded)
                    else:  # Numerical feature
                        input_value = st.number_input(f"Enter {col}", min_value=float(st.session_state.data[col].min()), max_value=float(st.session_state.data[col].max()), value=float(st.session_state.data[col].mean()))
                        user_input.append(input_value)

                if st.button("Predict Cluster"):
                    # Scale the user input data
                    if 'scaler' in st.session_state:
                        # Scale the user input data
                        if hasattr(st.session_state.scaler, 'mean_') and hasattr(st.session_state.scaler, 'scale_'):
                            scaled_input = st.session_state.scaler.transform([user_input])
                            predicted_cluster = st.session_state.kmeans.predict(scaled_input)
                            st.success(f'The predicted cluster for the entered data is Cluster {predicted_cluster[0]}.')
                        else:
                            st.error("Scaler is not fitted properly. Please check the data preprocessing steps.")
                    else:
                        st.error("Scaler has not been initialized. Please check the data preprocessing steps.")
                    
                # Display Rows for Each Cluster
                st.subheader('Clustered Data')
                selected_cluster = st.selectbox("Select a cluster to view", range(num_clusters))
                cluster_data = st.session_state.data[st.session_state.data['Cluster'] == selected_cluster].copy()

                # Decode the integer labels back to original names
                for col, encoder in st.session_state.encoders.items():
                    cluster_data[col] = encoder.inverse_transform(cluster_data[col])
                    
                # Drop the 'Cluster' column from display
                cluster_data = cluster_data.drop(columns=['Cluster'])

                st.write(f"Rows for Cluster {selected_cluster}")
                st.write(cluster_data)
            else:
                st.write("Please select at least two columns for clustering visualization.")
        else:
            st.write("Please select columns for clustering.")