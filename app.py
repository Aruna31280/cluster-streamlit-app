import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="Clustering App", layout="wide")

st.title("World Development Clustering App")

st.write("Upload your Excel dataset to perform clustering analysis")

# Upload Excel file
uploaded_file = st.file_uploader("Upload Excel File", type=["xlsx"])

if uploaded_file is not None:
    # Read Excel
    df = pd.read_excel(uploaded_file, engine='openpyxl')

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] == 0:
        st.error("No numeric columns found in dataset")
    else:
        st.subheader("Data Preprocessing")

        # Scaling
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df)

        st.write("✔ Data Standardized")

        # PCA
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(scaled_data)

        st.write("PCA Applied (Reduced to 2 Components)")

        # Model selection
        st.subheader("Model Selection")
        model_choice = st.selectbox(
            "Choose Clustering Model",
            ["KMeans", "DBSCAN", "Hierarchical"]
        )

        if model_choice == "KMeans":
            k = st.slider("Select number of clusters (K)", 2, 10, 3)
            model = KMeans(n_clusters=k, random_state=42)

        elif model_choice == "DBSCAN":
            eps = st.slider("Select eps", 0.1, 5.0, 0.5)
            min_samples = st.slider("Select min_samples", 2, 10, 5)
            model = DBSCAN(eps=eps, min_samples=min_samples)

        else:
            k = st.slider("Select number of clusters", 2, 10, 3)
            model = AgglomerativeClustering(n_clusters=k)

        # Fit model
        labels = model.fit_predict(pca_data)

        # Add cluster labels to dataframe
        df['Cluster'] = labels

        # Silhouette Score
        st.subheader("Model Evaluation")
        if len(set(labels)) > 1 and -1 not in set(labels):
            score = silhouette_score(pca_data, labels)
            st.success(f"Silhouette Score: {score:.3f}")
        else:
            st.warning("Silhouette Score cannot be calculated for this model")

        # Visualization
        st.subheader("Cluster Visualization")
        fig, ax = plt.subplots()
        scatter = ax.scatter(pca_data[:, 0], pca_data[:, 1], c=labels)
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.set_title("Clusters (PCA)")
        st.pyplot(fig)

        # Show clustered data
        st.subheader("Clustered Data")
        st.dataframe(df.head())

        # Download button
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Clustered Data",
            data=csv,
            file_name='clustered_data.csv',
            mime='text/csv'
        )

else:
    st.info("Please upload an Excel file to start analysis")

# Run command:
# streamlit run app.py