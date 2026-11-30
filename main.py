import pandas as pd
import numpy as np
from src.kmeans import KMeans
from src.bdscan import DBSCAN

def main():
    # full dataframe with title and artist columns
    df = pd.read_csv("data/final_songs.csv")
    df = df.dropna()

    # only numerical columns for clustering
    X = df[["tempo", "energy", "danceability", "acousticness", "valence"]].to_numpy()

    # create instances of KMeans, cluster the data, and get the cluster labels
    kmeans = KMeans(k=6, max_iter=20, X=X)
    kmeans.clusterize()
    kmeans.print_clusters(df)

    # create instances of DBSCAN, cluster the data, and get the cluster labels
    # dbscan = DBSCAN()
    # dbscan_labels = dbscan.clusterize(X)


if __name__ == "__main__":
    main()
