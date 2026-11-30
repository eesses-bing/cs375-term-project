import pandas as pd
from src.kmeans import KMeans
from src.bdscan import DBSCAN

def main():
    # full dataframe with title and artist columns
    df = pd.read_csv("data/final_songs.csv")
    df = df.dropna()

    # create instances of KMeans, cluster the data, and get the cluster labels
    kmeans = KMeans(k=6, max_iter=30, df=df)
    kmeans.clusterize()
    kmeans.save()
    kmeans.print_clusters()

    # create instances of DBSCAN, cluster the data, and get the cluster labels
    # dbscan = DBSCAN()
    # dbscan_labels = dbscan.clusterize(X)
    # dbscan.print_clusters(df)


if __name__ == "__main__":
    main()
