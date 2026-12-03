import pandas as pd
from src.kmeans import KMeans
from src.bdscan import DBSCAN

def main():
    # full dataframe with title, artist, and attributes columns
    df = pd.read_csv("data/final_songs.csv")

    # light sanitization of the dataframe to remove any rows with na's
    df = df.dropna()

    # create instances of KMeans, cluster the data, and get the cluster labels
    kmeans = KMeans(k=6, max_iter=30, df=df)
    kmeans.clusterize()
    kmeans.save()
    kmeans.print_clusters()

    # create instances of DBSCAN, cluster the data, and get the cluster labels
    dbscan = DBSCAN(eps=0.14, min_pts = 6, df=df)
    dbscan.clusterize()
    dbscan.save()
    dbscan.print_clusters()


if __name__ == "__main__":
    main()
