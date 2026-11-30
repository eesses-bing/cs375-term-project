import numpy as np
import pandas as pd
from random import sample
from math import sqrt

class KMeans:
    def __init__(self, k: int, df: pd.DataFrame, max_iter: int = 10):
        self.k = k
        self.df = df
        self.X: np.ndarray = df[["tempo", "energy", "danceability", "acousticness", "valence"]].to_numpy()
        self.max_iter = max_iter
        self.centers = None
        self.cluster_labels = [0] * len(self.X)
    
    def distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Calculate the euclidean distance between two points x1 and x2
        """
        total = 0
        for i in range(len(x1)):
            dif = x1[i]-x2[i]
            total += dif ** 2

        return sqrt(total)
    
    def clusterize(self):
        """
        Cluster the data using the K-Means algorithm.
        Returns a list of cluster labels for each data point in X in same order
        """
        idx = np.random.choice(self.X.shape[0], size=self.k, replace=False)
        self.centers = self.X[idx]

        for iteration in range(self.max_iter):
            # saves labels to check for convergence
            old_labels = self.cluster_labels.copy()

            # assign each point to the nearest center
            for i, x in enumerate(self.X):
                min_dist = float('inf')
                min_idx = -1

                for j, center in enumerate(self.centers):
                    dist = self.distance(x, center)
                    if dist < min_dist:
                        min_dist = dist
                        min_idx = j
                self.cluster_labels[i] = min_idx

            # update cluster centers
            for j in range(len(self.centers)):
                total = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
                count = 0
                for i, label in enumerate(self.cluster_labels):
                        if label == j:
                            total += self.X[i]
                            count += 1
                if count > 0:
                    self.centers[j] = (total / count)

            # check convergence 
            if old_labels == self.cluster_labels:
                print(f"Converged after {iteration} iterations.")
                break
            
        return self.cluster_labels
        
    def save(self):
        """
        Save the cluster labels to a CSV file.
        """
        self.df["cluster"] = self.cluster_labels
        self.df.to_csv("output/kmeans.csv", index=False)

    def print_clusters(self):
        """
        Cleanly prints songs in clusters.
        """
        print("K-Means Clusters:")
        for i in range(self.k):
            print(f"Cluster {i+1}:")
            for j, label in enumerate(self.cluster_labels):
                if label == i:
                    song = self.df.iloc[j]
                    print(f"  {song['title']} - {song['artist']}")
