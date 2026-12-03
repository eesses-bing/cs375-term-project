import numpy as np
import pandas as pd
from math import sqrt

FEATURES = ["tempo", "energy", "danceability", "acousticness", "valence"]


class DBSCAN:
    def __init__(self, eps:float, min_pts: int, df: pd.DataFrame):
        self.eps = eps
        self.min_pts = min_pts
        self.df = df
        self.X: np.ndarray = df[FEATURES].to_numpy()
        self.X = (self.X - self.X.min(axis=0)) / (self.X.max(axis = 0) - self.X.min(axis=0))
        self.num_clusters = 0
        self.cluster_labels = [None]*len(self.X)
        
    def distance(self, x1:np.ndarray, x2:np.ndarray) -> float:
        """
        Calculate the quclidean distance between two points x1 and x2
        """
        total = 0
        for i in range(len(x1)):
            dif = x1[i]-x2[i]
            total += dif ** 2
            
        return sqrt(total)
    
    def get_neighbors(self, i:int) -> list:
        """
        returns the indices of all points within eps of point i
        """
        neighbors = []
        for j, x in enumerate(self.X):
            if self.distance(self.X[i], x) <= self.eps:
                neighbors.append(j)

        return neighbors

    def clusterize(self):
        """
        Cluster the data using the DBSCAN algorithm.
        """
        cluster = 0

        for i in range (len(self.X)):
            # skip points that already have a label
            if self.cluster_labels[i] is not None:
                continue
            
            neighbors = self.get_neighbors(i)

            #if there arent anough neighbors to me a core point, mark it as nosie for now
            if len(neighbors) < self.min_pts:
                self.cluster_labels[i] = -1
                continue
        
            #if its a core point, start a new cluster
            self.cluster_labels[i] = cluster

            #expand the new cluster through its neighbors
            queue = neighbors.copy()
            while len(queue) > 0:
                j = queue.pop(0)

                #noise reachable from a core point becomes a border point
                if self.cluster_labels[j] == -1:
                    self.cluster_labels[j] = cluster

                #already in cluster
                if self.cluster_labels[j] is not None:
                    continue

                self.cluster_labels[j] = cluster

                # if j is also a core point, add its neighbors to keep expanding
                j_neighbors = self.get_neighbors(j)
                if len(j_neighbors) >= self.min_pts:
                    queue.extend(j_neighbors)

            cluster += 1
        self.num_clusters = cluster
        return self.cluster_labels

              
    def save(self):
        """
        Save the cluster labels to a CSV file.
        """
        self.df["cluster"] = self.cluster_labels
        self.df.to_csv("output/dbscan.csv", index = False)

    def print_clusters(self):
        """
        Cleanly prints songs in clusters.
        """
        print("DBSCAN Clusters:")
        for i in range(self.num_clusters):
            print(f"Cluster {i+1}:")
            for j, label in enumerate(self.cluster_labels):
                if label == i:
                    song = self.df.iloc[j]
                    print(f" {song['title']} - {song['artist']}")
        print("Nose:")
        for j, label in enumerate(self.cluster_labels):
            if label == -1:
                song = self.df.iloc[j]
                print(f" {song['title']} - {song['artist']}")

       
