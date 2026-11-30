class DBSCAN:
    def __init__(self):
        pass

    def clusterize(self, X):
        """
        Cluster the data using the DBSCAN algorithm.
        Returns a list of cluster labels for each data point in X in same order
        """
        raise NotImplementedError
    
    def print_clusters(self, df):
        """
        Print the clusters and their corresponding songs
        """
        raise NotImplementedError