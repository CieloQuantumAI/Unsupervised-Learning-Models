import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import hdbscan
from sklearn.preprocessing import StandardScaler

# geographical tools
import geopandas as gpd  # pandas dataframe-like geodataframes for geographical data
import contextily as ctx  # used for obtianing a basemap of Canada
from shapely.geometry import Point

path= 'your_file_path.csv'  # Replace with your actual file path
df = pd.read_csv(path)
df.head()

# Check the data
df.ODCAF_Facility_Type.value_counts()

# Select only latitude and longitude for clustering
df = df[['Latitude', 'Longitude']]
df.info()

# Remove observations with no coordinates 
df = df[df.Latitude!='..']

# Convert to float
df[['Latitude','Longitude']] = df[['Latitude','Longitude']].astype('float')

# Scale the coordinates
coords_scaled = df.copy()
coords_scaled["Latitude"] = 2*coords_scaled["Latitude"]
coords_scaled["Longitude"] = 2*coords_scaled["Longitude"]

#min_samples: minimum number of samples in a neighbourhood for a point to be considered as a core point.
min_samples=3
eps=1.0 # neighbourhood search radius
metric='euclidean' # distance measure 

dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(coords_scaled)

df['Cluster'] = dbscan.fit_predict(coords_scaled)  # Assign the cluster labels

# Display the size of each cluster
df['Cluster'].value_counts()

plot_clustered_locations(df, title='Museums Clustered by Proximity')


### HDBSCAN Clustering

min_samples=None
min_cluster_size=3
hdb = hdbscan.HDBSCAN(min_samples=min_samples, min_cluster_size=min_cluster_size, metric='euclidean')

df['Cluster'] = hdb.fit_predict(coords_scaled)  # Another way to assign the labels

# Display the size of each cluster
df['Cluster'].value_counts()

plot_clustered_locations(df, title='Museums Hierarchically Clustered by Proximity')
