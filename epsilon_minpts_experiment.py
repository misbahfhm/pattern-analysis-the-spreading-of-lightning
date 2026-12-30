import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs


# Generate sample data
centers = [[1, 1], [-1, -1], [1, -1]]
X, _ = make_blobs(
    n_samples=300,
    centers=centers,
    cluster_std=0.4,
    random_state=0,
)

eps = 0.015
min_pts = 11

# Compute DBSCAN
db = DBSCAN(eps=eps, min_samples=min_pts).fit(X)
core_samples_mask = np.zeros_like(db.labels_, dtype=bool)
core_samples_mask[db.core_sample_indices_] = True
labels = db.labels_

# Number of clusters in labels, ignoring noise if present.
n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
n_noise_ = list(labels).count(-1)

print("Estimated number of clusters: %d" % n_clusters_)
print("Estimated number of noise points: %d" % n_noise_)
if 2 <= n_clusters_ < len(X):
    print("Silhouette Coefficient: %0.3f" % metrics.silhouette_score(X, labels))
else:
    print(
        "Silhouette Coefficient: not available "
        "(requires 2 or more clusters and fewer clusters than samples)"
    )

# Plot result
# Black removed and is used for noise instead.
unique_labels = set(labels)
colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        # Black used for noise.
        col = [0, 0, 0, 1]

    class_member_mask = labels == k

    xy = X[class_member_mask & core_samples_mask]
    plt.scatter(
        xy[:, 0],
        xy[:, 1],
        marker="o",
        s=20,
        c=[tuple(col)],
    )

    xy = X[class_member_mask & ~core_samples_mask]
    plt.scatter(
        xy[:, 0],
        xy[:, 1],
        marker="o",
        s=20,
        c=[tuple(col)],
    )

plt.title(
    "Estimated number of clusters: %d\n"
    "Estimated number of noise: %d\n"
    "eps=%.3f  MinPts=%d"
    % (n_clusters_, n_noise_, eps, min_pts)
)
plt.show()
