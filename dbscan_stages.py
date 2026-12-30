import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import KDTree


DEFAULT_DATA_PATH = "sample_data.xlsx"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize DBSCAN stages for core points, epsilon, and density-reachable points."
    )
    parser.add_argument(
        "--data",
        default=DEFAULT_DATA_PATH,
        help=f"Excel data path (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument("--eps", type=float, default=0.025)
    parser.add_argument("--minpts", type=int, default=9)
    parser.add_argument("--core-index", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    data = pd.read_excel(args.data)
    X = data.values[:, 14:16]  # LON and LAT columns
    X = X.astype("float64")

    x = X[:, 0]
    y = X[:, 1]
    coordinates = np.column_stack((x, y))

    if args.core_index < 0 or args.core_index >= len(coordinates):
        raise IndexError("core-index is outside the data range")

    tree = KDTree(coordinates)
    core_neighbors = tree.query_ball_point(
        coordinates[args.core_index], args.eps
    )
    if len(core_neighbors) < args.minpts:
        raise ValueError(
            f"Core point index {args.core_index} has only "
            f"{len(core_neighbors)} neighbors at eps={args.eps}; "
            f"MinPts={args.minpts}."
        )

    distance = np.sqrt(
        (x - coordinates[args.core_index, 0]) ** 2
        + (y - coordinates[args.core_index, 1]) ** 2
    )
    reachable = distance <= args.eps
    unreachable = ~reachable

    plt.figure(figsize=(8, 6))
    plt.scatter(
        x[unreachable],
        y[unreachable],
        s=25,
        marker="x",
        c="r",
        label="Points outside epsilon",
    )
    plt.scatter(
        x[reachable],
        y[reachable],
        s=40,
        marker="o",
        c="b",
        label="Density Reachable Points",
    )
    plt.scatter(
        x[args.core_index],
        y[args.core_index],
        s=80,
        marker="o",
        c="yellow",
        edgecolors="black",
        label="Core Point",
    )

    theta = np.linspace(0, 2 * np.pi, 200)
    plt.plot(
        coordinates[args.core_index, 0] + args.eps * np.cos(theta),
        coordinates[args.core_index, 1] + args.eps * np.sin(theta),
        "g-",
        label="Epsilon",
    )
    plt.annotate(
        "Core Point!",
        (x[args.core_index], y[args.core_index]),
        xytext=(10, 10),
        textcoords="offset points",
    )
    plt.title(
        f"DBSCAN Algorithm Visualization\n"
        f"eps={args.eps} and MinPts={args.minpts}"
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
