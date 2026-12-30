# pattern-analysis-the-spreading-of-lightning

This repository contains two Python scripts for DBSCAN:

- `dbscan_stages.py`: visualizes DBSCAN stages for core points,
  epsilon, density-reachable points, and unreachable points.
- `epsilon_minpts_experiment.py`: experiments with DBSCAN parameters
  `eps` and `MinPts`, including cluster count, noise count,
  silhouette score, and result plot.

Install dependencies:

```bash
pip install -r requirements.txt
```

The stages script uses `sample_data.xlsx` by default. This file contains
300 sample points with LON/LAT in Excel columns O/P, so it can run
immediately:

```text
sample_data.xlsx
```

Run the sample directly:

```bash
python dbscan_stages.py
```

Run with your own Excel data path:

```bash
python dbscan_stages.py --data "C:\path\data.xlsx"
```

Parameters can be changed with `--eps`, `--minpts`, and `--core-index`.
The sample data is designed so the default core point index 0 has enough
neighbors for `eps=0.025` and `MinPts=9`.
The experiment script uses `make_blobs` sample data from the image. The two
`read_excel` lines in the image were only used to determine the sample count
(`len(sam)`), so this script uses `n_samples=300` and can run without an
Excel file.