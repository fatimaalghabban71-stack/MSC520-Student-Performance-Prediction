# Input data

Kaggle mirror: https://www.kaggle.com/datasets/uciml/student-alcohol-consumption
Original source: https://archive.ics.uci.edu/dataset/320/student-performance
Dataset DOI: https://doi.org/10.24432/C5TG7T
Original UCI data license: CC BY 4.0. Review the Kaggle mirror terms before redistribution. Credit Cortez and Silva (2008).

Download and extract `student-por.csv` (Portuguese course). Place it here as `data/student-por.csv` for local execution, or upload it directly to Colab session storage for notebook execution. Do not merge the mathematics file or commit raw student data.

Expected: 649 rows, 33 columns, no missing values or exact duplicate rows.
SHA-256 of the exact uploaded file used in the reported run:
`3fb408fe4b66d4cdb90ad4ec5e3fb6de94ba662d0471a3d46c03da483069f76b`

On Windows PowerShell: `Get-FileHash data/student-por.csv -Algorithm SHA256`. Different formatting of the same records can change the hash.
