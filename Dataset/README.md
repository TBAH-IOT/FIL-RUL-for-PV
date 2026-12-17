# Data

Place one CSV (or `.csv.gz`) per array here, named `DKA_site_<id>.csv`, for arrays
3, 8, 10, 11, 12, 13, 14, 16A, 19, 20, 23 (and optionally 7).

Required columns: `timestamp`, `Active_Power` (kW), `Global_Horizontal_Radiation`,
`Diffuse_Horizontal_Radiation` (W/m2), `Weather_Temperature_Celsius`.

Sources:
- DKASC download page: https://dkasolarcentre.com.au/download?location=alice-springs (5-minute data with weather)
- Kaggle mirror: https://www.kaggle.com/datasets/tranhnotfound/dkasc-pv

`code/prepare.py` reads `.csv` or `.csv.gz` transparently.
