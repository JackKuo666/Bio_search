# Data Directory

This directory contains various datasets and scripts related to the project. Below is a brief description of the contents:

## Directory Structure

```
data/
├── aggregated_data/
│   └── combined_biorxiv_data.parquet
├── biorxiv_ubin_embaddings.npy
├── combine_databases.py
├── db_update/
│   ├── details_data_240803_240804.parquet
│   ├── details_data_240804_240903.parquet
│   ├── details_data_240904_241003.parquet
│   ├── details_data_241004_241103.parquet
│   ├── details_data_241104_241203.parquet
│   ├── details_data_241204_250103.parquet
│   ├── details_data_250104_250203.parquet
│   └── details_data_250204_250303.parquet
├── db_update_json/
│   ├── details_data_240804_240903.json
│   ├── details_data_240904_241003.json
│   ├── details_data_241004_241103.json
│   ├── details_data_241104_241203.json
│   ├── details_data_241204_250103.json
│   ├── details_data_250104_250203.json
│   ├── details_data_250204_250303.json
│   └── details_data_250304_250317.json
├── db_update_json_med/
│   ├── details_data_240804_240903.json
│   ├── details_data_240904_241003.json
│   ├── details_data_241004_241103.json
│   ├── details_data_241104_241203.json
│   ├── details_data_241204_250103.json
│   ├── details_data_250104_250203.json
│   ├── details_data_250204_250303.json
│   └── details_data_250304_250314.json
├── db_update_med/
│   ├── database_2024-08-02.parquet
│   ├── database_2024-08-04.parquet
│   ├── details_data_240802_240804.parquet
│   ├── details_data_240804_240804.parquet
│   ├── details_data_240804_240903.parquet
│   ├── details_data_240904_241003.parquet
│   ├── details_data_241004_241103.parquet
│   ├── details_data_241104_241203.parquet
│   ├── details_data_241204_250103.parquet
│   ├── details_data_250104_250203.parquet
│   ├── details_data_250204_250303.parquet
│   └── details_data_250304_250314.parquet
├── embed_update/
│   └── details_data_240803_240804.npy
├── embed_update_med/
│   ├── database_2024-08-02.npy
│   ├── database_2024-08-04.npy
│   ├── details_data_240802_240804.npy
│   └── details_data_240804_240804.npy
├── log_update_database_biorxiv.py.txt
├── log_update_database_medarxiv.py.txt
├── readme.md
├── run_auto_update_biorxiv.sh
├── run_auto_update_medarxiv.sh
├── run_combine_databases.sh
└── update_database_biorxiv.py
└── update_database_medarxiv.py

```

## Description of Contents

- **aggregated_data/**: Contains aggregated data files.
  - `combined_biorxiv_data.parquet`: Combined data from biorxiv.

- **biorxiv_ubin_embaddings.npy**: Numpy file containing embeddings for biorxiv data.

- **combine_databases.py**: Script to combine multiple databases.

- **db_update/**: Contains parquet files with detailed data updates.
  - `details_data_*.parquet`: Detailed data updates in parquet format.

- **db_update_json/**: Contains JSON files with detailed data updates.
  - `details_data_*.json`: Detailed data updates in JSON format.

- **db_update_json_med/**: Contains JSON files with detailed data updates for medarxiv.
  - `details_data_*.json`: Detailed data updates in JSON format for medarxiv.

- **db_update_med/**: Contains parquet files with detailed data updates for medarxiv.
  - `database_*.parquet`: Database files for medarxiv.
  - `details_data_*.parquet`: Detailed data updates in parquet format for medarxiv.

- **embed_update/**: Contains numpy files with embedding updates.
  - `details_data_*.npy`: Embedding updates in numpy format.

- **embed_update_med/**: Contains numpy files with embedding updates for medarxiv.
  - `database_*.npy`: Database files in numpy format for medarxiv.
  - `details_data_*.npy`: Embedding updates in numpy format for medarxiv.

- **log_update_database_biorxiv.py.txt**: Log file for updating biorxiv database.

- **log_update_database_medarxiv.py.txt**: Log file for updating medarxiv database.

- **run_auto_update_biorxiv.sh**: Shell script to automatically update biorxiv database.

- **run_auto_update_medarxiv.sh**: Shell script to automatically update medarxiv database.

- **run_combine_databases.sh**: Shell script to combine databases.

- **update_database_biorxiv.py**: Python script to update biorxiv database.

- **update_database_medarxiv.py**: Python script to update medarxiv database.



# 运行

```sh
sh run_auto_update_medarxiv.sh
sh run_auto_update_biorxiv.sh

python combine_databases.py

```