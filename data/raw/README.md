# Raw data: `LSWMD.pkl`

WM-811K ("LSWMD") is not redistributable here; download it yourself and drop the pickle in this folder:

```bash
# Option A - Kaggle CLI (needs ~/.kaggle/kaggle.json)
pip install kaggle
kaggle datasets download -d qingyi/wm811k-wafer-map -p data/raw --unzip

# Option B - manual: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map  -> LSWMD.pkl (~2 GB)
```

Expected file: `data/raw/LSWMD.pkl` (811,457 rows; columns `waferMap, dieSize, lotName, waferIndex,
trianTestLabel, failureType`). If `pd.read_pickle` fails because the pickle was written with a very old pandas,
re-save it once with `pandas==1.5`:

```bash
python -c "import pandas as pd; pd.read_pickle('LSWMD.pkl').to_pickle('LSWMD_v2.pkl')"
python main.py all --pkl data/raw/LSWMD_v2.pkl
```

No data? `python main.py all --synthetic` runs the whole pipeline on generated wafers.
