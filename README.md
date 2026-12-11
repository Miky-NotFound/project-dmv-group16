# Development Pattern Explorer

Tipologi pembangunan 167 negara (Kaggle: Unsupervised Learning on Country Data).

- `scripts/prep.py`      transformasi Yeo-Johnson + standardisasi
- `scripts/pipeline.py`  PCA, K-Means / Ward / GMM / K-Medoids, evaluasi, tipologi, health gap
- `app.py`               dashboard Streamlit
- `output/`              dataset_bersih.xlsx dan seluruh tabel hasil

Jalankan: `pip install -r requirements.txt && python scripts/pipeline.py && streamlit run app.py`
Deploy: unggah folder ini ke GitHub, lalu Streamlit Community Cloud (main file: app.py).
