import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd, numpy as np
from prep import load, transform, FEATS
from scipy.stats import skew
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score)
from sklearn_extra.cluster import KMedoids

OUT = '/home/claude/fp/output'; os.makedirs(OUT, exist_ok=True)
K = 4
df = load()
Z, pt = transform(df)

# --- skewness before/after
sk = pd.DataFrame({'skew_asli': df[FEATS].apply(skew), 'skew_transformasi': Z.apply(skew)}).round(2)
sk.to_csv(f'{OUT}/skewness.csv')

# --- PCA
pca = PCA().fit(Z)
pcs = pca.transform(Z)
ev = pd.DataFrame({'PC': [f'PC{i+1}' for i in range(len(FEATS))],
                   'explained': pca.explained_variance_ratio_,
                   'cumulative': pca.explained_variance_ratio_.cumsum()})
ev.to_csv(f'{OUT}/pca_variance.csv', index=False)
load_df = pd.DataFrame(pca.components_[:3].T, index=FEATS, columns=['PC1', 'PC2', 'PC3']).round(3)
load_df.to_csv(f'{OUT}/pca_loadings.csv')

# --- model comparison
rows = []
for k in range(2, 9):
    for name, m in [('K-Means', KMeans(k, n_init=50, random_state=42)),
                    ('Ward', AgglomerativeClustering(k, linkage='ward')),
                    ('GMM', GaussianMixture(k, n_init=20, random_state=42)),
                    ('K-Medoids', KMedoids(k, random_state=42))]:
        l = m.fit_predict(Z.values)
        rows.append(dict(metode=name, k=k, silhouette=silhouette_score(Z, l),
                         davies_bouldin=davies_bouldin_score(Z, l),
                         calinski_harabasz=calinski_harabasz_score(Z, l)))
cmp_ = pd.DataFrame(rows).round(3)
cmp_.to_csv(f'{OUT}/model_comparison.csv', index=False)
inertia = [KMeans(k, n_init=50, random_state=42).fit(Z).inertia_ for k in range(2, 9)]
pd.DataFrame({'k': range(2, 9), 'inertia': inertia}).to_csv(f'{OUT}/elbow.csv', index=False)

# --- final models at K
km = KMeans(K, n_init=50, random_state=42).fit(Z)
ward = AgglomerativeClustering(K, linkage='ward').fit_predict(Z)
gmm = GaussianMixture(K, n_init=20, random_state=42).fit_predict(Z)
kmed = KMedoids(K, random_state=42).fit_predict(Z.values)
agree = pd.DataFrame({'pasangan': ['K-Means vs Ward', 'K-Means vs GMM', 'K-Means vs K-Medoids'],
                      'ARI': [adjusted_rand_score(km.labels_, x) for x in (ward, gmm, kmed)]}).round(3)
agree.to_csv(f'{OUT}/agreement.csv', index=False)

rng = np.random.default_rng(0); b = []
for _ in range(100):
    idx = rng.choice(len(Z), len(Z), replace=True)
    m = KMeans(K, n_init=10, random_state=int(rng.integers(1e6))).fit(Z.iloc[idx])
    b.append(adjusted_rand_score(km.labels_, m.predict(Z)))
json.dump({'bootstrap_ari_mean': float(np.mean(b)), 'bootstrap_ari_sd': float(np.std(b))}, open(f'{OUT}/stability.json', 'w'))

# --- relabel clusters by median gdpp (ascending) and name them
df['raw'] = km.labels_
order = df.groupby('raw')['gdpp'].median().sort_values().index.tolist()
remap = {c: i + 1 for i, c in enumerate(order)}
df['cluster'] = df['raw'].map(remap)
med = df.groupby('cluster')[FEATS].median()
assert med.loc[3, 'exports'] > med.loc[4, 'exports'] and med.loc[4, 'health'] > med.loc[3, 'health'], 'penamaan perlu ditinjau'
names = {1: 'Tertinggal (Prioritas Pembangunan)', 2: 'Berkembang (Transisi)',
         3: 'Ekonomi Terbuka Perdagangan', 4: 'Maju Berorientasi Kesejahteraan'}
df['tipologi'] = df['cluster'].map(names)
df['gmm_cluster_cocok'] = pd.Series(gmm).map(lambda x: x).values  # raw GMM label for reference

# --- PCA coords, silhouette per point
from sklearn.metrics import silhouette_samples
df['PC1'], df['PC2'], df['PC3'] = pcs[:, 0], pcs[:, 1], pcs[:, 2]
df['silhouette'] = silhouette_samples(Z, df['raw']).round(3)

# --- mismatch: economy vs health (OLS on log gdpp)
lg = np.log(df[['gdpp']].values)
for tgt, sign in [('life_expec', 'life'), ('child_mort', 'child')]:
    y = np.log(df[tgt].values) if tgt == 'child_mort' else df[tgt].values
    r = LinearRegression().fit(lg, y)
    res = y - r.predict(lg)
    df[f'resid_{tgt}'] = res / res.std()
# health gap: positive = kesehatan lebih buruk dari yang diharapkan dari tingkat ekonominya
df['health_gap'] = ((-df['resid_life_expec']) + df['resid_child_mort']) / 2
df['health_gap'] = df['health_gap'].round(3)
df['pola_kesenjangan'] = np.where(df['health_gap'] >= 1, 'Ekonomi lebih maju dari kesehatan',
                         np.where(df['health_gap'] <= -1, 'Kesehatan lebih maju dari ekonomi', 'Selaras'))

# --- ISO3 codes (untuk peta)
import pycountry
_fix={'Congo, Dem. Rep.':'COD','Congo, Rep.':'COG',"Cote d'Ivoire":'CIV','Kyrgyz Republic':'KGZ','Lao':'LAO','Macedonia, FYR':'MKD','Micronesia, Fed. Sts.':'FSM','Slovak Republic':'SVK','Cape Verde':'CPV','Brunei':'BRN','Russia':'RUS','Timor-Leste':'TLS','Gambia':'GMB','Bahamas':'BHS','Iran':'IRN','South Korea':'KOR','Turkey':'TUR','Venezuela':'VEN','Vietnam':'VNM','Bolivia':'BOL','Moldova':'MDA','Tanzania':'TZA','St. Vincent and the Grenadines':'VCT','United States':'USA','United Kingdom':'GBR','Czech Republic':'CZE','Myanmar':'MMR'}
df['iso3']=df['country'].map(lambda n:_fix.get(n) or pycountry.countries.lookup(n).alpha_3)
# --- save
clean = df.drop(columns=['raw', 'gmm_cluster_cocok'])
clean.to_csv(f'{OUT}/hasil_klaster.csv', index=False)
Z.assign(country=df.country).to_csv(f'{OUT}/data_transformasi.csv', index=False)
med.round(2).assign(n=df.groupby('cluster').size(), tipologi=pd.Series(names)).to_csv(f'{OUT}/profil_klaster.csv')
pd.DataFrame(km.cluster_centers_, columns=FEATS).assign(raw=range(K)).assign(cluster=lambda d: d.raw.map(remap)).sort_values('cluster').to_csv(f'{OUT}/centroid_z.csv', index=False)
with pd.ExcelWriter(f'{OUT}/dataset_bersih.xlsx') as w:
    df[['country'] + FEATS].to_excel(w, 'dataset_bersih', index=False)
    clean.to_excel(w, 'hasil_analisis', index=False)
    med.round(2).to_excel(w, 'profil_klaster')
    cmp_.to_excel(w, 'perbandingan_model', index=False)
print('done')
print(med.round(1).to_string())
print(df.groupby('tipologi').size())
print(df.groupby('pola_kesenjangan').size())
print(df.nlargest(10,'health_gap')[['country','gdpp','life_expec','child_mort','tipologi','health_gap']].to_string())
print(df.nsmallest(8,'health_gap')[['country','gdpp','life_expec','child_mort','tipologi','health_gap']].to_string())
print(agree.to_string()); print(np.mean(b).round(3), np.std(b).round(3))
print(df.groupby('tipologi')['silhouette'].mean().round(3), (df.silhouette<0).sum())
print(ev.round(3).head(4).to_string())
