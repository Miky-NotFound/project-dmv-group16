"""Development Pattern Explorer - Streamlit dashboard.

Jalankan lokal:  streamlit run app.py
Data hasil analisis dibaca dari folder output/ (dihasilkan scripts/pipeline.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent / "output"
FEATS = ["child_mort", "exports", "health", "imports", "income",
         "inflation", "life_expec", "total_fer", "gdpp"]
LABEL = {
    "child_mort": "Kematian anak (per 1.000 kelahiran)",
    "exports": "Ekspor (% PDB per kapita)",
    "health": "Belanja kesehatan (% PDB per kapita)",
    "imports": "Impor (% PDB per kapita)",
    "income": "Pendapatan per orang (USD)",
    "inflation": "Inflasi (%)",
    "life_expec": "Harapan hidup (tahun)",
    "total_fer": "Total fertilitas (anak/perempuan)",
    "gdpp": "PDB per kapita (USD)",
}
COLORS = {
    "Tertinggal (Prioritas Pembangunan)": "#C0392B",
    "Berkembang (Transisi)": "#E69F00",
    "Ekonomi Terbuka Perdagangan": "#009E73",
    "Maju Berorientasi Kesejahteraan": "#0072B2",
}
ORDER = list(COLORS)

st.set_page_config(page_title="Development Pattern Explorer", layout="wide")


@st.cache_data
def load():
    df = pd.read_csv(BASE / "hasil_klaster.csv")
    z = pd.read_csv(BASE / "data_transformasi.csv")
    cmp_ = pd.read_csv(BASE / "model_comparison.csv")
    load_ = pd.read_csv(BASE / "pca_loadings.csv", index_col=0)
    ev = pd.read_csv(BASE / "pca_variance.csv")
    return df, z, cmp_, load_, ev


@st.cache_data
def load_stability():
    agree = pd.read_csv(BASE / "agreement.csv")
    stab = json.loads((BASE / "stability.json").read_text())
    return agree, stab


df, Z, cmp_, loadings, ev = load()
agree, stab = load_stability()
SHORT = {
    "Tertinggal (Prioritas Pembangunan)": "Tertinggal",
    "Berkembang (Transisi)": "Berkembang",
    "Ekonomi Terbuka Perdagangan": "Ekonomi Terbuka",
    "Maju Berorientasi Kesejahteraan": "Maju",
}

st.title("Development Pattern Explorer")
st.caption(
    "Tipologi pembangunan 167 negara berdasarkan indikator ekonomi, kesehatan, dan "
    "demografi (K-Means, k = 4, setelah transformasi Yeo-Johnson dan standardisasi)."
)

# ---------- sidebar ----------
st.sidebar.header("Filter")
sel_types = st.sidebar.multiselect("Tipologi", ORDER, default=ORDER)
gdp_lo, gdp_hi = st.sidebar.slider(
    "Rentang PDB per kapita (USD)", int(df.gdpp.min()), int(df.gdpp.max()),
    (int(df.gdpp.min()), int(df.gdpp.max())))
view = df[df.tipologi.isin(sel_types) & df.gdpp.between(gdp_lo, gdp_hi)]
st.sidebar.metric("Negara terpilih", f"{len(view)} / {len(df)}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Peta & Tipologi", "Profil Kelompok", "Kesenjangan Ekonomi vs Kesehatan",
     "Profil Negara", "Metodologi & Evaluasi"])

# ---------- tab 1 ----------
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    for col, t in zip((c1, c2, c3, c4), ORDER):
        col.metric(SHORT[t], int((view.tipologi == t).sum()), help=t)
    fig = px.choropleth(view, locations="iso3", color="tipologi", hover_name="country",
                        hover_data={"iso3": False, "gdpp": True, "life_expec": True,
                                    "child_mort": True},
                        color_discrete_map=COLORS, category_orders={"tipologi": ORDER})
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), legend_title_text="",
                      legend=dict(orientation="h", y=-0.05),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      geo_bgcolor="rgba(0,0,0,0)")
    fig.update_geos(showframe=False, projection_type="natural earth",
                    bgcolor="rgba(0,0,0,0)", showlakes=False,
                    landcolor="rgba(128,128,128,0.25)", countrycolor="rgba(128,128,128,0.5)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Ruang komponen utama (PCA)")
    fig2 = px.scatter(view, x="PC1", y="PC2", color="tipologi", hover_name="country",
                      color_discrete_map=COLORS, category_orders={"tipologi": ORDER})
    fig2.update_layout(legend_title_text="", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        f"PC1 ({ev.explained[0]:.0%} varians) ≈ tingkat pembangunan umum (kematian anak, "
        f"fertilitas vs pendapatan, harapan hidup). PC2 ({ev.explained[1]:.0%}) ≈ keterbukaan "
        "perdagangan (ekspor dan impor).")

# ---------- tab 2 ----------
with tab2:
    st.subheader("Median indikator per tipologi")
    med = df.groupby("tipologi")[FEATS].median().loc[ORDER]
    n = df.groupby("tipologi").size().loc[ORDER].rename("Jumlah negara")
    st.dataframe(med.rename(columns=LABEL).round(1).join(n), width="stretch")

    st.subheader("Profil relatif (z-score rata-rata)")
    zz = Z.merge(df[["country", "tipologi"]], on="country")
    prof = zz.groupby("tipologi")[FEATS].mean().loc[ORDER]
    heat = px.imshow(prof.rename(columns=LABEL), color_continuous_scale="RdBu_r",
                     zmin=-2, zmax=2, aspect="auto", text_auto=".2f")
    heat.update_layout(coloraxis_colorbar_title="z")
    st.plotly_chart(heat, width="stretch")
    st.caption("Merah: di atas rata-rata dunia; biru: di bawah rata-rata (data ditransformasi).")

    var = st.selectbox("Distribusi indikator", FEATS, format_func=LABEL.get, index=8)
    box = px.box(view, x="tipologi", y=var, color="tipologi", points="all", hover_name="country",
                 color_discrete_map=COLORS, category_orders={"tipologi": ORDER},
                 log_y=var in ("gdpp", "income"))
    box.update_layout(showlegend=False, xaxis_title="", yaxis_title=LABEL[var])
    st.plotly_chart(box, width="stretch")

# ---------- tab 3 ----------
with tab3:
    st.markdown(
        "**Health gap** = seberapa buruk capaian kesehatan suatu negara dibanding yang "
        "diharapkan dari PDB per kapitanya (regresi terhadap log PDB per kapita; rata-rata "
        "residu harapan hidup dan kematian anak, dalam simpangan baku). "
        "Nilai ≥ 1: **ekonomi lebih maju dari kesehatan**; ≤ −1: **kesehatan lebih maju dari ekonomi**.")
    pola = df.pola_kesenjangan.value_counts()
    g1, g2, g3 = st.columns(3)
    g1.metric("Ekonomi lebih maju dari kesehatan", int(pola.get("Ekonomi lebih maju dari kesehatan", 0)))
    g2.metric("Selaras", int(pola.get("Selaras", 0)))
    g3.metric("Kesehatan lebih maju dari ekonomi", int(pola.get("Kesehatan lebih maju dari ekonomi", 0)))
    st.caption("Hitungan atas seluruh 167 negara, tidak terpengaruh filter di sidebar.")
    sc = px.scatter(view, x="gdpp", y="life_expec", color="tipologi", hover_name="country",
                    size=view.health_gap.abs().clip(lower=0.2) + 0.5, log_x=True,
                    color_discrete_map=COLORS, category_orders={"tipologi": ORDER},
                    hover_data={"health_gap": True})
    sc.update_layout(xaxis_title=LABEL["gdpp"], yaxis_title=LABEL["life_expec"],
                     legend_title_text="", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(sc, width="stretch")
    cols = ["country", "tipologi", "gdpp", "life_expec", "child_mort", "health_gap"]
    a, b = st.columns(2)
    a.subheader("Ekonomi lebih maju dari kesehatan")
    a.dataframe(view.nlargest(10, "health_gap")[cols].reset_index(drop=True), width="stretch")
    b.subheader("Kesehatan lebih maju dari ekonomi")
    b.dataframe(view.nsmallest(10, "health_gap")[cols].reset_index(drop=True), width="stretch")
    st.caption("Catatan: harapan hidup Haiti (32,1 tahun) sangat ekstrem; tafsirkan dengan hati-hati.")

# ---------- tab 4 ----------
with tab4:
    country = st.selectbox("Pilih negara", sorted(df.country))
    r = df[df.country == country].iloc[0]
    st.markdown(f"### {country}  —  {r.tipologi}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PDB per kapita", f"${r.gdpp:,.0f}")
    m2.metric("Harapan hidup", f"{r.life_expec:.1f} th")
    m3.metric("Kematian anak", f"{r.child_mort:.1f}")
    m4.metric("Health gap", f"{r.health_gap:+.2f}", help=r.pola_kesenjangan)
    st.write(f"Pola kesenjangan: **{r.pola_kesenjangan}**. "
             f"Silhouette titik: {r.silhouette:.2f} "
             f"({'dekat batas kelompok' if r.silhouette < 0.1 else 'cukup jelas di kelompoknya'}).")

    zrow = Z[Z.country == country][FEATS].iloc[0]
    gmean = Z.merge(df[["country", "tipologi"]], on="country").query("tipologi == @r.tipologi")[FEATS].mean()
    comp = pd.DataFrame({"Indikator": [LABEL[f] for f in FEATS] * 2,
                         "z-score": list(zrow) + list(gmean),
                         "Seri": [country] * 9 + ["Rata-rata kelompok"] * 9})
    bar = px.bar(comp, x="z-score", y="Indikator", color="Seri", barmode="group", orientation="h")
    st.plotly_chart(bar, width="stretch")

    st.subheader("Negara paling mirip (jarak Euclid pada data ternormalisasi)")
    Zi = Z.set_index("country")[FEATS]
    d = ((Zi - Zi.loc[country]) ** 2).sum(axis=1) ** 0.5
    sim = d.drop(country).nsmallest(5).rename("jarak").round(2).reset_index()
    sim = sim.merge(df[["country", "tipologi", "gdpp"]], on="country")
    st.dataframe(sim, width="stretch", hide_index=True)

# ---------- tab 5 ----------
with tab5:
    st.subheader("Perbandingan metode klaster")
    metric = st.radio("Metrik", ["silhouette", "davies_bouldin", "calinski_harabasz"], horizontal=True)
    ln = px.line(cmp_, x="k", y=metric, color="metode", markers=True)
    st.plotly_chart(ln, width="stretch")
    st.caption("Silhouette dan Calinski-Harabasz: lebih tinggi lebih baik; Davies-Bouldin: lebih rendah "
               "lebih baik. k = 2 unggul di hampir semua metrik tetapi hanya memisahkan negara "
               "kaya dan miskin; k = 4 dipilih agar pola pembangunan yang berbeda dapat dibedakan.")
    st.subheader("Kestabilan dan kesepakatan antar metode (ARI)")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("ARI bootstrap (rata-rata)", f"{stab['bootstrap_ari_mean']:.2f}",
              help=f"Simpangan baku {stab['bootstrap_ari_sd']:.2f}; 100 sampel bootstrap.")
    for col, (_, row) in zip((a2, a3, a4), agree.iterrows()):
        col.metric(row["pasangan"], f"{row['ARI']:.2f}")
    st.caption("ARI 1 berarti dua pengelompokan identik. Stabilitas cukup, bukan sangat kuat.")
    st.subheader("Loading PCA")
    st.dataframe(loadings, width="stretch")
    st.subheader("Varians dijelaskan")
    st.dataframe(ev.round(3), width="stretch", hide_index=True)
    st.download_button("Unduh hasil klaster (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="hasil_klaster.csv", mime="text/csv",
                       key="dl_klaster", on_click="ignore")
