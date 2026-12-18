import os
from datetime import datetime
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

from styles import apply_styles
from engine import (
    get_default_feed_data,
    load_nrc_and_sni,
    hitung_optimasi_ransum,
    hitung_cost_per_gain,
    simulasi_pertumbuhan_ml,
    proses_chat_agentic,
)

# Muat environment variables dari file .env jika tersedia
load_dotenv()

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="SmartFeed - Precision Livestock AI",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_styles()

# 2. Inisialisasi State Global (Sinkronisasi Antarhalaman)
if "df_pakan" not in st.session_state:
    st.session_state.df_pakan = get_default_feed_data()
if "df_nrc" not in st.session_state or "df_sni" not in st.session_state:
    df_nrc_init, df_sni_init = load_nrc_and_sni()
    st.session_state.df_nrc = df_nrc_init
    st.session_state.df_sni = df_sni_init
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard Utama"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# State parameter ternak aktif (default awal 300 kg, ADG 1.0 kg/hari)
if "sapi_state" not in st.session_state:
    df_init, ringkasan_init = hitung_optimasi_ransum(st.session_state.df_pakan, 300, 1.0)
    st.session_state.sapi_state = {
        "bobot_sapi": 300,
        "target_adg": 1.00,
        "biaya_harian": ringkasan_init["total_biaya"],
        "indeks_kualitas_pakan": ringkasan_init["indeks_kualitas_pakan"],
        "df_ransum_terbaru": df_init,
        "ringkasan_terbaru": ringkasan_init,
        "sudah_dihitung": False,
    }


def buat_grafik_bersih(df_kurva: pd.DataFrame, tinggi: int = 350):
    fig = px.line(df_kurva, x="Hari Ke-", y="Proyeksi Bobot (kg)")
    fig.update_traces(line_color="#15803D", line_width=3.5)
    fig.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A", size=13),
        margin=dict(l=20, r=20, t=20, b=20),
        height=tinggi,
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showline=False,
            tickfont=dict(color="#0F172A", size=13),
            title=dict(text="Hari Ke-", font=dict(color="#0F172A", size=14)),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E2E8F0",
            gridwidth=1,
            zeroline=False,
            showline=False,
            tickfont=dict(color="#0F172A", size=13),
            title=dict(text="Proyeksi Bobot (kg)", font=dict(color="#0F172A", size=14)),
        ),
    )
    return fig


# KODE BARU
def buat_laporan_cetak(
    df_hasil: pd.DataFrame, ringkasan: dict, bobot: int, adg: float
) -> str:
    """Menyusun teks laporan resep ransum siap cetak/simpan."""
    garis = "=" * 56
    teks = [
        garis,
        "LAPORAN FORMULASI RANSUM SAPI - SMARTFEED",
        garis,
        f"Bobot Badan Sapi   : {bobot} kg",
        f"Target ADG Harian  : {adg} kg/hari",
        f"Total Biaya Pakan  : Rp {ringkasan['total_biaya']:,} / hari",
        f"Total Takaran Segar: {ringkasan['total_segar']} kg / hari",
        f"Total Bahan Kering : {ringkasan['total_dm']} kg (Target NRC: {ringkasan['target_dmi']} kg)",
        "-" * 56,
        "KOMPOSISI TAKARAN PAKAN HARIAN (SIAP TIMBANG):",
        "-" * 56,
    ]
    for _, r in df_hasil.iterrows():
        teks.append(
            f"- {r['Bahan Pakan']} ({r['Kategori']}): "
            f"{r['Takaran Segar (kg/hari)']} kg segar | Rp {r['Subtotal Biaya (Rp)']:,}"
        )
    teks.append(garis)
    return "\n".join(teks)


# 3. Sidebar Navigasi & Pengaturan
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand-box">
            <div class="sidebar-brand-title">SmartFeed</div>
            <div class="sidebar-brand-subtitle">Precision Livestock AI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    daftar_halaman = [
        "Dashboard Utama",
        "Optimasi Ransum (PuLP)",
        "Prediksi Pertumbuhan (ML)",
        "Agentic Chatbot AI",
        "Repositori Dataset (4 Clean)",
    ]
    for halaman in daftar_halaman:
        is_active = st.session_state.active_page == halaman
        if st.button(
            halaman,
            key=f"nav_{halaman}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_page = halaman
            st.rerun()

    st.markdown("---")
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            api_key = ""
    status_api = "✅ Aktif" if api_key else "⚠️ Belum Diatur"

    # Cek ketersediaan artefak lokal secara dinamis
    status_model = (
    "✅ Terhubung (RF)"
    if os.path.exists("models/best_adg_model.joblib")
    else "❌ Model .joblib Tidak Ditemukan")
    status_csv = "✅ 4 CSV Bersih" if os.path.exists("dataset/processed/pakan_clean_smartfeed.csv") else "⚠️ Dataset Default"
    st.info(
        f"**STATUS ARTEFAK SISTEM**\n\n"
        f"- **Model ML:** {status_model}\n"
        f"- **Dataset:** {status_csv}\n"
        f"- **Bahan Pakan:** {len(st.session_state.df_pakan)} Komoditas\n"
        f"- **Profil NRC:** {len(st.session_state.df_nrc)} Baris"
    )

# Header Atas Konsisten
col_head1, col_head2 = st.columns([4, 1.3])
with col_head2:
    tgl_hari_ini = datetime.now().strftime("%d %b %Y")
    st.markdown(
        f"<div style='text-align:right;'>"
        f"<span style='display:inline-block; background:#FFFFFF; border:1px solid #E2E8F0; "
        f"padding:6px 14px; border-radius:8px; font-size:0.85rem; color:#0F172A; "
        f"white-space:nowrap;'>{tgl_hari_ini}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

menu = st.session_state.active_page


# HALAMAN 1: DASHBOARD UTAMA
if menu == "Dashboard Utama":
    st.title("Dashboard Utama")
    state = st.session_state.sapi_state
    bobot_aktif = state["bobot_sapi"]
    adg_target_aktif = state["target_adg"]
    kualitas_aktif = state["indeks_kualitas_pakan"]

    df_dash_ransum, ringkasan_dash = hitung_optimasi_ransum(
        st.session_state.df_pakan, bobot_aktif, adg_target_aktif
    )
    adg_ml, bobot_60, thi_ref, status_thi_ref, df_kurva_ref = simulasi_pertumbuhan_ml(
        bobot_aktif, 60, kualitas_aktif, 24.5, 72.0, 300.0, 4.0, 0.28
    )
    cost_per_gain = hitung_cost_per_gain(ringkasan_dash["total_biaya"], adg_ml)

    label_status_data = (
        "Profil Terkini Anda" if state["sudah_dihitung"] else "Profil Acuan Awal (300 kg)"
    )
    st.caption(
        f"Ringkasan kondisi peternakan berdasarkan **{label_status_data}** "
        f"(Bobot {bobot_aktif} kg | Target ADG {adg_target_aktif} kg/hari)"
    )

    with st.expander("Panduan Langkah Cepat (Quick Start) - Klik untuk melihat alur penggunaan", expanded=True):
        col_qs1, col_qs2, col_qs3 = st.columns(3)
        with col_qs1:
            st.markdown(
                "**1. Racik Pakan Termurah**\n\n"
                "Buka menu **Optimasi Ransum (PuLP)**, centang bahan pakan yang tersedia di kandang, "
                "sesuaikan harga pasar, lalu klik *Hitung Formula*."
            )
        with col_qs2:
            st.markdown(
                "**2. Simulasi Pertumbuhan**\n\n"
                "Buka **Prediksi Pertumbuhan (ML)**. Bobot sapi dari langkah 1 "
                "otomatis terisi untuk memproyeksikan bobot panen."
            )
        with col_qs3:
            st.markdown(
                "**3. Konsultasi & Aksi via AI**\n\n"
                "Gunakan **Agentic Chatbot AI** untuk meracik pakan, memprediksi bobot, mengecek nutrisi/SNI, "
                "atau mengubah harga pakan langsung lewat chat."
            )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Biaya Pakan Optimal", f"Rp {ringkasan_dash['total_biaya']:,}/hr", f"Sapi {bobot_aktif} kg | Target {adg_target_aktif} kg/hr")
    k2.metric("Prediksi ADG (ML)", f"{adg_ml} kg/hr", f"Cost/Gain: Rp {cost_per_gain:,}/kg")
    k3.metric("Indeks Stres (THI)", f"{thi_ref}", f"Status: {status_thi_ref}")
    k4.metric("Bahan Pakan Aktif", f"{int(st.session_state.df_pakan['Tersedia'].sum())} Komoditas", "NRC • Feedipedia • SNI • Mendeley")

    st.markdown("<br>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.subheader("Formulasi Ransum Aktif (Siap Timbang)")
        st.caption(f"Takaran pakan termurah untuk sapi **{bobot_aktif} kg** berdasarkan bahan yang dicentang tersedia")
        if not df_dash_ransum.empty:
            st.dataframe(
                df_dash_ransum[["Bahan Pakan", "Kategori", "Takaran Segar (kg/hari)", "Proporsi DM (%)", "Subtotal Biaya (Rp)"]],
                hide_index=True,
                use_container_width=True,
                height=260,
            )
        else:
            st.warning("Belum ada formulasi valid. Silakan centang minimal 1 hijauan & 1 konsentrat di menu Optimasi Ransum.")

    with c_right:
        st.subheader("Proyeksi Kurva Penggemukan (60 Hari)")
        st.caption(f"Estimasi bobot naik dari **{bobot_aktif} kg** menjadi **{bobot_60} kg**")
        fig_dash = buat_grafik_bersih(df_kurva_ref, tinggi=260)
        st.plotly_chart(fig_dash, use_container_width=True)


# HALAMAN 2: OPTIMASI RANSUM (PULP)
elif menu == "Optimasi Ransum (PuLP)":
    st.title("Optimasi Ransum (PuLP)")
    st.caption("Kalkulator Formulasi Ransum Berbiaya Minimum (Least-Cost Ration) Sesuai Standar NRC & SNI")

    c_in1, c_in2, c_in3 = st.columns([1, 1, 1])
    with c_in1:
        bobot_sapi = st.number_input(
            "1. Bobot Badan Sapi (kg)",
            min_value=100,
            max_value=1000,
            value=int(st.session_state.sapi_state["bobot_sapi"]),
            step=10,
        )
    with c_in2:
        target_adg = st.slider(
            "2. Target Kenaikan Bobot / ADG (kg/hari)",
            min_value=0.20,
            max_value=1.80,
            value=float(st.session_state.sapi_state["target_adg"]),
            step=0.05,
        )
    with c_in3:
        pakai_batas = st.checkbox("Aktifkan Batas Anggaran Harian")
        batas_anggaran = st.number_input(
            "Maksimal Biaya (Rp/hari)",
            min_value=5000,
            max_value=200000,
            value=40000,
            step=1000,
            disabled=not pakai_batas,
        )

    with st.expander("Pilih Ketersediaan & Sesuaikan Harga Bahan Pakan Lokal", expanded=True):
        st.caption("Centang kolom **Tersedia** untuk bahan pakan yang ada di peternakan Anda, lalu sesuaikan **Harga Pasar (Rp/kg)**")
        df_edit_view = st.session_state.df_pakan[["Tersedia", "Bahan_Pakan", "Kategori", "Harga_Segar_Rp_kg"]].copy()
        edited_df = st.data_editor(
            df_edit_view,
            column_config={
                "Tersedia": st.column_config.CheckboxColumn("Tersedia", default=True, help="Centang jika bahan pakan ini tersedia di kandang"),
                "Bahan_Pakan": st.column_config.TextColumn("Nama Bahan Pakan", disabled=True),
                "Kategori": st.column_config.TextColumn("Kelompok Pakan", disabled=True),
                "Harga_Segar_Rp_kg": st.column_config.NumberColumn(
                    "Harga Pasar (Rp/kg)",
                    min_value=100,
                    max_value=100000,
                    step=100,
                    format="Rp %d",
                ),
            },
            hide_index=True,
            use_container_width=True,
            key="editor_harga_pakan_awam",
        )
        st.session_state.df_pakan["Tersedia"] = edited_df["Tersedia"]
        st.session_state.df_pakan["Harga_Segar_Rp_kg"] = edited_df["Harga_Segar_Rp_kg"]

    if st.button("Hitung Formula Pakan Termurah", type="primary"):
        df_hasil, ringkasan = hitung_optimasi_ransum(
            st.session_state.df_pakan,
            bobot_sapi,
            target_adg,
            batas_anggaran if pakai_batas else None,
        )
        st.markdown("---")

        if ringkasan["status"] != "Optimal":
            st.error(f"**Optimasi Gagal ({ringkasan['status']}):** {ringkasan['pesan_error']}")
            if ringkasan["estimasi_biaya_min"] is not None:
                st.info(
                    f"**Rekomendasi Biaya Minimum:** Dengan bahan pakan yang dicentang saat ini, "
                    f"biaya pakan paling murah yang memungkinkan adalah **Rp {ringkasan['estimasi_biaya_min']:,}/hari**. "
                    f"Silakan naikkan batas anggaran Anda minimal ke angka tersebut."
                )
        else:
            st.session_state.sapi_state.update({
                "bobot_sapi": bobot_sapi,
                "target_adg": target_adg,
                "biaya_harian": ringkasan["total_biaya"],
                "indeks_kualitas_pakan": ringkasan["indeks_kualitas_pakan"],
                "df_ransum_terbaru": df_hasil,
                "ringkasan_terbaru": ringkasan,
                "sudah_dihitung": True,
            })
            st.success("Formula optimal berhasil dihitung dan disinkronkan ke **Dashboard Utama** serta **Prediksi Pertumbuhan (ML)**.")

            cost_gain_est = hitung_cost_per_gain(ringkasan["total_biaya"], target_adg)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Biaya Pakan / Hari", f"Rp {ringkasan['total_biaya']:,}", f"Cost/Gain: Rp {cost_gain_est:,}/kg")
            m2.metric("Total Takaran Segar", f"{ringkasan['total_segar']} kg/hari")
            m3.metric("Total Bahan Kering (DM)", f"{ringkasan['total_dm']} kg", f"Target NRC: {ringkasan['target_dmi']} kg")
            m4.metric("Status Optimasi", "Optimal")

            tinggi_panel = max(230, (len(df_hasil) + 1) * 38)
            col_res1, col_res2 = st.columns([1.25, 1])
            with col_res1:
                st.subheader("Takaran Bahan Pakan Harian (Siap Timbang)")
                st.dataframe(df_hasil, hide_index=True, use_container_width=True, height=tinggi_panel)
            with col_res2:
                st.subheader("Proporsi Bahan Kering (% DM)")
                fig_bar = px.bar(df_hasil, x="Bahan Pakan", y="Proporsi DM (%)", color_discrete_sequence=["#15803D"])
                fig_bar.update_layout(
                    plot_bgcolor="#FFFFFF",
                    paper_bgcolor="#FFFFFF",
                    font=dict(color="#0F172A", size=12),
                    margin=dict(l=15, r=15, t=15, b=15),
                    height=tinggi_panel,
                    xaxis=dict(showgrid=False, tickfont=dict(color="#0F172A"), title=dict(text="Bahan Pakan", font=dict(color="#0F172A"))),
                    yaxis=dict(showgrid=True, gridcolor="#E2E8F0", gridwidth=1, tickfont=dict(color="#0F172A"), title=dict(text="Proporsi DM (%)", font=dict(color="#0F172A"))),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            st.markdown("#### Ekspor Resep Ransum Harian")
            dl1, dl2, _ = st.columns([1, 1, 2])
            with dl1:
                csv_data = df_hasil.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Unduh Tabel Resep (CSV)",
                    data=csv_data,
                    file_name=f"resep_ransum_sapi_{bobot_sapi}kg.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl2:
                # KODE BARU
                laporan_txt = buat_laporan_cetak(df_hasil, ringkasan, bobot_sapi, target_adg).encode("utf-8")
                st.download_button(
                    label="Unduh Ringkasan Cetak (TXT)",
                    data=laporan_txt,
                    file_name=f"laporan_ransum_sapi_{bobot_sapi}kg.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            st.subheader("Audit Kecukupan Nutrisi (NRC) & Mutu Konsentrat (SNI 3148-2:2017)")
            df_audit = pd.DataFrame([
                {
                    "Parameter": "Bahan Kering (DMI)",
                    "Tercapai": f"{ringkasan['total_dm']} kg",
                    "Standar Minimum": f"{ringkasan['target_dmi']} kg (±5%)",
                    "Status": "Terpenuhi" if ringkasan["total_dm"] >= round(ringkasan["target_dmi"] * 0.95, 2) else "Kurang",
                },
                {
                    "Parameter": "Protein Kasar (CP)",
                    "Tercapai": f"{ringkasan['total_cp']} kg",
                    "Standar Minimum": f"{ringkasan['min_cp']} kg",
                    "Status": "Terpenuhi" if ringkasan["total_cp"] >= ringkasan["min_cp"] else "Kurang",
                },
                {
                    "Parameter": "Energi (TDN)",
                    "Tercapai": f"{ringkasan['total_tdn']} kg",
                    "Standar Minimum": f"{ringkasan['min_tdn']} kg",
                    "Status": "Terpenuhi" if ringkasan["total_tdn"] >= ringkasan["min_tdn"] else "Kurang",
                },
                {
                    "Parameter": "Kalsium (Ca)",
                    "Tercapai": f"{ringkasan['total_ca']} kg",
                    "Standar Minimum": f"{ringkasan['min_ca']} kg (toleransi 90%)",
                    "Status": (
                        "Terpenuhi"
                        if ringkasan["total_ca"] >= ringkasan["min_ca"]
                        else ("Toleransi (≥90%)" if ringkasan["total_ca"] >= round(ringkasan["min_ca"] * 0.9, 4) else "Kurang")
                    ),
                },
                {
                    "Parameter": "Fosfor (P)",
                    "Tercapai": f"{ringkasan['total_p']} kg",
                    "Standar Minimum": f"{ringkasan['min_p']} kg",
                    "Status": "Terpenuhi" if ringkasan["total_p"] >= ringkasan["min_p"] else "Kurang",
                },
                {
                    "Parameter": "Mutu Konsentrat SNI (CP / TDN)",
                    "Tercapai": f"{ringkasan['sni_cp_persen']}% / {ringkasan['sni_tdn_persen']}%",
                    "Standar Minimum": "Min 13.0% / 68.0%",
                    "Status": "Memenuhi SNI" if ringkasan["sni_cp_persen"] >= 13.0 and ringkasan["sni_tdn_persen"] >= 68.0 else "Perlu Penyesuaian",
                },
            ])
            st.dataframe(df_audit, hide_index=True, use_container_width=True)
            st.caption("Catatan: Batas minimum Kalsium (Ca) menggunakan toleransi 90% karena formulasi hanya memakai 7 bahan pakan lokal tanpa tambahan suplemen mineral makro.")

# HALAMAN 3: PREDIKSI PERTUMBUHAN (ML)
elif menu == "Prediksi Pertumbuhan (ML)":
    st.title("Prediksi Pertumbuhan (ML)")
    st.caption("Simulator Prediksi ADG (Random Forest Regressor), Proyeksi Bobot Akhir, dan Efisiensi Biaya (Cost per Gain)")

    state = st.session_state.sapi_state
    if state["sudah_dihitung"]:
        st.info(
            f"**Data Tersinkronisasi Otomatis:** Bobot awal (**{state['bobot_sapi']} kg**) "
            f"diambil langsung dari hasil formulasi ransum terakhir Anda."
        )

    c1, c2 = st.columns(2)
    with c1:
        bobot_awal = st.number_input(
            "1. Bobot Awal Sapi (kg)",
            min_value=100,
            max_value=1000,
            value=int(state["bobot_sapi"]),
            step=5,
        )
        durasi_hari = st.slider("2. Durasi Penggemukan (Hari)", min_value=15, max_value=180, value=60, step=5)
        dosis_suplemen_gram = st.number_input(
            "3. Dosis Suplemen Harian (gram/ekor/hari)",
            min_value=0.0,
            max_value=2000.0,
            value=300.0,
            step=25.0,
        )
        suhu = st.slider("4. Rata-rata Suhu Kandang (°C)", min_value=18.0, max_value=40.0, value=24.5, step=0.5)

    with c2:
        kelembapan = st.slider("5. Kelembapan Udara Kandang (%)", min_value=30.0, max_value=100.0, value=72.0, step=1.0)
        curah_hujan = st.number_input("6. Curah Hujan Harian Rata-rata (mm/hari)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
        ndvi = st.slider("7. Indeks Kehijauan Lahan / Hijauan (NDVI)", min_value=0.05, max_value=0.80, value=0.28, step=0.02)

    if st.button("Jalankan Prediksi Pertumbuhan", type="primary"):
        try:
            adg, bobot_akhir, thi, status_thi, df_kurva = simulasi_pertumbuhan_ml(
                bobot_awal,
                durasi_hari,
                state["indeks_kualitas_pakan"],
                suhu,
                kelembapan,
                dosis_suplemen_gram,
                curah_hujan,
                ndvi,
            )
        except FileNotFoundError as e:
            st.error(str(e))
            st.stop()

        biaya_harian_aktif = state["biaya_harian"]
        cost_per_gain = hitung_cost_per_gain(biaya_harian_aktif, adg)

        st.markdown("---")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prediksi ADG Harian", f"{adg} kg/hari", f"THI: {thi} ({status_thi})")
        r2.metric("Pertambahan Bobot", f"+{round(bobot_akhir - bobot_awal, 2)} kg", f"Selama {durasi_hari} hari")
        r3.metric("Proyeksi Bobot Akhir", f"{bobot_akhir} kg", f"Awal: {bobot_awal} kg")
        r4.metric("Cost per Gain (Ekonomi)", f"Rp {cost_per_gain:,}/kg", f"Biaya pakan: Rp {biaya_harian_aktif:,}/hr")

        st.subheader("Grafik Proyeksi Pertambahan Bobot Sapi")
        fig_ml = buat_grafik_bersih(df_kurva, tinggi=360)
        st.plotly_chart(fig_ml, use_container_width=True)


# HALAMAN 4: AGENTIC CHATBOT AI
elif menu == "Agentic Chatbot AI":
    st.title("Agentic Chatbot AI")
    st.caption("Konsultasi nutrisi ternak, racik pakan otomatis, prediksi bobot, atau perbarui harga bahan pakan")

    st.markdown("**Contoh Perintah Cepat (Klik untuk langsung menjalankan):**")
    b1, b2, b3 = st.columns(3)
    prompt_klik = None
    with b1:
        if st.button("Racik pakan & prediksi bobot sapi 300 kg", use_container_width=True):
            prompt_klik = "Hitungkan ransum termurah untuk sapi bobot 300 kg dengan target ADG 1 kg/hari, lalu prediksikan bobot akhirnya selama 60 hari ke depan."
    with b2:
        if st.button("Cek nutrisi Dedak Padi & standar SNI", use_container_width=True):
            prompt_klik = "Berapa kandungan nutrisi Dedak Padi dan bagaimana syarat mutu konsentrat menurut standar SNI 3148-2:2017?"
    with b3:
        if st.button("Ubah harga Jerami Padi jadi Rp 2.000/kg", use_container_width=True):
            prompt_klik = "Ubah harga jerami padi menjadi Rp 2000 per kg."

    # 1. (Opsional) Tombol reset topik tanpa perlu refresh browser
    if st.session_state.chat_history:
        if st.button("Hapus Riwayat Chat", type="secondary"):
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    input_user = st.chat_input("Ketik pertanyaan atau perintah untuk asisten SmartFeed di sini...")
    pesan_aktif = prompt_klik or input_user
    if pesan_aktif:
        # 2. Simpan salinan riwayat SEBELUM pesan baru ditambahkan
        riwayat_sebelumnya = st.session_state.chat_history.copy()

        st.session_state.chat_history.append({"role": "user", "content": pesan_aktif})
        with st.chat_message("user"):
            st.markdown(pesan_aktif)

        with st.chat_message("assistant"):
            with st.spinner("AI sedang memanggil tools dan menghitung data..."):
                # <--- 3. Kirim chat_history=riwayat_sebelumnya ke engine.py
                jawaban, df_baru = proses_chat_agentic(
                    api_key,
                    pesan_aktif,
                    st.session_state.df_pakan,
                    chat_history=riwayat_sebelumnya,
                )
                st.session_state.df_pakan = df_baru
                st.markdown(jawaban)
        st.session_state.chat_history.append({"role": "assistant", "content": jawaban})

# HALAMAN 5: REPOSITORI DATASET (4 CLEAN)
elif menu == "Repositori Dataset (4 Clean)":
    st.title("Repositori Dataset (4 Clean)")
    st.caption("Transparansi penuh data kandungan nutrisi Feedipedia, tabel standar kebutuhan NRC, dan mutu SNI 3148-2:2017")

    tab1, tab2, tab3 = st.tabs([
        "1. Bahan Pakan Lokal (Feedipedia)",
        "2. Standar Kebutuhan Nutrisi (NRC)",
        "3. Syarat Mutu Konsentrat (SNI 3148-2:2017)",
    ])
    with tab1:
        st.info("Tabel ini menampilkan seluruh parameter nutrisi ilmiah yang digunakan mesin optimasi PuLP serta harga pasar terkini.")
        st.dataframe(st.session_state.df_pakan, hide_index=True, use_container_width=True)
    with tab2:
        st.info("Acuan kebutuhan harian minimum sapi potong (DMI, CP, TDN, Ca, dan P) berdasarkan bobot badan dan target ADG:")
        st.dataframe(st.session_state.df_nrc, hide_index=True, use_container_width=True)
    with tab3:
        st.info("Standar Nasional Indonesia (SNI 3148-2:2017) untuk pakan konsentrat sapi potong penggemukan:")
        st.dataframe(st.session_state.df_sni, hide_index=True, use_container_width=True)