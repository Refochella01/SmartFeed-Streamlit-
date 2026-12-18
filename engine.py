import os
import json
import joblib
import numpy as np
import pandas as pd
import pulp
from google import genai
from google.genai import types

# 1. PEMUATAN DATASET BERSIH & MODEL TERLATIH
def get_default_feed_data() -> pd.DataFrame:
    """Memuat dataset pakan bersih (Feedipedia) dari CSV sesuai struktur notebook."""
    path_csv = "dataset/processed/pakan_clean_smartfeed.csv"
    if os.path.exists(path_csv):
        df = pd.read_csv(path_csv)
        df.columns = df.columns.str.strip()

        if "Harga_Segar_Rp_kg" not in df.columns:
            if "Harga_Rp_kg_AsFed" in df.columns:
                df["Harga_Segar_Rp_kg"] = df["Harga_Rp_kg_AsFed"]
            else:
                df["Harga_Segar_Rp_kg"] = 2500

        # Kembalikan label kategori rinci jika di CSV sudah disederhanakan menjadi 'Konsentrat'
        kategori_rinci = {
            "Dedak Padi / Bekatul": "Konsentrat / Sumber Energi",
            "Onggok Singkong": "Konsentrat / Sumber Energi",
            "Bungkil Kedelai / SBM": "Konsentrat / Sumber Protein",
            "Bungkil Kelapa / Kopra": "Konsentrat / Sumber Protein",
            "Jagung Pipil / Giling": "Konsentrat / Sumber Energi",
        }
        df["Kategori"] = df.apply(
            lambda r: kategori_rinci.get(r["Bahan_Pakan"], r["Kategori"]), axis=1
        )

        for col_min, val_def in [("Ca_persen_DM", 0.2), ("P_persen_DM", 0.2), ("CF_persen_DM", 15.0)]:
            if col_min not in df.columns:
                df[col_min] = val_def

        df = df.loc[:, ~df.columns.duplicated()].copy()
        if "Tersedia" not in df.columns:
            df.insert(0, "Tersedia", True)
        return df

    data = [
        {"Tersedia": True, "Kategori": "Hijauan", "Bahan_Pakan": "Rumput Gajah / Odot", "DM_persen": 17.9, "CP_persen_DM": 9.7, "CF_persen_DM": 36.1, "TDN_persen_DM": 54.2, "Ca_persen_DM": 0.36, "P_persen_DM": 0.29, "Harga_Segar_Rp_kg": 500},
        {"Tersedia": True, "Kategori": "Hijauan", "Bahan_Pakan": "Jerami Padi", "DM_persen": 92.8, "CP_persen_DM": 4.2, "CF_persen_DM": 35.1, "TDN_persen_DM": 38.3, "Ca_persen_DM": 0.29, "P_persen_DM": 0.09, "Harga_Segar_Rp_kg": 700},
        {"Tersedia": True, "Kategori": "Konsentrat / Sumber Energi", "Bahan_Pakan": "Dedak Padi / Bekatul", "DM_persen": 90.2, "CP_persen_DM": 12.7, "CF_persen_DM": 16.3, "TDN_persen_DM": 66.8, "Ca_persen_DM": 0.08, "P_persen_DM": 1.48, "Harga_Segar_Rp_kg": 3500},
        {"Tersedia": True, "Kategori": "Konsentrat / Sumber Energi", "Bahan_Pakan": "Onggok Singkong", "DM_persen": 89.0, "CP_persen_DM": 2.4, "CF_persen_DM": 17.2, "TDN_persen_DM": 50.9, "Ca_persen_DM": 0.24, "P_persen_DM": 0.08, "Harga_Segar_Rp_kg": 2200},
        {"Tersedia": True, "Kategori": "Konsentrat / Sumber Protein", "Bahan_Pakan": "Bungkil Kedelai / SBM", "DM_persen": 88.0, "CP_persen_DM": 52.6, "CF_persen_DM": 6.8, "TDN_persen_DM": 87.9, "Ca_persen_DM": 0.34, "P_persen_DM": 0.69, "Harga_Segar_Rp_kg": 9500},
        {"Tersedia": True, "Kategori": "Konsentrat / Sumber Protein", "Bahan_Pakan": "Bungkil Kelapa / Kopra", "DM_persen": 91.5, "CP_persen_DM": 22.4, "CF_persen_DM": 14.2, "TDN_persen_DM": 84.6, "Ca_persen_DM": 0.14, "P_persen_DM": 0.56, "Harga_Segar_Rp_kg": 5500},
        {"Tersedia": True, "Kategori": "Konsentrat / Sumber Energi", "Bahan_Pakan": "Jagung Pipil / Giling", "DM_persen": 87.2, "CP_persen_DM": 9.7, "CF_persen_DM": 2.6, "TDN_persen_DM": 89.3, "Ca_persen_DM": 0.04, "P_persen_DM": 0.30, "Harga_Segar_Rp_kg": 5800},
    ]
    return pd.DataFrame(data)


def load_nrc_and_sni():
    """Memuat tabel standar NRC dan SNI 3148-2:2017 dari folder dataset/processed."""
    path_nrc = "dataset/processed/nrc_sapi_potong_clean.csv"
    path_sni = "dataset/processed/sni_3148_2_2017_sapi_potong.csv"

    df_nrc = pd.read_csv(path_nrc) if os.path.exists(path_nrc) else pd.DataFrame([
        {"Sumber_Tabel": "Table 10 - Feeder Yearlings", "Bobot_Dewasa_kg": 544.3, "Bobot_Badan_kg": 300.0, "Target_ADG_kg_hari": 1.0, "DMI_kg_hari": 7.50, "TDN_kg_hari": 4.64, "CP_kg_hari": 0.74, "Ca_kg_hari": 0.024, "P_kg_hari": 0.015},
    ])
    df_sni = pd.read_csv(path_sni) if os.path.exists(path_sni) else pd.DataFrame([
        {"Nutrien": "Protein Kasar", "Jenis_Konsentrat": "Konsentrat Penggemukan", "Min": 13.0, "Max": None, "Unit": "%"},
        {"Nutrien": "TDN", "Jenis_Konsentrat": "Konsentrat Penggemukan", "Min": 68.0, "Max": None, "Unit": "%"},
    ])
    return df_nrc, df_sni


def load_ml_model_and_meta():
    """Memuat model Random Forest terlatih dan metadata fitur dari folder models/."""
    model_path = "models/best_adg_model.joblib"
    meta_path = "models/model_metadata.json"
    model = joblib.load(model_path) if os.path.exists(model_path) else None
    meta = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return model, meta


# 2. INTERPOLASI NRC & SOLVER OPTIMASI RANSUM (PULP)
def get_nrc_requirements(bobot_badan_kg: float, target_adg_kg: float) -> dict:
    """Mengambil target gizi harian NRC memakai Inverse Distance Weighting (sama persis dengan notebook)."""
    df_nrc, _ = load_nrc_and_sni()
    if "Bobot_Dewasa_kg" in df_nrc.columns:
        ref = df_nrc[df_nrc["Bobot_Dewasa_kg"] < 560].copy()
    else:
        ref = df_nrc.copy()

    bw_clamped = float(np.clip(bobot_badan_kg, ref["Bobot_Badan_kg"].min(), ref["Bobot_Badan_kg"].max()))
    adg_clamped = float(np.clip(target_adg_kg, ref["Target_ADG_kg_hari"].min(), ref["Target_ADG_kg_hari"].max()))

    dist = np.sqrt(((ref["Bobot_Badan_kg"] - bw_clamped) / 100.0) ** 2 + ((ref["Target_ADG_kg_hari"] - adg_clamped) / 0.5) ** 2)
    weights = 1.0 / (dist + 1e-6) ** 2
    top_idx = weights.nlargest(4).index
    w_norm = weights.loc[top_idx] / weights.loc[top_idx].sum()

    return {
        "DMI_kg_hari": round(float((ref.loc[top_idx, "DMI_kg_hari"] * w_norm).sum()), 2),
        "TDN_kg_hari": round(float((ref.loc[top_idx, "TDN_kg_hari"] * w_norm).sum()), 2),
        "CP_kg_hari": round(float((ref.loc[top_idx, "CP_kg_hari"] * w_norm).sum()), 3),
        "Ca_kg_hari": round(float((ref.loc[top_idx, "Ca_kg_hari"] * w_norm).sum()), 4) if "Ca_kg_hari" in ref.columns else 0.024,
        "P_kg_hari": round(float((ref.loc[top_idx, "P_kg_hari"] * w_norm).sum()), 4) if "P_kg_hari" in ref.columns else 0.015,
    }


def _solve_pulp_core(df_aktif: pd.DataFrame, bobot_sapi: float, target_adg: float, batas_anggaran: float = None):
    """Solver inti Linear Programming PuLP dengan seluruh kendala sesuai Tahap 5 Notebook."""
    req = get_nrc_requirements(bobot_sapi, target_adg)
    pakan = df_aktif.reset_index(drop=True)

    prob = pulp.LpProblem("SmartFeed_LeastCost_Ration", pulp.LpMinimize)
    x = {i: pulp.LpVariable(f"dm_{i}", lowBound=0) for i in pakan.index}

    harga_dm = {
        i: float(pakan.loc[i, "Harga_Segar_Rp_kg"]) / (float(pakan.loc[i, "DM_persen"]) / 100.0)
        for i in pakan.index
    }
    total_cost_expr = pulp.lpSum(harga_dm[i] * x[i] for i in pakan.index)
    prob += total_cost_expr, "Total_Biaya_Harian_Rp"

    # Kendala 1: DMI sesuai NRC (±5%)
    total_dm = pulp.lpSum(x[i] for i in pakan.index)
    prob += total_dm >= req["DMI_kg_hari"] * 0.95
    prob += total_dm <= req["DMI_kg_hari"] * 1.05

    # Kendala 2: Kecukupan Nutrisi Minimum NRC (CP, TDN, Ca, P)
    prob += pulp.lpSum(x[i] * pakan.loc[i, "CP_persen_DM"] / 100.0 for i in pakan.index) >= req["CP_kg_hari"]
    prob += pulp.lpSum(x[i] * pakan.loc[i, "TDN_persen_DM"] / 100.0 for i in pakan.index) >= req["TDN_kg_hari"]
    prob += pulp.lpSum(x[i] * pakan.loc[i, "Ca_persen_DM"] / 100.0 for i in pakan.index) >= req["Ca_kg_hari"] * 0.9
    prob += pulp.lpSum(x[i] * pakan.loc[i, "P_persen_DM"] / 100.0 for i in pakan.index) >= req["P_kg_hari"]

    # Kendala 3: Kesehatan Rumen (Hijauan 30-70% DM, Serat Kasar CF >= 14% DM)
    hijauan_idx = pakan[pakan["Kategori"] == "Hijauan"].index
    prob += pulp.lpSum(x[i] for i in hijauan_idx) >= 0.30 * total_dm
    prob += pulp.lpSum(x[i] for i in hijauan_idx) <= 0.70 * total_dm
    prob += pulp.lpSum(x[i] * pakan.loc[i, "CF_persen_DM"] / 100.0 for i in pakan.index) >= 0.14 * total_dm

    # Kendala 4: Batas Palatabilitas & Keamanan Bahan Konsentrat
    max_share = {
        "Onggok Singkong": 0.25,
        "Dedak Padi / Bekatul": 0.35,
        "Bungkil Kelapa / Kopra": 0.25,
        "Bungkil Kedelai / SBM": 0.30,
        "Jagung Pipil / Giling": 0.45,
    }
    for i in pakan.index:
        nm = pakan.loc[i, "Bahan_Pakan"]
        if nm in max_share:
            prob += x[i] <= max_share[nm] * total_dm

    # Kendala 5: Batas Anggaran Harian
    if batas_anggaran is not None and batas_anggaran > 0:
        prob += total_cost_expr <= float(batas_anggaran)

    status_code = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return prob, pulp.LpStatus[status_code], x, pakan, req


def hitung_optimasi_ransum(df_pakan: pd.DataFrame, bobot_sapi: float, target_adg: float, batas_anggaran: float = None):
    df_aktif = df_pakan[df_pakan["Tersedia"] == True].copy()
    if df_aktif.empty or df_aktif[df_aktif["Kategori"] == "Hijauan"].empty:
        return pd.DataFrame(), {
            "status": "Infeasible",
            "pesan_error": "Minimal harus ada 1 bahan Hijauan dan 1 bahan Konsentrat yang dicentang tersedia.",
            "estimasi_biaya_min": None, "total_biaya": 0, "total_segar": 0,
            "total_dm": 0, "target_dmi": round(0.025 * bobot_sapi, 2),
            "total_cp": 0, "min_cp": 0, "total_tdn": 0, "min_tdn": 0,
            "total_ca": 0, "min_ca": 0, "total_p": 0, "min_p": 0,
            "sni_cp_persen": 0, "sni_tdn_persen": 0,
            "indeks_kualitas_pakan": 300,
        }

    _, status_str, x, pakan, req = _solve_pulp_core(df_aktif, bobot_sapi, target_adg, batas_anggaran)

    if status_str != "Optimal":
        estimasi_min = None
        if batas_anggaran is not None:
            _, status_alt, x_alt, pakan_alt, _ = _solve_pulp_core(df_aktif, bobot_sapi, target_adg, None)
            if status_alt == "Optimal":
                biaya_alt = sum(
                    ((x_alt[i].varValue or 0.0) / (pakan_alt.loc[i, "DM_persen"] / 100.0)) * pakan_alt.loc[i, "Harga_Segar_Rp_kg"]
                    for i in pakan_alt.index
                )
                estimasi_min = round(biaya_alt)

        pesan = (
            f"Solusi tidak ditemukan ({status_str}). Anggaran Rp {batas_anggaran:,}/hari terlalu kecil untuk memenuhi target ADG {target_adg} kg/hari."
            if estimasi_min else "Kombinasi bahan pakan yang dicentang belum mencukupi standar nutrisi minimum NRC."
        )
        return pd.DataFrame(), {
            "status": status_str, "pesan_error": pesan, "estimasi_biaya_min": estimasi_min,
            "total_biaya": 0, "total_segar": 0, "total_dm": 0, "target_dmi": req["DMI_kg_hari"],
            "total_cp": 0, "min_cp": req["CP_kg_hari"], "total_tdn": 0, "min_tdn": req["TDN_kg_hari"],
            "total_ca": 0, "min_ca": req["Ca_kg_hari"], "total_p": 0, "min_p": req["P_kg_hari"],
            "sni_cp_persen": 0, "sni_tdn_persen": 0,
            "indeks_kualitas_pakan": 300,
        }

    hasil = []
    total_biaya = total_dm = total_cp = total_tdn = total_ca = total_p = 0.0
    kons_dm = kons_cp = kons_tdn = 0.0

    for i in pakan.index:
        val_dm = float(x[i].varValue or 0.0)
        if val_dm > 1e-3:
            berat_segar = val_dm / (pakan.loc[i, "DM_persen"] / 100.0)
            biaya = berat_segar * pakan.loc[i, "Harga_Segar_Rp_kg"]
            total_biaya += biaya
            total_dm += val_dm
            total_cp += val_dm * (pakan.loc[i, "CP_persen_DM"] / 100.0)
            total_tdn += val_dm * (pakan.loc[i, "TDN_persen_DM"] / 100.0)
            total_ca += val_dm * (pakan.loc[i, "Ca_persen_DM"] / 100.0)
            total_p += val_dm * (pakan.loc[i, "P_persen_DM"] / 100.0)

            if pakan.loc[i, "Kategori"] != "Hijauan":
                kons_dm += val_dm
                kons_cp += val_dm * (pakan.loc[i, "CP_persen_DM"] / 100.0)
                kons_tdn += val_dm * (pakan.loc[i, "TDN_persen_DM"] / 100.0)

            hasil.append({
                "Kategori": pakan.loc[i, "Kategori"],
                "Bahan Pakan": pakan.loc[i, "Bahan_Pakan"],
                "Takaran Segar (kg/hari)": round(berat_segar, 2),
                "Bahan Kering / DM (kg)": round(val_dm, 2),
                "Harga Satuan (Rp/kg)": int(pakan.loc[i, "Harga_Segar_Rp_kg"]),
                "Subtotal Biaya (Rp)": round(biaya),
            })

    df_hasil = pd.DataFrame(hasil)
    if not df_hasil.empty and total_dm > 0:
        df_hasil["Proporsi DM (%)"] = round((df_hasil["Bahan Kering / DM (kg)"] / total_dm) * 100, 1)

    rasio_tdn = (total_tdn / total_dm) if total_dm > 0 else 0.60
    indeks_kualitas = int(min(500, max(100, round(rasio_tdn * 450))))

    ringkasan = {
        "status": "Optimal", "pesan_error": None,
        "estimasi_biaya_min": round(total_biaya),
        "total_biaya": round(total_biaya),
        "total_segar": round(df_hasil["Takaran Segar (kg/hari)"].sum(), 2) if not df_hasil.empty else 0,
        "total_dm": round(total_dm, 2), "target_dmi": req["DMI_kg_hari"],
        "total_cp": round(total_cp, 3), "min_cp": req["CP_kg_hari"],
        "total_tdn": round(total_tdn, 2), "min_tdn": req["TDN_kg_hari"],
        "total_ca": round(total_ca, 4), "min_ca": req["Ca_kg_hari"],
        "total_p": round(total_p, 4), "min_p": req["P_kg_hari"],
        "sni_cp_persen": round((kons_cp / kons_dm * 100.0), 1) if kons_dm > 0 else 0.0,
        "sni_tdn_persen": round((kons_tdn / kons_dm * 100.0), 1) if kons_dm > 0 else 0.0,
        "indeks_kualitas_pakan": indeks_kualitas,
    }
    return df_hasil, ringkasan


def hitung_cost_per_gain(biaya_harian: float, adg_harian: float) -> int:
    return round(biaya_harian / adg_harian) if adg_harian > 0 else 0


# 3. PREDIKSI PERTUMBUHAN (MODEL RANDOM FOREST .JOBLIB)
def simulasi_pertumbuhan_ml(
    bobot_awal: float, durasi_hari: int, kualitas_pakan: float,
    suhu: float, kelembapan: float, dosis_suplemen: float,
    curah_hujan: float = 4.0, ndvi: float = 0.28
):
    """Memprediksi ADG menggunakan best_adg_model.joblib dengan 10 fitur asli Mendeley UFMS."""
    # Rumus THI Thom (1959) sesuai Tahap 2.1 Notebook
    thi = 0.8 * suhu + (kelembapan / 100.0) * (suhu - 14.4) + 46.4
    model, meta = load_ml_model_and_meta()

    if model is None:
        raise FileNotFoundError(
            "File model ML 'models/best_adg_model.joblib' tidak ditemukan. "
            "Pastikan folder 'models/' tersedia atau jalankan notebook training terlebih dahulu."
        )

    # Konversi dosis suplemen kg -> gram jika input dari UI (<= 20 kg)
    ads_gram = dosis_suplemen * 1000.0 if dosis_suplemen <= 20 else dosis_suplemen
    ndvi_val = ndvi
    attendance_rate = 0.35
    total_days = round(durasi_hari * attendance_rate, 1)
    fitur_dict = {
        "START_WEIGHT": float(bobot_awal),
        "AMOUNT_DAYS": int(durasi_hari),
        "ADS": float(ads_gram),
        "TOTAL_DAYS": float(total_days),
        "ATTENDANCE_RATE": float(attendance_rate),
        "TEMP_AVG": float(suhu),
        "RAIN_AVG": float(curah_hujan),
        "HUM_REL_AVG": float(kelembapan),
        "NDVI": float(ndvi_val),
        "THI": float(thi),
    }
    cols = meta["feature_columns"] if (meta and "feature_columns" in meta) else list(fitur_dict.keys())
    fitur_df = pd.DataFrame([fitur_dict])[cols]
    adg = float(model.predict(fitur_df)[0])

    adg = round(max(0.25, min(1.65, adg)), 3)
    hari = list(range(0, durasi_hari + 1))
    bobot_harian = [round(bobot_awal + adg * h, 2) for h in hari]
    df_kurva = pd.DataFrame({"Hari Ke-": hari, "Proyeksi Bobot (kg)": bobot_harian})
    status_thi = "Nyaman" if thi < 72 else ("Stres Ringan" if thi <= 79 else "Stres Berat")
    return adg, bobot_harian[-1], round(thi, 1), status_thi, df_kurva



# 4. AGENTIC CHATBOT (4 TOOLS SESUAI TAHAP 6 NOTEBOOK)
def proses_chat_agentic(
    api_key: str,
    prompt: str,
    df_pakan: pd.DataFrame,
    chat_history: list = None,  
):
    api_key_aktif = api_key or os.getenv("GEMINI_API_KEY", "")
    if not api_key_aktif:
        return "**Google Gemini API Key** belum diatur di file `.env` atau Streamlit Secrets.", df_pakan

    updated_df = df_pakan.copy()
    _, df_sni = load_nrc_and_sni()

    def optimasi_kombinasi_pakan(bobot_sapi: float, target_adg: float, batas_anggaran: float = 0) -> str:
        """Menghitung takaran ransum harian termurah (PuLP) sesuai bobot sapi (kg) dan target ADG (kg/hari)."""
        anggaran = batas_anggaran if batas_anggaran > 0 else None
        df_res, ringkasan = hitung_optimasi_ransum(updated_df, bobot_sapi, target_adg, anggaran)
        if ringkasan["status"] != "Optimal":
            return f"Status: {ringkasan['status']}. {ringkasan['pesan_error']}"
        rincian = df_res[["Bahan Pakan", "Takaran Segar (kg/hari)", "Subtotal Biaya (Rp)"]].to_dict(orient="records")
        return (
            f"Ransum Optimal ditemukan! Biaya: Rp {ringkasan['total_biaya']:,}/hari (Rp {ringkasan['total_biaya']*30:,}/bulan). "
            f"Total segar: {ringkasan['total_segar']} kg/hari. Komposisi: {rincian}. "
            f"Nutrisi: DMI {ringkasan['total_dm']}/{ringkasan['target_dmi']} kg, CP {ringkasan['total_cp']}/{ringkasan['min_cp']} kg, "
            f"TDN {ringkasan['total_tdn']}/{ringkasan['min_tdn']} kg, P {ringkasan['total_p']}/{ringkasan['min_p']} kg. "
            f"Mutu Konsentrat SNI: CP {ringkasan['sni_cp_persen']}% (min 13%), TDN {ringkasan['sni_tdn_persen']}% (min 68%)."
        )

    def prediksi_pertumbuhan_sapi(
        bobot_awal: float, durasi_hari: int, dosis_suplemen_gram: float = 300.0,
        suhu: float = 24.5, kelembapan: float = 72.0, curah_hujan: float = 4.0, ndvi: float = 0.28
    ) -> str:
        """Memprediksi ADG harian dan proyeksi bobot akhir sapi menggunakan model Random Forest terlatih."""
        adg, bobot_akhir, thi, status_thi, _ = simulasi_pertumbuhan_ml(
            bobot_awal, durasi_hari, 330.0, suhu, kelembapan, dosis_suplemen_gram, curah_hujan, ndvi
        )
        return (
            f"Hasil Prediksi Model Random Forest: Estimasi ADG = {adg} kg/hari. "
            f"Dalam {durasi_hari} hari, bobot sapi naik dari {bobot_awal} kg menjadi {bobot_akhir} kg. "
            f"Indeks stres panas (THI) = {thi} ({status_thi})."
        )

    def cari_nutrisi_dan_sni(nama_bahan: str = "") -> str:
        """Mencari kandungan nutrisi bahan pakan (Feedipedia) serta syarat mutu konsentrat SNI 3148-2:2017."""
        info_sni = df_sni.to_dict(orient="records")
        if nama_bahan:
            mask = updated_df["Bahan_Pakan"].str.contains(nama_bahan, case=False, na=False)
            if mask.any():
                return f"Data Nutrisi: {updated_df.loc[mask].to_dict(orient='records')} | SNI: {info_sni}"
        return f"Semua Bahan Pakan: {updated_df.to_dict(orient='records')} | SNI: {info_sni}"

    def ubah_harga_pakan(nama_bahan: str, harga_baru_rp: int) -> str:
        """Mengubah harga bahan pakan lokal (Rupiah/kg segar) di tabel aplikasi."""
        nonlocal updated_df
        mask = updated_df["Bahan_Pakan"].str.contains(nama_bahan, case=False, na=False)
        if mask.any():
            updated_df.loc[mask, "Harga_Segar_Rp_kg"] = int(harga_baru_rp)
            if "Harga_Rp_kg_DM" in updated_df.columns:
                updated_df["Harga_Rp_kg_DM"] = (
                    updated_df["Harga_Segar_Rp_kg"] / (updated_df["DM_persen"] / 100.0)
                ).round().astype(int)
            nama_resmi = updated_df.loc[mask, "Bahan_Pakan"].values[0]
            return f"Harga {nama_resmi} berhasil diperbarui menjadi Rp {int(harga_baru_rp):,}/kg."
        return f"Bahan '{nama_bahan}' tidak ditemukan."

    try:
        client = genai.Client(api_key=api_key_aktif)
        system_instruction = (  # <--- 2. GANTI SYSTEM INSTRUCTION INI
            "Anda adalah SmartFeed AI, asisten ahli nutrisi dan penggemukan sapi potong berbasis data. "
            "Jawablah dengan Bahasa Indonesia yang ramah, praktis, dan mudah dipahami peternak.\n"
            "Aturan penggunaan tools:\n"
            "1. Jika pertanyaan butuh perhitungan/angka dari sistem (racik ransum termurah, prediksi ADG/bobot, "
            "cek nutrisi Feedipedia/SNI 3148-2:2017, atau ubah harga pakan), WAJIB panggil tool yang sesuai.\n"
            "2. Jika user menyapa atau menanyakan tips umum peternakan yang tidak butuh tool, jawab langsung secara natural.\n"
            "3. Jika parameter penting (seperti bobot sapi atau target ADG) belum lengkap, tanyakan balik dulu dengan sopan.\n"
            "4. Jika bahan pakan di luar 7 komoditas database, sampaikan dengan jujur bahwa datanya belum tersedia."
        )

        # <--- 3. TAMBAH BLOK PENYUSUNAN RIWAYAT CHAT INI
        contents = []
        if chat_history:
            for msg in chat_history:
                role_gemini = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role_gemini,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt)],
            )
        )

        kandidat_model = ["gemini-3.6-flash", "gemini-2.5-flash"]
        error_terakhir = None

        for mdl in kandidat_model:
            try:
                response = client.models.generate_content(
                    model=mdl,
                    contents=contents,  # <--- 4. UBAH DARI prompt KE contents
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        tools=[optimasi_kombinasi_pakan, prediksi_pertumbuhan_sapi, cari_nutrisi_dan_sni, ubah_harga_pakan],
                        temperature=0.2,
                    ),
                )
                return response.text or "Perintah berhasil diproses.", updated_df
            except Exception as e:
                error_terakhir = e
                continue

        return f"Terjadi kendala saat menghubungi Gemini AI: {error_terakhir}", updated_df
    except Exception as e:
        return f"Terjadi kendala saat menghubungi Gemini AI: {e}", updated_df