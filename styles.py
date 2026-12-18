import streamlit as st

def apply_styles():
    st.markdown("""
    <style>
        /* 1. Latar Belakang & Teks Dasar */
        .stApp {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }

        /* 2. Label Slider, Number Input, & Widget di Area Utama */
        .stMain label, .stMain .stSlider label, .stMain .stNumberInput label,
        .stMain .stTextInput label, .stMain [data-testid="stWidgetLabel"] p {
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }

        /* 3. Perbaikan Expander ("Sesuaikan Harga & Ketersediaan Pakan") */
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
            border-radius: 8px !important;
            padding: 12px 16px !important;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: #E2E8F0 !important;
        }
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary p {
            color: #0F172A !important;
            font-weight: 600 !important;
        }

        /* 4. Perbaikan Box / Tombol di Area Utama */
        .stMain .stButton > button, .stMain .stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
            padding: 12px 16px !important;
            font-weight: 500 !important;
            min-height: 48px !important;
            height: auto !important;
            white-space: normal !important;
            word-wrap: break-word !important;
            text-align: left !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
            transition: all 0.2s ease;
        }
        .stMain .stButton > button:hover, .stMain .stDownloadButton > button:hover {
            background-color: #F1F5F9 !important;
            border-color: #15803D !important;
            color: #15803D !important;
        }
        .stMain .stButton > button p, .stMain .stDownloadButton > button p {
            color: inherit !important;
            margin: 0 !important;
        }

        /* Tombol Utama (Primary - Hijau) */
        .stMain .stButton > button[kind="primary"] {
            background-color: #15803D !important;
            color: #FFFFFF !important;
            border: none !important;
            text-align: center !important;
            font-weight: 600 !important;
        }
        .stMain .stButton > button[kind="primary"]:hover {
            background-color: #166534 !important;
            color: #FFFFFF !important;
        }

        /* 5. Perbaikan Bubble Chat AI & User */
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 14px 18px !important;
            margin-bottom: 10px !important;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] span {
            color: #0F172A !important;
        }

        /* 6. Kotak Ketik Chat AI Seragam */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background-color: #F8FAFC !important;
        }
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div {
            background-color: #334155 !important;
            border: 1px solid #475569 !important;
            border-radius: 12px !important;
        }
        [data-testid="stChatInput"] textarea {
            background-color: transparent !important;
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            caret-color: #FFFFFF !important;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: #CBD5E1 !important;
            -webkit-text-fill-color: #CBD5E1 !important;
        }

        /* 7. Kartu KPI / Metric (Tinggi Seragam Semua Boks) */
        [data-testid="stMetric"] {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            padding: 16px 20px !important;
            height: 135px !important;
            min-height: 135px !important;
            max-height: 135px !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
            overflow: hidden !important;
        }
        [data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-size: 0.9rem !important;
            white-space: normal !important;
            line-height: 1.3 !important;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            white-space: normal !important;
            line-height: 1.2 !important;
            margin-top: 4px !important;
        }

        /* 8. Sidebar Gelap + Kontras Tinggi Label Input & Header Brand */
        [data-testid="stSidebar"] {
            background-color: #143628 !important;
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] label p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
            color: #FFFFFF !important;
        }
        .sidebar-brand-box {
            width: 100%;
            text-align: center;
            padding: 8px 4px 4px 4px;
        }
        .sidebar-brand-title {
            font-size: 2.35rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.5px;
            line-height: 1.15 !important;
            margin: 0 !important;
            color: #FFFFFF !important;
        }
        .sidebar-brand-subtitle {
            font-size: 1.02rem !important;
            font-weight: 400 !important;
            letter-spacing: 0.3px;
            color: #DCFCE7 !important;
            margin-top: 6px !important;
            margin-bottom: 0 !important;
        }
        [data-testid="stSidebar"] input {
            background-color: #1E4D3A !important;
            color: #FFFFFF !important;
            border: 1px solid #4ADE80 !important;
        }
        [data-testid="stSidebar"] input::placeholder {
            color: #BBF7D0 !important;
        }
        /* Styling Box Menu Navigasi di Sidebar */
        [data-testid="stSidebar"] .stButton > button {
            background-color: #1E4D3A !important;
            color: #FFFFFF !important;
            border: 1px solid #2D6A4F !important;
            border-radius: 10px !important;
            padding: 12px 16px !important;
            margin-bottom: 4px !important;
            text-align: left !important;
            font-weight: 500 !important;
            width: 100% !important;
            justify-content: flex-start !important;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #2D6A4F !important;
            border-color: #4ADE80 !important;
        }
        /* Box Menu Aktif di Sidebar */
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #16A34A !important;
            border: 1px solid #86EFAC !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25) !important;
        }
    </style>
    """, unsafe_allow_html=True)