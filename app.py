import streamlit as st
import tempfile
import os
from vision_core import process_video

# Konfigurasi Halaman Aplikasi
st.set_page_config(
    page_title="Deteksi Barang Tertinggal", 
    page_icon="🎒", 
    layout="wide"
)

# Konten Sidebar
with st.sidebar:
    st.header("📖 Tentang Proyek")
    st.markdown(
        """
        Aplikasi ini adalah prototipe sistem cerdas untuk menganalisis 
        rekaman video dan mendeteksi barang yang kemungkinan tertinggal.
        """
    )
    st.info("**Teknologi:** YOLOv8, Streamlit, OpenCV")

# Konten Utama
st.title("🕵️ Sistem Deteksi Barang Tertinggal")
st.write("---")

with st.container(border=True):
    st.subheader("Unggah Video CCTV Anda")
    uploaded_file = st.file_uploader(
        "Pilih file video", 
        type=["mp4", "mov", "avi", "mkv"], 
        label_visibility="collapsed"
    )

if uploaded_file:
    st.subheader("Pratinjau Video")
    st.video(uploaded_file)

    if st.button("🚀 Mulai Analisis", type="primary"):
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tfile:
            tfile.write(uploaded_file.read())
            temp_video_path = tfile.name
        
        with st.spinner("⏳ Menganalisis video... Proses ini mungkin memakan waktu beberapa menit."):
            analysis_results = process_video(temp_video_path)
            st.session_state['analysis_results'] = analysis_results
        
        os.remove(temp_video_path)

if 'analysis_results' in st.session_state:
    results = st.session_state['analysis_results']
    
    st.write("---")
    st.header("✅ Hasil Analisis")

    if not results:
        st.success("Analisis selesai. Tidak ada barang tertinggal yang terdeteksi.")
    else:
        st.success(f"Analisis selesai. Terdeteksi {len(results)} barang tertinggal.")
        
        for item_id, data in results.items():
            with st.container(border=True):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(data['image_path'], caption=f"Barang ID: {item_id}")
                with col2:
                    timestamp = data['timestamp'].split('T')[1].split('.')[0]
                    st.metric(label="Waktu Terdeteksi", value=timestamp)
                    st.write(f"**Path Gambar:** `{data['image_path']}`")