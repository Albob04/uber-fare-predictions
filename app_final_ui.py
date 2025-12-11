import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import st_folium
import datetime
import holidays

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Uber NYC Official App", layout="wide", page_icon="🚖")

# --- 1. LOAD MODEL ADVANCE ---
@st.cache_resource
def load_artifacts():
    try:
        # Memuat model 'Complete' yang sudah kita training sebelumnya
        model = joblib.load('uber_model_complete.pkl')
        kmeans = joblib.load('kmeans_complete.pkl')
        traffic_map = joblib.load('traffic_map_complete.pkl')
        price_map = joblib.load('price_map_complete.pkl')
        return model, kmeans, traffic_map, price_map
    except FileNotFoundError:
        return None, None, None, None

model, kmeans, traffic_map, price_map = load_artifacts()

if not model:
    st.error("⚠️ File Model tidak ditemukan. Pastikan Anda sudah menjalankan 'train_final_complete.py'!")
    st.stop()

# --- 2. FUNGSI HELPER & LOGIKA BISNIS ---

def get_rotated_coords(lat, lon):
    # Rotasi koordinat untuk perhitungan jarak Manhattan yang akurat
    theta = np.radians(-29)
    c, s = np.cos(theta), np.sin(theta)
    return lon * c - lat * s, lon * s + lat * c

def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c

def check_valid_nyc_area(lat, lon):
    # Batas Area NYC yang wajar untuk Uber (Bounding Box)
    # Lat: 40.45 - 41.15, Lon: -74.30 - -73.65
    if (40.45 <= lat <= 41.15) and (-74.30 <= lon <= -73.65):
        return True
    return False

def check_airport_user(lat, lon):
    # Definisi Box Bandara
    jfk_box = {'min_lat': 40.640, 'max_lat': 40.650, 'min_lon': -73.790, 'max_lon': -73.770}
    lga_box = {'min_lat': 40.770, 'max_lat': 40.780, 'min_lon': -73.880, 'max_lon': -73.860}
    ewr_box = {'min_lat': 40.680, 'max_lat': 40.700, 'min_lon': -74.190, 'max_lon': -74.160}

    is_jfk = 1 if (jfk_box['min_lat'] <= lat <= jfk_box['max_lat']) and (jfk_box['min_lon'] <= lon <= jfk_box['max_lon']) else 0
    is_lga = 1 if (lga_box['min_lat'] <= lat <= lga_box['max_lat']) and (lga_box['min_lon'] <= lon <= lga_box['max_lon']) else 0
    is_ewr = 1 if (ewr_box['min_lat'] <= lat <= ewr_box['max_lat']) and (ewr_box['min_lon'] <= lon <= ewr_box['max_lon']) else 0
    
    return is_jfk, is_lga, is_ewr

# Fungsi Reset
def reset_map():
    st.session_state.pickup = None
    st.session_state.dropoff = None

# Fungsi Set Airport (Callback)
def set_airport_pickup(name, lat, lon):
    st.session_state.pickup = {'lat': lat, 'lng': lon}
    st.session_state.dropoff = None # Reset dropoff jika pickup berubah

# --- 3. UI: SIDEBAR & INPUT ---
st.title("🚖 NYC Uber Fare Prediction")
st.markdown("Aplikasi prediksi tarif Uber cerdas dengan fitur **Deteksi Musim, Validasi Area, & Tombol Cepat Bandara**.")

# Inisialisasi State
if 'pickup' not in st.session_state: st.session_state.pickup = None
if 'dropoff' not in st.session_state: st.session_state.dropoff = None

# --- KOLOM KIRI: INPUT DATA ---
col_input, col_map = st.columns([1, 2])

with col_input:
    st.header("1. Waktu & Musim")
    
    # Input Tanggal
    travel_date = st.date_input("Tanggal Perjalanan", datetime.date(2015, 6, 15))
    travel_time = st.time_input("Jam Keberangkatan", datetime.time(14, 0))
    
    # Cek Holiday
    us_holidays = holidays.US(state='NY')
    is_holiday = 1 if travel_date in us_holidays else 0
    st.checkbox("Hari Libur Nasional?", value=bool(is_holiday), disabled=True, help="Otomatis terdeteksi dari tanggal")
    
    st.divider()
    
    # Input Musim & Cuaca (LOGIC REQUESTED)
    season_option = st.selectbox("Pilih Musim:", ["Spring (Semi)", "Summer (Panas)", "Fall (Gugur)", "Winter (Dingin)"])
    
    # Filter Cuaca Berdasarkan Musim
    if season_option == "Summer (Panas)":
        weather_opts = ["Cerah / Berawan", "Hujan Ringan", "Hujan Badai"]
        season_val = 2
    elif season_option == "Winter (Dingin)":
        weather_opts = ["Cerah / Berawan", "Hujan", "Salju Ringan", "Badai Salju"]
        season_val = 0
    elif season_option == "Spring (Semi)":
        weather_opts = ["Cerah / Berawan", "Hujan", "Berangin"]
        season_val = 1
    else: # Fall
        weather_opts = ["Cerah / Berawan", "Hujan", "Berangin"]
        season_val = 3
        
    weather_cond = st.selectbox("Kondisi Cuaca:", weather_opts)
    
    # Mapping Cuaca ke Angka (TMAX, PRCP, SNOW, AWND)
    # Default values
    tmax = 65; prcp = 0.0; snow = 0.0; awnd = 5.0
    
    if season_option == "Summer (Panas)":
        tmax = 85
        if "Hujan" in weather_cond: prcp = 0.5
        if "Badai" in weather_cond: prcp = 1.5; awnd = 20.0
            
    elif season_option == "Winter (Dingin)":
        tmax = 30
        if "Salju" in weather_cond: snow = 2.0; tmax = 25
        if "Badai" in weather_cond: snow = 5.0; awnd = 25.0; tmax = 20
        if "Hujan" in weather_cond: prcp = 0.2
            
    elif season_option in ["Spring (Semi)", "Fall (Gugur)"]:
        tmax = 60
        if "Hujan" in weather_cond: prcp = 0.3
        if "Berangin" in weather_cond: awnd = 15.0

    st.divider()
    st.header("2. Penumpang")
    passenger_count = st.slider("Jumlah Penumpang", 1, 6, 1)

# --- KOLOM KANAN: PETA & LOKASI ---
with col_map:
    st.header("3. Lokasi Jemput & Antar")
    
    # TOMBOL CEPAT BANDARA (REQUESTED)
    st.markdown("📍 **Pilih Cepat Titik Jemput (Bandara):**")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("✈️ JFK Airport"):
        set_airport_pickup("JFK", 40.6413, -73.7781)
        st.rerun()
    if b2.button("✈️ LaGuardia"):
        set_airport_pickup("LGA", 40.7769, -73.8740)
        st.rerun()
    if b3.button("✈️ Newark (EWR)"):
        set_airport_pickup("EWR", 40.6895, -74.1745)
        st.rerun()
    if b4.button("🔄 Reset Peta"):
        reset_map()
        st.rerun()

    st.info("Atau klik manual di peta: **Klik 1 (Hijau) = Jemput**, **Klik 2 (Merah) = Tujuan**.")

    # TAMPILKAN PETA
    # Center map based on selection or default NYC
    map_center = [40.75, -73.98]
    if st.session_state.pickup:
        map_center = [st.session_state.pickup['lat'], st.session_state.pickup['lng']]
        
    m = folium.Map(location=map_center, zoom_start=11)
    
    # Boundary Box Visual (Opsional, visualisasi area valid)
    folium.Rectangle(
        bounds=[[40.45, -74.30], [41.15, -73.65]],
        color="gray", weight=1, fill=False, dash_array="5, 5",
        popup="Area Layanan Valid"
    ).add_to(m)

    if st.session_state.pickup:
        folium.Marker(
            [st.session_state.pickup['lat'], st.session_state.pickup['lng']], 
            popup="Jemput", icon=folium.Icon(color="green", icon="play")
        ).add_to(m)
        
    if st.session_state.dropoff:
        folium.Marker(
            [st.session_state.dropoff['lat'], st.session_state.dropoff['lng']], 
            popup="Tujuan", icon=folium.Icon(color="red", icon="stop")
        ).add_to(m)
        
        # Garis Rute
        if st.session_state.pickup:
            folium.PolyLine([
                [st.session_state.pickup['lat'], st.session_state.pickup['lng']],
                [st.session_state.dropoff['lat'], st.session_state.dropoff['lng']]
            ], color="blue", weight=3, opacity=0.7).add_to(m)

    output = st_folium(m, height=500, use_container_width=True)

    # LOGIKA KLIK PETA DENGAN VALIDASI AREA
    if output and output['last_clicked']:
        coords = output['last_clicked']
        lat, lon = coords['lat'], coords['lng']
        
        # Cek Validasi Area (REQUESTED)
        if check_valid_nyc_area(lat, lon):
            if not st.session_state.pickup:
                st.session_state.pickup = coords
                st.rerun()
            elif not st.session_state.dropoff:
                st.session_state.dropoff = coords
                st.rerun()
        else:
            st.warning("⚠️ Lokasi di luar jangkauan area NYC! Harap pilih titik di dalam area peta.")

# --- BAGIAN BAWAH: EKSEKUSI PREDIKSI ---
st.divider()

if st.session_state.pickup and st.session_state.dropoff:
    # Siapkan Data
    p_lat = st.session_state.pickup['lat']
    p_lon = st.session_state.pickup['lng']
    d_lat = st.session_state.dropoff['lat']
    d_lon = st.session_state.dropoff['lng']
    
    # 1. Hitung Jarak
    dist_km = haversine(p_lat, p_lon, d_lat, d_lon)
    
    # VALIDASI JARAK (REQUESTED)
    if dist_km < 0.2:
        st.error("❌ Jarak terlalu dekat (< 200 meter). Silakan pilih tujuan yang lebih jauh.")
    elif dist_km > 100:
        st.error("❌ Jarak terlalu jauh (> 100 km). Uber mungkin tidak melayani rute ini.")
    else:
        # Jika Valid, Lanjutkan Proses Advance
        if st.button("🚀 HITUNG ESTIMASI HARGA", type="primary", use_container_width=True):
            
            # --- FEATURE ENGINEERING (BACKEND ADVANCE) ---
            # Rotated Coords
            px, py = get_rotated_coords(p_lat, p_lon)
            dx, dy = get_rotated_coords(d_lat, d_lon)
            dist_rot = abs(px - dx) + abs(py - dy)
            
            # Time Features
            dt_combined = datetime.datetime.combine(travel_date, travel_time)
            hour = dt_combined.hour
            day_of_week = dt_combined.weekday()
            year = dt_combined.year
            
            # Airport Features
            is_p_jfk, is_p_lga, is_p_ewr = check_airport_user(p_lat, p_lon)
            is_d_jfk, is_d_lga, is_d_ewr = check_airport_user(d_lat, d_lon)
            
            # Clustering & Traffic Density
            p_cluster = kmeans.predict([[p_lat, p_lon]])[0]
            d_cluster = kmeans.predict([[d_lat, d_lon]])[0]
            
            traffic_row = traffic_map[
                (traffic_map['pickup_cluster'] == p_cluster) & 
                (traffic_map['hour'] == hour) & 
                (traffic_map['day_of_week'] == day_of_week)
            ]
            traffic_val = traffic_row['traffic_density'].values[0] if not traffic_row.empty else 0
            
            price_row = price_map[
                (price_map['pickup_cluster'] == p_cluster) & 
                (price_map['hour'] == hour)
            ]
            price_val = price_row['avg_cluster_price'].values[0] if not price_row.empty else 10.0
            
            # Susun Input DataFrame (Sesuai Training Complete)
            input_df = pd.DataFrame([[
                dist_km, dist_rot, 
                px, py, dx, dy,
                passenger_count, hour, day_of_week, year,
                season_val, is_holiday,
                is_p_jfk, is_p_lga, is_p_ewr, is_d_jfk,
                p_cluster, d_cluster,
                traffic_val, price_val,
                prcp, snow, tmax, 50, awnd # TMIN default 50
            ]], columns=[
                'dist_haversine', 'dist_manhattan_rot', 
                'pickup_x', 'pickup_y', 'dropoff_x', 'dropoff_y',
                'passenger_count', 'hour', 'day_of_week', 'year',
                'season', 'is_holiday',
                'is_pickup_JFK', 'is_pickup_LGA', 'is_pickup_EWR', 'is_dropoff_JFK',
                'pickup_cluster', 'dropoff_cluster',
                'traffic_density', 'avg_cluster_price',
                'PRCP', 'SNOW', 'TMAX', 'TMIN', 'AWND'
            ])
            
            # Prediksi
            ratio = model.predict(input_df)[0]
            base_fare = 2.5 + (1.56 * dist_km)
            final_fare = ratio * base_fare
            
            # --- TAMPILAN HASIL ---
            st.success(f"### 💰 Estimasi Tarif: ${final_fare:.2f}")
            
            # Info Tambahan
            c1, c2, c3 = st.columns(3)
            c1.metric("Jarak", f"{dist_km:.2f} km")
            c2.metric("Lama Perjalanan", f"{int(dist_km * 3)} - {int(dist_km * 5)} menit", delta_color="off")
            
            # Tampilkan info traffic/surge
            if traffic_val > 500:
                c3.error(f"Traffic: Padat ({traffic_val})")
            elif traffic_val > 100:
                c3.warning(f"Traffic: Ramai ({traffic_val})")
            else:
                c3.success(f"Traffic: Lancar ({traffic_val})")
            
            if is_p_jfk or is_p_lga or is_p_ewr:
                st.caption("ℹ️ Termasuk biaya tambahan (surcharge) Bandara.")

else:
    st.info("👈 Silakan lengkapi data di sidebar dan pilih lokasi di peta.")