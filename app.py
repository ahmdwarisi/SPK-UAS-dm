import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# Konfigurasi Halaman Web
st.set_page_config(page_title="Sistem Klasifikasi Obesitas", layout="wide")
st.title("📊 Aplikasi Klasifikasi Tingkat Obesitas")
st.write("Aplikasi ini mengintegrasikan Blok 1 (Preprocessing) dan Blok 2 (Modeling & Evaluasi) ke dalam satu Dashboard Interaktif.")

# Sidebar untuk Unggah File
st.sidebar.header("Input Data")
uploaded_file = st.sidebar.file_uploader("Unggah file Obesity Classification.csv", type=["csv"])

if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file)
else:
    st.info("Silakan unggah file dataset 'Obesity Classification.csv' di sidebar kiri untuk memulai.")
    st.stop()

# Membuat Menu Tabulasi
tab1, tab2, tab3 = st.tabs(["📝 Blok 1: Preprocessing", "🤖 Blok 2: Model & Evaluasi", "🔮 Uji Prediksi Mandiri"])

# ============================================================
# ALUR LOGIKA BLOK 1: PREPROCESSING
# ============================================================
df = df_raw.copy()

# Handling Missing Values (Mean)
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
imputer = SimpleImputer(strategy='mean')
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

# Drop Duplicates
df = df.drop_duplicates()

# Encoding Data Kategorikal
categorical_cols = df.select_dtypes(include='object').columns
encoders = {}
for col in categorical_cols:
    encoder = LabelEncoder()
    df[col] = encoder.fit_transform(df[col])
    encoders[col] = encoder

# Fitur Seleksi & Normalisasi MinMax
target = 'Label'
X_features = df.drop(columns=[target])
if 'ID' in X_features.columns:
    X_features = X_features.drop(columns=['ID'])

scaler = MinMaxScaler()
X_scaled_np = scaler.fit_transform(X_features)
X_scaled = pd.DataFrame(X_scaled_np, columns=X_features.columns)

# Dataset Akhir Preprocessing
final_dataset = X_scaled.copy()
final_dataset['Label'] = df[target].values

# TAMPILAN TAB 1
with tab1:
    st.header("Hasil Eksekusi Blok 1: Preprocessing Data")
    st.subheader("Perbandingan Data (Raw vs Hasil Preprocessing)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**5 Data Mentah Teratas (Raw):**")
        st.dataframe(df_raw.head())
    with col_b:
        st.write("**5 Data Teratas Setelah Preprocessing & Normalisasi:**")
        st.dataframe(final_dataset.head())
        
    st.subheader("Informasi Pembersihan:")
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.write(f"**Ukuran Akhir Dataset:** {final_dataset.shape[0]} Baris, {final_dataset.shape[1]} Kolom")
    with col_info2:
        st.write(f"**Jumlah Data Duplikat Dihapus:** {df_raw.duplicated().sum()} baris")
    with col_info3:
        st.write("**Info Aturan Encoding:**")
        st.code("Gender: Female = 0, Male = 1\nLabel: Normal Weight = 0, Obese = 1, Overweight = 2, Underweight = 3")

# ============================================================
# ALUR LOGIKA BLOK 2: TRAINING & EVALUASI
# ============================================================
kolom_drop = ['Label']
if 'BMI' in final_dataset.columns:
    kolom_drop.append('BMI')
if 'ID' in final_dataset.columns:
    kolom_drop.append('ID')

X = final_dataset.drop(columns=kolom_drop)
y = final_dataset['Label']

# Split 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Training 4 Model
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Naive Bayes': GaussianNB(),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'SVM': SVC(probability=True, random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)

# Evaluasi Metrik
results_list = []
predictions = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    predictions[name] = y_pred
    y_prob = model.predict_proba(X_test)
    
    results_list.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'ROC-AUC': roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
    })

hasil_df = pd.DataFrame(results_list).sort_values(by='Accuracy', ascending=False)
model_terbaik_nama = hasil_df.iloc[0]['Model']

# TAMPILAN TAB 2
with tab2:
    st.header("Hasil Eksekusi Blok 2: Pelatihan & Perbandingan Model")
    st.write(f"Fitur yang digunakan untuk pelatihan: `{list(X.columns)}` (Kolom BMI & ID otomatis dihapus).")
    
    st.subheader("Tabel Perbandingan Performa Algoritma")
    st.dataframe(hasil_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']))
    
    # Grafik Bar Chart Perbandingan Performa
    fig, ax = plt.subplots(figsize=(10, 4))
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    x_indices = np.arange(len(hasil_df))
    width = 0.15
    for i, m in enumerate(metrics_names):
        ax.bar(x_indices + i*width, hasil_df[m], width, label=m)
    ax.set_xticks(x_indices + width * 2)
    ax.set_xticklabels(hasil_df['Model'])
    ax.set_ylim(0, 1.1)
    ax.set_title("Grafik Perbandingan Evaluasi Seluruh Algoritma")
    ax.legend()
    st.pyplot(fig)
    
    st.success(f"🏆 **Keputusan Akhir:** Model **{model_terbaik_nama}** direkomendasikan karena memiliki nilai Accuracy tertinggi.")
    
    # Detail Confusion Matrix & Report Model Terbaik
    col_cm, col_rep = st.columns(2)
    with col_cm:
        st.subheader(f"Confusion Matrix - {model_terbaik_nama}")
        cm = confusion_matrix(y_test, predictions[model_terbaik_nama])
        fig_cm, ax_cm = plt.subplots()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoders['Label'].classes_)
        disp.plot(ax=ax_cm, cmap='Blues', colorbar=False)
        st.pyplot(fig_cm)
    with col_rep:
        st.subheader(f"Classification Report - {model_terbaik_nama}")
        st.text(classification_report(y_test, predictions[model_terbaik_nama], target_names=encoders['Label'].classes_, zero_division=0))

# ============================================================
# TAMPILAN TAB 3: PREDIKSI INTERAKTIF DATA BARU
# ============================================================
with tab3:
    st.header("🔮 Uji Prediksi Mandiri dengan Data Baru")
    st.write("Masukkan karakteristik data di bawah ini untuk menguji model secara langsung:")
    
    # Ambil batas min-max riil dari data awal
    raw_age_min, raw_age_max = int(df_raw['Age'].min()), int(df_raw['Age'].max())
    raw_height_min, raw_height_max = float(df_raw['Height'].min()), float(df_raw['Height'].max())
    raw_weight_min, raw_weight_max = float(df_raw['Weight'].min()), float(df_raw['Weight'].max())
    
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        input_age = st.number_input("Umur (Age)", min_value=raw_age_min, max_value=raw_age_max, value=25)
        input_gender = st.selectbox("Jenis Kelamin (Gender)", options=["Female", "Male"])
    with col_in2:
        input_height = st.number_input("Tinggi Badan (Height)", min_value=raw_height_min, max_value=raw_height_max, value=170.0)
        input_weight = st.number_input("Berat Badan (Weight)", min_value=raw_weight_min, max_value=raw_weight_max, value=70.0)
        
    # Pemetaan Manual Stabil untuk Gender (Female = 0, Male = 1)
    gender_numeric = 0 if input_gender == "Female" else 1
    
    # Membuat DataFrame Input Penguji dengan struktur kolom PERSIS seperti urutan X latih
    # Urutan kolom latih Anda adalah: ['Age', 'Gender', 'Height', 'Weight']
    input_data = pd.DataFrame(columns=list(X.columns))
    input_data.loc[0] = [input_age, gender_numeric, input_height, input_weight]
    
    # Membuat tracker MinMaxScaler khusus untuk 4 kolom fitur ini saja
    scaler_prediksi = MinMaxScaler()
    
    # Mengambil basis data asli dari df_raw untuk fitting min-max tracker 4 fitur
    df_fitur_mentah = df_raw[['Age', 'Gender', 'Height', 'Weight']].copy()
    df_fitur_mentah['Gender'] = df_fitur_mentah['Gender'].map({'Female': 0, 'Male': 1}).fillna(0)
    
    # Menyamakan urutan kolom basis data sebelum melakukan fit
    df_fitur_mentah = df_fitur_mentah[list(X.columns)]
    scaler_prediksi.fit(df_fitur_mentah)
    
    # Transformasi data baru secara aman
    input_scaled = scaler_prediksi.transform(input_data)
    
    # Pilih Model Penguji
    model_pilihan = st.selectbox("Pilih Model untuk Prediksi:", options=list(models.keys()), index=list(models.keys()).index(model_terbaik_nama))
    
    if st.button("🚀 Hitung Klasifikasi Obesitas"):
        pred_num = models[model_pilihan].predict(input_scaled)[0]
        # Decode nomor kembali ke teks asli tingkat obesitas
        pred_label = encoders['Label'].inverse_transform([int(pred_num)])[0]
        
        st.success("Perhitungan Berhasil!")
        st.metric(label=f"Hasil Keputusan Kategori ({model_pilihan}):", value=pred_label)
        
        # Probabilitas Keyakinan Model
        prob = models[model_pilihan].predict_proba(input_scaled)[0]
        prob_df = pd.DataFrame([prob], columns=encoders['Label'].classes_)
        st.write("**Tingkat Keyakinan Model (Probabilitas Kelas):**")
        st.dataframe(prob_df)
