import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

# Mendapatkan direktori tempat script ini berada
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Konfigurasi File menggunakan SCRIPT_DIR
# Asumsi: liver_disease_raw.csv berada satu level di atas folder script
RAW_DATA_FILE = os.path.join(SCRIPT_DIR, '..', 'liver_disease_raw.csv')
OUTPUT_FILE = os.path.join(SCRIPT_DIR, 'liver_disease_preprocessing.csv')

def load_data(path):
    """
    Fungsi untuk memuat dataset dari file CSV.
    """
    print(f"Info: Mencoba memuat data dari: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File tidak ditemukan di: {path}. Pastikan struktur folder sudah benar.")
    
    df = pd.read_csv(path)
    print(f"Info: Data berhasil dimuat. Ukuran awal: {df.shape}")
    return df

def handle_missing_values(df):
    """
    Mengganti nilai 0 dengan NaN pada kolom medis (BMI & LiverFunctionTest), 
    lalu mengisi dengan Median.
    """
    print("[PROCESS] Menangani Missing Values (Nilai 0 pada kolom medis)...")
    
    # Kolom medis yang relevan untuk dataset Liver Disease
    cols_invalid_zero = ['BMI', 'LiverFunctionTest']
    
    # Pastikan kolom ada di dataframe
    cols_present = [col for col in cols_invalid_zero if col in df.columns]
    
    df[cols_present] = df[cols_present].replace(0, np.nan)
    
    for col in cols_present:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Info: Mengisi missing value di '{col}' dengan median.")
        
    print("Info: Missing values telah ditangani.")
    return df

def remove_outliers(df):
    """
    Menghapus outlier menggunakan metode IQR pada kolom LiverFunctionTest.
    """
    target_outlier_col = 'LiverFunctionTest'
    if target_outlier_col not in df.columns:
        return df

    print(f"[PROCESS] Mendeteksi dan menghapus Outliers pada {target_outlier_col}...")
    
    Q1 = df[target_outlier_col].quantile(0.25)
    Q3 = df[target_outlier_col].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    rows_before = df.shape[0]
    df_clean = df[(df[target_outlier_col] >= lower_bound) & (df[target_outlier_col] <= upper_bound)]
    rows_after = df_clean.shape[0]
    
    print(f"Info: Outliers dihapus: {rows_before - rows_after} baris.")
    return df_clean

def normalize_features(df):
    """
    Melakukan standarisasi (Scaling) pada fitur numerik.
    """
    print("[PROCESS] Melakukan Normalisasi data...")
    
    scaler = StandardScaler()
    
    # Target col disesuaikan menjadi 'Diagnosis' sesuai dataset Liver Disease
    target_col = 'Diagnosis'
    
    if target_col in df.columns:
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        X_scaled = scaler.fit_transform(X)
        
        df_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        df_scaled[target_col] = y.values 
        
        return df_scaled
    else:
        return pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

def main():
    """
    Fungsi utama untuk menjalankan seluruh alur preprocessing.
    """
    try:
        # 1. Load Data
        df = load_data(RAW_DATA_FILE)
        
        # 2. Hapus Duplikat
        initial_count = df.shape[0]
        df = df.drop_duplicates()
        print(f"Info: Duplikat dihapus: {initial_count - df.shape[0]}")
        
        # 3. Tangani Missing Values
        df = handle_missing_values(df)
        
        # 4. Hapus Outliers
        df = remove_outliers(df)
        
        # 5. Normalisasi (Scaling)
        df_final = normalize_features(df)
        
        # 6. Simpan Hasil ke CSV Baru
        print(f"Info: Menyimpan data bersih ke: {OUTPUT_FILE}")
        df_final.to_csv(OUTPUT_FILE, index=False)
        
        print("Sukses: Otomatisasi Preprocessing Selesai!")
        print(f"Hasil akhir: {df_final.shape}")
        
    except Exception as e:
        print(f"Error: Terjadi kesalahan: {e}")

if __name__ == "__main__":
    main()