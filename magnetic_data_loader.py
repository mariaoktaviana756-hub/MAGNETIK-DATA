"""
Modul untuk membaca dan memvalidasi data magnetik (X, Y, TMI3)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings

class MagneticDataLoader:
    """
    Loader untuk data magnetik dengan kolom X, Y, dan TMI3
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.data = None
        self.metadata = {}
    
    def load_csv(self, filepath, sep=None):
        """
        Load data dari file CSV
        
        Parameters:
        -----------
        filepath : str
            Path ke file CSV
        sep : str, optional
            Delimiter CSV. Auto-detect jika None
            
        Returns:
        --------
        pd.DataFrame
            Data yang telah di-load
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {filepath}")
        
        try:
            # Auto-detect separator
            if sep is None:
                with open(filepath, 'r') as f:
                    first_line = f.readline()
                    if ',' in first_line:
                        sep = ','
                    elif ';' in first_line:
                        sep = ';'
                    elif '\t' in first_line:
                        sep = '\t'
                    else:
                        sep = ','
            
            # Load data
            df = pd.read_csv(filepath, sep=sep)
            
            if self.verbose:
                print(f"✓ File dimuat: {filepath.name}")
                print(f"  Shape: {df.shape}")
                print(f"  Kolom: {list(df.columns)}")
            
            # Validasi kolom yang diperlukan
            required_cols = ['X', 'Y', 'TMI3']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                # Coba alternatif nama kolom
                col_mapping = self._find_column_mapping(df, required_cols)
                if col_mapping:
                    df = df.rename(columns=col_mapping)
                    if self.verbose:
                        print(f"  Kolom di-rename: {col_mapping}")
                else:
                    raise ValueError(f"Kolom yang diperlukan tidak ditemukan: {missing_cols}")
            
            # Konversi ke numeric
            for col in required_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Cek NaN
            nan_count = df[required_cols].isna().sum().sum()
            if nan_count > 0:
                print(f"⚠ Warning: {nan_count} nilai NaN ditemukan")
                df = df.dropna(subset=required_cols)
            
            self.data = df
            self._compute_statistics()
            
            return df
        
        except Exception as e:
            raise RuntimeError(f"Error saat membaca file: {e}")
    
    def _find_column_mapping(self, df, required_cols):
        """Cari mapping kolom alternatif"""
        col_map = {}
        df_cols_lower = {col.lower(): col for col in df.columns}
        
        for req_col in required_cols:
            for alt_name in [req_col.lower(), req_col.upper(), req_col]:
                if alt_name in df_cols_lower:
                    col_map[df_cols_lower[alt_name]] = req_col
                    break
        
        return col_map if len(col_map) == len(required_cols) else {}
    
    def _compute_statistics(self):
        """Hitung statistik data"""
        if self.data is None:
            return
        
        stats = {}
        for col in ['X', 'Y', 'TMI3']:
            if col in self.data.columns:
                stats[col] = {
                    'min': self.data[col].min(),
                    'max': self.data[col].max(),
                    'mean': self.data[col].mean(),
                    'std': self.data[col].std(),
                    'count': len(self.data[col])
                }
        
        self.metadata['statistics'] = stats
        
        if self.verbose:
            print("\n📊 Statistik Data:")
            for col, stat in stats.items():
                print(f"\n  {col}:")
                print(f"    Min  : {stat['min']:.2f}")
                print(f"    Max  : {stat['max']:.2f}")
                print(f"    Mean : {stat['mean']:.2f}")
                print(f"    Std  : {stat['std']:.2f}")
                print(f"    Count: {stat['count']}")
    
    def remove_outliers(self, column='TMI3', method='iqr', threshold=3.0):
        """
        Hapus outlier dari data
        
        Parameters:
        -----------
        column : str
            Kolom yang akan difilter
        method : str
            'iqr' atau 'zscore'
        threshold : float
            Threshold untuk zscore method
        """
        if self.data is None:
            raise ValueError("Data belum di-load")
        
        if method == 'iqr':
            Q1 = self.data[column].quantile(0.25)
            Q3 = self.data[column].quantile(0.75)
            IQR = Q3 - Q1
            mask = (self.data[column] >= Q1 - 1.5*IQR) & (self.data[column] <= Q3 + 1.5*IQR)
        elif method == 'zscore':
            z_scores = np.abs((self.data[column] - self.data[column].mean()) / self.data[column].std())
            mask = z_scores < threshold
        else:
            raise ValueError(f"Method tidak dikenal: {method}")
        
        removed = (~mask).sum()
        self.data = self.data[mask].reset_index(drop=True)
        
        if self.verbose:
            print(f"✓ {removed} outlier dihapus dari kolom {column}")
        
        return self.data
    
    def get_data(self):
        """Return data sebagai DataFrame"""
        return self.data
    
    def get_arrays(self):
        """Return data sebagai numpy arrays"""
        if self.data is None:
            raise ValueError("Data belum di-load")
        
        return (
            self.data['X'].values,
            self.data['Y'].values,
            self.data['TMI3'].values
        )
    
    def save_processed(self, filepath, include_processed=False):
        """Simpan data yang telah diproses"""
        if self.data is None:
            raise ValueError("Data belum di-load")
        
        self.data.to_csv(filepath, index=False)
        if self.verbose:
            print(f"✓ Data disimpan ke: {filepath}")
