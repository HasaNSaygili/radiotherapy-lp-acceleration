"""
Projenin bütün yolları ve sabitleri tek yerde.

Neden tek yer: Bir yol birden fazla dosyaya yazılırsa, biri değişince diğerleri
sessizce bozulur. Her notebook ve her src dosyası yolları buradan alır.

Not: Bu yollar Colab'da, Drive bağlandıktan sonra geçerlidir.
Klasör adları (sonuclar, islenmis, ...) Türkçe kalıyor; sadece koddaki adlar İngilizce.
"""
import os

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
DRIVE = '/content/drive'

# Her şey tek klasörde: Drive'ım/OptimizationProject.
# Bilgisayarda G:\Drive'ım\OptimizationProject olarak görünür ("dosya akışı" modu:
# dosyalar bulutta durur, sadece açılan dosya bilgisayara iner).
PROJECT = os.path.join(DRIVE, 'MyDrive', 'OptimizationProject')

# Kod ve küçük dosyalar
RESULTS = os.path.join(PROJECT, 'sonuclar')
FIGURES = os.path.join(PROJECT, 'figurler')

# Büyük dosyalar (bilgisayarda hiç açılmaz)
DATA_ROOT = os.path.join(PROJECT, 'portpy')     # PortPy'ye indirme hedefi olarak verilen klasör
DATA = os.path.join(DATA_ROOT, 'data')          # PortPy 'data' alt klasörünü kendisi açar; hastalar burada
PROCESSED = os.path.join(PROJECT, 'islenmis')   # Bir kez hesaplanan büyük dosyalar (S, H, W, kümeler...)

# Hangi hastanın ne zaman, hangi PortPy sürümüyle indirildiği (küçük bir json).
DOWNLOAD_LOG = os.path.join(RESULTS, 'indirme_kaydi.json')

# ---------------------------------------------------------------------------
# Problem sabitleri
# ---------------------------------------------------------------------------
PROTOCOL = 'Lung_2Gy_30Fx'           # PortPy klinik kural dosyası: 60 Gy / 30 seans
DEV_PATIENT = 'Lung_Patient_3'       # Geliştirme hastası; ana deneye girmez (§4)
SEED = 42                            # Rastgele yöntemler (RMR, gradnorm, k-means) için sabit tohum

# Yapı adları (PortPy'deki yazılışıyla)
PTV = 'PTV'      # tümör + güvenlik payı: alt sınır (reçete) ve üst sınır burada
BODY = 'BODY'    # amaç: vücut ortalama dozu

# Model (§3): amaç = vücut ortalama dozu + LAMBDA_PTV · (PTV'deki hacim ağırlıklı ortalama eksik)
# 1000: eksik dozun bedeli vücut dozundan çok büyük olsun ki çözücü önce tümörü kapsasın.
LAMBDA_PTV = 1000

# İhlal sayarken tolerans (toplam doz, Gy). 0,01 Gy = 1 cGy = K'deki δ (§5).
# "doz > sınır + tolerans" ise ihlal; çözücünün yuvarlama hatası ihlal sayılmasın diye.
VIOLATION_TOL_GY = 0.01

# K (kısıt üretimi) durma toleransı δ (toplam doz, Gy): modelde olmayan hiçbir voxel sınırı
# δ'dan fazla aşmıyorsa dur. 0,01 Gy = 1 cGy (§5; Fountain 2022'nin orta değeri).
K_DELTA_GY = 0.01
K_MAX_ROUNDS = 200        # güvenlik sınırı: bu kadar turda bitmezse dur ve bildir

# Yöntem başına süre bütçesi (20 Ekim 2026, Hasan): bir yöntemin bütün çözümleri (K/M1'de bütün
# turlar) en fazla bu kadar sürebilir; aşan yöntem "zaman aşımı" olarak kaydedilir (bu da bir sonuç:
# "bu boyutta pratik değil"). Neden: büyük hastalarda simplex tabanlı yöntemler saatlerce sürüyordu
# (LP108: R_simplex ~2 sa, K 3,5 sa'te yakınsamadı). Daha önce biten koşulara analizde aynı kural uygulanır.
METHOD_TIME_BUDGET_SEC = 3600.0

# HiGHS ayarları: adil kıyas için bütün koşularda aynı (§6). Değiştirirsen sonuçlara not düş.
HIGHS_THREADS = 4
HIGHS_OPTIONS = {
    'primal_feasibility_tolerance': 1e-7,   # HiGHS varsayılanı; açıkça yazıyoruz ki kayıtta görünsün
    'dual_feasibility_tolerance': 1e-7,
    'time_limit': METHOD_TIME_BUDGET_SEC,   # tek bir çözüm en fazla bütçe kadar (20 Ekim'e kadar 3 saatti)
    'random_seed': SEED,
}


def prepare_folders():
    """Eksik klasörleri oluşturur. Varsa dokunmaz (exist_ok=True)."""
    for path in (DATA_ROOT, PROCESSED, RESULTS, FIGURES):
        os.makedirs(path, exist_ok=True)


def project_folder_exists():
    """Drive doğru bağlandı mı? Proje klasörü görünmüyorsa yol ya da eşitleme sorunludur."""
    return os.path.isdir(PROJECT)
