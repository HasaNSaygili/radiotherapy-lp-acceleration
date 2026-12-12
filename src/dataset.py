"""
Hasta verisini indirme ve yükleme.

Her hastada doz etki matrisinin iki hali var:
- kırpılmış (PortPy'de inf_matrix_sparse): küçük değerler sıfırlanmış, küçük ve hızlı.
  Optimizasyonda bu kullanılır.
- tam (inf_matrix_full): hiçbir değer atılmamış, büyük. Sadece değerlendirmede,
  planın "gerçek dozunu" hesaplamak için kullanılır.

Bu dosya sadece veriyi getirir; model kurmak ve değerlendirmek başka dosyalarda.
"""
import datetime
import json
import os
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import portpy.photon as pp
import scipy.sparse as sp

import config


# ---------------------------------------------------------------------------
# İndirme
# ---------------------------------------------------------------------------
def read_download_log():
    """İndirme kaydını sözlük olarak döndürür: {hasta_id: {date, portpy_version, ...}}."""
    if not os.path.exists(config.DOWNLOAD_LOG):
        return {}
    with open(config.DOWNLOAD_LOG, encoding='utf-8') as f:
        return json.load(f)


def _folder_size_gb(folder):
    """Klasördeki dosyaların toplam boyutu (GB). İndirmenin tam olup olmadığını görmek için."""
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total / 1e9


def download(patient_id):
    """
    Hastayı Hugging Face'ten indirir; sadece uzmanın seçtiği ışınlar (~2 GB).

    Neden kayda bakıyoruz, klasöre değil: İndirme yarıda kesilirse klasör var
    ama eksik olur. Kayıt sadece indirme bittikten sonra yazıldığı için
    "kayıtta var" = "indirme tamamlandı" demektir.
    """
    # Projede sadece akciğer hastaları kullanılıyor (klinik kurallar Lung_2Gy_30Fx).
    # Yanlışlıkla prostat ya da başka bir hasta indirilmesin.
    if not patient_id.startswith('Lung_Patient_'):
        raise ValueError(f'{patient_id} bir akciğer hastası değil; sadece Lung_Patient_X indirilebilir.')

    patient_folder = os.path.join(config.DATA, patient_id)
    log = read_download_log()

    if patient_id in log and os.path.isdir(patient_folder):
        print(f'{patient_id} zaten indirilmiş ({log[patient_id]["date"]}), atlandı.')
        return patient_folder

    print(f'{patient_id} indiriliyor (uzman ışınları, ~2 GB). Birkaç dakika sürebilir...')
    pp.download_portpy_data([patient_id], out=config.DATA_ROOT, beam_mode='planner')

    # İndirme bitti: kaydı yaz. Tarih ve sürüm, veri seti zamanla değiştiği için raporda gerekli.
    log[patient_id] = {
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'portpy_version': version('portpy'),
        'beam_mode': 'planner',
        'size_gb': round(_folder_size_gb(patient_folder), 2),
    }
    os.makedirs(os.path.dirname(config.DOWNLOAD_LOG), exist_ok=True)
    with open(config.DOWNLOAD_LOG, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print(f'Bitti: {log[patient_id]["size_gb"]} GB.')
    return patient_folder


# ---------------------------------------------------------------------------
# Yükleme
# ---------------------------------------------------------------------------
@dataclass
class Patient:
    """Bir hastanın bütün PortPy nesnelerini bir arada tutar."""
    id: str
    data: object            # pp.DataExplorer: dosyalara erişim
    ct: object              # pp.CT: BT görüntüsü
    structs: object         # pp.Structures: organlar (PTV, CORD, ...)
    beams: object           # pp.Beams: uzman ışınları (kırpılmış matrisle)
    cc: object              # pp.ClinicalCriteria: klinik kurallar (Lung_2Gy_30Fx)
    inf: object             # pp.InfluenceMatrix: kırpılmış etki matrisi
    inf_full: object = None  # kırpılmamış etki matrisi; sadece istenirse yüklenir (büyük)

    @property
    def A(self):
        """Kırpılmış matris (scipy CSR). Satır = voxel, sütun = beamlet."""
        return self.inf.A

    @property
    def A_full(self):
        """Kırpılmamış matris. Önce load_full_matrix() çağrılmalı."""
        if self.inf_full is None:
            raise ValueError('Tam matris yüklenmedi: önce dataset.load_full_matrix(patient) çağır.')
        return self.inf_full.A

    @property
    def num_fractions(self):
        """Seans sayısı. Klinik sınırlar 30 seansın toplamı; matris tek seanslık doz verir."""
        return self.cc.get_num_of_fractions()


def _create_opt_structures(structs, data, cc):
    """
    LUNGS_NOT_GTV gibi "optimizasyon yapılarını" oluşturur (ör. tümör hariç akciğer).

    Neden InfluenceMatrix'ten ÖNCE: matris, o anda var olan yapıların voxel'lerini
    indeksler. Sonradan eklenen yapı matriste görünmez.

    Neden try/except: PortPy'nin bazı sürümleri bu fonksiyona klinik kuralları da
    istiyor, bazıları istemiyor. Önce yeni imzayı deniyoruz, olmazsa eskisini.
    """
    opt_params = data.load_config_opt_params(protocol_name=config.PROTOCOL)
    try:
        structs.create_opt_structures(opt_params=opt_params, clinical_criteria=cc)
    except TypeError:
        structs.create_opt_structures(opt_params=opt_params)


def load_patient(patient_id, full_matrix=False):
    """
    Hastayı kırpılmış matrisle yükler. full_matrix=True ise kırpılmamış matrisi de yükler.

    Örnek:
        patient = load_patient('Lung_Patient_3')
        patient.A.shape   # (voxel sayısı, beamlet sayısı)
    """
    data = pp.DataExplorer(data_dir=config.DATA, patient_id=patient_id)
    ct = pp.CT(data)
    structs = pp.Structures(data)
    beams = pp.Beams(data)  # varsayılan: uzmanın seçtiği ışınlar
    cc = pp.ClinicalCriteria(data, protocol_name=config.PROTOCOL)

    _create_opt_structures(structs, data, cc)
    inf = pp.InfluenceMatrix(ct=ct, structs=structs, beams=beams)

    patient = Patient(id=patient_id, data=data, ct=ct, structs=structs, beams=beams, cc=cc, inf=inf)
    if full_matrix:
        load_full_matrix(patient)
    return patient


def load_full_matrix(patient):
    """
    Kırpılmamış matrisi yükler ve patient.inf_full'a koyar.

    Ayrı fonksiyon, çünkü büyük: önce kırpılmış matrisle çalışıp, gerçek doz
    gerektiğinde bunu çağırırız. Belleğe sığmazsa ışın ışın hesaplama yoluna geçeceğiz.
    """
    beams_full = pp.Beams(patient.data, load_inf_matrix_full=True)
    patient.inf_full = pp.InfluenceMatrix(ct=patient.ct, structs=patient.structs,
                                          beams=beams_full, is_full=True)
    return patient.inf_full


# ---------------------------------------------------------------------------
# Özet
# ---------------------------------------------------------------------------
def structure_summary(patient):
    """
    Her yapı için optimizasyon voxel sayısı ve toplam hacim (cc).

    Döndürdüğü liste: [{'structure': 'PTV', 'n_voxels': 7151, 'volume_cc': ...}, ...]
    Voxel'i olmayan yapılar (ör. bu hastada kalp) 0 olarak görünür.
    """
    rows = []
    for name in patient.structs.get_structures():
        idx = patient.inf.get_opt_voxels_idx(name)
        volume = patient.inf.get_opt_voxels_volume_cc(name)
        rows.append({
            'structure': name,
            'n_voxels': int(len(idx)),
            'volume_cc': round(float(volume.sum()), 1) if len(idx) else 0.0,
        })
    return rows


def zero_row_mask(A):
    """
    Her satır için True/False: satırın bütün değerleri sıfır mı?

    Sıfır satırlı voxel'in dozu model için her x'te 0'dır; kısıtı hep sağlanır (gözlem defteri, 13 Ekim).
    """
    if sp.issparse(A):
        # CSR'de indptr ardışık farkı = o satırdaki sıfır olmayan eleman sayısı
        return np.diff(A.tocsr().indptr) == 0
    return ~A.any(axis=1)


def matrix_summary(A):
    """
    Matrisin boyutu, sıfır olmayan eleman sayısı (nnz), doluluk oranı ve bellekteki yeri.

    İki biçimi de kabul eder, çünkü PortPy tam matrisi seyrek değil yoğun (numpy dizisi)
    olarak verebilir:
    - seyrek (CSR): sadece sıfır olmayanlar saklanır; bellek = değerler + konumları
    - yoğun: her hücre saklanır, sıfırlar dahil; bellek = satır × sütun × 4 bayt (float32)
    """
    n_rows, n_cols = A.shape
    if sp.issparse(A):
        fmt = 'sparse (CSR)'
        nnz = int(A.nnz)
        memory_mb = (A.data.nbytes + A.indices.nbytes + A.indptr.nbytes) / 1e6
    else:
        fmt = 'dense (numpy)'
        nnz = int(np.count_nonzero(A))
        memory_mb = A.nbytes / 1e6
    return {
        'format': fmt,
        'n_voxels': n_rows,       # satır
        'n_beamlets': n_cols,     # sütun
        'nnz': nnz,
        'density_pct': round(100 * nnz / (n_rows * n_cols), 3),
        'memory_mb': round(memory_mb, 1),
        'dtype': str(A.dtype),
    }
