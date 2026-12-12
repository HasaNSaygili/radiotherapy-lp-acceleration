"""
Ana deney hastalarının seçimi (kural: docs/proje_baglam.md §4, 17 Ekim 2026).

Kural kısaca: akciğer hastaları (Lung_Patient_3 hariç) boyuta göre sıralanır, teknik nedenle
uygun olmayanlar çıkarılır, %10 / 30 / 50 / 70 / 90'lık sıradaki 5 hasta seçilir.

Seçim SADECE küçük bilgi dosyalarına dayanır; hiçbir doz matrisi indirilmez, hiçbir yöntem
çalıştırılmaz. Böylece seçim sonuçlardan etkilenemez.

Boyut tahmini = tahmini voxel × ham beamlet × 4 bayt (yoğun float32 tam matris):
- tahmini voxel = vücut hacmi × kutudaki payı / optimizasyon voxel hacmi   (JSON'lardan)
- ham beamlet  = uzman ışınlarının beamlet listesi uzunlukları toplamı
                 (HDF5 dosyasından uzaktan parça okuma; ışın başına ~30 KB, dosyanın tamamı inmez)
Tahmin gerçek boyutu büyük gösteriyor (LP3'te ~1,8×; PortPy beamlet'lerin bir kısmını atıyor) —
sıralama için yeterli; gerçek boyut indirmeden sonra ölçülür.
"""
import datetime
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
import storage

REPO = 'PortPy-Project/PortPy_Dataset'
REQUIRED_STRUCTURES = ['PTV', 'GTV', 'CORD', 'ESOPHAGUS', 'LUNG_L', 'LUNG_R', 'SKIN', 'BODY']
MAX_ESTIMATE_GB = 20.0                       # tahmine uygulanan sınır (§4 madde 3a)
QUANTILES = [0.10, 0.30, 0.50, 0.70, 0.90]   # 5 hasta (§4 madde 4)
SELECTION_FILE = os.path.join(config.RESULTS, 'hasta_secimi.json')
META_CACHE = '/content/hf_meta'              # bilgi dosyaları için geçici klasör (Drive'a yazılmaz)


# ---------------------------------------------------------------------------
# Hasta listesi ve bilgi dosyaları
# ---------------------------------------------------------------------------
def list_lung_patients():
    """Hugging Face dosya listesinden akciğer hastaları (sadece adlar; indirme yok), numara sırasıyla."""
    from huggingface_hub import list_repo_files
    files = list_repo_files(REPO, repo_type='dataset')
    ids = {f.split('/')[1] for f in files if f.startswith('data/Lung_Patient_')}
    return sorted(ids, key=lambda name: int(name.split('_')[-1]))


def _read_json(patient_id, filename):
    """Hastanın küçük bir bilgi dosyasını indirip (birkaç KB) okur."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, f'data/{patient_id}/{filename}', repo_type='dataset',
                           local_dir=META_CACHE)
    with open(path) as f:
        return json.load(f)


def _raw_beamlet_count(patient_id, beam_id):
    """
    Bir ışının ham beamlet sayısı: HDF5 dosyasından sadece 'beamlets/id' listesinin boyunu okur.
    fsspec dosyayı internetten parça parça açar; h5py sadece gereken birkaç KB'ı ister.
    """
    import fsspec
    import h5py
    url = (f'https://huggingface.co/datasets/{REPO}/resolve/main/data/{patient_id}/'
           f'Beams/Beam_{beam_id}_Data.h5')
    with fsspec.filesystem('https').open(url, block_size=256 * 1024) as f, h5py.File(f, 'r') as h:
        return int(h['beamlets/id'].shape[0])


# ---------------------------------------------------------------------------
# Bir hastanın boyut tahmini
# ---------------------------------------------------------------------------
def patient_size(patient_id):
    """
    Bir hastanın boyut tahmini ve gerekli yapıların varlığı.
    Hata olursa (dosya yok, bozuk) 'error' alanıyla döner; hasta dışlanır (§4 madde 3c).
    """
    try:
        structures = {s['name']: s for s in _read_json(patient_id, 'StructureSet_MetaData.json')}
        voxels = _read_json(patient_id, 'OptimizationVoxels_MetaData.json')
        beam_ids = _read_json(patient_id, 'PlannerBeams.json')['IDs']

        body = structures.get('BODY', {})
        voxel_cc = float(np.prod(voxels['dose_voxel_resolution_xyz_mm'])) / 1000
        n_voxels = body.get('volume_cc', 0) * body.get('fraction_of_vol_in_calc_box', 0) / voxel_cc
        n_beamlets = sum(_raw_beamlet_count(patient_id, b) for b in beam_ids)
        return {
            'patient': patient_id,
            'n_beams': len(beam_ids),
            'n_voxels_est': int(round(n_voxels)),
            'n_beamlets_raw': n_beamlets,
            'size_est_gb': round(n_voxels * n_beamlets * 4 / 1e9, 2),
            'missing_structures': [s for s in REQUIRED_STRUCTURES if s not in structures],
            'ptv_cc': round(structures.get('PTV', {}).get('volume_cc', 0), 1),
        }
    except Exception as error:                     # dosya yok / bozuk → teknik dışlama
        return {'patient': patient_id, 'error': f'{type(error).__name__}: {error}'}


def measure_all(patient_ids, workers=16, cache_path=None):
    """
    Bütün adayların boyutunu ölçer (paralel; hasta başına ~20 sn; 201 hasta 16 iş parçacığıyla ~15–30 dk).
    cache_path verilirse her hasta bittikçe yazılır; yarıda kalırsa kaldığı yerden devam eder.
    """
    done = {}
    if cache_path and os.path.exists(cache_path):
        done = {row['patient']: row for row in storage.read_json(cache_path)}
    todo = [p for p in patient_ids if p not in done]
    print(f'{len(done)} hasta önceden ölçülmüş, {len(todo)} hasta ölçülecek.')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, row in enumerate(pool.map(patient_size, todo), 1):
            done[row['patient']] = row
            if cache_path and (k % 10 == 0 or k == len(todo)):
                storage.write_json(cache_path, list(done.values()))
                print(f'  {k}/{len(todo)} ölçüldü')
    return [done[p] for p in patient_ids]


# ---------------------------------------------------------------------------
# Kural
# ---------------------------------------------------------------------------
def exclusion_reason(row):
    """Teknik dışlama nedeni (§4 madde 3); uygunsa None."""
    if row['patient'] == config.DEV_PATIENT:
        return 'geliştirme hastası (LP3)'
    if 'error' in row:
        return f"veri okunamadı: {row['error']}"
    if row['missing_structures']:
        return f"eksik yapı: {', '.join(row['missing_structures'])}"
    if row['size_est_gb'] > MAX_ESTIMATE_GB:
        return f"boyut tahmini {row['size_est_gb']} GB > {MAX_ESTIMATE_GB} GB"
    return None


def select(rows, quantiles=QUANTILES):
    """
    Uygun hastaları boyut tahminine göre sıralar; her yüzdelik için en yakın sıradaki hastayı seçer.
    Örnek: 150 uygun hasta, %10 → sıra round(0,10 × 149) = 15 (0'dan sayarak).
    Döndürür: (seçilenler [{'quantile', 'rank', ...satır}], sıralı uygun liste)
    """
    eligible = sorted([r for r in rows if exclusion_reason(r) is None], key=lambda r: r['size_est_gb'])
    chosen = []
    for q in quantiles:
        rank = int(round(q * (len(eligible) - 1)))
        chosen.append(dict(eligible[rank], quantile=q, rank=rank))
    return chosen, eligible


def verify_selected(max_actual_gb=12.0):
    """
    Seçilen hastaları indirir ve GERÇEK boyutu ölçer (§4 madde 5): yoğun tam matris =
    voxel × beamlet × 4 bayt, PortPy'nin kullandığı gerçek sayılarla (kırpılmış matrisin şekli).
    Gerçek > max_actual_gb ise hasta 'yedek gerekli' diye işaretlenir (yedek elle, kuralla seçilir).
    Sonuç seçim dosyasına 'verification' olarak EKLENİR; seçimin kendisi değişmez.
    Daha önce doğrulanmış hastalar atlanır (oturum koparsa kaldığı yerden).
    """
    import dataset                                        # portpy gerektirir; sadece burada
    record = storage.read_json(SELECTION_FILE)
    record.setdefault('verification', {})
    for item in record['selected']:
        patient_id = item['patient']
        if patient_id in record['verification']:
            print(f'{patient_id}: önceden doğrulanmış, atlandı.')
            continue
        dataset.download(patient_id)
        patient = dataset.load_patient(patient_id)
        n_voxels, n_beamlets = patient.A.shape
        actual_gb = n_voxels * n_beamlets * 4 / 1e9
        record['verification'][patient_id] = {
            'n_voxels': int(n_voxels),
            'n_beamlets': int(n_beamlets),
            'actual_full_gb': round(actual_gb, 2),
            'estimate_gb': item['size_est_gb'],
            'needs_replacement': actual_gb > max_actual_gb,
            'checked_at': datetime.datetime.now().isoformat(timespec='seconds'),
        }
        storage.write_json(SELECTION_FILE, record)        # her hastadan sonra kaydet
        print(f"{patient_id}: {n_voxels:,} voxel × {n_beamlets:,} beamlet = {actual_gb:.2f} GB "
              f"(tahmin {item['size_est_gb']} GB)" + ('  ← 12 GB ÜSTÜ: YEDEK GEREKLİ' if actual_gb > max_actual_gb else ''))
        del patient
    return record['verification']


def save_selection(rows, chosen, eligible):
    """Seçimi kaydeder (§4 madde 6). Dosya zaten varsa üzerine YAZMAZ: liste sabittir."""
    if os.path.exists(SELECTION_FILE):
        raise FileExistsError(f'{SELECTION_FILE} zaten var; seçim sabittir, değiştirilmez.')
    record = {
        'rule': 'docs/proje_baglam.md §4 (17 Ekim 2026)',
        'created_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'quantiles': QUANTILES,
        'max_estimate_gb': MAX_ESTIMATE_GB,
        'required_structures': REQUIRED_STRUCTURES,
        'n_candidates': len(rows),
        'n_eligible': len(eligible),
        'selected': chosen,
        'excluded': [{'patient': r['patient'], 'reason': exclusion_reason(r)}
                     for r in rows if exclusion_reason(r) is not None],
        'eligible_sorted': [r['patient'] for r in eligible],   # yedek seçimi için sıra (§4 madde 5)
        'all_rows': rows,
        'replacements': [],                                    # madde 5 gerekirse buraya
    }
    storage.write_json(SELECTION_FILE, record)
    print(f'Kaydedildi: {SELECTION_FILE}')
    return record
