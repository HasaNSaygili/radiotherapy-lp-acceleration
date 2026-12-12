"""
Tam (kırpılmamış) matrisi tanıma: H1'in açık soruları (docs/proje_baglam.md §12).

Sorular:
1. Tam matris bellekte ne kadar yer tutuyor?
2. Kırpma nasıl yapılmış? Tek bir eşiğin altı mı sıfırlanmış, eşik en büyük değerin %1'i mi?
3. Kırpma ne kadar doz atıyor, hangi organda ne kadar? (S1: kırpma hatası)
4. Kırpılmış matriste hiç dozu olmayan (tamamen sıfır) satır var mı? (gizli voxel azaltma)
5. Bir optimizasyon voxel'ine kaç BT voxel'i düşüyor? (ızgara ne kadar kaba)
6. Matris-vektör çarpımı (doz = A x) iki matriste ne kadar sürüyor? (K'de her tur bir çarpım)

Bu dosya sadece ölçer; hiçbir şeyi değiştirmez. Tam matris seyrek de olabilir yoğun da
(PortPy sürümüne göre), bu yüzden fonksiyonlar iki biçimi de kabul eder.
"""
import os
import resource
import time

import numpy as np
import psutil
import scipy.sparse as sp

import config
import criteria
import dataset
import evaluate
import storage


# ---------------------------------------------------------------------------
# Küçük yardımcılar
# ---------------------------------------------------------------------------
def memory_gb():
    """
    Python sürecinin şu an kullandığı bellek ve şimdiye kadarki en yüksek bellek (GB).

    Tepe değer önemli: yükleme sırasında geçici kopyalar oluşabilir; sonra silinseler
    bile Colab'ın RAM'i o anda yetmezse oturum çöker.
    """
    current = psutil.Process().memory_info().rss / 1e9
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux'ta KB cinsinden
    return {'current_gb': round(current, 2), 'peak_gb': round(peak, 2)}


def _structures(patient):
    """Voxel'i olan yapıların adları (bu hastada kalbin voxel'i yok, o atlanır)."""
    return [name for name in patient.structs.get_structures()
            if len(patient.inf.get_opt_voxels_idx(name)) > 0]


# ---------------------------------------------------------------------------
# 1. İki matris aynı voxel'leri mi anlatıyor?
# ---------------------------------------------------------------------------
def same_grid(patient):
    """
    Kırpılmış ve tam matrisin satırları aynı voxel'ler mi?

    Neden önemli: Değerlendirmede "x planının gerçek dozu" A_full @ x ile hesaplanacak ve
    kırpılmış dozla satır satır karşılaştırılacak. Satır sırası farklıysa bütün
    karşılaştırma sessizce yanlış olur.
    """
    mismatched = [
        name for name in patient.structs.get_structures()
        if not np.array_equal(patient.inf.get_opt_voxels_idx(name),
                              patient.inf_full.get_opt_voxels_idx(name))
    ]
    return {
        'clipped_shape': patient.A.shape,
        'full_shape': patient.A_full.shape,
        'same_shape': patient.A.shape == patient.A_full.shape,
        'structures_with_different_voxel_order': mismatched,  # boş olmalı
    }


# ---------------------------------------------------------------------------
# 2. Kırpma nasıl yapılmış?
# ---------------------------------------------------------------------------
def check_clipping(A_clip, A_full):
    """
    Kırpılmış matris = "tam matrisin bir eşiğin altındaki değerleri sıfırlanmış hali" mi?

    Üç şeye bakıyoruz:
    - Tutulan değerler tam matristekiyle aynı mı? (en büyük mutlak fark ~0 olmalı)
    - Tek bir eşik var mı? Kırpılmışta tutulan en küçük değer, atılan en büyük değerden
      büyükse evet: o ikisinin arasında bir eşik bütün matris için geçerli.
    - Eşik, tam matrisin en büyük değerinin yüzde kaçı? (%1 mi sorusu)
    Ek olarak: atılan değerler, matristeki toplam "doz katsayısının" yüzde kaçı?
    """
    A_clip = A_clip.tocoo()  # (satır, sütun, değer) üçlüleri: tutulan her eleman için
    min_kept = float(A_clip.data.min())

    # Tutulan konumlarda tam matrisin değerleri
    if sp.issparse(A_full):
        A_full = A_full.tocsr()
        full_at_kept = np.asarray(A_full[A_clip.row, A_clip.col]).ravel()
        full_values = A_full.data  # sadece sıfır olmayanlar
        full_nnz = int(A_full.nnz)
    else:
        full_at_kept = A_full[A_clip.row, A_clip.col]
        full_values = A_full  # yoğun: bütün hücreler (sıfırlar max/sum sonucunu değiştirmez)
        full_nnz = int(np.count_nonzero(A_full))

    full_max = float(full_values.max())
    dropped = full_values[full_values < min_kept]
    max_dropped = float(dropped.max()) if dropped.size else 0.0  # hiç atılan yoksa 0
    del dropped  # yoğun matriste bu dizi ~1 GB olabilir; hemen bırak
    n_above_threshold = int(np.count_nonzero(full_values >= min_kept))

    full_sum = float(full_values.sum(dtype=np.float64))
    clip_sum = float(A_clip.data.sum(dtype=np.float64))

    return {
        'kept_values_max_abs_diff': float(np.abs(full_at_kept - A_clip.data).max()),  # ~0 olmalı
        'min_kept_value': min_kept,
        'max_dropped_value': max_dropped,
        'single_threshold': max_dropped < min_kept,
        'full_max_value': full_max,
        'threshold_over_max_pct': round(100 * min_kept / full_max, 3),
        'n_above_threshold_full': n_above_threshold,   # kırpılmış nnz ile aynı olmalı
        'nnz_clipped': int(A_clip.nnz),
        'nnz_full': full_nnz,
        'dropped_entries_pct': round(100 * (1 - A_clip.nnz / full_nnz), 2),
        'dropped_coefficient_sum_pct': round(100 * (1 - clip_sum / full_sum), 2),
    }


# ---------------------------------------------------------------------------
# 3. Kırpma ne kadar doz atıyor? (organ organ)
# ---------------------------------------------------------------------------
def dose_loss(patient, x):
    """
    Aynı x planı için kırpılmış doz ile gerçek (tam) doz arasındaki fark, yapı başına.

    Kırpılan değerler hep pozitif olduğu için kırpılmış doz her voxel'de gerçek dozdan
    küçük ya da eşittir. "Eksik %" = gerçek dozun ne kadarını kırpılmış matris göremiyor.

    Sütunlar:
    - total_missing_pct: yapıdaki bütün dozun yüzde kaçı kayıp
    - voxel_missing_pct_median / _max: voxel voxel bakınca tipik ve en kötü kayıp
    """
    dose_clip = np.asarray(patient.A @ x).ravel()
    dose_full = np.asarray(patient.A_full @ x).ravel()

    rows = [{
        'structure': 'ALL_VOXELS',
        'n_voxels': len(dose_full),
        # CompressRTP'nin ölçütü: 100·‖A_full x − A_clip x‖₁ / ‖A_full x‖₁
        'total_missing_pct': round(100 * np.abs(dose_full - dose_clip).sum() / np.abs(dose_full).sum(), 2),
        'voxel_missing_pct_median': None,
        'voxel_missing_pct_max': None,
    }]
    for name in _structures(patient):
        idx = patient.inf.get_opt_voxels_idx(name)
        full, clip = dose_full[idx], dose_clip[idx]
        has_dose = full > 0  # gerçek dozu sıfır olan voxel'de oran tanımsız; onları atla
        relative = (full[has_dose] - clip[has_dose]) / full[has_dose]
        rows.append({
            'structure': name,
            'n_voxels': len(idx),
            'total_missing_pct': round(100 * (full.sum() - clip.sum()) / full.sum(), 2),
            'voxel_missing_pct_median': round(100 * float(np.median(relative)), 2),
            'voxel_missing_pct_max': round(100 * float(relative.max()), 2),
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Gizli voxel azaltma: hiç dozu olmayan satırlar
# ---------------------------------------------------------------------------
def zero_rows(patient):
    """
    Her yapıda kaç voxel'in satırı tamamen sıfır (hiçbir beamlet doz vermiyor gibi)?

    Neden önemli: Kırpılmış matriste sıfır satırlı bir voxel için "doz ≤ limit" kısıtı
    her zaman sağlanır; model o voxel'i fiilen görmez. Tam matriste aynı voxel'in dozu
    sıfır değilse, bu kırpmanın gizli bir voxel azaltması demektir.
    """
    zero_clip = dataset.zero_row_mask(patient.A)
    zero_full = dataset.zero_row_mask(patient.A_full)

    rows = [{'structure': 'ALL_VOXELS', 'n_voxels': len(zero_clip),
             'zero_rows_clipped': int(zero_clip.sum()),
             'zero_rows_full': int(zero_full.sum())}]
    for name in _structures(patient):
        idx = patient.inf.get_opt_voxels_idx(name)
        rows.append({'structure': name, 'n_voxels': len(idx),
                     'zero_rows_clipped': int(zero_clip[idx].sum()),
                     'zero_rows_full': int(zero_full[idx].sum())})
    return rows


# ---------------------------------------------------------------------------
# 5. Izgara ne kadar kaba?
# ---------------------------------------------------------------------------
def grid_info(patient):
    """
    BT çözünürlüğü, optimizasyon ızgarasının çözünürlüğü ve yapı başına
    "bir optimizasyon voxel'i kaç BT voxel'i büyüklüğünde".

    Hacimden hesaplıyoruz: optimizasyon voxel hacmi / BT voxel hacmi. Yapı sınırındaki
    voxel'ler kısmen yapının içinde olduğundan ortalama biraz küçük çıkabilir.
    """
    voxels = patient.inf.opt_voxels_dict
    ct_res = [float(v) for v in voxels['ct_voxel_resolution_xyz_mm']]
    ct_voxel_cc = float(np.prod(ct_res)) / 1000  # mm³ → cc

    rows = []
    for name in _structures(patient):
        volume = np.asarray(patient.inf.get_opt_voxels_volume_cc(name))
        rows.append({
            'structure': name,
            'n_voxels': len(volume),
            'ct_voxels_per_opt_voxel_mean': round(float(volume.mean() / ct_voxel_cc), 1),
            'ct_voxels_per_opt_voxel_max': round(float(volume.max() / ct_voxel_cc), 1),
        })
    return {
        'ct_resolution_xyz_mm': ct_res,
        # Anahtar adı PortPy sürümüne göre değişebilir; yoksa None döner
        'opt_grid_resolution_xyz_mm': voxels.get('dose_voxel_resolution_xyz_mm'),
        'structures': rows,
    }


# ---------------------------------------------------------------------------
# 6. Doz hesabı (A x) ne kadar sürüyor?
# ---------------------------------------------------------------------------
def matvec_time(A, x, repeats=3):
    """
    A @ x süresinin ortancası (saniye).

    Neden: Kısıt üretiminde (K) her turda bütün voxel'lerin dozu bir kez hesaplanıyor.
    İhlal kontrolü tam matrisle yapılırsa (özgün fikir (a)) bu süre her tura eklenir.
    Ortanca, çünkü ilk çalıştırma önbellek yüzünden yavaş olabilir.
    """
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        A @ x
        times.append(time.perf_counter() - t0)
    return round(float(np.median(times)), 3)


# ---------------------------------------------------------------------------
# 7. Hesaplama kutusu: "kutu dışı = 0" varsayımı sonucu değiştiriyor mu?
# ---------------------------------------------------------------------------
def _voxel_slices(patient):
    """
    Her optimizasyon voxel'inin BT kesit numarası (z, baş-ayak yönü).

    ct_to_dose_voxel_map: BT ızgarasıyla aynı boyutta 3B dizi; her BT voxel'inde, düştüğü
    optimizasyon voxel'inin numarası (kutu dışında -1). PortPy'de eksen sırası (z, y, x).
    Opt ızgarasının z adımı BT ile aynı (3 mm), yani her opt voxel'i tek bir kesitte.
    """
    ct_map = np.asarray(patient.inf.opt_voxels_dict['ct_to_dose_voxel_map'])
    if ct_map.ndim == 4:            # bazı sürümlerde [harita] listesi olarak geliyor
        ct_map = ct_map[0]
    z, y, x = np.nonzero(ct_map >= 0)
    slices = np.full(patient.A.shape[0], -1)
    slices[ct_map[z, y, x]] = z
    return slices, ct_map.shape


def calc_box_check(patient, x, crit=None):
    """
    Kutu dışındaki dozu bilmiyoruz; ana analizde PortPy gibi 0 kabul ediyoruz. Bu fonksiyon
    bu varsayımın sonucu değiştirip değiştirmediğini tek seferlik kontrol eder (gerçek dozla).

    Fikir: Doz ışından uzaklaştıkça azalır. Kutunun en üst ve en alt kesitindeki (kenar)
    voxel'lerin dozu, kutu dışındaki dozun üst sınırıdır. Buradan:
      edge_dose_max_gy:  kenardaki en yüksek doz → kutu dışındaki en yüksek doz bundan küçük
      mean_lower_gy:     kutu dışı = 0 (PortPy tanımı, ana analiz)
      mean_upper_gy:     kutu dışının her yeri kenardaki en yüksek doz kadar (en kötü durum)
    Kural hem alt hem üst sınırda sağlanıyorsa sonuç varsayımdan bağımsızdır.
    """
    crit = crit or criteria.read_criteria(patient)
    dose_full = evaluate.total_dose(patient.A_full, x, patient.num_fractions)
    slices, ct_shape = _voxel_slices(patient)
    z_low, z_high = slices[slices >= 0].min(), slices.max()
    on_edge = (slices == z_low) | (slices == z_high)      # kutunun alt ve üst kesiti

    max_limits = {item['structure']: item['limit_gy'] for item in crit['max']}
    mean_limits = {item['structure']: item['limit_gy'] for item in crit['mean']}
    rows = []
    for name in sorted(set(max_limits) | set(mean_limits)):
        idx, weights = criteria.structure_weights(patient, name)
        box = criteria.calc_box_fraction(patient, name)
        edge_idx = idx[on_edge[idx]]
        edge_max = float(dose_full[edge_idx].max()) if len(edge_idx) else 0.0
        mean_in_box = float(weights @ dose_full[idx])
        rows.append({
            'structure': name,
            'box_fraction': round(box, 3),
            'edge_voxels': len(edge_idx),
            'edge_dose_max_gy': round(edge_max, 2),
            'max_limit_gy': max_limits.get(name),
            'mean_lower_gy': round(box * mean_in_box, 2),
            'mean_upper_gy': round(box * mean_in_box + max(1 - box, 0) * edge_max, 2),
            'mean_limit_gy': mean_limits.get(name),
        })
    return {
        'ct_shape_zyx': ct_shape,
        'box_slices': (int(z_low), int(z_high)),
        'n_box_slices': int(z_high - z_low + 1),
        'structures': rows,
    }


# ---------------------------------------------------------------------------
# Kaydetme
# ---------------------------------------------------------------------------
def save(result, patient_id):
    """Keşif sonuçlarını sonuclar/kesif/<hasta>_tam_matris.json'a yazar."""
    path = os.path.join(config.RESULTS, 'kesif', f'{patient_id}_tam_matris.json')
    storage.write_json(path, result)
    print(f'Kaydedildi: {path}')
    return path
