"""
M3 — seyrek + düşük rank (Tefagh, Jhanwar, Zarepisheh 2025, CompressRTP; §5).

Tam matris = S + L
    S: büyük değerler (en büyüğün %1'i üstü) = PortPy kırpılmış matrisi (aynı eşik, §4)
    L: kırpmada atılan küçük değerler (saçılma dozu; dozun ~%25'i)
L'nin satırları birbirine çok benzer (saçılma uzaklıkla yumuşakça azalır), bu yüzden birkaç
"desen"le iyi özetlenir:  L ≈ H · W   (H: voxel × r, W: r × beamlet; r = 5 ya da 10).

LP'de model dozu = S·x + H·z,  z = W·x  (model.build_m3). Atılan saçılma artık plan değiştikçe
kendiliğinden hesaba giriyor (M1'deki gibi eski plandan sabit Δ yok) → tek seferde çözülür.

Desenler nasıl bulunuyor: L'nin en önemli r yönü = Lᵀ·L (beamlet × beamlet, 2.558 × 2.558)
matrisinin en büyük r özvektörü (V). Sonra H = L·V, W = Vᵀ. Bu, L'nin en iyi rank-r
yaklaşımıdır (kesik SVD ile aynı). L hiçbir zaman bütünüyle kopyalanmaz: 50 bin satırlık
bloklar halinde işlenir (bellek ~0,5 GB; büyük hastalarda da çalışsın diye).

Desenler hasta başına bir kez hesaplanıp islenmis/<hasta>/M3_factors.npz'e saklanır; en büyük
rank (10) için hesaplanır, küçük rank'lar ilk sütunları kullanır.
"""
import os
import time

import numpy as np

import config
import criteria
import model

MAX_RANK = 10          # saklanan desen sayısı; r ≤ 10 için yeniden hesaplamaya gerek yok
BLOCK_ROWS = 50_000    # L'yi kaç satırlık bloklarla işleyeceğimiz (bellek ~ blok × beamlet × 4 bayt)


# ---------------------------------------------------------------------------
# Desenler (ön işlem)
# ---------------------------------------------------------------------------
def _factors_path(patient_id):
    return os.path.join(config.PROCESSED, patient_id, 'M3_factors.npz')


def _residual_block(patient, start, stop):
    """L'nin bir bloğu: tam matris − kırpılmış matris (yoğun, float32)."""
    full = np.asarray(patient.A_full[start:stop], dtype=np.float32)
    clipped = patient.A[start:stop].toarray().astype(np.float32)
    return full - clipped


def compute_factors(patient):
    """
    L'nin en önemli MAX_RANK desenini hesaplar. Tam matris yüklenmiş olmalı.

    1. geçiş: G = Lᵀ·L blok blok toplanır (float64 biriktirme, yuvarlama hatası birikmesin).
    2. G'nin en büyük özvektörleri → V (beamlet × r). Özdeğerler = desenlerin "enerjisi".
    3. geçiş: H = L·V blok blok.
    Döndürür: {'H', 'W', 'eigenvalues', 'energy_total', 'factor_sec'}
    """
    t0 = time.perf_counter()
    n_voxels, n_beamlets = patient.A.shape

    gram = np.zeros((n_beamlets, n_beamlets))
    for start in range(0, n_voxels, BLOCK_ROWS):
        block = _residual_block(patient, start, min(start + BLOCK_ROWS, n_voxels))
        gram += (block.T @ block).astype(np.float64)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)          # küçükten büyüğe sıralı
    order = np.argsort(eigenvalues)[::-1][:MAX_RANK]          # en büyük MAX_RANK
    V = eigenvectors[:, order]

    H = np.zeros((n_voxels, MAX_RANK), dtype=np.float32)
    for start in range(0, n_voxels, BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, n_voxels)
        H[start:stop] = _residual_block(patient, start, stop) @ V.astype(np.float32)

    return {
        'H': H,
        'W': V.T,                                              # r × beamlet
        'eigenvalues': eigenvalues[order],
        'energy_total': float(np.trace(gram)),                 # ‖L‖² (Frobenius)
        'factor_sec': time.perf_counter() - t0,
    }


def load_or_compute_factors(patient, fresh=False):
    """
    Desenler daha önce saklandıysa okur, yoksa hesaplayıp saklar.
    fresh=True: saklı olsa bile yeniden hesaplar (ana deney: desen süresi aynı oturumda ölçülsün,
    yoksa başka oturumun/işlemcinin süresi karışır; §6 oturum içi oranlar).
    """
    path = _factors_path(patient.id)
    if os.path.exists(path) and not fresh:
        saved = np.load(path)
        factors = {key: saved[key] for key in ('H', 'W', 'eigenvalues')}
        factors['energy_total'] = float(saved['energy_total'])
        factors['factor_sec'] = float(saved['factor_sec'])
        factors['cached'] = True
        return factors
    factors = compute_factors(patient)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **{key: value for key, value in factors.items()})
    factors['cached'] = False
    return factors


def model_dose(patient, x, rank, factors=None):
    """
    M3 modelinin gördüğü doz (toplam Gy): (S·x + H·(W·x)) · seans. Değerlendirmenin (a) düzeyi.
    """
    factors = factors or load_or_compute_factors(patient)
    H, W = factors['H'][:, :rank], factors['W'][:rank]
    per_fraction = np.asarray(patient.A @ x).ravel() + H @ (W @ x)
    return per_fraction * patient.num_fractions


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------
def solve(patient, params):
    """
    params:
        rank:   kaç desen (5 ya da 10; ≤ MAX_RANK)
        solver: 'ipm' (varsayılan, §8)
        fresh_factors: True = desenleri saklı olsa bile yeniden hesapla (ana deney, §6)
    Tam matris yüklenmiş olmalı (desenler henüz saklanmadıysa).

    Döndürür (ortak arayüz) + 'rank', 'energy_captured' (L'nin enerjisinin yüzde kaçı r desende),
    'factor_sec' (desen hesabı; saklıysa 0 değil, ilk hesaplamanın süresi kayıtlı), '_model_dose'.
    """
    rank = params['rank']
    solver = params.get('solver', 'ipm')
    if rank > MAX_RANK:
        raise ValueError(f'rank en fazla {MAX_RANK} olabilir.')

    t0 = time.perf_counter()
    factors = load_or_compute_factors(patient, fresh=params.get('fresh_factors', False))
    factor_wall = time.perf_counter() - t0
    H, W = factors['H'][:, :rank], factors['W'][:rank]

    t1 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    lp = model.build_m3(patient, patient.A, crit, H, W)
    h = model.create_highs(lp, solver)
    build_sec = time.perf_counter() - t1

    result = model.run(h, lp.n_beamlets)
    result.update(model.describe(lp))
    result.update({
        # Ön işlem = desenler (ilk hesaplamanın süresi; hasta başına bir kez) + LP kurma
        'preprocess_sec': round(factors['factor_sec'] + build_sec, 1),
        'factor_sec': round(factors['factor_sec'], 1),
        'factor_cached': factors['cached'],
        'factor_wall_sec': round(factor_wall, 1),          # bu çalıştırmada desene harcanan gerçek süre
        'build_sec': round(build_sec, 1),
        'n_rounds': 1,
        'solver': solver,
        'formulation': 'r0+lowrank',
        'params': params,
        'rank': rank,
        'energy_captured': round(float(factors['eigenvalues'][:rank].sum() / factors['energy_total']), 4),
        'model_level': True,                               # değerlendirmede (a) düzeyi var
        'timed_out': model.is_timeout(result['status']),
    })
    result['_model_dose'] = model_dose(patient, result['x'], rank, factors)
    return result
