"""
M1 — düzeltme döngüsü (Siebers 2002; §5).

Sorun: Kırpılmış matris dozu ~%20 eksik gösteriyor (kırpma hatası). Model "sınırdayım" derken
gerçek doz sınırı aşıyor (R'de tümör 85 Gy, sınır 69).

Fikir: Hatayı ölç, hesaba kat, tekrar çöz.
    tur 0:  kırpılmış matrisle çöz (= R)                                     → x₀
    tur k:  Δ = (tam matris − kırpılmış matris) · x_{k−1}   (her voxel için, gerçek − model)
            aynı LP'yi sınırları Δ kadar kaydırarak çöz:
                a_i · x + Δ_i ≤ sınır        →   a_i · x ≤ sınır − Δ_i       (üst sınırlar)
                a_i · x + Δ_i + s_i ≥ reçete →   a_i · x + s_i ≥ reçete − Δ_i (PTV alt sınırı)
                ā_o · x + Δ̄_o ≤ m_o         →   ortalama sınırı Δ'nın ortalaması kadar sıkı
                                                                             → x_k
Örnek: yemek borusu voxel'i, sınır 66. R'de kırpılmış 66,0, gerçek 70,3 → Δ = 4,3.
Yeni kural: kırpılmış ≤ 61,7 → gerçek ≈ 66.

Neden birden çok tur: Δ plana bağlı (Δ = L·x). Plan değişince Δ da değişir; bir önceki planın
Δ'sı yeni plan için tam doğru değil. Birkaç turda oturması beklenir ama garanti değil (sabit
nokta yöntemi). Her turun gerçek doz özeti history'de; ilerlemeyi oradan izliyoruz.

Matrislerin satırları (kısıtların katsayıları) turdan tura değişmiyor, sadece sınırlar değişiyor.
Algoritma: iç nokta (tek geçişli yöntemler için §8 kararı).
"""
import time

import numpy as np
import scipy.sparse as sp

import config
import criteria
import evaluate
import model


def _base_lp(patient, A, crit):
    """
    Turlar boyunca değişmeyen parçalar: amaç, satırlar ve düzeltmesiz (R) sınırlar.
    R0 ile aynı LP (model.build_r0); burada sınırları ayrıca tutuyoruz ki her turda kaydırabilelim.
    """
    lp = model.build_r0(patient, A, crit)
    ptv_idx = patient.inf.get_opt_voxels_idx(config.PTV)
    limits = criteria.voxel_max_limits(patient, crit)
    max_voxels = np.flatnonzero(np.isfinite(limits))
    mean_parts = []                                       # her ortalama satırı için (indeksler, ağırlık)
    for item in crit['mean']:
        idx, weights = criteria.structure_weights(patient, item['structure'])
        mean_parts.append((idx, criteria.calc_box_fraction(patient, item['structure']) * weights))
    return lp, ptv_idx, max_voxels, mean_parts


def _corrected_bounds(lp, ptv_idx, max_voxels, mean_parts, delta):
    """
    Δ (seans başına, her voxel için) ile kaydırılmış satır sınırları.
    Satır sırası build_r0 ile aynı: [PTV alt | voxel üst | ortalamalar].

    Bir üst sınır Δ yüzünden 0'ın altına düşerse (satır sıfıra yakın ama Δ büyük) LP
    çözümsüz olur; o satırları 0'a çekiyoruz ve kaç tane olduğunu bildiriyoruz.
    """
    n_ptv, n_max = len(ptv_idx), len(max_voxels)
    lower = lp.row_lower.copy()
    upper = lp.row_upper.copy()
    lower[:n_ptv] -= delta[ptv_idx]                                   # reçete − Δ
    upper[n_ptv:n_ptv + n_max] -= delta[max_voxels]                   # sınır − Δ
    for k, (idx, weights) in enumerate(mean_parts):
        upper[n_ptv + n_max + k] -= weights @ delta[idx]              # ortalama sınırı − ortalama Δ
    clamped = int((upper < 0).sum())
    upper = np.maximum(upper, 0)
    return lower, upper, clamped


def solve(patient, params):
    """
    params:
        rounds: düzeltme turu sayısı (varsayılan 3; §5: 1, 2, 3)
        solver: 'ipm' (varsayılan, §8) ya da 'simplex'
    Tam matris yüklenmiş olmalı (dataset.load_full_matrix): Δ için gerekli.

    Döndürür (ortak arayüz): {'x', 'solve_sec', 'preprocess_sec', 'n_constraints', 'n_rounds', ...}
        history: tur 0 (= R) ve her düzeltme turu için amaç, süre, gerçek doz özeti
        x: son turun planı
    """
    rounds = params.get('rounds', 3)
    solver = params.get('solver', 'ipm')
    n_fractions = patient.num_fractions

    # --- Ön işlem: LP'nin değişmeyen parçaları
    t0 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    A = sp.csr_matrix(patient.A, dtype=np.float64)
    A_full = patient.A_full                                # yoğun; sadece Δ için
    lp, ptv_idx, max_voxels, mean_parts = _base_lp(patient, A, crit)
    preprocess_sec = time.perf_counter() - t0

    history = []
    t_loop = time.perf_counter()
    monitor_sec = 0.0                                      # izleme (quick_check) süresi; yönteme dahil değil
    delta = np.zeros(A.shape[0])
    timed_out = False
    for round_no in range(rounds + 1):                     # tur 0 = düzeltmesiz (R)
        # Süre bütçesi (config.METHOD_TIME_BUDGET_SEC): bütün turların toplamı, izleme hariç.
        # Bütçe biterse son tamamlanan turun planı döner ve "zaman aşımı" diye işaretlenir.
        remaining = config.METHOD_TIME_BUDGET_SEC - (time.perf_counter() - t_loop - monitor_sec)
        if remaining <= 0:
            timed_out = True
            break
        # Δ: bir önceki planın gerçek dozu ile kırpılmış dozu arasındaki fark (seans başına)
        t1 = time.perf_counter()
        if round_no > 0:
            delta = np.asarray(A_full @ x, dtype=float).ravel() - np.asarray(A @ x).ravel()
        lower, upper, clamped = _corrected_bounds(lp, ptv_idx, max_voxels, mean_parts, delta)
        delta_sec = time.perf_counter() - t1

        h = model.create_highs(model.LP(cost=lp.cost, col_lower=lp.col_lower, col_upper=lp.col_upper,
                                        rows=lp.rows, row_lower=lower, row_upper=upper,
                                        n_beamlets=lp.n_beamlets, row_groups=lp.row_groups), solver)
        model.set_time_limit(h, remaining)
        out = model.run(h, lp.n_beamlets)
        if out['status'] != 'Optimal' and round_no > 0:
            # Bu tur bitmedi (zaman sınırı): yarım planı kullanma; bir önceki turun planıyla dur
            timed_out = model.is_timeout(out['status'])
            history.append({'round': round_no, 'status': out['status'], 'solve_sec': out['solve_sec']})
            break
        x = out['x']

        row = {
            'round': round_no,
            'status': out['status'],
            'objective': out['objective'],                 # düzeltilmiş modelin amacı
            'solve_sec': out['solve_sec'],
            'ipm_iterations': out['ipm_iterations'],
            'delta_sec': round(delta_sec, 1),
            'delta_max_gy': round(float(delta.max()) * n_fractions, 2),   # toplam doz
            'clamped_rows': clamped,
        }
        t2 = time.perf_counter()
        row.update(evaluate.quick_check(patient, x, crit))  # bu planın kırpılmış ve gerçek dozu
        monitor_sec += time.perf_counter() - t2
        history.append(row)
        if out['status'] != 'Optimal':
            timed_out = model.is_timeout(out['status'])
            break                                          # çözümsüz/başarısız: dur, raporla
    loop_sec = time.perf_counter() - t_loop - monitor_sec

    completed = [row for row in history if 'violating_full' in row]   # tamamlanan turlar (izlemesi olan)
    if timed_out:
        status = 'Time limit reached (süre bütçesi aşıldı; son tamamlanan turun planı)'
    else:
        status = out['status']
    return {
        'x': x,                                            # son tamamlanan turun planı
        'status': status,
        'objective': completed[-1]['objective'] if completed else out['objective'],
        'timed_out': timed_out,
        'solve_sec': round(loop_sec, 1),                   # bütün turlar (tur 0 = R dahil) + Δ hesapları
        'preprocess_sec': round(preprocess_sec, 1),
        'monitor_sec': round(monitor_sec, 1),              # izleme, toplama dahil değil
        'n_rounds': len(completed),                        # tamamlanan turlar, tur 0 dahil
        'correction_rounds': max(len(completed) - 1, 0),
        'n_constraints': lp.rows.shape[0],
        'n_variables': len(lp.cost),
        'ipm_iterations': int(sum(row.get('ipm_iterations', 0) for row in history)),
        'solver': solver,
        'formulation': 'r0',
        'params': params,
        'history': history,
    }
