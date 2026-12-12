"""
K — kısıt üretimi (Fountain 2022, Case 1; §5).

Fikir: R'nin 140 bin kısıtının çoğu çözümde hiç devreye girmiyor. Bütün voxel'lerle başlamak
yerine her kümeden bir temsilciyle küçük bir model kur, çöz, bulunan planın dozunu BÜTÜN
voxel'lerde kontrol et (tek A @ x, ~0,01 sn), sınırı aşanları ekle, tekrar çöz. Hiç ihlal
kalmayınca (δ = 1 cGy) dur. Sonuç R ile aynı plan (kesin yöntem); soru sadece hız.

Adımlar:
1. Kümeleme: her voxel'in baskın beamlet'i = satırının en büyük değerinin sütunu. Aynı yapı
   ve aynı baskın beamlet'e sahip voxel'ler bir küme.
2. Başlangıç: her kümeden baskın beamlet'ten en çok etkilenen voxel (Fountain'ın tezinde rastgele).
3. Çöz (dual simplex).
4. Bütün voxel'lerin dozu → ihlaller:
   - üst sınırlar (organlar + PTV): doz − sınır, modelde olmayan voxel'lerde
   - PTV alt sınırı: sınır − doz, SADECE modelde olmayan PTV voxel'lerinde. Modeldeki bir PTV
     voxel'i optimumda bile 60'ın altında kalabilir (yumuşak kısıt, cezası ödenmiş); onu ihlal
     saymak döngüyü bitirmez.
5. Her kümeden en çok ihlal eden voxel'i ekle; dual simplex önceki çözümden devam eder.
6. En büyük ihlal ≤ δ ise dur.

Bütün PTV eksik değişkenleri (s) baştan modelde: satırı olmayan s_i cezası pozitif olduğu için
0 kalır. Böylece turlarda sadece satır eklenir, sütun eklenmez (warm start kolaylaşır).

Sıfır satırlı voxel'ler aday değil: kısıtları "0 ≤ sınır", kırpılmış matrisle hiç ihlal edilmez.
"""
import time

import numpy as np
import scipy.sparse as sp

import config
import criteria
import model


# ---------------------------------------------------------------------------
# Kümeleme yardımcıları
# ---------------------------------------------------------------------------
def dominant_beamlets(A):
    """
    Her voxel'in baskın beamlet'i (satırın en büyük değerinin sütunu) ve o en büyük değer.
    Satırı sıfır olan voxel'de en büyük değer 0'dır (baskın beamlet anlamsız).
    """
    A = sp.csr_matrix(A)
    row_max = A.max(axis=1).toarray().ravel()
    dominant = np.asarray(A.argmax(axis=1)).ravel()
    return dominant, row_max


def owner_structure(patient, crit):
    """
    Her voxel'in "sahibi" olan yapının crit['max'] listesindeki sırası (yoksa -1).
    Kümeleme organ başına ayrı yapılsın diye; birden çok yapıdaki voxel ilk yapıya yazılır.
    """
    owner = np.full(patient.A.shape[0], -1)
    for k, item in enumerate(crit['max']):
        idx = patient.inf.get_opt_voxels_idx(item['structure'])
        owner[idx[owner[idx] < 0]] = k
    return owner


def best_per_group(groups, scores):
    """
    Her grupta skoru en büyük elemanın konumu (grup başına bir tane).

    Örnek: groups = [7, 7, 3, 3, 3], scores = [0.1, 0.5, 0.2, 0.9, 0.4] → [3, 1]
    (3. grubun en iyisi konum 3, 7. grubun en iyisi konum 1; sonuç grup numarasına göre sıralı).
    Döngü yerine sıralamayla: önce gruba, grup içinde skora göre (büyükten küçüğe) sırala;
    her grubun ilk elemanı en iyisi.
    """
    if len(groups) == 0:
        return np.array([], dtype=int)
    order = np.lexsort((-scores, groups))
    sorted_groups = groups[order]
    is_first = np.ones(len(order), dtype=bool)
    is_first[1:] = sorted_groups[1:] != sorted_groups[:-1]
    return order[is_first]


# ---------------------------------------------------------------------------
# İhlal kontrolü (matris parametre: kırpılmış ya da ileride tam matris, §5)
# ---------------------------------------------------------------------------
def find_violations(A_check, x, cand, delta_per_fraction):
    """
    Planın dozunu bütün voxel'lerde hesaplar; modelde olmayan adaylardan ihlal edenleri bulur
    ve her kümeden en çok ihlal edeni seçer.

    A_check: ihlalin hangi matrisle kontrol edileceği (şimdilik kırpılmış = modelin matrisi).
    Döndürür: (eklenecek üst sınır adayları, eklenecek PTV alt sınır adayları, en büyük ihlal)
              ihlal seans başına Gy; adaylar cand dizilerindeki konumlar.
    """
    dose = np.asarray(A_check @ x).ravel()                       # seans başına doz

    over = dose[cand['max_voxels']] - cand['max_limits']        # üst sınır ihlali
    over[cand['in_max']] = -np.inf                               # modeldekiler sayılmaz
    under = cand['ptv_lower'] - dose[cand['ptv_idx']]            # PTV alt sınır ihlali
    under[cand['in_min']] = -np.inf                              # modeldeki PTV'ler yumuşak

    worst = max(over.max(initial=-np.inf), under.max(initial=-np.inf))

    bad = np.flatnonzero(over > delta_per_fraction)
    new_max = bad[best_per_group(cand['max_groups'][bad], over[bad])]
    bad = np.flatnonzero(under > delta_per_fraction)
    new_min = bad[best_per_group(cand['min_groups'][bad], under[bad])]
    return new_max, new_min, worst


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------
def _candidates(patient, A, crit, ptv_idx, init):
    """
    Aday kısıtlar, kümeleri ve başlangıçta modele girecekler.

    init: 'clusters'     = her kümeden bir temsilci (Fountain 2022, Case 1)
          'clusters+ptv' = ayrıca BÜTÜN PTV alt sınırları baştan (14 Ekim varyantı: K'de
                           eklemelerin çoğu PTV alt sınırıydı; tümör sadece ~7 bin voxel)
    """
    n_beamlets = A.shape[1]
    limits = criteria.voxel_max_limits(patient, crit)
    dominant, row_max = dominant_beamlets(A)
    owner = owner_structure(patient, crit)

    # Üst sınır adayları: sınırı olan ve satırı sıfır olmayan voxel'ler
    max_voxels = np.flatnonzero(np.isfinite(limits) & (row_max > 0))
    max_groups = owner[max_voxels] * n_beamlets + dominant[max_voxels]   # (yapı, baskın beamlet)
    min_groups = dominant[ptv_idx]                                        # PTV alt: baskın beamlet

    in_max = np.zeros(len(max_voxels), dtype=bool)
    in_min = np.zeros(len(ptv_idx), dtype=bool)
    # Başlangıç: her kümeden baskın beamlet'ten en çok etkilenen voxel
    in_max[best_per_group(max_groups, row_max[max_voxels])] = True
    in_min[best_per_group(min_groups, row_max[ptv_idx])] = True
    if init == 'clusters+ptv':
        in_min[:] = True
    elif init != 'clusters':
        raise ValueError(f"Bilinmeyen başlangıç: {init} ('clusters' ya da 'clusters+ptv')")

    return {
        'limits': limits,
        'max_voxels': max_voxels,
        'max_limits': limits[max_voxels] / patient.num_fractions,
        'max_groups': max_groups,
        'ptv_idx': ptv_idx,
        'ptv_lower': np.full(len(ptv_idx), criteria.prescription_gy(patient) / patient.num_fractions),
        'min_groups': min_groups,
        'in_max': in_max,
        'in_min': in_min,
    }


def solve(patient, params):
    """
    params:
        check: ihlal kontrol matrisi; şimdilik sadece 'clipped' (kırpılmış = modelin matrisi)
        max_rounds: güvenlik sınırı (varsayılan config.K_MAX_ROUNDS)
        warm_start: True (varsayılan) = her tur önceki çözümden devam. False = her tur sıfırdan
                    (sadece warm start'ın kazancını ölçmek için, §5)
        init:       'clusters' (varsayılan, Fountain) ya da 'clusters+ptv' (bütün PTV alt sınırları baştan)
        solver:     'simplex' (varsayılan, dual simplex; warm start bununla çalışır) ya da 'ipm'
                    (iç nokta; warm start yapamaz, her tur sıfırdan ama her turdaki model küçük —
                    14 Ekim varyantı: K'yi R_ipm'den geride bırakan algoritma farkı mı?)

    Döndürür (ortak arayüz): {'x', 'solve_sec', 'preprocess_sec', 'n_constraints', 'n_rounds', ...}
        history: tur tur satır sayısı, eklenen, en büyük ihlal, simplex iterasyonu, süreler
    """
    if params.get('check', 'clipped') != 'clipped':
        raise NotImplementedError('Şimdilik ihlal kontrolü sadece kırpılmış matrisle.')
    max_rounds = params.get('max_rounds', config.K_MAX_ROUNDS)
    warm_start = params.get('warm_start', True)
    init = params.get('init', 'clusters')
    solver = params.get('solver', 'simplex')
    n_fractions = patient.num_fractions
    delta = config.K_DELTA_GY / n_fractions                     # seans başına tolerans

    # --- Ön işlem: kümeleme + başlangıç modeli
    t0 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    A = sp.csr_matrix(patient.A, dtype=np.float64)
    cost, ptv_idx = model.objective(patient, A)
    n_ptv = len(ptv_idx)
    cand = _candidates(patient, A, crit, ptv_idx, init)

    min_rows, min_lower = model.ptv_min_rows(patient, A, ptv_idx, np.flatnonzero(cand['in_min']))
    max_rows, max_upper = model.voxel_max_rows(patient, A, cand['max_voxels'][cand['in_max']],
                                               cand['limits'], n_ptv)
    avg_rows, avg_upper = model.mean_rows(patient, A, crit, n_ptv)
    n_min, n_max, n_avg = min_rows.shape[0], max_rows.shape[0], avg_rows.shape[0]
    lp = model.LP(
        cost=cost,
        col_lower=np.zeros(len(cost)),
        col_upper=np.full(len(cost), np.inf),
        rows=sp.vstack([min_rows, max_rows, avg_rows], format='csr'),
        row_lower=np.concatenate([min_lower, np.full(n_max + n_avg, -np.inf)]),
        row_upper=np.concatenate([np.full(n_min, np.inf), max_upper, avg_upper]),
        n_beamlets=A.shape[1],
        row_groups={'ptv_min': n_min, 'voxel_max': n_max, 'mean': n_avg},
    )
    h = model.create_highs(lp, solver)
    preprocess_sec = time.perf_counter() - t0
    n_rows = lp.rows.shape[0]

    # --- Turlar: çöz → kontrol et → ekle
    history = []
    t_loop = time.perf_counter()
    converged = False
    timed_out = False
    for round_no in range(1, max_rounds + 1):
        # Süre bütçesi (config.METHOD_TIME_BUDGET_SEC): bütün turların toplamı. Bu turun HiGHS'ı
        # en fazla kalan süre kadar çalışabilir.
        remaining = config.METHOD_TIME_BUDGET_SEC - (time.perf_counter() - t_loop)
        if remaining <= 0:
            timed_out = True
            break
        model.set_time_limit(h, remaining)
        if not warm_start:
            h.clearSolver()      # önceki çözümü ve tabanı unut → bu tur sıfırdan çözülür
        out = model.run(h, A.shape[1])

        # Tur Optimal bitmediyse (zaman sınırı ya da başka sorun) plan yarım: ihlal kontrolü ve
        # satır ekleme anlamsız. Dur ve "yakınsamadı" diye kaydet (20 Ekim düzeltmesi; öncesinde
        # K yarım planla devam ediyordu — LP108'de gerçek dozda 1.482 Gy'lik plan bu yüzden).
        if out['status'] != 'Optimal':
            timed_out = model.is_timeout(out['status'])
            history.append({'round': round_no, 'n_rows': n_rows, 'status': out['status'],
                            'simplex_iterations': out['simplex_iterations'],
                            'ipm_iterations': out['ipm_iterations'], 'solve_sec': out['solve_sec'],
                            'check_sec': 0.0, 'max_violation_gy': None, 'added_max': 0, 'added_min': 0})
            break

        t1 = time.perf_counter()
        new_max, new_min, worst = find_violations(A, out['x'], cand, delta)
        check_sec = time.perf_counter() - t1

        history.append({
            'round': round_no,
            'n_rows': n_rows,
            'status': out['status'],
            'simplex_iterations': out['simplex_iterations'],
            'ipm_iterations': out['ipm_iterations'],
            'solve_sec': out['solve_sec'],
            'check_sec': round(check_sec, 3),
            'max_violation_gy': round(float(worst) * n_fractions, 4),   # toplam doz
            'added_max': len(new_max),
            'added_min': len(new_min),
        })
        if worst <= delta:
            converged = True
            break

        # Yeni satırları ekle (dual simplex bir sonraki turda önceki çözümden devam eder)
        if len(new_max):
            rows, upper = model.voxel_max_rows(patient, A, cand['max_voxels'][new_max],
                                               cand['limits'], n_ptv)
            model.add_rows(h, rows, np.full(len(new_max), -np.inf), upper)
            cand['in_max'][new_max] = True
        if len(new_min):
            rows, lower = model.ptv_min_rows(patient, A, ptv_idx, new_min)
            model.add_rows(h, rows, lower, np.full(len(new_min), np.inf))
            cand['in_min'][new_min] = True
        n_rows += len(new_max) + len(new_min)
    loop_sec = time.perf_counter() - t_loop

    if timed_out:
        status = 'Time limit reached (süre bütçesi aşıldı, yakınsamadı)'
    elif converged:
        status = out['status']
    else:
        status = f"{out['status']} (δ'ya ulaşmadı)"
    return {
        'x': out['x'],
        'status': status,
        'objective': out['objective'],
        'converged': converged,
        'timed_out': timed_out,
        'solve_sec': round(loop_sec, 1),             # bütün turlar: çözümler + kontroller + eklemeler
        'preprocess_sec': round(preprocess_sec, 1),
        'n_rounds': len(history),
        'n_constraints': n_rows,
        'n_variables': len(cost),
        'n_candidates': int(len(cand['max_voxels']) + n_ptv + n_avg),
        'n_initial_constraints': lp.rows.shape[0],
        'simplex_iterations': int(sum(r['simplex_iterations'] for r in history)),
        'ipm_iterations': int(sum(r['ipm_iterations'] for r in history)),
        'final_max_violation_gy': history[-1]['max_violation_gy'] if history else None,
        'solver': solver,
        'formulation': 'r0',
        'warm_start': warm_start,
        'init': init,
        'params': params,
        'history': history,
    }
