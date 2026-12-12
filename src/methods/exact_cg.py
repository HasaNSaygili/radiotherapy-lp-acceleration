"""
KF — tam matris kâhinli kısıt üretimi (P1 pilotu, 8 Aralık 2026).

Sorun: R kırpılmış matrisle çözüyor; kırpılmış matris dozu ~%20 eksik gösterdiği için plan gerçek
dozda (tam matris) kuralları çiğniyor. Bütün LP'yi tam matrisle kurmak ise pahalı: 140 bin yoğun
satır (RMR bunu ~320 GB'lık HPC'de yaptı). M1 ihlalleri düzeltiyor ama garantisi yok.

Fikir: K'nin mekanizması (az kuralla başla, aşanları ekle), ama "aşıyor mu?" sorusu TAM matrisle
sorulur ve aşan voxel'in kuralı TAM satırla eklenir.
    1. Ana model: amaç, PTV alt sınırları ve ortalamalar TAM matrisle; voxel üst sınırları kırpılmış.
    2. Çöz (ilk çözüm iç nokta, R ile aynı; sonraki turlar dual simplex, önceki tabandan devam).
    3. Planın gerçek dozu: tek çarpım A_full @ x (LP3'te ~4 sn).
    4. Gerçek dozda üst sınırı δ'dan fazla aşan voxel'lerin TAM satırlarını ekle.
    5. Aşan kalmayınca dur.

Neden sonuç kesin ve her tur bir alt sınır:
    Kırpma sadece pozitif değerleri siliyor → her voxel'de kırpılmış satır ≤ tam satır. x ≥ 0 olduğu
    için "kırpılmış doz ≤ sınır" kuralı "gerçek doz ≤ sınır" kuralından GEVŞEK. Yani ana model,
    gerçek problemin gevşetilmiş hali: gerçek problemin her çözümü ana modelin de çözümü.
    → Ana modelin optimum değeri ≤ gerçek optimum (her tur bir ALT SINIR).
    → Son turda plan gerçek dozda da kuralları sağlıyorsa, gerçek problemin hem çözümü hem optimumu.
    Dikkat: PTV alt sınırında durum tersine (kırpılmış satır DAHA SIKI). Bu yüzden PTV alt satırları
    ve amaç baştan tam matrisle; aksi halde alt sınır ve kesinlik bozulur.

Ekleme kuralı (params['add_rule']):
    'cluster': her kümeden (yapı, baskın beamlet) en çok aşan voxel (Fountain 2022, K ile aynı)
    'all'    : δ'dan fazla aşan bütün voxel'ler (az tur, çok satır)
"""
import json
import os
import time

import numpy as np
import scipy.sparse as sp

import config
import criteria
import model
from methods import constraint_gen


# ---------------------------------------------------------------------------
# Tam matristen satır kurma yardımcıları
# ---------------------------------------------------------------------------
def full_rows(A_full, voxels):
    """
    Tam matrisin seçilen satırları, HiGHS'ın istediği seyrek (CSR, float64) biçimde.
    A_full PortPy'de yoğun numpy dizisi; testte seyrek de olabilir, ikisi de çalışır.
    """
    block = A_full[voxels]
    if not sp.issparse(block):
        block = np.asarray(block, dtype=np.float64)
    return sp.csr_matrix(block, dtype=np.float64)


def full_mean_row(patient, A_full, name):
    """
    Yapının TAM matrisle ortalama doz satırı: Σ w_i a_i (hacim ağırlıklı).

    model._mean_row ile aynı hesap, ama A[idx] kopyası yerine A_fullᵀ · w: vücut neredeyse bütün
    voxel'leri kapsıyor; yoğun matristen kopya almak birkaç GB ek bellek demek.
    """
    idx, weights = criteria.structure_weights(patient, name)
    w = np.zeros(A_full.shape[0])
    w[idx] = weights
    return np.asarray(A_full.T @ w, dtype=np.float64).ravel()


def _build_master(patient, A, A_full, crit):
    """
    Başlangıç ana modeli. Sütunlar [x | s], satırlar [PTV alt (tam) | voxel üst (kırpılmış) | ortalama (tam)].
    Döndürür: (LP, ptv_idx, max_voxels, limits)
    """
    n_beamlets = A.shape[1]
    ptv_idx, ptv_weights = criteria.structure_weights(patient, config.PTV)
    n_ptv = len(ptv_idx)
    n_fr = patient.num_fractions

    # Amaç: gerçek vücut ortalaması + λ · PTV eksiği (R ile aynı amaç, tam matrisle)
    cost = np.concatenate([full_mean_row(patient, A_full, config.BODY), config.LAMBDA_PTV * ptv_weights])

    # 1) PTV alt sınırı: bütün PTV voxel'leri, TAM satır (kırpılmış satır burada daha sıkı olurdu)
    ptv_rows = sp.hstack([full_rows(A_full, ptv_idx), sp.identity(n_ptv, format='csr')], format='csr')
    ptv_lower = np.full(n_ptv, criteria.prescription_gy(patient) / n_fr)

    # 2) Voxel üst sınırları: R0 ile aynı, kırpılmış satırlar (gevşek; turlarda tam satırlar eklenecek)
    limits = criteria.voxel_max_limits(patient, crit)
    max_voxels = np.flatnonzero(np.isfinite(limits))
    max_rows, max_upper = model.voxel_max_rows(patient, A, max_voxels, limits, n_ptv)

    # 3) Ortalama sınırları: organ başına tek TAM satır (bütün organ, PortPy tanımı)
    mean_blocks = [sp.hstack([sp.csr_matrix(criteria.calc_box_fraction(patient, item['structure'])
                                            * full_mean_row(patient, A_full, item['structure'])),
                              model._zeros(1, n_ptv)])
                   for item in crit['mean']]
    mean_rows = model._stack(mean_blocks, n_beamlets + n_ptv)
    mean_upper = np.array([item['limit_gy'] / n_fr for item in crit['mean']])

    n_max, n_mean = len(max_voxels), mean_rows.shape[0]
    lp = model.LP(
        cost=cost,
        col_lower=np.zeros(n_beamlets + n_ptv),
        col_upper=np.full(n_beamlets + n_ptv, np.inf),
        rows=sp.vstack([ptv_rows, max_rows, mean_rows], format='csr'),
        row_lower=np.concatenate([ptv_lower, np.full(n_max + n_mean, -np.inf)]),
        row_upper=np.concatenate([np.full(n_ptv, np.inf), max_upper, mean_upper]),
        n_beamlets=n_beamlets,
        row_groups={'ptv_min_full': n_ptv, 'voxel_max_clipped': n_max, 'mean_full': n_mean},
    )
    return lp, ptv_idx, max_voxels, limits


# ---------------------------------------------------------------------------
# Kâhin: gerçek dozda kim aşıyor?
# ---------------------------------------------------------------------------
def find_full_violations(dose, max_voxels, upper, has_full_row, groups, delta, add_rule):
    """
    Gerçek doza (tam matris, seans başına) bakıp eklenecek voxel'leri seçer.

    upper:        her max_voxels elemanının seans başına sınırı
    has_full_row: tam satırı zaten modelde olanlar (tekrar eklenmez)
    Döndürür: (eklenecek konumlar (max_voxels içinde), en büyük aşım, aşan voxel sayısı) — seans başına.
    En büyük aşım BÜTÜN voxel'lerde ölçülür (tam satırı olanlar dahil): durma kararı gerçek
    problemin bütün kurallarına bakar.
    """
    over = dose[max_voxels] - upper
    worst = float(over.max(initial=-np.inf))
    n_violating = int((over > delta).sum())

    candidates = np.flatnonzero((over > delta) & ~has_full_row)
    if add_rule == 'cluster':
        candidates = candidates[constraint_gen.best_per_group(groups[candidates], over[candidates])]
    elif add_rule != 'all':
        raise ValueError(f"Bilinmeyen ekleme kuralı: {add_rule} ('cluster' ya da 'all')")
    return candidates, worst, n_violating


def scaled_upper_bound(cost, n_beamlets, dose, x, max_voxels, upper, ptv_idx, prescription):
    """
    Turun planını gerçek dozda kurallara uyacak kadar küçültüp (t · x, 0 < t ≤ 1) gerçek amaç değerini
    hesaplar → gerçek optimum için ÜST SINIR (rapor önerisi, 8 Aralık).

    Neden geçerli: bütün sert kurallar "doz ≤ sınır" biçiminde ve doz x ile doğrusal; x'i t ile
    çarpınca her voxel'in dozu da t ile çarpılır. t = en sıkı voxel'in sınır / doz oranı seçilince
    hiçbir voxel aşmaz; ortalama satırları ana modelde zaten tam ve sağlanıyor, küçülünce de sağlanır.
    PTV alt sınırı yumuşak: eksik s_i = max(0, reçete − t · doz_i), bedeli amaçta.
    Böylece her turda [alt sınır, üst sınır] aralığı: optimum bu aralıkta (sertifikalı açık).
    Döndürür: (üst sınır (seans başına), t)
    """
    d = dose[max_voxels]
    ratios = upper[d > 0] / d[d > 0]
    t = float(min(1.0, ratios.min(initial=np.inf)))
    deficit = np.maximum(prescription - t * dose[ptv_idx], 0.0)
    return float(t * (cost[:n_beamlets] @ x) + cost[n_beamlets:] @ deficit), t


# ---------------------------------------------------------------------------
# Kıyas noktası: bütün LP doğrudan tam matrisle (R_full)
# ---------------------------------------------------------------------------
def solve_direct(patient, params):
    """
    Bütün R0 LP'si TAM matrisle, tek seferde (R ile aynı kuruluş, sadece matris farklı).

    Neden: KF'nin "sınırlı bellek" gerekçesi ancak bu doğrudan yol Colab'da pahalıysa geçerli
    (rapordaki hakem itirazı). Ayrıca çözerse KF'nin sonucu için bağımsız bir kontrol: iki amaç
    değeri aynı olmalı. Bellek: LP3'te ~140 bin yoğun satır (~150 milyon sıfır olmayan değer);
    büyük hastalarda sığmayabilir — bu da bir sonuç.

    params: solver ('ipm' varsayılan), time_budget_sec (varsayılan config.METHOD_TIME_BUDGET_SEC)
    """
    solver = params.get('solver', 'ipm')
    budget = params.get('time_budget_sec', config.METHOD_TIME_BUDGET_SEC)

    t0 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    lp = model.build_r0(patient, sp.csr_matrix(patient.A_full), crit)   # build_r0 float64'e çevirir
    h = model.create_highs(lp, solver)
    model.set_time_limit(h, budget)
    preprocess_sec = time.perf_counter() - t0

    result = model.run(h, lp.n_beamlets)
    result.update(model.describe(lp))
    result.update({
        'preprocess_sec': round(preprocess_sec, 1),
        'n_rounds': 1,
        'solver': solver,
        'formulation': 'r0 (tam matris)',
        'params': params,
        'timed_out': model.is_timeout(result['status']),
    })
    return result


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------
def _switch_solver(h, solver):
    """İlk çözümden sonra algoritmayı değiştirir (iç nokta → dual simplex, tabandan devam)."""
    h.setOptionValue('solver', solver)
    if solver == 'simplex':
        h.setOptionValue('simplex_strategy', 1)    # 1 = dual simplex


# ---------------------------------------------------------------------------
# Kayıt noktası: büyük hastada KF saatler sürebilir; Colab kapanırsa turlar kaybolmasın
# ---------------------------------------------------------------------------
def _to_python(value):
    """json'un tanımadığı numpy sayılarını sade Python sayısına çevirir."""
    return value.item() if hasattr(value, 'item') else str(value)


def _save_checkpoint(path, has_full_row, history, lower_bounds, upper_bounds, elapsed_sec,
                     last_done, last_done_round):
    """
    Her turdan sonra: eklenen tam satırlar (max_voxels içindeki sıra numaraları), tur geçmişi,
    sınırlar, geçen süre ve son tamamlanan turun planı. Önce geçici dosyaya yazıp sonra adını
    değiştiriyoruz: yazma sırasında oturum koparsa eski kayıt bozulmadan kalır.
    """
    if not path:
        return
    state = {'history': history, 'lower_bounds': lower_bounds, 'upper_bounds': upper_bounds,
             'elapsed_sec': elapsed_sec, 'last_done_round': last_done_round,
             'last_objective': last_done['objective'] if last_done is not None else None}
    tmp = path + '.tmp.npz'
    np.savez(tmp, added=np.flatnonzero(has_full_row),
             last_x=last_done['x'] if last_done is not None else np.zeros(0),
             state=np.array(json.dumps(state, default=_to_python)))
    os.replace(tmp, path)


def _load_checkpoint(path):
    """Önceki oturumdan kalan KF kaydı; yoksa None."""
    if not path or not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as data:
        state = json.loads(str(data['state']))
        state['added'] = data['added']
        state['last_x'] = data['last_x'] if data['last_x'].size else None
    return state


def solve(patient, params):
    """
    params:
        add_rule:       'cluster' (varsayılan) ya da 'all'
        first_solver:   'ipm' (varsayılan; R ile aynı) ya da 'simplex'
        round_solver:   'simplex' (varsayılan; satır ekleyince dual simplex önceki tabandan devam eder)
                        ya da 'ipm' (her tur sıfırdan)
        max_rounds:     güvenlik sınırı (varsayılan config.K_MAX_ROUNDS)
        time_budget_sec: bütün turların süre sınırı (varsayılan config.METHOD_TIME_BUDGET_SEC)
        checkpoint_path: (isteğe bağlı) her turdan sonra yazılan kayıt dosyası (.npz). Dosya varsa
                        KF oradan devam eder: kayıtlı tam satırlar modele geri eklenir, tur numarası
                        ve süre kaldığı yerden sayılır. Devam eden ilk tur yine iç nokta (taban kayboldu).
    Tam matris yüklenmiş olmalı (dataset.load_full_matrix).

    Döndürür (ortak arayüz): {'x', 'solve_sec', 'preprocess_sec', 'n_constraints', 'n_rounds', ...}
        lower_bounds: her Optimal turun amaç değeri (gerçek optimum için alt sınır, seans başına)
        history:      tur tur satır sayısı, eklenen tam satır, en büyük gerçek aşım, iterasyonlar, süreler
    """
    add_rule = params.get('add_rule', 'cluster')
    first_solver = params.get('first_solver', 'ipm')
    round_solver = params.get('round_solver', 'simplex')
    max_rounds = params.get('max_rounds', config.K_MAX_ROUNDS)
    budget = params.get('time_budget_sec', config.METHOD_TIME_BUDGET_SEC)
    n_fr = patient.num_fractions
    delta = config.K_DELTA_GY / n_fr                         # seans başına tolerans (K ile aynı δ)

    # --- Ön işlem: ana model + kümeler
    t0 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    A = sp.csr_matrix(patient.A, dtype=np.float64)
    A_full = patient.A_full
    lp, ptv_idx, max_voxels, limits = _build_master(patient, A, A_full, crit)
    n_ptv = len(ptv_idx)
    upper = limits[max_voxels] / n_fr
    dominant, _ = constraint_gen.dominant_beamlets(A)
    owner = constraint_gen.owner_structure(patient, crit)
    groups = owner[max_voxels] * A.shape[1] + dominant[max_voxels]   # (yapı, baskın beamlet)
    has_full_row = np.zeros(len(max_voxels), dtype=bool)
    prescription = criteria.prescription_gy(patient) / n_fr
    h = model.create_highs(lp, first_solver)
    n_rows = lp.rows.shape[0]
    full_nnz = int(lp.rows[:n_ptv].nnz + lp.rows[n_ptv + len(max_voxels):].nnz)   # PTV + ortalama

    # --- Önceki oturumdan kayıt varsa: eklenmiş tam satırları geri koy, geçmişi ve süreyi devral
    checkpoint = params.get('checkpoint_path')
    state = _load_checkpoint(checkpoint)
    history, lower_bounds, upper_bounds = [], [], []
    last_done, last_done_round = None, 0     # son Optimal biten tur: süre dolarsa planı bu
    elapsed_before = 0.0                     # önceki oturumlarda turlara harcanan süre
    if state is not None:
        added = state['added']
        if len(added):
            voxels = max_voxels[added]
            rows = sp.hstack([full_rows(A_full, voxels), model._zeros(len(voxels), n_ptv)], format='csr')
            model.add_rows(h, rows, np.full(len(voxels), -np.inf), upper[added])
            has_full_row[added] = True
            n_rows += len(voxels)
            full_nnz += rows.nnz
        history, lower_bounds, upper_bounds = state['history'], state['lower_bounds'], state['upper_bounds']
        elapsed_before = state['elapsed_sec']
        if state['last_x'] is not None:
            last_done = {'x': state['last_x'], 'objective': state['last_objective']}
            last_done_round = state['last_done_round']
        print(f'KF kayıttan devam ediyor: {len(history)} tur yapılmış, {int(has_full_row.sum())} tam satır, '
              f'{elapsed_before:.0f} sn harcanmış.')
    first_round = len(history) + 1
    preprocess_sec = time.perf_counter() - t0

    def save():
        _save_checkpoint(checkpoint, has_full_row, history, lower_bounds, upper_bounds,
                         elapsed_before + time.perf_counter() - t_loop, last_done, last_done_round)

    # --- Turlar: çöz → gerçek dozu kontrol et → tam satır ekle
    t_loop = time.perf_counter()
    converged = timed_out = False
    out = None
    for round_no in range(first_round, max_rounds + 1):
        remaining = budget - elapsed_before - (time.perf_counter() - t_loop)
        if remaining <= 0:
            timed_out = True
            break
        if round_no == first_round + 1:
            _switch_solver(h, round_solver)
        if round_no > first_round and round_solver == 'ipm':
            h.clearSolver()                                  # iç nokta tabandan devam edemez
        model.set_time_limit(h, remaining)
        out = model.run(h, A.shape[1])
        row = {'round': round_no, 'n_rows': n_rows, 'status': out['status'],
               'solver': first_solver if round_no == first_round else round_solver,
               'simplex_iterations': out['simplex_iterations'], 'ipm_iterations': out['ipm_iterations'],
               'crossover_iterations': out['crossover_iterations'], 'solve_sec': out['solve_sec']}
        if round_no == first_round:
            row['basis_valid'] = bool(h.getInfo().basis_validity)   # simplex buradan devam edebilir mi?
            if state is not None:
                row['resumed'] = True                        # önceki oturumdan devam edilen ilk tur

        # Tur Optimal bitmediyse plan yarım: kontrol ve ekleme anlamsız (K'deki 20 Ekim düzeltmesi)
        if out['status'] != 'Optimal':
            timed_out = model.is_timeout(out['status'])
            history.append(row)
            save()
            break
        last_done, last_done_round = out, round_no
        lower_bounds.append(out['objective'])               # gevşetilmiş modelin optimumu ≤ gerçek optimum

        t1 = time.perf_counter()
        dose = np.asarray(A_full @ out['x'], dtype=np.float64).ravel()   # gerçek doz, seans başına
        new, worst, n_violating = find_full_violations(dose, max_voxels, upper, has_full_row,
                                                       groups, delta, add_rule)
        ub, scale = scaled_upper_bound(lp.cost, A.shape[1], dose, out['x'], max_voxels, upper,
                                       ptv_idx, prescription)
        upper_bounds.append(ub)
        row.update({'check_sec': round(time.perf_counter() - t1, 2),
                    'lower_bound': out['objective'],
                    'upper_bound': ub,
                    'scale': round(scale, 4),
                    'gap_pct': round(100 * (min(upper_bounds) - out['objective']) / abs(out['objective']), 4),
                    'max_violation_full_gy': round(worst * n_fr, 4),   # toplam doz
                    'violating_full': n_violating})
        if worst <= delta:
            converged = True
            row.update({'added': 0, 'added_nnz': 0, 'add_sec': 0.0})
            history.append(row)
            save()
            break

        # Aşanların TAM satırlarını ekle (kırpılmış satırları modelde kalır; tam satır daha sıkı, onları gereksiz kılar)
        t2 = time.perf_counter()
        voxels = max_voxels[new]
        rows = sp.hstack([full_rows(A_full, voxels), model._zeros(len(voxels), n_ptv)], format='csr')
        model.add_rows(h, rows, np.full(len(voxels), -np.inf), upper[new])
        has_full_row[new] = True
        n_rows += len(voxels)
        full_nnz += rows.nnz
        row.update({'added': len(voxels), 'added_nnz': int(rows.nnz),
                    'add_sec': round(time.perf_counter() - t2, 2)})
        history.append(row)
        save()                                               # bu tur kayda geçti; oturum koparsa buradan devam
    loop_sec = elapsed_before + time.perf_counter() - t_loop   # önceki oturumlar dahil

    if converged:
        status = 'Optimal (tam matrise göre kesin)'
    elif timed_out:
        status = 'Time limit reached (süre bütçesi aşıldı, yakınsamadı)'
    else:
        status = f"{out['status'] if out else 'çözülmedi'} (δ'ya ulaşmadı)"
    # Yarıda kesilen turun planı anlamsız (dual simplex ara noktası; LP3'te PTV max 984 Gy) →
    # son tamamlanan turun planı döndürülür (M1'deki kural gibi). Yakınsamadıysa bu plan
    # gerçek dozda hâlâ aşıyor ve amacı sadece bir ALT SINIR (gevşetilmiş modelin optimumu).
    return {
        'x': last_done['x'] if last_done is not None else None,
        'plan_round': last_done_round,                    # planın geldiği tur (0 = hiçbir tur bitmedi)
        'status': status,
        'objective': last_done['objective'] if last_done is not None else None,   # seans başına; yakınsadıysa kesin optimum
        'converged': converged,
        'timed_out': timed_out,
        'solve_sec': round(loop_sec, 1),                  # bütün turlar: çözümler + kontroller + eklemeler
        'preprocess_sec': round(preprocess_sec, 1),       # sadece son oturumun ön işlemi
        'resumed_from_round': first_round if state is not None else None,   # kayıttan devam edildiyse
        'n_rounds': len(history),
        'n_constraints': n_rows,
        'n_variables': len(lp.cost),
        'n_initial_constraints': lp.rows.shape[0],
        'n_full_max_rows': int(has_full_row.sum()),       # eklenen tam üst sınır satırları
        'full_rows_nnz': full_nnz,                        # modeldeki bütün tam satırların nnz'si
        'lower_bounds': lower_bounds,
        'best_lower_bound': max(lower_bounds) if lower_bounds else None,
        'upper_bounds': upper_bounds,
        'best_upper_bound': min(upper_bounds) if upper_bounds else None,   # küçültülmüş planın gerçek amacı
        'final_max_violation_gy': history[-1].get('max_violation_full_gy') if history else None,
        'simplex_iterations': int(sum(r['simplex_iterations'] for r in history)),
        'ipm_iterations': int(sum(r['ipm_iterations'] for r in history)),
        'solver': f'{first_solver} → {round_solver}',
        'formulation': 'r0 + tam satırlar',
        'add_rule': add_rule,
        'params': params,
        'history': history,
    }
