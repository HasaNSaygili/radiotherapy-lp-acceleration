"""
LP'yi kurma ve çözme (highspy). Model (§3), seans başına doz:

    min   ā_BODY · x  +  λ · Σ_{i∈PTV} w_i s_i
    k.a.  a_i · x + s_i ≥ p        i ∈ PTV                   (tümör alt sınırı, yumuşak)
          a_i · x ≤ u_i            i: sınırı olan voxel'ler  (organ ve PTV üst sınırları, sert)
          ā_o · x ≤ m_o            o: ortalama sınırı olan organlar
          x ≥ 0,  s ≥ 0

    x: beamlet yoğunlukları, s: PTV voxel'inin reçeteden eksik kalan dozu,
    ā_o: o organdaki satırların hacim ağırlıklı ortalaması, w_i: PTV hacim ağırlığı.

İki kuruluş (aynı optimumu verir, boyutları farklı):
- 'r0'   : Ortalamalar önceden hesaplanmış tek satır, d = A x ara değişkeni yok
           (R0; Ungun 2019 "voxel collapse"). Sadece sınırı olan voxel'ler satır olur.
- 'naive': d = A x ara değişkeni: her voxel için bir değişken ve bir eşitlik satırı
           (ön denemedeki CVXPY modelinin karşılığı). R0'ın kazancını ölçmek için.
"""
import time
from dataclasses import dataclass

import highspy
import numpy as np
import scipy.sparse as sp

import config
import criteria
import dataset


@dataclass
class LP:
    """highspy'a verilecek LP. Sütunlar = değişkenler, satırlar = kısıtlar."""
    cost: np.ndarray          # amaç katsayıları (sütun başına)
    col_lower: np.ndarray
    col_upper: np.ndarray
    rows: sp.csr_matrix       # kısıt matrisi
    row_lower: np.ndarray
    row_upper: np.ndarray
    n_beamlets: int           # ilk n_beamlets sütun = x (plan)
    row_groups: dict          # satır türlerinin sayısı (rapor için)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _mean_row(patient, A, name):
    """
    Organın ortalama doz satırı: ā_o = Σ w_i a_i (hacim ağırlıklı).

    Neden işe yarıyor: ortalama doz = Σ w_i (a_i · x) = (Σ w_i a_i) · x. Yani binlerce
    satır yerine tek satır yeterli ve kayıpsız (R0'ın özü).
    """
    idx, weights = criteria.structure_weights(patient, name)
    return A[idx].T @ weights    # uzunluğu beamlet sayısı olan vektör


def _zeros(n_rows, n_cols):
    """Boş (hepsi sıfır) seyrek blok: bir kısıtın ilgilenmediği değişkenler için."""
    return sp.csr_matrix((n_rows, n_cols))


def _stack(blocks, n_cols):
    """Satır bloklarını alt alta koyar; liste boşsa 0 satırlı matris döndürür."""
    return sp.vstack(blocks, format='csr') if blocks else _zeros(0, n_cols)


# ---------------------------------------------------------------------------
# R0 parçaları: R0 bütün satırları bir kerede kullanır, K (kısıt üretimi) bir kısmıyla
# başlayıp turlarda ekler. İkisi de aynı parçalardan kurulsun ki aynı LP'yi çözsünler.
# Hepsinde sütunlar: [x (beamlet) | s (PTV eksikleri)]
# ---------------------------------------------------------------------------
def objective(patient, A):
    """
    Amaç katsayıları ve PTV voxel'leri.
    Amaç = vücut ortalama dozu (x'in katsayıları) + λ · ağırlıklı PTV eksiği (s'nin katsayıları).
    """
    ptv_idx, ptv_weights = criteria.structure_weights(patient, config.PTV)
    cost = np.concatenate([_mean_row(patient, A, config.BODY), config.LAMBDA_PTV * ptv_weights])
    return cost, ptv_idx


def ptv_min_rows(patient, A, ptv_idx, positions):
    """
    PTV alt sınırı satırları: a_i · x + s_i ≥ reçete / seans.
    positions: PTV içindeki sıra numaraları (0..n_ptv-1); her satır kendi s_i'sini görür.
    Döndürür: (satırlar, alt sınırlar)
    """
    n_ptv = len(ptv_idx)
    slack = sp.csr_matrix((np.ones(len(positions)), (np.arange(len(positions)), positions)),
                          shape=(len(positions), n_ptv))
    rows = sp.hstack([A[ptv_idx[positions]], slack], format='csr')
    lower = np.full(len(positions), criteria.prescription_gy(patient) / patient.num_fractions)
    return rows, lower


def voxel_max_rows(patient, A, voxels, limits, n_ptv):
    """
    Voxel üst sınırı satırları: a_i · x ≤ sınır / seans (s'ye dokunmaz).
    limits: criteria.voxel_max_limits (her voxel'in en sıkı sınırı, toplam Gy).
    Döndürür: (satırlar, üst sınırlar)
    """
    rows = sp.hstack([A[voxels], _zeros(len(voxels), n_ptv)], format='csr')
    return rows, limits[voxels] / patient.num_fractions


def mean_rows(patient, A, crit, n_ptv):
    """
    Ortalama sınırları: organ başına tek satır. Bütün organın ortalaması (PortPy tanımı):
    kutudaki ortalama × kutu oranı (criteria.calc_box_fraction).
    Döndürür: (satırlar, üst sınırlar)
    """
    blocks = [sp.hstack([sp.csr_matrix(criteria.calc_box_fraction(patient, item['structure'])
                                       * _mean_row(patient, A, item['structure'])),
                         _zeros(1, n_ptv)])
              for item in crit['mean']]
    upper = np.array([item['limit_gy'] / patient.num_fractions for item in crit['mean']])
    return _stack(blocks, A.shape[1] + n_ptv), upper


# ---------------------------------------------------------------------------
# R0 kuruluşu (asıl kullanılacak olan)
# ---------------------------------------------------------------------------
def build_r0(patient, A, crit):
    """
    Değişkenler: [x (beamlet) | s (PTV eksikleri)]
    Satırlar:    [PTV alt sınırı | voxel üst sınırları | organ ortalamaları]
    """
    A = sp.csr_matrix(A, dtype=np.float64)       # HiGHS double ister
    n_beamlets = A.shape[1]
    cost, ptv_idx = objective(patient, A)
    n_ptv = len(ptv_idx)
    n_cols = n_beamlets + n_ptv

    # 1) PTV alt sınırı: bütün PTV voxel'leri
    ptv_rows, ptv_lower = ptv_min_rows(patient, A, ptv_idx, np.arange(n_ptv))

    # 2) Voxel üst sınırları: sınırı olan her voxel için tek satır, en sıkı sınırla
    limits = criteria.voxel_max_limits(patient, crit)
    max_voxels = np.flatnonzero(np.isfinite(limits))
    max_rows, max_upper = voxel_max_rows(patient, A, max_voxels, limits, n_ptv)

    # 3) Ortalama sınırları
    avg_rows, avg_upper = mean_rows(patient, A, crit, n_ptv)

    n_max, n_mean = len(max_voxels), len(crit['mean'])
    return LP(
        cost=cost,
        col_lower=np.zeros(n_cols),
        col_upper=np.full(n_cols, np.inf),
        rows=sp.vstack([ptv_rows, max_rows, avg_rows], format='csr'),
        row_lower=np.concatenate([ptv_lower, np.full(n_max, -np.inf), np.full(n_mean, -np.inf)]),
        row_upper=np.concatenate([np.full(n_ptv, np.inf), max_upper, avg_upper]),
        n_beamlets=n_beamlets,
        row_groups={
            'ptv_min': n_ptv,
            'voxel_max': n_max,
            # Sıfır satırlı voxel'lerin kısıtı "0 ≤ sınır": hep doğru, HiGHS bunları siler
            'voxel_max_zero_rows': int(dataset.zero_row_mask(A[max_voxels]).sum()),
            'mean': n_mean,
        },
    )


# ---------------------------------------------------------------------------
# M3 kuruluşu: seyrek + düşük rank (CompressRTP)
# ---------------------------------------------------------------------------
def build_m3(patient, A, crit, H, W):
    """
    R0 + kırpılan küçük değerlerin düşük rank özeti. Model dozu: S·x + H·z, z = W·x.

    Değişkenler: [x (beamlet) | s (PTV eksikleri) | z (r desen şiddeti, serbest işaretli)]
    Satırlar:    [PTV alt | voxel üst | ortalamalar | z − W·x = 0 (r satır)]
    S = A (kırpılmış matris; PortPy'nin kırpma eşiği CompressRTP'nin %1 eşiğiyle aynı, §4).
    H: voxel × r (her voxel'in desenlerden aldığı), W: r × beamlet (desenler).

    Her kısıt satırı R0'daki satırın aynısı + H'nin o satırı (z sütunlarında). Amaç da modelin
    dozuyla: vücut ortalaması = ā_S·x + ā_H·z.
    """
    A = sp.csr_matrix(A, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    n_beamlets, rank = A.shape[1], W.shape[0]

    # R0 parçaları ([x | s] sütunları)
    lp = build_r0(patient, A, crit)
    ptv_idx = patient.inf.get_opt_voxels_idx(config.PTV)
    limits = criteria.voxel_max_limits(patient, crit)
    max_voxels = np.flatnonzero(np.isfinite(limits))

    # Her satırın z katsayıları: PTV alt → H[ptv], voxel üst → H[max], ortalama → kutu·w·H[organ]
    mean_h = []
    for item in crit['mean']:
        idx, weights = criteria.structure_weights(patient, item['structure'])
        box = criteria.calc_box_fraction(patient, item['structure'])
        mean_h.append(box * (weights @ H[idx]))            # organın ortalama desen katsayıları
    z_block = np.vstack([H[ptv_idx], H[max_voxels]] + [row[None, :] for row in mean_h])
    rows = sp.hstack([lp.rows, sp.csr_matrix(z_block)], format='csr')

    # z = W·x bağlantısı: −W·x + z = 0
    n_ptv = len(ptv_idx)
    link = sp.hstack([sp.csr_matrix(-W), _zeros(rank, n_ptv), sp.identity(rank, format='csr')],
                     format='csr')

    # Amaç: vücut ortalaması model dozuyla (z'nin katsayısı = vücut ağırlıkları · H)
    body_idx, body_weights = criteria.structure_weights(patient, config.BODY)
    cost = np.concatenate([lp.cost, body_weights @ H[body_idx]])

    n_rows = rows.shape[0]
    return LP(
        cost=cost,
        col_lower=np.concatenate([lp.col_lower, np.full(rank, -np.inf)]),   # z serbest işaretli
        col_upper=np.concatenate([lp.col_upper, np.full(rank, np.inf)]),
        rows=sp.vstack([rows, link], format='csr'),
        row_lower=np.concatenate([lp.row_lower, np.zeros(rank)]),
        row_upper=np.concatenate([lp.row_upper, np.zeros(rank)]),
        n_beamlets=n_beamlets,
        row_groups=dict(lp.row_groups, link=rank),
    )


# ---------------------------------------------------------------------------
# Naif kuruluş (sadece R0'ın kazancını ölçmek için)
# ---------------------------------------------------------------------------
def build_naive(patient, A, crit):
    """
    Değişkenler: [x (beamlet) | s (PTV eksikleri) | d (her voxel'in dozu)]
    Satırlar:    [d − A x = 0 (her voxel) | d_i + s_i ≥ p (PTV) | w · d_o ≤ m (ortalamalar)]
    Üst sınırlar satır değil, d'nin değişken sınırı olarak yazılır.
    """
    n_fractions = patient.num_fractions
    A = sp.csr_matrix(A, dtype=np.float64)
    n_voxels, n_beamlets = A.shape
    ptv_idx, ptv_weights = criteria.structure_weights(patient, config.PTV)
    body_idx, body_weights = criteria.structure_weights(patient, config.BODY)
    n_ptv = len(ptv_idx)
    d_start = n_beamlets + n_ptv           # d değişkenlerinin ilk sütunu
    n_cols = d_start + n_voxels

    # Amaç: λ · PTV eksiği (s) + vücut ortalaması (d üzerinden)
    cost = np.zeros(n_cols)
    cost[n_beamlets:d_start] = config.LAMBDA_PTV * ptv_weights
    cost[d_start + body_idx] = body_weights

    # Değişken sınırları: x ≥ 0, s ≥ 0, 0 ≤ d ≤ voxel sınırı
    col_upper = np.full(n_cols, np.inf)
    col_upper[d_start:] = criteria.voxel_max_limits(patient, crit) / n_fractions

    # 1) d − A x = 0
    eq_rows = sp.hstack([-A, _zeros(n_voxels, n_ptv), sp.identity(n_voxels, format='csr')], format='csr')

    # 2) d_i + s_i ≥ p  (i ∈ PTV): pick_d, d içinden PTV voxel'lerini seçen 0/1 matrisi
    pick_d = sp.csr_matrix((np.ones(n_ptv), (np.arange(n_ptv), ptv_idx)), shape=(n_ptv, n_voxels))
    ptv_rows = sp.hstack([_zeros(n_ptv, n_beamlets), sp.identity(n_ptv, format='csr'), pick_d], format='csr')
    ptv_lower = np.full(n_ptv, criteria.prescription_gy(patient) / n_fractions)

    # 3) kutu oranı · w · d_o ≤ m  (bütün organın ortalaması, PortPy tanımı)
    mean_blocks = []
    for item in crit['mean']:
        idx, weights = criteria.structure_weights(patient, item['structure'])
        weights = criteria.calc_box_fraction(patient, item['structure']) * weights
        row_d = sp.csr_matrix((weights, (np.zeros(len(idx), dtype=int), idx)), shape=(1, n_voxels))
        mean_blocks.append(sp.hstack([_zeros(1, d_start), row_d]))
    mean_rows = _stack(mean_blocks, n_cols)
    mean_upper = np.array([item['limit_gy'] / n_fractions for item in crit['mean']])

    n_mean = len(crit['mean'])
    return LP(
        cost=cost,
        col_lower=np.zeros(n_cols),
        col_upper=col_upper,
        rows=sp.vstack([eq_rows, ptv_rows, mean_rows], format='csr'),
        row_lower=np.concatenate([np.zeros(n_voxels), ptv_lower, np.full(n_mean, -np.inf)]),
        row_upper=np.concatenate([np.zeros(n_voxels), np.full(n_ptv, np.inf), mean_upper]),
        n_beamlets=n_beamlets,
        row_groups={'d_equals_Ax': n_voxels, 'ptv_min': n_ptv, 'mean': n_mean},
    )


# ---------------------------------------------------------------------------
# HiGHS
# ---------------------------------------------------------------------------
def describe(lp):
    """LP'nin boyutu: değişken, kısıt ve sıfır olmayan katsayı sayısı."""
    return {
        'n_variables': len(lp.cost),
        'n_constraints': lp.rows.shape[0],
        'nnz': int(lp.rows.nnz),
        'row_groups': lp.row_groups,
    }


def create_highs(lp, solver):
    """
    HiGHS nesnesini kurar ve LP'yi içine yükler.

    solver: 'ipm' (iç nokta) ya da 'simplex' (dual simplex). Hangisinin kullanıldığı her
    koşuda kaydedilir (§6); K warm start için dual simplex'e mecbur.
    """
    h = highspy.Highs()
    h.setOptionValue('output_flag', True)          # çözücü günlüğü ekranda görünsün
    h.setOptionValue('solver', solver)
    if solver == 'simplex':
        h.setOptionValue('simplex_strategy', 1)    # 1 = dual simplex
    h.setOptionValue('threads', config.HIGHS_THREADS)
    for name, value in config.HIGHS_OPTIONS.items():
        h.setOptionValue(name, value)

    # HiGHS matrisi sütun sütun (CSC) bekliyor: start = her sütunun başladığı yer
    csc = lp.rows.tocsc()
    model = highspy.HighsLp()
    model.num_col_ = len(lp.cost)
    model.num_row_ = lp.rows.shape[0]
    model.col_cost_ = lp.cost
    model.col_lower_ = lp.col_lower
    model.col_upper_ = lp.col_upper
    model.row_lower_ = lp.row_lower
    model.row_upper_ = lp.row_upper
    model.a_matrix_.start_ = csc.indptr.astype(np.int32)
    model.a_matrix_.index_ = csc.indices.astype(np.int32)
    model.a_matrix_.value_ = csc.data.astype(np.float64)

    if h.passModel(model) == highspy.HighsStatus.kError:
        raise RuntimeError('HiGHS modeli kabul etmedi (boyutları kontrol et).')
    return h


def add_rows(h, rows, lower, upper):
    """
    Çözülmüş modele yeni kısıt satırları ekler (K'nin her turu).

    Neden HiGHS'ı yeniden kurmuyoruz: HiGHS son çözümün "tabanını" (basis) hatırlar. Satır
    eklenince eski çözüm sadece yeni kısıtları ihlal eder; dual simplex oradan devam eder
    (warm start) ve sıfırdan başlamaktan çok daha az iterasyonla yeni optimuma ulaşır.
    HiGHS satırları CSR biçiminde ister: starts = her satırın başladığı yer (son eleman hariç).
    """
    rows = sp.csr_matrix(rows, dtype=np.float64)
    status = h.addRows(rows.shape[0],
                       np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64),
                       rows.nnz, rows.indptr[:-1].astype(np.int32),
                       rows.indices.astype(np.int32), rows.data)
    if status == highspy.HighsStatus.kError:
        raise RuntimeError('HiGHS satırları kabul etmedi.')


def set_time_limit(h, seconds):
    """
    Bu HiGHS nesnesinin bir sonraki çözümü en fazla kaç saniye sürebilir (döngülü yöntemlerde kalan bütçe).

    Dikkat: HiGHS'ın time_limit'i çözüm başına değil, nesnenin ömrü boyunca BİRİKİMLİ sayılır
    (getRunTime). Aynı nesneyle tur tur çözen yöntemlerde (K, KF) sınırı "şimdiye kadarki süre +
    kalan" olarak vermezsek sonraki turlar sessizce kısa kesilir. 8 Aralık 2026'da bulundu
    (LP3 KF: 2. tura ~430 yerine ~176 sn; LP165 K: bütçe 3.600 yerine ~2.965 sn).
    """
    h.setOptionValue('time_limit', float(h.getRunTime() + max(seconds, 1.0)))


def is_timeout(status):
    """HiGHS durumu zaman sınırına çarpıldığını mı söylüyor? ('Time limit reached')"""
    return 'time limit' in str(status).lower()


def run(h, n_beamlets):
    """
    Çözer; plan x'i, süreyi ve çözücü bilgilerini döndürür.

    x'teki çok küçük negatif değerler (ör. -1e-12) çözücünün yuvarlama hatası; 0'a çekiyoruz.
    """
    t0 = time.perf_counter()
    h.run()
    solve_sec = time.perf_counter() - t0

    info = h.getInfo()
    col_value = np.asarray(h.getSolution().col_value)
    return {
        'x': np.maximum(col_value[:n_beamlets], 0),
        'status': h.modelStatusToString(h.getModelStatus()),   # 'Optimal' beklenir
        'objective': info.objective_function_value,
        'solve_sec': round(solve_sec, 1),
        'simplex_iterations': info.simplex_iteration_count,
        'ipm_iterations': info.ipm_iteration_count,
        'crossover_iterations': info.crossover_iteration_count,
    }
