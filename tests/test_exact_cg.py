"""
KF (methods/exact_cg.py) için yerel test: sahte hasta, PortPy gerekmez.

Kontroller:
1. KF yakınsıyor ve sonucu, bütün LP'yi TAM matrisle kurup çözmekle aynı amaç değerini veriyor (kesinlik).
2. Her turun alt sınırı gerçek optimumdan büyük değil ve turlar boyunca azalmıyor.
3. Son plan gerçek dozda bütün üst sınırları δ içinde sağlıyor.
4. Kırpılmış matrisle çözülen R gerçek dozda sınırı aşıyor (yani test anlamlı: kırpma bir şey değiştiriyor).
5. model.set_time_limit sınırı çözüm başına veriyor (HiGHS'ın birikimli sayacına rağmen).
6. Süre dolunca KF son tamamlanan turun planını döndürüyor (yarım planı değil).
7. Kesintiden sonra KF kayıt dosyasından devam ediyor ve aynı optimuma varıyor.

Çalıştırma (proje klasöründe):  python tests/test_exact_cg.py
Gerekenler: numpy, scipy, highspy (Colab'daki sürüm: 1.15.1).
"""
import os
import sys
import types

import numpy as np
import scipy.sparse as sp

# src/ modüllerini bul; dataset.py PortPy'yi import ediyor, yerelde yok → boş bir yer tutucu koy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
if 'portpy' not in sys.modules:
    portpy = types.ModuleType('portpy')
    portpy.photon = types.ModuleType('portpy.photon')
    sys.modules['portpy'] = portpy
    sys.modules['portpy.photon'] = portpy.photon

import config            # noqa: E402
import model             # noqa: E402
from methods import exact_cg  # noqa: E402


# ---------------------------------------------------------------------------
# Sahte hasta: 1 boyutlu "vücut", ortada tümör, yanında omurilik
# ---------------------------------------------------------------------------
class FakeInf:
    def __init__(self, structures, volumes):
        self.structures, self.volumes = structures, volumes

    def get_opt_voxels_idx(self, name):
        return self.structures[name]

    def get_opt_voxels_volume_cc(self, name):
        return self.volumes[self.structures[name]]

    def get_fraction_of_vol_in_calc_box(self, name):
        return 1.0


class FakeStructs:
    def __init__(self, names):
        self.names = names

    def get_structures(self):
        return self.names


class FakeCC:
    def __init__(self, rules):
        self.clinical_criteria_dict = {'criteria': rules}

    def get_prescription(self):
        return 60.0

    def get_num_of_fractions(self):
        return 30


class FakePatient:
    def __init__(self, A_clip, A_full, inf, structs, cc):
        self.A, self.A_full, self.inf, self.structs, self.cc = A_clip, A_full, inf, structs, cc
        self.num_fractions = cc.get_num_of_fractions()


def make_patient(n_voxels=300, n_beamlets=24, clip_ratio=0.2, seed=0):
    """
    Dozu Gauss biçimli beamlet'ler + geniş saçılma. Kırpma eşiği bilerek büyük (en büyük değerin
    %20'si; PortPy'de %1): küçük problemde de kırpma hatası belirgin olsun.
    """
    rng = np.random.default_rng(seed)
    pos = np.linspace(0, 1, n_voxels)
    centers = np.linspace(0.25, 0.75, n_beamlets)
    A_full = (np.exp(-((pos[:, None] - centers[None, :]) / 0.03) ** 2)
              + 0.15 * np.exp(-np.abs(pos[:, None] - centers[None, :]) / 0.15))
    A_full *= rng.uniform(0.8, 1.2, size=A_full.shape) * 0.1      # seans başına ~Gy ölçeği
    A_clip = np.where(A_full >= clip_ratio * A_full.max(), A_full, 0.0)

    structures = {
        'BODY': np.arange(n_voxels),
        'PTV': np.flatnonzero((pos > 0.40) & (pos < 0.60)),
        'CORD': np.flatnonzero((pos > 0.64) & (pos < 0.72)),
    }
    rules = [
        {'type': 'max_dose', 'parameters': {'structure_name': 'PTV'}, 'constraints': {'limit_dose_gy': 69}},
        {'type': 'max_dose', 'parameters': {'structure_name': 'CORD'}, 'constraints': {'limit_dose_gy': 50}},
        {'type': 'max_dose', 'parameters': {'structure_name': 'BODY'}, 'constraints': {'limit_dose_gy': 66}},
        {'type': 'mean_dose', 'parameters': {'structure_name': 'CORD'}, 'constraints': {'limit_dose_gy': 30}},
    ]
    inf = FakeInf(structures, rng.uniform(0.9, 1.1, n_voxels))
    return FakePatient(sp.csr_matrix(A_clip), A_full, inf, FakeStructs(list(structures)), FakeCC(rules))


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def solve_quiet(lp, solver='ipm'):
    h = model.create_highs(lp, solver)
    h.setOptionValue('output_flag', False)
    return model.run(h, lp.n_beamlets)


def max_full_excess(patient, x):
    """Gerçek dozda (toplam Gy) en büyük üst sınır aşımı."""
    import criteria
    limits = criteria.voxel_max_limits(patient, criteria.read_criteria(patient))
    dose = patient.A_full @ x * patient.num_fractions
    return float(np.max(dose - limits))


def run_checks(add_rule):
    patient = make_patient()
    import criteria
    crit = criteria.read_criteria(patient)

    # Referans: bütün LP tam matrisle (gerçek optimum) ve kırpılmış matrisle (R)
    exact = solve_quiet(model.build_r0(patient, sp.csr_matrix(patient.A_full), crit))
    r = solve_quiet(model.build_r0(patient, patient.A, crit))
    assert exact['status'] == 'Optimal' and r['status'] == 'Optimal'
    r_excess = max_full_excess(patient, r['x'])
    assert r_excess > 1.0, f'Test anlamsız: R gerçek dozda aşmıyor ({r_excess:.2f} Gy)'

    # KF (çözücü günlüğünü kapat)
    original = model.create_highs

    def quiet_create(lp, solver):
        h = original(lp, solver)
        h.setOptionValue('output_flag', False)
        return h
    model.create_highs = quiet_create
    try:
        result = exact_cg.solve(patient, {'add_rule': add_rule})
    finally:
        model.create_highs = original

    # 1. Kesinlik
    assert result['converged'], result['status']
    rel_gap = abs(result['objective'] - exact['objective']) / abs(exact['objective'])
    assert rel_gap < 1e-6, f"KF amacı {result['objective']} ≠ tam LP {exact['objective']}"
    # 2. Alt sınırlar ve üst sınırlar
    lbs = np.array(result['lower_bounds'])
    assert np.all(lbs <= exact['objective'] * (1 + 1e-7) + 1e-9), 'Alt sınır gerçek optimumu aşıyor'
    assert np.all(np.diff(lbs) >= -1e-7 * abs(exact['objective'])), 'Alt sınır turlar boyunca azaldı'
    ubs = np.array(result['upper_bounds'])
    assert np.all(ubs >= exact['objective'] * (1 - 1e-7) - 1e-9), 'Üst sınır gerçek optimumun altında'
    assert abs(result['best_upper_bound'] - exact['objective']) / abs(exact['objective']) < 1e-4, \
        'Yakınsayınca üst sınır optimuma inmeli'
    # 2b. solve_direct (bütün LP tam matrisle) aynı optimumu vermeli
    model.create_highs = quiet_create
    try:
        direct = exact_cg.solve_direct(patient, {})
    finally:
        model.create_highs = original
    assert abs(direct['objective'] - exact['objective']) / abs(exact['objective']) < 1e-7
    # 3. Gerçek dozda fizibilite
    excess = max_full_excess(patient, result['x'])
    assert excess <= config.K_DELTA_GY + 1e-6, f'Son plan gerçek dozda {excess:.4f} Gy aşıyor'

    first = result['history'][0]
    print(f"[{add_rule}] tur {result['n_rounds']}, eklenen tam satır {result['n_full_max_rows']}, "
          f"amaç {result['objective']:.6f} (tam LP {exact['objective']:.6f}, R {r['objective']:.6f}), "
          f"R gerçek aşım {r_excess:.1f} Gy → KF {excess:.4f} Gy, "
          f"ilk taban geçerli: {first.get('basis_valid')}, "
          f"açık % (tur tur): {[h.get('gap_pct') for h in result['history']]}, "
          f"simplex iterasyonları (tur 2+): {[h['simplex_iterations'] for h in result['history'][1:]]}")
    return result


def check_time_limit_is_per_solve():
    """
    5. set_time_limit "bu çözüm için kalan süre" demeli.

    HiGHS'ın time_limit'i nesnenin ömrü boyunca birikimli sayılıyor. Aynı nesne önceden toplam
    ~1,5 sn çözdüyse ve biz "1 sn daha" dersek, düzeltmeden önce çözüm hiç çalışmadan
    "Time limit reached" dönüyordu (8 Aralık 2026: LP3 KF, LP165 K).
    """
    import criteria
    patient = make_patient()
    lp = model.build_r0(patient, patient.A, criteria.read_criteria(patient))
    h = model.create_highs(lp, 'ipm')
    h.setOptionValue('output_flag', False)
    for _ in range(2000):                      # birikimli süre 1 sn'yi geçene kadar tekrar çöz
        h.clearSolver()
        h.run()
        if h.getRunTime() > 1.5:
            break
    assert h.getRunTime() > 1.5, 'Test kurulamadı: birikimli süre 1,5 sn olmadı'
    h.clearSolver()
    model.set_time_limit(h, 1.0)               # bu çözüm için 1 sn (küçük LP'ye fazlasıyla yeter)
    out = model.run(h, lp.n_beamlets)
    assert out['status'] == 'Optimal', f"Süre sınırı birikimli sayıldı: {out['status']}"
    print(f"[süre] birikimli {h.getRunTime():.2f} sn sonrası 1 sn'lik sınırla çözüm: {out['status']}")


def check_timeout_returns_last_completed_round():
    """
    6. Süre dolunca KF yarım kalan turun planını DEĞİL, son tamamlanan (Optimal) turun planını döndürmeli.

    Yarıda kesilen dual simplex planı anlamsız (LP3: PTV max 984 Gy). 2. çözümü yapay olarak
    "Time limit reached" sayıp kontrol ediyoruz.
    """
    patient = make_patient()
    original_run, original_create = model.run, model.create_highs
    outputs = []

    def fake_run(h, n_beamlets):
        out = original_run(h, n_beamlets)
        if outputs:                                # 2. çözüm: zaman aşımı gibi davran
            out = dict(out, status='Time limit reached', x=out['x'] * 0 + 999.0, objective=-1.0)
        outputs.append(out)
        return out

    def quiet_create(lp, solver):
        h = original_create(lp, solver)
        h.setOptionValue('output_flag', False)
        return h

    model.run, model.create_highs = fake_run, quiet_create
    try:
        result = exact_cg.solve(patient, {'add_rule': 'cluster'})
    finally:
        model.run, model.create_highs = original_run, original_create

    assert result['timed_out'] and not result['converged'], result['status']
    assert np.array_equal(result['x'], outputs[0]['x']), 'Yarım turun planı döndürüldü'
    assert result['objective'] == outputs[0]['objective'], 'Yarım turun amacı döndürüldü'
    assert result['plan_round'] == 1
    print(f"[zaman aşımı] döndürülen plan: tur {result['plan_round']} (son tamamlanan), "
          f"amaç {result['objective']:.6f}")


def check_resume_from_checkpoint():
    """
    7. Oturum koparsa KF kayıt dosyasından devam etmeli ve kesintisiz koşuyla aynı optimuma varmalı.

    Kesinti taklidi: önce en fazla 2 tur (yarıda bırakılmış gibi), sonra aynı kayıt dosyasıyla yeniden.
    """
    import tempfile
    patient = make_patient()
    original_create = model.create_highs

    def quiet_create(lp, solver):
        h = original_create(lp, solver)
        h.setOptionValue('output_flag', False)
        return h

    model.create_highs = quiet_create
    try:
        full = exact_cg.solve(patient, {'add_rule': 'cluster'})          # kesintisiz
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'kf_kayit.npz')
            part = exact_cg.solve(patient, {'add_rule': 'cluster', 'max_rounds': 2, 'checkpoint_path': path})
            assert os.path.exists(path) and not part['converged']
            resumed = exact_cg.solve(patient, {'add_rule': 'cluster', 'checkpoint_path': path})
    finally:
        model.create_highs = original_create

    assert resumed['converged'], resumed['status']
    assert resumed['resumed_from_round'] == 3
    assert [r['round'] for r in resumed['history']] == list(range(1, resumed['n_rounds'] + 1))
    assert abs(resumed['objective'] - full['objective']) / abs(full['objective']) < 1e-7, \
        f"devam eden {resumed['objective']} ≠ kesintisiz {full['objective']}"
    assert resumed['solve_sec'] >= part['solve_sec']               # önceki oturumun süresi dahil
    print(f"[devam] 2 tur sonra kesildi, tur {resumed['resumed_from_round']}'ten devam; toplam "
          f"{resumed['n_rounds']} tur (kesintisiz {full['n_rounds']}), amaç {resumed['objective']:.6f} = "
          f"{full['objective']:.6f}")


if __name__ == '__main__':
    for rule in ('cluster', 'all'):
        run_checks(rule)
    check_time_limit_is_per_solve()
    check_timeout_returns_last_completed_round()
    check_resume_from_checkpoint()
    print('Bütün kontroller geçti.')
