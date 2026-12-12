"""
Ana deney (H8; §6 protokolü, 17 Ekim 2026): 5 hasta × yöntemler × 3 tekrar.

Birim = (hasta, tekrar). Bir birimin BÜTÜN yöntemleri aynı Colab oturumunda (aynı makinede)
arka arkaya koşulur; hızlanma hep aynı oturumdaki R'ye oranla hesaplanır (makine hızı oranda
sadeleşir; "CPU + Yüksek RAM" her oturumda aynı işlemciyi vermiyor).

Kaldığı yerden devam (20 Ekim'de değişti; öncesinde yarım birim baştan koşuluyordu — büyük
hastalarda saatlerce iş tekrar ediliyordu):
- Bitmiş birim atlanır.
- Yarım kalmış birim yeni bir oturumda DEVAM eder: kaydı olan yöntemler korunur, yeni oturumda
  önce bir referans R (R_ipm_anchor) koşulur, sonra sadece eksik yöntemler. Her kayıt kendi
  oturum kimliğini taşır; hızlanma her yöntem için KENDİ oturumundaki R'ye göre hesaplanır
  (R_ipm ya da R_ipm_anchor) → oturum içi oran kuralı korunur.
- Değerlendirmesi yarım kalmış kayıtların değerlendirmesi tamamlanır (süre ölçümüne girmez).
- Süre bütçesi (config.METHOD_TIME_BUDGET_SEC, 1 saat): 1. tekrarda bütçeyi aşan yöntem o hastanın
  2. ve 3. tekrarında koşulmaz (zaten aşacağı belli); birim kaydına 'skipped_timeout' yazılır.
Oturum kimliği Colab'ın yerel diskinde (/content) tutulur: yeni çalışma zamanı = yeni kimlik.

Her birimin kaydı (sonuclar/deney/birimler.json): oturum kimliği, işlemci, kalibrasyon testi,
kod sürümü (src/ dosyalarının özeti), başlangıç/bitiş, hata veren yöntemler.
Yöntem sonuçları her zamanki yerde: sonuclar/ham/<hasta>/<kod>_calisma<tekrar>.*
"""
import datetime
import gc
import glob
import hashlib
import os
import time
import traceback
import uuid

import numpy as np
import scipy.sparse as sp

import config
import criteria
import dataset
import evaluate
import explore
import model
import selection
import storage
from methods import constraint_gen, correction, downsample, lowrank, reference

REPEATS = [1, 2, 3]
UNITS_FILE = os.path.join(config.RESULTS, 'deney', 'birimler.json')
SESSION_FILE = '/content/deney_oturum_kimligi.txt'   # Colab yerel diski: yeni çalışma zamanında silinir

# Yöntemler (kademe 1). Sıra: R_ipm önce (oturumun referansı).
#   (kayıt adı, modül, parametreler, hangi tekrarlarda)
# Tekrarlar sadece SÜRE ölçümünü sağlamlaştırır (plan/doz her tekrarda aynı). Bu yüzden:
# - R_naive_ipm (R0'ın kazancı) ve M3_r10: pahalı, LP3'te tek ölçüm yeterince bilgi verdi → 1. tekrar.
# - R_simplex, K, K_ptv (simplex tabanlı): büyük hastalarda süre bütçesini aşıyor, küçüklerde R'ye
#   göre farkları büyük → tek ölçüm yeterli → 1. tekrar (20 Ekim, Hasan; toplam süreyi ~yarıya indirir).
# - 2.–3. tekrarda sadece iç nokta tabanlı yöntemler: R_ipm, V1, M1, M3_r5.
METHODS = [
    ('R_ipm',       reference,      {'solver': 'ipm', 'formulation': 'r0'},     REPEATS),
    ('R_simplex',   reference,      {'solver': 'simplex', 'formulation': 'r0'}, [1]),
    ('R_naive_ipm', reference,      {'solver': 'ipm', 'formulation': 'naive'},  [1]),
    ('V1_k2',       downsample,     {'level': 2},                               REPEATS),
    ('V1_k3',       downsample,     {'level': 3},                               REPEATS),
    ('V1_k5',       downsample,     {'level': 5},                               REPEATS),
    ('V1_k10',      downsample,     {'level': 10},                              REPEATS),
    ('K',           constraint_gen, {},                                         [1]),
    ('K_ptv',       constraint_gen, {'init': 'clusters+ptv'},                   [1]),
    ('M1',          correction,     {'rounds': 3},                              REPEATS),
    ('M3_r5',       lowrank,        {'rank': 5, 'fresh_factors': True},         REPEATS),
    ('M3_r10',      lowrank,        {'rank': 10, 'fresh_factors': True},        [1]),
]


# ---------------------------------------------------------------------------
# Oturum, kod sürümü, kalibrasyon
# ---------------------------------------------------------------------------
def session_id():
    """Bu Colab çalışma zamanının kimliği. İlk çağrıda oluşturulur, çalışma zamanı boyunca aynı kalır."""
    if os.path.exists(SESSION_FILE):
        with open(SESSION_FILE) as f:
            return f.read().strip()
    new_id = datetime.datetime.now().strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:6]
    with open(SESSION_FILE, 'w') as f:
        f.write(new_id)
    return new_id


def code_version():
    """src/ altındaki bütün .py dosyalarının ortak özeti (SHA-256'nın ilk 12 hanesi).
    Birimler arasında kod değiştiyse kayıtta farklı görünür."""
    digest = hashlib.sha256()
    for path in sorted(glob.glob(os.path.join(config.PROJECT, 'src', '**', '*.py'), recursive=True)):
        with open(path, 'rb') as f:
            digest.update(f.read())
    return digest.hexdigest()[:12]


def calibrate():
    """
    Makine hızını ölçen sabit küçük test (~10 sn): yoğun matris çarpımı ve küçük bir LP (iç nokta).
    Oturumlar arasında makine hızının ne kadar değiştiğini görmek için; süreler bununla
    düzeltilmez, sadece kaydedilir.
    """
    rng = np.random.default_rng(config.SEED)
    matrix = rng.random((2000, 2000))
    matmul = []
    for _ in range(3):
        t0 = time.perf_counter()
        matrix @ matrix
        matmul.append(time.perf_counter() - t0)

    # Küçük sabit LP: min −1·x, k.a. A x ≤ 1, 0 ≤ x (A seyrek, pozitif) → sınırlı ve çözülebilir
    A = sp.random(1500, 3000, density=0.01, random_state=config.SEED, format='csr') + 0.0
    A.data = np.abs(A.data) + 0.1
    lp = model.LP(cost=-np.ones(3000), col_lower=np.zeros(3000), col_upper=np.full(3000, np.inf),
                  rows=A, row_lower=np.full(1500, -np.inf), row_upper=np.ones(1500),
                  n_beamlets=3000, row_groups={})
    h = model.create_highs(lp, 'ipm')
    h.setOptionValue('output_flag', False)
    lp_sec = model.run(h, 3000)['solve_sec']
    return {'matmul_sec': round(float(np.median(matmul)), 3), 'lp_ipm_sec': lp_sec}


# ---------------------------------------------------------------------------
# Birim planı ve durum dosyası
# ---------------------------------------------------------------------------
def selected_patients():
    """Sabitlenmiş seçim listesindeki hastalar (küçükten büyüğe, §4)."""
    return [item['patient'] for item in storage.read_json(selection.SELECTION_FILE)['selected']]


def plan():
    """
    Birimlerin sırası: önce bütün hastaların 1. tekrarı, sonra 2., sonra 3.
    Böylece her hastanın ilk sonuçları (S1, S2) erkenden elde olur; tekrarlar süre ölçümünü sağlamlaştırır.
    """
    return [(patient_id, repeat) for repeat in REPEATS for patient_id in selected_patients()]


def load_units():
    return storage.read_json(UNITS_FILE) if os.path.exists(UNITS_FILE) else {}


def _save_unit(key, info):
    units = load_units()
    units[key] = info
    storage.write_json(UNITS_FILE, units)


def unit_key(patient_id, repeat):
    return f'{patient_id}#{repeat}'


def progress():
    """Birim birim durum tablosu (notebook'ta göstermek için)."""
    units = load_units()
    rows = []
    for patient_id, repeat in plan():
        info = units.get(unit_key(patient_id, repeat), {})
        rows.append({'hasta': patient_id, 'tekrar': repeat, 'durum': info.get('state', 'bekliyor'),
                     'oturum sayısı': len(info.get('sessions', [])) or (1 if info.get('session') else 0),
                     'işlemci': info.get('machine', {}).get('cpu_model'),
                     'hata': ', '.join(info.get('failed', [])) or None,
                     'bütçe aşımı atlanan': ', '.join(info.get('skipped_timeout', [])) or None,
                     'süre dk': info.get('duration_min')})
    return rows


# ---------------------------------------------------------------------------
# Bir yöntem, bir birim
# ---------------------------------------------------------------------------
ANCHOR_PARAMS = {'solver': 'ipm', 'formulation': 'r0'}   # referans R: R_ipm'in aynısı


def anchor_code(session):
    """Devam oturumunun referans R kaydının adı, ör. 'R_ipm_anchor_6cfba2' (oturum başına ayrı)."""
    return f'R_ipm_anchor_{session[-6:]}'


def _record(patient_id, code, repeat):
    """Kayıt varsa sözlüğü, yoksa None."""
    if not storage.is_done(patient_id, code, repeat):
        return None
    return storage.load_run(patient_id, code, repeat)[0]


def exceeded_budget(record):
    """
    Kayıt süre bütçesini aşmış mı? Zaman aşımı işareti/durumu ya da toplam süre > bütçe.
    Toplam süre şartı 20 Ekim öncesi (3 saatlik sınırla koşulmuş) kayıtlara da aynı kuralı uygular.
    """
    if record is None:
        return False
    if record.get('timed_out') or model.is_timeout(record.get('status', '')):
        return True
    return record.get('preprocess_sec', 0) + record.get('solve_sec', 0) > config.METHOD_TIME_BUDGET_SEC


def _anchor_ready(patient_id, repeat, session):
    """Bu oturumda koşulmuş bir R var mı (R_ipm ya da bu oturumun referans R'si)?"""
    record = _record(patient_id, 'R_ipm', repeat)
    if record is not None and record.get('session_id') == session:
        return True
    return storage.is_done(patient_id, anchor_code(session), repeat)


def _ensure_evaluated(patient, crit, code, repeat):
    """
    Çözümü kayıtlı ama değerlendirmesi eksik/eski yöntemin değerlendirmesini tamamlar (oturum
    değerlendirme sırasında düştüyse). Süre ölçümüne girmez. Değerlendirme yapıldıysa True.
    """
    record, x = storage.load_run(patient.id, code, repeat)
    done = False
    if record.get('evaluation', {}).get('version') != evaluate.VERSION:
        model_patient = model_dose = None
        if 'n_model_voxels' in record:                             # V1: büyük kareleri yeniden kur
            model_patient, _, _ = downsample.coarse_patient(patient, record['level'])
        elif record.get('model_level'):                            # M3: modelin dozu (desenler saklı)
            model_dose = lowrank.model_dose(patient, x, record['rank'])
        evaluate.load_evaluated(patient, code, repeat, crit, model_patient=model_patient,
                                model_dose=model_dose)
        done = True
    if code == 'R_ipm' and repeat == 1 and 'calc_box_check' not in record:
        storage.add_to_run(patient.id, code, repeat, 'calc_box_check',
                           explore.calc_box_check(patient, x, crit))
        done = True
    return done


def run_method(patient, crit, code, module, params, repeat, session):
    """Bir yöntemi çözer, hemen kaydeder, değerlendirip kayda ekler."""
    result = module.solve(patient, params)
    result['session_id'] = session
    result['memory'] = explore.memory_gb()
    model_patient = result.get('_model_patient')                  # V1: büyük kareli hasta
    model_dose = result.get('_model_dose')                        # M3: modelin dozu
    storage.save_run(patient.id, code, repeat, result)

    report = evaluate.evaluate(patient, result['x'], crit, model_patient=model_patient,
                               model_dose=model_dose)
    storage.add_to_run(patient.id, code, repeat, 'evaluation', report)
    if code == 'R_ipm' and repeat == 1:                          # kutu varsayımı kontrolü (§12), hasta başına bir kez
        storage.add_to_run(patient.id, code, repeat, 'calc_box_check',
                           explore.calc_box_check(patient, result['x'], crit))
    del result, model_patient, model_dose, report
    gc.collect()


def _run_and_report(patient, crit, code, module, params, repeat, session, info, key):
    """Bir yöntemi koşar; hata verirse birim kaydına yazar ve devam eder."""
    t0 = time.time()
    try:
        run_method(patient, crit, code, module, params, repeat, session)
        print(f'  {code}: tamam ({time.time() - t0:.0f} sn)')
    except Exception as error:                                     # bir yöntem çökerse diğerleri devam etsin
        info['failed'].append(code)
        info.setdefault('errors', {})[code] = f'{type(error).__name__}: {error}\n{traceback.format_exc()[-1500:]}'
        _save_unit(key, info)
        print(f'  {code}: HATA — {type(error).__name__}: {error}')
        gc.collect()


def run_unit(patient_id, repeat, session):
    """
    Bir birimi (hasta, tekrar) koşar. Bitmişse atlar. Yarım kalmışsa (başka oturumda) DEVAM eder:
    kayıtlı yöntemler korunur, bu oturumda önce bir referans R koşulur, sonra sadece eksikler.
    Bir yöntem hata verirse kaydedilir ve sıradakine geçilir (birim 'hatalı bitti' olur).
    """
    key = unit_key(patient_id, repeat)
    previous = load_units().get(key, {})
    if previous.get('state') in ('done', 'done_with_errors'):
        print(f'{key}: bitmiş, atlandı.')
        return
    resumed = previous.get('state') == 'started' and previous.get('session') != session
    if resumed:
        print(f'{key}: başka oturumda yarım kalmış → kayıtlı yöntemler korunuyor, eksikler bu oturumda.')

    # Birim kaydı: her oturum ayrı satır (işlemci, kalibrasyon, kod sürümü) — devamda öncekiler korunur
    start = time.time()
    this_session = {'session': session, 'machine': storage.machine_info(), 'calibration': calibrate(),
                    'code_version': code_version(),
                    'started_at': datetime.datetime.now().isoformat(timespec='seconds')}
    sessions = previous.get('sessions') or ([{k: previous[k] for k in ('session', 'machine', 'calibration',
                                               'code_version', 'started_at') if k in previous}]
                                             if previous.get('session') else [])
    if not sessions or sessions[-1].get('session') != session:
        sessions.append(this_session)
    info = dict(previous, **this_session, state='started', sessions=sessions, failed=[],
                skipped_timeout=previous.get('skipped_timeout', []))
    info['started_at'] = previous.get('started_at', this_session['started_at'])
    _save_unit(key, info)
    print(f"===== {key} | oturum {session} | {this_session['machine']['cpu_model']} | "
          f"kalibrasyon {this_session['calibration']}")

    patient = dataset.load_patient(patient_id)
    crit = criteria.read_criteria(patient)
    dataset.load_full_matrix(patient)                              # değerlendirme ve M1 için; birim boyunca bellekte

    for code, module, params, repeats in METHODS:
        if repeat not in repeats:
            continue
        # 1. tekrarda bütçeyi aşan yöntem 2.–3. tekrarda koşulmaz (zaten aşacağı belli)
        if repeat > 1 and exceeded_budget(_record(patient_id, code, 1)):
            print(f'  {code}: 1. tekrarda süre bütçesini aştı → atlandı.')
            if code not in info['skipped_timeout']:
                info['skipped_timeout'].append(code)
                _save_unit(key, info)
            continue
        # Zaten çözülmüş (bu ya da önceki oturumda): sadece değerlendirmesi eksikse tamamla
        if storage.is_done(patient_id, code, repeat):
            note = 'değerlendirmesi tamamlandı' if _ensure_evaluated(patient, crit, code, repeat) else 'kayıtlı, atlandı'
            print(f'  {code}: {note}.')
            continue
        # Çözülecek: bu oturumda R yoksa önce referans R (oranlar kendi oturumundaki R'ye göre)
        if code != 'R_ipm' and not _anchor_ready(patient_id, repeat, session):
            print(f'  Referans R ({anchor_code(session)}) bu oturumda koşuluyor...')
            _run_and_report(patient, crit, anchor_code(session), reference, ANCHOR_PARAMS,
                            repeat, session, info, key)
        _run_and_report(patient, crit, code, module, params, repeat, session, info, key)

    info['state'] = 'done_with_errors' if info['failed'] else 'done'
    info['finished_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    info['duration_min'] = round(previous.get('duration_min') or 0, 1) + round((time.time() - start) / 60, 1)
    _save_unit(key, info)
    print(f"===== {key}: {info['state']} ({info['duration_min']} dk)")
    del patient
    gc.collect()


def run_all(session, max_units=None):
    """
    Plandaki birimleri sırayla koşar (bitmişleri atlar). max_units: bu oturumda en fazla kaç birim
    (oturum süresini planlamak için; None = hepsi).
    """
    started = 0
    for patient_id, repeat in plan():
        state = load_units().get(unit_key(patient_id, repeat), {}).get('state')
        if state in ('done', 'done_with_errors'):
            continue
        if max_units is not None and started >= max_units:
            print(f'Bu oturum için {max_units} birim sınırına ulaşıldı.')
            break
        run_unit(patient_id, repeat, session)
        started += 1
