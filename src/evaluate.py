"""
Ortak değerlendirme (§6). Bu fonksiyon hiçbir yere kopyalanmaz; her yöntem bunu çağırır.

Her plan x için doz üç şekilde hesaplanır ve aynı kurallarla kontrol edilir:
    model   (a): yöntemin kendi matrisi ve kendi voxel'leri (ör. V1'in büyük kareleri)
                 → optimizasyonun "gördüğü" doz. Sadece model_patient verilirse hesaplanır;
                 R için (a) = (b).
    clipped (b): PortPy kırpılmış matrisi, bütün voxel'ler
    full    (c): kırpılmamış tam matris, bütün voxel'ler   → hastanın gerçekten aldığı doz
(a) ile (b) arasındaki fark = voxel hatası, (b) ile (c) arasındaki fark = kırpma hatası (S1).

Ek kontroller (gözlem defteri, 13 Ekim):
    binding_voxels:    kırpılmış dozda sınıra dayanan voxel'lerin gerçek dozu
    zero_row_voxels:   kırpılmış satırı sıfır olan (modelin göremediği) voxel'lerin gerçek dozu
    violation_sources: gerçek dozda sınırı aşan voxel'ler bu iki gruptan hangisinde?

Bütün dozlar TOPLAM doz (Gy, 30 seans). Matris tek seanslık doz verdiği için seans sayısıyla çarpılır.
"""
import numpy as np

import config
import criteria
import dataset
import storage

# Değerlendirmenin sürümü. Değerlendirme kodu değişince artırılır; notebook'lar kayıttaki
# sürüm farklıysa değerlendirmeyi yeniden hesaplar (çözüme dokunmadan).
#   1: ilk sürüm   2: tekil ihlal sayısı, amaç bileşenleri (14 Ekim)
#   3: amaç bileşenlerinin gerçek doz (tam matris) hali de (16 Ekim; M1 kırpılmış dozu bilerek
#      düşük tutuyor, kırpılmış dozla ölçülen tümör eksiği onu olduğundan kötü gösteriyordu)
VERSION = 3


# ---------------------------------------------------------------------------
# Doz
# ---------------------------------------------------------------------------
def total_dose(A, x, n_fractions):
    """Her voxel'in toplam dozu (Gy): (A x) · seans sayısı."""
    return np.asarray(A @ x, dtype=float).ravel() * n_fractions


def _dose_at_volume(dose, weights, volume_pct, box_fraction=1.0):
    """
    D_v: hacmin en sıcak volume_pct'inin aldığı en düşük doz. Ör. D95 = hacmin %95'i
    en az bu dozu alıyor. Voxel'leri dozu büyükten küçüğe sıralayıp hacmi biriktiriyoruz.

    box_fraction < 1 ise yapının bir kısmı hesaplama kutusu dışında ve dozu 0 sayılıyor
    (PortPy tanımı). Kutudaki voxel'ler bütün organın sadece box_fraction kadarı.
    """
    share_in_box = volume_pct / 100 / box_fraction       # istenen hacim, kutudaki hacmin kaçta kaçı
    if share_in_box > 1:
        return 0.0                                         # o kadar hacim kutuda yok → dozu 0
    order = np.argsort(dose)[::-1]
    cumulative = np.cumsum(weights[order])                 # toplam 1'e çıkar
    k = min(np.searchsorted(cumulative, share_in_box), len(order) - 1)
    return float(dose[order][k])


# ---------------------------------------------------------------------------
# Tek bir doz dağılımının raporu (clipped ya da full için ayrı ayrı çağrılır)
# ---------------------------------------------------------------------------
def check_criteria(patient, dose, crit, tol):
    """Klinik kural tablosu: her kural için sınır, ölçülen değer, sağlandı mı."""
    rows = []
    for item in crit['max']:
        idx = patient.inf.get_opt_voxels_idx(item['structure'])
        value = dose[idx].max()
        rows.append(_criterion_row(item['structure'], 'max_dose_gy', item['limit_gy'], value,
                                   value <= item['limit_gy'] + tol))
    # Ortalama ve V bütün organ üzerinden (PortPy tanımı): kutudaki değer × kutu oranı
    for item in crit['mean']:
        idx, weights = criteria.structure_weights(patient, item['structure'])
        box = criteria.calc_box_fraction(patient, item['structure'])
        value = box * (weights @ dose[idx])
        rows.append(_criterion_row(item['structure'], 'mean_dose_gy', item['limit_gy'], value,
                                   value <= item['limit_gy'] + tol))
    for item in crit['dose_volume']:
        # V60 = hacmin yüzde kaçı 60 Gy veya üstü alıyor (modelde yok, sadece burada kontrol)
        idx, weights = criteria.structure_weights(patient, item['structure'])
        box = criteria.calc_box_fraction(patient, item['structure'])
        value = 100 * box * weights[dose[idx] >= item['dose_gy']].sum()
        rows.append(_criterion_row(item['structure'], f'V{item["dose_gy"]:g}_pct',
                                   item['limit_volume_pct'], value,
                                   value <= item['limit_volume_pct']))
    return rows


def _criterion_row(structure, criterion, limit, value, ok):
    return {'structure': structure, 'criterion': criterion, 'limit': round(float(limit), 2),
            'value': round(float(value), 2), 'ok': bool(ok)}


def max_violations(patient, dose, crit, tol):
    """
    Üst sınırı olan her yapıda: kaç voxel sınırı aşıyor, en büyük aşım ne kadar (Gy).
    max_excess_gy negatifse hiç aşım yok; değeri en yakın voxel'in sınıra olan payı.
    """
    rows = []
    for item in crit['max']:
        idx = patient.inf.get_opt_voxels_idx(item['structure'])
        excess = dose[idx] - item['limit_gy']
        rows.append({
            'structure': item['structure'],
            'limit_gy': item['limit_gy'],
            'n_voxels': len(idx),
            'n_violating': int((excess > tol).sum()),
            'max_excess_gy': round(float(excess.max()), 2),
        })
    return rows


def ptv_coverage(patient, dose):
    """Tümör kapsamı: D95, D98, en düşük / ortalama / en yüksek doz, reçeteyi alan hacim %."""
    idx, weights = criteria.structure_weights(patient, config.PTV)
    box = criteria.calc_box_fraction(patient, config.PTV)   # PTV için 1 beklenir
    ptv_dose = dose[idx]
    prescription = criteria.prescription_gy(patient)
    return {
        'prescription_gy': prescription,
        'box_fraction': round(box, 3),
        'D95_gy': round(_dose_at_volume(ptv_dose, weights, 95, box), 2),
        'D98_gy': round(_dose_at_volume(ptv_dose, weights, 98, box), 2),
        'min_gy': round(float(ptv_dose.min()), 2),
        'mean_gy': round(float(box * (weights @ ptv_dose)), 2),
        'max_gy': round(float(ptv_dose.max()), 2),
        'V100_pct': round(float(100 * box * weights[ptv_dose >= prescription].sum()), 2),
    }


def _level_report(patient, dose, crit, tol):
    """Bir doz dağılımı için bütün rapor."""
    body_idx, body_weights = criteria.structure_weights(patient, config.BODY)
    body_box = criteria.calc_box_fraction(patient, config.BODY)
    # Tekil ihlal sayısı: her voxel bir kez (en sıkı sınırıyla). Yapı yapı toplam yanıltır,
    # çünkü bir voxel birden çok yapıda olabilir (GTV ⊂ PTV, LUNG_L ∩ LUNGS_NOT_GTV).
    limits = criteria.voxel_max_limits(patient, crit)
    return {
        'criteria': check_criteria(patient, dose, crit, tol),
        'max_violations': max_violations(patient, dose, crit, tol),
        'n_violating_voxels': int((dose > limits + tol).sum()),
        'ptv': ptv_coverage(patient, dose),
        'body_mean_gy': round(float(body_box * (body_weights @ dose[body_idx])), 3),
    }


# ---------------------------------------------------------------------------
# Ek kontroller: bağlayıcı ve sıfır satırlı voxel'ler
# ---------------------------------------------------------------------------
def _group_row(name, voxels, dose_clip, dose_full, limits, tol):
    """Bir voxel grubunun kırpılmış ve gerçek dozu, gerçek dozda sınırı aşanlar."""
    if len(voxels) == 0:
        return {'structure': name, 'n_voxels': 0, 'clipped_dose_max': None, 'full_dose_max': None,
                'n_violating_full': 0, 'max_excess_full_gy': None}
    excess = dose_full[voxels] - limits[voxels]
    return {
        'structure': name,
        'n_voxels': len(voxels),
        'clipped_dose_max': round(float(dose_clip[voxels].max()), 2),
        'full_dose_max': round(float(dose_full[voxels].max()), 2),
        'n_violating_full': int((excess > tol).sum()),
        'max_excess_full_gy': round(float(excess.max()), 2),
    }


def _group_by_structure(patient, mask, dose_clip, dose_full, limits, crit, tol):
    """Maskedeki voxel'leri önce hepsi birden, sonra üst sınırı olan yapı yapı raporlar."""
    rows = [_group_row('ALL', np.flatnonzero(mask), dose_clip, dose_full, limits, tol)]
    for item in crit['max']:
        idx = patient.inf.get_opt_voxels_idx(item['structure'])
        rows.append(_group_row(item['structure'], idx[mask[idx]], dose_clip, dose_full, limits, tol))
    return rows


def binding_voxels(patient, dose_clip, dose_full, crit, tol):
    """
    Bağlayıcı voxel = kırpılmış dozu sınırına dayanmış voxel (sınır − tol ve üstü).
    Çözücü bunları sınıra kadar itti; kırpılmış doz eksikse gerçek doz sınırı aşar.
    """
    limits = criteria.voxel_max_limits(patient, crit)
    mask = np.isfinite(limits) & (dose_clip >= limits - tol)
    return _group_by_structure(patient, mask, dose_clip, dose_full, limits, crit, tol)


def zero_row_voxels(patient, dose_clip, dose_full, crit, tol):
    """
    Sıfır satırlı voxel = kırpılmış matriste satırı tamamen sıfır, üst sınırı olan voxel.
    Model bunların dozunu her x'te 0 sanar; kısıtları hep sağlanır.
    """
    limits = criteria.voxel_max_limits(patient, crit)
    mask = np.isfinite(limits) & dataset.zero_row_mask(patient.A)
    return _group_by_structure(patient, mask, dose_clip, dose_full, limits, crit, tol)


def violation_sources(patient, dose_clip, dose_full, crit, tol):
    """
    Gerçek dozda sınırı aşan voxel'ler hangi gruptan geliyor?
        binding:  kırpılmışta sınıra dayanmış
        zero_row: kırpılmışta satırı sıfır (model hiç görmedi)
        other:    ikisi de değil (kırpılmışta payı vardı ama yetmedi)
    """
    limits = criteria.voxel_max_limits(patient, crit)
    constrained = np.isfinite(limits)
    violating = constrained & (dose_full > limits + tol)
    binding = constrained & (dose_clip >= limits - tol)
    zero_row = constrained & dataset.zero_row_mask(patient.A)
    return {
        'n_violating_full': int(violating.sum()),
        'binding': int((violating & binding).sum()),
        'zero_row': int((violating & zero_row).sum()),
        'other': int((violating & ~binding & ~zero_row).sum()),
    }


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------
def lp_objective(patient, x):
    """
    R'nin amaç fonksiyonunun bu x'teki değeri (seans başına, kırpılmış matris, bütün voxel'ler):
        vücut ortalaması + λ · (PTV'de hacim ağırlıklı ortalama eksik)

    Neden: Her yöntem kendi (küçültülmüş) problemini çözüp kendi amaç değerini bildiriyor;
    bunlar birbiriyle kıyaslanamaz. Hepsinin planını AYNI ölçüyle (R'nin amacı) tartıyoruz.
    R'nin kendi planı için bu değer çözücünün bildirdiği amaçla aynı olmalı.
    """
    parts = lp_objective_parts(patient, x)
    n_fractions = patient.num_fractions
    # Bileşenler toplam doz (Gy); amaç seans başına → seans sayısına böl
    return (parts['body_mean_gy'] + config.LAMBDA_PTV * parts['ptv_mean_deficit_gy']) / n_fractions


def lp_objective_parts(patient, x, A=None):
    """
    R'nin amacının iki bileşeni, toplam doz (Gy) olarak, bütün voxel'ler:
        body_mean_gy:        vücut ortalama dozu (amaçta küçültülen)
        ptv_mean_deficit_gy: PTV'de reçetenin (60 Gy) altında kalan dozun hacim ağırlıklı ortalaması
    Amaç = (vücut + λ · eksik) / seans. λ = 1000 olduğu için küçük bir eksik bile amacı
    çok büyütür; bu yüzden yöntemleri kıyaslarken bileşenlere ayrı ayrı bakıyoruz.

    A: hangi matrisle (varsayılan kırpılmış = R'nin ölçüsü). patient.A_full verilirse gerçek
    dozdaki bileşenler: tümör gerçekte ne kadar eksik kalıyor?
    """
    A = patient.A if A is None else A
    dose = total_dose(A, x, patient.num_fractions)
    body_idx, body_weights = criteria.structure_weights(patient, config.BODY)
    ptv_idx, ptv_weights = criteria.structure_weights(patient, config.PTV)
    deficit = np.maximum(criteria.prescription_gy(patient) - dose[ptv_idx], 0)
    return {'body_mean_gy': float(body_weights @ dose[body_idx]),
            'ptv_mean_deficit_gy': float(ptv_weights @ deficit)}


def evaluate(patient, x, crit=None, tol=config.VIOLATION_TOL_GY, model_patient=None, model_dose=None):
    """
    Planı değerlendirir. Tam matris yüklenmiş olmalı (dataset.load_full_matrix).

    (a) model düzeyi iki yoldan biriyle hesaplanır:
    model_patient: Yöntem kendi voxel'leriyle çalıştıysa (V1'in büyük kareleri) o voxel'leri ve
                   matrisi taşıyan hasta nesnesi.
    model_dose:    Yöntem aynı voxel'lerde ama kendi matrisiyle çalıştıysa (M3: S + H·W) o
                   matrisin verdiği doz (toplam Gy, her voxel için). Ayrıca matris yaklaşımı
                   hatası (CompressRTP ölçütü) hesaplanır.
    Sonuç küçük bir sözlük; storage ile kaydedilir.
    """
    crit = crit or criteria.read_criteria(patient)
    n_fractions = patient.num_fractions
    dose_clip = total_dose(patient.A, x, n_fractions)
    dose_full = total_dose(patient.A_full, x, n_fractions)

    report = {
        'version': VERSION,
        'tol_gy': tol,
        'clipped': _level_report(patient, dose_clip, crit, tol),
        'full': _level_report(patient, dose_full, crit, tol),
        'lp_objective': lp_objective(patient, x),
        'lp_objective_parts': lp_objective_parts(patient, x),                    # kırpılmış (b)
        'full_objective_parts': lp_objective_parts(patient, x, patient.A_full),  # gerçek (c)
        # CompressRTP ölçütü: 100 · ‖A_full x − A_clip x‖₁ / ‖A_full x‖₁
        'clipping_error_pct': round(float(100 * np.abs(dose_full - dose_clip).sum()
                                          / np.abs(dose_full).sum()), 2),
        'binding_voxels': binding_voxels(patient, dose_clip, dose_full, crit, tol),
        'zero_row_voxels': zero_row_voxels(patient, dose_clip, dose_full, crit, tol),
        'violation_sources': violation_sources(patient, dose_clip, dose_full, crit, tol),
    }
    if model_patient is not None:
        # (a): yöntemin kendi voxel'leri ve kendi kuralları (aynı kurallar, kendi voxel kümesinde)
        model_crit = criteria.read_criteria(model_patient)
        dose_model = total_dose(model_patient.A, x, n_fractions)
        report['model'] = _level_report(model_patient, dose_model, model_crit, tol)
        report['model']['n_voxels_total'] = int(model_patient.A.shape[0])
    elif model_dose is not None:
        # (a): aynı voxel'ler, yöntemin kendi matrisi (ör. M3: S + H·W)
        report['model'] = _level_report(patient, np.asarray(model_dose, dtype=float), crit, tol)
        # Matris yaklaşımı hatası: 100 · ‖A_full x − A_model x‖₁ / ‖A_full x‖₁ (CompressRTP)
        report['model_error_pct'] = round(float(100 * np.abs(dose_full - model_dose).sum()
                                                / np.abs(dose_full).sum()), 2)
    return report


def quick_check(patient, x, crit, tol=config.VIOLATION_TOL_GY):
    """
    Bir planın kırpılmış ve gerçek dozdaki en önemli sayıları (hızlı; tam değerlendirme değil).
    Döngülü yöntemlerde (M1, ileride fikir (a)) her turun ilerlemesini izlemek için.
    Tam matris yüklenmiş olmalı. Dozlar toplam (Gy).
    """
    n_fractions = patient.num_fractions
    limits = criteria.voxel_max_limits(patient, crit)
    ptv_idx = patient.inf.get_opt_voxels_idx(config.PTV)
    result = {}
    for level, A in (('clipped', patient.A), ('full', patient.A_full)):
        dose = total_dose(A, x, n_fractions)
        excess = dose - limits                                   # sınırı olmayan voxel'de -∞
        result[f'violating_{level}'] = int((excess > tol).sum())
        result[f'max_excess_{level}_gy'] = round(float(excess.max()), 2)
        result[f'ptv_min_{level}_gy'] = round(float(dose[ptv_idx].min()), 2)
        result[f'ptv_max_{level}_gy'] = round(float(dose[ptv_idx].max()), 2)
    return result


def load_evaluated(patient, code, run_no, crit=None, model_patient=None, model_dose=None):
    """
    Kayıtlı koşuyu okur; değerlendirmesi yoksa ya da eski sürümse (VERSION) yeniden hesaplayıp
    kayda yazar. Çözüme dokunmaz. Tam matris yüklenmiş olmalı.

    model_patient / model_dose: (a) düzeyi gereken yöntemler için (V1: büyük kareli hasta;
    M3: modelin dozu). Böyle bir koşunun değerlendirmesi eskiyse ve ikisi de verilmediyse hata
    verir: (a) düzeyi olmadan yenilemek bilgiyi kaybettirir.
    Döndürür: (kayıt, x)
    """
    record, x = storage.load_run(patient.id, code, run_no)
    if record.get('evaluation', {}).get('version') != VERSION:
        needs_model = 'n_model_voxels' in record or record.get('model_level', False)
        if needs_model and model_patient is None and model_dose is None:
            raise ValueError(f'{code}: değerlendirme eski ve (a) düzeyi için model_patient/model_dose gerekli.')
        record['evaluation'] = evaluate(patient, x, crit, model_patient=model_patient,
                                        model_dose=model_dose)
        storage.add_to_run(patient.id, code, run_no, 'evaluation', record['evaluation'])
    return record, x


def headline(report):
    """
    Bir değerlendirmenin en çok baktığımız sayıları, düzey düzey (model / clipped / full).
    Notebook'larda yöntemleri tek tabloda kıyaslamak için.
    """
    rows = {}
    for level in ('model', 'clipped', 'full'):
        if level not in report:
            continue
        part = report[level]
        maxes = {r['structure']: r['value'] for r in part['criteria'] if r['criterion'] == 'max_dose_gy'}
        rows[level] = {
            'ihlal eden voxel': part['n_violating_voxels'],    # tekil: her voxel bir kez
            'PTV min': part['ptv']['min_gy'],
            'PTV D95': part['ptv']['D95_gy'],
            'PTV max': part['ptv']['max_gy'],
            'yemek borusu max': maxes.get('ESOPHAGUS'),
            'omurilik max': maxes.get('CORD'),
            'cilt max': maxes.get('SKIN'),
        }
    return rows


def method_row(record, reference=None):
    """
    Bir koşunun (kayıt + değerlendirme) yöntemleri kıyaslayan özet satırı.

    reference: R'nin kaydı. Verilirse hızlanma da hesaplanır.
    Amaç, R'nin ölçüsüyle iki bileşen olarak verilir (lp_objective_parts): vücut ortalaması ve
    PTV'deki ortalama eksik doz. Yüzde amaç farkı kullanılmıyor: λ = 1000 yüzünden küçük bir
    tümör eksiği bile yüzdeyi binlere çıkarıp okunmaz hale getiriyor.
    """
    report = record['evaluation']
    levels = headline(report)
    model_level = levels.get('model', levels['clipped'])    # R için model = kırpılmış
    total_sec = record['preprocess_sec'] + record['solve_sec']
    row = {
        'model voxel': record.get('n_model_voxels'),
        'kısıt': record['n_constraints'],
        'ön işlem sn': record['preprocess_sec'],
        'çözüm sn': record['solve_sec'],
        'toplam sn': round(total_sec, 1),
        'ihlal (a) model': model_level['ihlal eden voxel'],
        'ihlal (b) kırpılmış': levels['clipped']['ihlal eden voxel'],
        'ihlal (c) gerçek': levels['full']['ihlal eden voxel'],
        'PTV min (c)': levels['full']['PTV min'],
        'PTV max (c)': levels['full']['PTV max'],
        'yemek borusu max (c)': levels['full']['yemek borusu max'],
        'cilt max (c)': levels['full']['cilt max'],
        'vücut ort. Gy (b)': round(report['lp_objective_parts']['body_mean_gy'], 3),
        'PTV ort. eksik Gy (b)': round(report['lp_objective_parts']['ptv_mean_deficit_gy'], 3),
        # Gerçek dozda: kırpma hatasını düzelten yöntemlerde (M1) asıl anlamlı olan bunlar
        'vücut ort. Gy (c)': round(report['full_objective_parts']['body_mean_gy'], 3),
        'PTV ort. eksik Gy (c)': round(report['full_objective_parts']['ptv_mean_deficit_gy'], 3),
        # Dozun yüzde kaçı yanlış hesaplanıyor (planın kendi dozunda):
        'kırpma hatası %': report['clipping_error_pct'],           # kırpılmış vs gerçek
        'model hatası %': report.get('model_error_pct'),           # M3: (S + H·W) vs gerçek
    }
    if reference is not None:
        ref_total = reference['preprocess_sec'] + reference['solve_sec']
        row['hızlanma (×)'] = round(ref_total / total_sec, 2) if total_sec > 0 else None
    return row


def side_by_side(report, part):
    """
    'criteria' ya da 'max_violations' tablosunu düzeyler (model varsa model, kırpılmış,
    gerçek) yan yana olacak şekilde birleştirir (notebook'ta tek tabloda görmek için).

    Satırlar (yapı, kural) adıyla eşleştirilir, sıraya güvenilmez: model düzeyinde bir yapı
    eksik olabilir (ör. çok büyük karelerde küçük bir yapının voxel'i kalmayabilir).
    """
    label_keys = ('structure', 'criterion', 'limit', 'limit_gy', 'n_voxels')
    levels = [level for level in ('model', 'clipped', 'full') if level in report]

    def key(row):
        return row['structure'], row.get('criterion')

    by_level = {level: {key(r): r for r in report[level][part]} for level in levels}
    rows = []
    for base in report['clipped'][part]:
        row = {k: base[k] for k in base if k in label_keys}
        for level in levels:
            entry = by_level[level].get(key(base), {})
            for k in base:
                if k not in label_keys:
                    row[f'{k}_{level}'] = entry.get(k)
            if level == 'model' and 'n_voxels' in base:
                row['n_voxels_model'] = entry.get('n_voxels')   # büyük karelerde voxel sayısı farklı
        rows.append(row)
    return rows
