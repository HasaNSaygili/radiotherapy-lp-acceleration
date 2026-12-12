"""
Klinik kurallar (Lung_2Gy_30Fx): PortPy'nin kural dosyasını model ve değerlendirmenin
kullanacağı sade listelere çevirir.

Neden ayrı dosya: Model "hangi sınırı kısıt olarak yazayım", değerlendirme "hangi sınırı
kontrol edeyim" diye aynı listeyi kullanmalı. İki yerde ayrı ayrı okunursa biri
değişince diğeri sessizce farklı kalır.

Bütün dozlar burada TOPLAM doz (30 seans, Gy). Model seans başına çalıştığı için
sınırları kendisi seans sayısına böler.

PortPy'deki bir kural şöyle görünür:
    {'type': 'max_dose',
     'parameters': {'structure_name': 'CORD'},
     'constraints': {'limit_dose_gy': 50}}
"""
import numpy as np


def prescription_gy(patient):
    """Reçete dozu (toplam, Gy): akciğerde 60 Gy = 2 Gy × 30 seans."""
    try:
        return float(patient.cc.get_prescription())
    except AttributeError:
        # Eski PortPy sürümlerinde bu fonksiyon yok; sözlükten hesapla
        per_fraction = patient.cc.clinical_criteria_dict['pres_per_fraction_gy']
        return float(per_fraction) * patient.num_fractions


def _dose_gy(values, key_gy, key_perc, prescription):
    """Doz ya doğrudan Gy olarak ya da reçetenin yüzdesi olarak yazılmış olabilir."""
    if key_gy in values:
        return float(values[key_gy])
    if key_perc in values:
        return float(values[key_perc]) * prescription / 100
    return None


def read_criteria(patient):
    """
    Kuralları türüne göre ayırır:
        max:         [{'structure': 'CORD', 'limit_gy': 50.0}, ...]
        mean:        [{'structure': 'ESOPHAGUS', 'limit_gy': 34.0}, ...]
        dose_volume: [{'structure': 'ESOPHAGUS', 'dose_gy': 60.0, 'limit_volume_pct': 17.0}, ...]
        skipped:     [{'type': ..., 'structure': ..., 'reason': ...}, ...]

    Atlanan kurallar da listelenir ki neyin neden modelde olmadığı görünsün
    (ör. bu hastada kalbin voxel'i yok).
    """
    prescription = prescription_gy(patient)
    has_voxels = {name for name in patient.structs.get_structures()
                  if len(patient.inf.get_opt_voxels_idx(name)) > 0}
    result = {'max': [], 'mean': [], 'dose_volume': [], 'skipped': []}

    for rule in patient.cc.clinical_criteria_dict['criteria']:
        rule_type = rule['type']
        name = rule['parameters'].get('structure_name')
        limits = rule.get('constraints', {})

        def skip(reason):
            result['skipped'].append({'type': rule_type, 'structure': name, 'reason': reason})

        if name not in has_voxels:
            skip('yapının optimizasyon voxel\'i yok')
            continue

        if rule_type in ('max_dose', 'mean_dose'):
            limit = _dose_gy(limits, 'limit_dose_gy', 'limit_dose_perc', prescription)
            if limit is None:
                skip('sınır yok (sadece hedef değer)')
                continue
            key = 'max' if rule_type == 'max_dose' else 'mean'
            result[key].append({'structure': name, 'limit_gy': limit})

        elif rule_type == 'dose_volume_V':
            # "V60 ≤ %17": hacmin en fazla %17'si 60 Gy veya üstü alabilir
            dose = _dose_gy(rule['parameters'], 'dose_gy', 'dose_perc', prescription)
            volume = limits.get('limit_volume_perc')
            if dose is None or volume is None:
                skip('doz ya da hacim sınırı okunamadı')
                continue
            result['dose_volume'].append({'structure': name, 'dose_gy': dose,
                                          'limit_volume_pct': float(volume)})
        else:
            skip('desteklenmeyen kural türü')

    return result


def voxel_max_limits(patient, criteria):
    """
    Her voxel için en yüksek doz sınırı (toplam Gy); sınırı olmayan voxel'de sonsuz.

    Bir voxel birden fazla yapıda olabilir (ör. GTV voxel'i PTV'nin de içinde; PTV ile
    yemek borusu üst üste binebilir). O zaman en sıkı (en küçük) sınır geçerli.
    Böylece her voxel için tek kısıt yazılır, aynı voxel'e iki satır eklenmez.
    """
    limits = np.full(patient.A.shape[0], np.inf)
    for item in criteria['max']:
        idx = patient.inf.get_opt_voxels_idx(item['structure'])
        limits[idx] = np.minimum(limits[idx], item['limit_gy'])
    return limits


def calc_box_fraction(patient, name):
    """
    Yapının doz hesaplama kutusunun içinde kalan hacim oranı (0–1).

    PortPy dozu sadece ışınların etrafındaki bir kutuda hesaplıyor; optimizasyon voxel'leri
    sadece orada var. Ör. Lung_Patient_3'te akciğerin ~yarısı, omuriliğin ~%45'i kutuda.

    Ortalama ve doz-hacim (V) için PortPy'nin tanımını kullanıyoruz (karar 14 Ekim 2026):
    kutu dışındaki kısmın dozu 0 kabul edilir, sonuç bütün organa yayılır:
        bütün organın ortalaması = (kutudaki voxel'lerin ortalaması) × bu oran
    Böylece sayılarımız klinik tanımla (bütün organ) ve PortPy'nin tablosuyla aynı olur.
    """
    try:
        fraction = patient.inf.get_fraction_of_vol_in_calc_box(name)
    except AttributeError:
        print(f'Uyarı: PortPy bu sürümde kutu oranını vermiyor; {name} için 1 kabul edildi.')
        return 1.0
    return 1.0 if fraction is None else float(fraction)


def structure_weights(patient, name):
    """
    Yapının voxel indeksleri ve hacim ağırlıkları (toplamı 1).

    Ortalama doz = ağırlıklar · dozlar. Hacim ağırlıklı, çünkü voxel'lerin hacmi eşit
    değil (yapı sınırındaki voxel'in sadece bir kısmı yapının içinde).
    """
    idx = patient.inf.get_opt_voxels_idx(name)
    volume = np.asarray(patient.inf.get_opt_voxels_volume_cc(name), dtype=float)
    return idx, volume / volume.sum()
