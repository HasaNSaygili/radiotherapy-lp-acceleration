"""
V1 — geometrik alt örnekleme (§5; PortPy create_down_sample; Ripsman 2025 "Integer").

Fikir: Optimizasyon voxel'lerini (şu an 2,93 × 2,93 × 3 mm) her kesitin içinde daha büyük
karelere birleştir. Büyük karenin doz satırı = içindeki küçük karelerin hacim ağırlıklı
ortalaması (PortPy). Daha az kare → daha az kısıt → daha hızlı çözüm.

Bedeli: Büyük karenin dozu bir ortalama. Karenin içindeki sıcak nokta ortalamada kaybolur;
model "sınır sağlandı" derken içindeki küçük voxel'lerden biri sınırı aşabilir (voxel hatası).

Seviye (level) = şu anki ızgaranın kaç katı: 2 → ~5,9 mm, 3 → ~8,8 mm, 5 → ~14,7 mm, 10 → ~29 mm.
Kesit kalınlığı (z, 3 mm) değişmiyor. Çözüm R0 yazımıyla, iç nokta ile (§8 algoritma kararı).
"""
import dataclasses
import time

import criteria
import model


def _grid_in_ct_voxels(patient):
    """Şu anki optimizasyon karesi kaç BT pikseli genişliğinde (Lung_Patient_3'te 3)."""
    voxels = patient.inf.opt_voxels_dict
    ct_res = float(voxels['ct_voxel_resolution_xyz_mm'][0])
    opt_res = voxels.get('dose_voxel_resolution_xyz_mm')
    return round(float(opt_res[0]) / ct_res) if opt_res is not None else 3


def coarse_patient(patient, level):
    """
    Kareleri level katına büyütülmüş hasta: aynı hasta, sadece optimizasyon voxel'leri ve
    matris (inf) farklı. Orijinal hastaya dokunulmaz (PortPy bir kopya üzerinde çalışır).

    Döndürür: (büyük kareli hasta, hedef kare boyu mm, alt örnekleme süresi sn)
    """
    ct_res = [float(v) for v in patient.inf.opt_voxels_dict['ct_voxel_resolution_xyz_mm']]
    pixels = level * _grid_in_ct_voxels(patient)          # ör. 2 × 3 = 6 BT pikseli
    target_mm = [pixels * ct_res[0], pixels * ct_res[1], ct_res[2]]

    t0 = time.perf_counter()
    inf_small = patient.inf.create_down_sample(opt_vox_xyz_res_mm=target_mm)
    downsample_sec = time.perf_counter() - t0

    # Tam matris büyük kareli hastaya taşınmaz: değerlendirme hep orijinal hastayla yapılır
    small = dataclasses.replace(patient, inf=inf_small, inf_full=None)
    if small.A.shape[1] != patient.A.shape[1]:
        raise RuntimeError('Alt örnekleme beamlet sayısını değiştirdi; planlar kıyaslanamaz.')
    return small, target_mm, downsample_sec


def solve(patient, params):
    """
    params:
        level:  şu anki ızgaranın kaç katı (2, 3, 5, 10)
        solver: 'ipm' (varsayılan, §8) ya da 'simplex'

    Döndürür (ortak arayüz): {'x', 'solve_sec', 'preprocess_sec', 'n_constraints', 'n_rounds', ...}
    '_model_patient': değerlendirmenin (a) düzeyi için büyük kareli hasta (kaydedilmez).
    """
    level = params['level']
    solver = params.get('solver', 'ipm')

    # Ön işlem = alt örnekleme + LP'yi kurma (§6: çözümden ayrı ölçülür)
    t0 = time.perf_counter()
    small, target_mm, downsample_sec = coarse_patient(patient, level)
    crit = criteria.read_criteria(small)
    lp = model.build_r0(small, small.A, crit)
    h = model.create_highs(lp, solver)
    preprocess_sec = time.perf_counter() - t0

    result = model.run(h, lp.n_beamlets)
    result.update(model.describe(lp))
    result.update({
        'preprocess_sec': round(preprocess_sec, 1),
        'downsample_sec': round(downsample_sec, 1),
        'n_rounds': 1,
        'solver': solver,
        'formulation': 'r0',
        'params': params,
        'level': level,
        'target_res_mm': [round(v, 2) for v in target_mm],
        'n_model_voxels': int(small.A.shape[0]),
        'timed_out': model.is_timeout(result['status']),
        '_model_patient': small,
    })
    return result
