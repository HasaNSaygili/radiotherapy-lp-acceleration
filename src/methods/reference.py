"""
R — referans (§5): bütün voxel'ler + PortPy kırpılmış matrisi, tek seferde çözülür.

Diğer yöntemler buna göre kıyaslanır: "R ile aynı amaca ulaşıyor mu, ne kadar hızlı?"
Kuruluş varsayılan olarak R0 (ortalamalar tek satır, d = A x yok); 'naive' kuruluş sadece
R0'ın kazancını ölçmek için.
"""
import time

import criteria
import model


def solve(patient, params):
    """
    params:
        solver:      'ipm' (iç nokta) ya da 'simplex' (dual simplex)
        formulation: 'r0' (varsayılan) ya da 'naive'

    Döndürür: {'x', 'solve_sec', 'preprocess_sec', 'n_constraints', 'n_rounds', ...}
    """
    solver = params.get('solver', 'ipm')
    formulation = params.get('formulation', 'r0')
    build = {'r0': model.build_r0, 'naive': model.build_naive}[formulation]

    # Ön işlem: kuralları oku, LP'yi kur, HiGHS'a yükle (çözümden ayrı ölçülür, §6)
    t0 = time.perf_counter()
    crit = criteria.read_criteria(patient)
    lp = build(patient, patient.A, crit)
    h = model.create_highs(lp, solver)
    preprocess_sec = time.perf_counter() - t0

    result = model.run(h, lp.n_beamlets)
    result.update(model.describe(lp))
    result.update({
        'preprocess_sec': round(preprocess_sec, 1),
        'n_rounds': 1,                 # R tek seferde çözülür; K'de tur sayısı > 1
        'solver': solver,
        'formulation': formulation,
        'params': params,
        'timed_out': model.is_timeout(result['status']),   # süre bütçesi aşıldı mı (config.METHOD_TIME_BUDGET_SEC)
    })
    return result
