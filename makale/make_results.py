"""
Makaledeki bütün sonuç tablolarını ve şekilleri kayıtlı sonuçlardan üretir (çözüm yapmaz).

Çalıştırma (proje klasöründe):  python makale/make_results.py
Girdi:  sonuclar/ham/*, sonuclar/hasta_secimi.json, sonuclar/deney/birimler.json
Çıktı:  makale/tables/*.tex (LaTeX tablo satırları), makale/figures/*.pdf ve *.png,
        makale/numbers.txt (metinde elle yazılan sayıların kaynağı; metni bununla karşılaştır)

Neden ayrı betik: sayılar makaleye elle yazılmasın; kayıt değişirse tablo da değişsin.
Hesaplar src/analysis.py'den gelir; burada sadece İngilizce adlar ve LaTeX biçimi var.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROJECT, 'src'))

import config  # noqa: E402

# config yolları Colab'a göre; betik bilgisayarda da çalışsın diye kendi konumumuza çeviriyoruz
config.PROJECT = PROJECT
config.RESULTS = os.path.join(PROJECT, 'sonuclar')
config.FIGURES = os.path.join(PROJECT, 'figurler')

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis  # noqa: E402
import storage  # noqa: E402

# Koddaki yöntem kodu → makaledeki ad
NAMES = {'R_ipm': 'R', 'R_simplex': 'R-simplex', 'R_naive_ipm': 'R-naive', 'V1_k2': 'DS2', 'V1_k3': 'DS3',
         'V1_k5': 'DS5', 'V1_k10': 'DS10', 'K': 'CG', 'K_ptv': 'CG-T', 'M1': 'DC', 'M3_r5': 'SLR5',
         'M3_r10': 'SLR10'}
STRUCTURES = {'PTV': 'PTV', 'GTV': 'GTV', 'CORD': 'Spinal cord', 'ESOPHAGUS': 'Esophagus',
              'LUNGS_NOT_GTV': 'Lungs without GTV', 'HEART': 'Heart', 'SKIN': 'Skin'}
DEV = 'Lung_Patient_3'
LARGEST = 'Lung_Patient_165'


def paper_patient(name):
    """'LP108' → 'P108' (makaledeki ad)."""
    return name.replace('LP', 'P')


def integer(value):
    """12345 → '12{,}345' (LaTeX'te binlik ayracı)."""
    return f'{int(round(value)):,}'.replace(',', '{,}')


def write_table(name, rows):
    path = os.path.join(HERE, 'tables', f'{name}.tex')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('% make_results.py üretti; elle değiştirme\n' + '\n'.join(rows) + '\n')
    print('tablo:', os.path.relpath(path, PROJECT))


def read_run(patient_id, code, run_no):
    """Tek bir kayıt (sonuclar/ham/<hasta>/<kod>_calismaN.json)."""
    return storage.read_json(os.path.join(config.RESULTS, 'ham', patient_id, f'{code}_calisma{run_no}.json'))


def total_sec(record):
    return record['preprocess_sec'] + record['solve_sec']


# ---------------------------------------------------------------------------
# Tablolar
# ---------------------------------------------------------------------------
def size_table():
    """Tablo II: LP boyutları. Voxel ve beamlet sayıları hasta seçim dosyasından; LP3 elle (kesif kaydı)."""
    verification = storage.read_json(analysis.selection.SELECTION_FILE)['verification']
    sizes = {DEV: (432753, 2558)}       # sonuclar/kesif/Lung_Patient_3_tam_matris.json, proje_baglam §4
    sizes.update({p: (v['n_voxels'], v['n_beamlets']) for p, v in verification.items()})
    rows = []
    for patient_id, (voxels, beamlets) in sizes.items():
        record = read_run(patient_id, 'R_ipm', 1)
        mark = '$^{\\dagger}$' if patient_id == DEV else ''
        rows.append(f"P{patient_id.rsplit('_', 1)[1]}{mark} & {integer(voxels)} & {integer(beamlets)} & "
                    f"{integer(record['n_variables'])} & {integer(record['n_constraints'])} & "
                    f"{record['nnz'] / 1e6:.1f} & {voxels * beamlets * 4 / 1e9:.1f} \\\\")
    write_table('size', rows)


def speed_table(runs):
    """Tablo: hızlanma (aynı oturumdaki R'ye göre, tekrarların ortancası); ilk satır R'nin saniyesi."""
    summary = analysis.timing_summary(runs).set_index(['patient', 'code'])
    patients = analysis.patient_order()
    rows = ['R (seconds) & ' + ' & '.join(f"{summary.loc[(p, 'R_ipm'), 'total_sec_median']:.0f}" for p in patients)
            + ' \\\\', '\\midrule']
    for code in analysis.METHOD_ORDER[1:]:
        cells = []
        for p in patients:
            row = summary.loc[(p, code)]
            cells.append(f"{row['speedup_median']:.2f}" if row['converged'] else '$>$1\\,h')
        rows.append(f'{NAMES[code]} & ' + ' & '.join(cells) + ' \\\\')
        if code in ('R_naive_ipm', 'V1_k10', 'K_ptv'):
            rows.append('\\addlinespace')
    write_table('speed', rows)


def dose_table(runs):
    """Tablo: gerçek dozda en büyük aşım, ihlal eden voxel, PTV min (5 hasta × 3 ölçü)."""
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    patients = analysis.patient_order()
    rows = []
    for code in ['R_ipm', 'V1_k2', 'V1_k3', 'V1_k5', 'V1_k10', 'M1', 'M3_r5', 'M3_r10']:
        full = [first.loc[(p, code), 'record']['evaluation']['full'] for p in patients]
        excess = [f'{analysis.max_excess(f):.2f}' if analysis.max_excess(f) < 10 else f'{analysis.max_excess(f):.1f}'
                  for f in full]
        voxels = [integer(f['n_violating_voxels']) for f in full]
        ptv_min = [f"{f['ptv']['min_gy']:.1f}" for f in full]
        rows.append(f'{NAMES[code]} & ' + ' & '.join(excess + voxels + ptv_min) + ' \\\\')
        if code in ('R_ipm', 'V1_k10', 'M1'):
            rows.append('\\addlinespace')
    write_table('dose', rows)


def structure_table(runs):
    """Tablo: yapı başına en kötü aşım (kaç hastada). Boş = hiçbir hastada aşım yok."""
    table = analysis.violations_by_structure(analysis.violations_long(runs))
    limits = {'PTV': 69, 'GTV': 69, 'CORD': 50, 'ESOPHAGUS': 66, 'LUNGS_NOT_GTV': 66, 'HEART': 66, 'SKIN': 60}
    rows = []
    for key, name in STRUCTURES.items():
        cells = [table.loc[key, c].replace(' (', '~(') or '---' for c in ['R_ipm', 'V1_k2', 'M1', 'M3_r5']]
        rows.append(f'{name} & {limits[key]} & ' + ' & '.join(cells) + ' \\\\')
    write_table('structures', rows)


def exact_table():
    """Tablo: P3'te kesin optimum. Plan ölçüleri (amaç, ihlal, PTV min) tam matrisle."""
    r_eval = read_run(DEV, 'R_ipm', 1)['evaluation']        # R ve M1'in planı P1 oturumunda da aynı
    m1_eval = read_run(DEV, 'M1', 1)['evaluation']
    rows = []
    for name, code, evaluation in [('R', 'P1_R_ipm', r_eval), ('DC', 'P1_M1', m1_eval)]:
        record, full = read_run(DEV, code, 2), evaluation['full']
        parts = evaluation['full_objective_parts']
        objective = (parts['body_mean_gy'] + config.LAMBDA_PTV * parts['ptv_mean_deficit_gy']) / 30
        rows.append(f"{name} & {integer(total_sec(record))} & {objective:.4f} & {integer(full['n_violating_voxels'])} & "
                    f"{analysis.max_excess(full):.2f} & {full['ptv']['min_gy']:.2f} \\\\")
    rows.append('\\addlinespace')
    for name, code in [('FM-CG, clusters', 'P1_KF_cluster'), ('FM-CG, all', 'P1_KF_all'), ('Full LP', 'P1_R_full')]:
        record = read_run(DEV, code, 2)
        # Üç çözüm aynı plan (amaçları 1e-10 düzeyinde aynı). İhlal 0: KF'nin son turunda en büyük aşım 0
        # (final_max_violation_gy). PTV min 60,00: notebook 09 §6; kayıtla tutarlı (amaç × 30 = vücut
        # ortalaması 5,837 Gy, yani PTV eksiği 0).
        assert record.get('final_max_violation_gy', 0.0) == 0.0
        rows.append(f"{name} & {integer(total_sec(record))} & {record['objective']:.4f} & 0 & 0.00 & 60.00 \\\\")
    write_table('exact', rows)


# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
STYLE = {'R': ('#52514e', 'o', 'R and variants'), 'V1': ('#2a78d6', 's', 'Downsampling (DS)'),
         'K': ('#eb6834', '^', 'Constraint generation (CG)'), 'M1': ('#1baf7a', 'D', 'Dose correction (DC)'),
         'M3': ('#eda100', 'P', 'Sparse + low rank (SLR)')}
INK, GRID = '#333333', '#e1e0d9'


def style_axes(ax):
    ax.grid(True, which='major', color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, colors=INK, width=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(which='minor', width=0.4, length=1.5)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(HERE, 'figures', f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('şekil:', name)


def legend_handles():
    return [plt.Line2D([], [], linestyle='', marker=m, markersize=5, color=c, label=t) for c, m, t in STYLE.values()]


def tradeoff_figure(runs):
    """Şekil 1: hasta başına panel; x = hızlanma, y = gerçek dozda en büyük aşım."""
    summary = analysis.timing_summary(runs)
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    sizes = analysis.patient_sizes()
    # Etiket konumları (nokta cinsinden kaydırma): çakışmayı önlemek için sabit
    offsets = {'R_ipm': (-2, -9), 'M1': (5, -2), 'M3_r5': (5, 1), 'V1_k2': (-14, 4), 'V1_k10': (-8, 5), 'R_naive_ipm': (-6, -9)}
    labels = {'R_ipm': 'R', 'M1': 'DC', 'M3_r5': 'SLR', 'V1_k2': 'DS2', 'V1_k10': 'DS10', 'R_naive_ipm': 'naive'}
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.0), sharey=True)
    for ax, patient in zip(axes, analysis.patient_order()):
        part = summary[(summary['patient'] == patient) & summary['converged']].set_index('code')
        points = {code: (row['speedup_median'],
                         max(analysis.max_excess(first.loc[(patient, code), 'record']['evaluation']['full']), 0.01))
                  for code, row in part.iterrows()}
        ds = [points[c] for c in ('V1_k2', 'V1_k3', 'V1_k5', 'V1_k10')]
        ax.plot(*zip(*ds), color=STYLE['V1'][0], linewidth=0.8, zorder=2)
        for code, (x, y) in points.items():
            color, marker, _ = STYLE[analysis.family(code)]
            ax.scatter(x, y, s=18, color=color, marker=marker, edgecolor='white', linewidth=0.4, zorder=3)
            if code in labels:
                ax.annotate(labels[code], (x, y), xytext=offsets[code], textcoords='offset points',
                            fontsize=6, color=INK)
        ax.axvline(1, color='#898781', linewidth=0.6, linestyle='--')
        ax.axhline(config.VIOLATION_TOL_GY, color='#898781', linewidth=0.6, linestyle=':')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.08, 70)
        ax.set_ylim(0.006, 900)
        ax.set_xticks([0.1, 1, 10], labels=['0.1', '1', '10'])
        ax.set_title(f'{paper_patient(patient)} ({sizes[patient]:.1f} GB)', fontsize=7.5, color=INK)
        style_axes(ax)
    axes[0].set_ylabel('Largest excess,\nfull dose (Gy)', fontsize=7.5, color=INK)
    axes[2].set_xlabel('Speedup over R', fontsize=7.5, color=INK)
    fig.legend(handles=legend_handles(), loc='lower center', ncol=5, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, -0.21), handletextpad=0.1, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, 'tradeoff')


def scaling_figure(runs):
    """Şekil 2: hızlanma, tam matris boyutuna göre; 1 saatte bitmeyenler alttaki şeritte."""
    summary = analysis.timing_summary(runs)
    sizes = analysis.patient_sizes()
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    fail_y, failed = 0.035, {}
    for code, line in [('V1_k10', ':'), ('V1_k2', '-'), ('M3_r5', '-'), ('M1', '-'), ('R_simplex', '-'),
                       ('K', '-'), ('K_ptv', ':')]:
        part = summary[summary['code'] == code].copy()
        part['size'] = part['patient'].map(sizes)
        part = part.sort_values('size')
        color, marker, _ = STYLE[analysis.family(code)]
        ok = part[part['converged']]
        ax.plot(ok['size'], ok['speedup_median'], color=color, linestyle=line, linewidth=1.3, marker=marker,
                markersize=4, markeredgecolor='white', markeredgewidth=0.4)
        for size in part.loc[~part['converged'], 'size']:
            failed.setdefault(size, []).append(NAMES[code])
        at = 0 if code == 'K' else -1      # CG'nin sonu diğer çizgilerin arasında; adı çizginin başında
        x, y = ok['size'].iloc[at], ok['speedup_median'].iloc[at]
        shift = {'K': (4, 3), 'R_simplex': (4, 3), 'K_ptv': (4, -6), 'M3_r5': (3, -9)}.get(code, (4, -2))
        ax.annotate(NAMES[code], (x, y), xytext=shift, textcoords='offset points', fontsize=6.5, color=INK)
    ax.axhspan(0.018, 0.068, color=GRID, alpha=0.6, zorder=0)
    ax.text(0.9, fail_y, 'not finished\nin 1 h', fontsize=6, color=INK, va='center')
    for size, names in failed.items():
        ax.scatter([size], [fail_y], color=INK, marker='x', s=16, linewidth=1)
        ax.annotate('\n'.join(names), (size, fail_y), xytext=(4, 0), textcoords='offset points', fontsize=5.5,
                    color=INK, va='center')
    ax.axhline(1, color='#898781', linewidth=0.6, linestyle='--')
    ax.set_yscale('log')
    ax.set_ylim(0.018, 60)
    ax.set_xlim(0.7, 9.8)
    ax.set_yticks([0.1, 1, 10], labels=['0.1', '1', '10'])
    ax.set_xlabel('Size of the full matrix (GB)', fontsize=7.5, color=INK)
    ax.set_ylabel('Speedup over R', fontsize=7.5, color=INK)
    style_axes(ax)
    save(fig, 'scaling')


# ---------------------------------------------------------------------------
# Metindeki sayılar
# ---------------------------------------------------------------------------
def text_numbers(runs):
    """Metinde geçen sayılar; makaleyi okurken bu dosyayla karşılaştır."""
    lines = []
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    summary = analysis.timing_summary(runs).set_index(['patient', 'code'])
    patients = analysis.patient_order()

    def spread(label, values, fmt='{:.2f}'):
        lines.append(f"{label}: " + ', '.join(fmt.format(v) for v in values)
                     + f"  [min {fmt.format(min(values))}, max {fmt.format(max(values))}]")

    def evaluation(code):
        return [first.loc[(p, code), 'record']['evaluation'] for p in patients]

    lines.append('Hasta sırası: ' + ', '.join(patients))
    spread('R kırpma hatası %', [e['clipping_error_pct'] for e in evaluation('R_ipm')])
    spread('R ihlal eden voxel', [e['full']['n_violating_voxels'] for e in evaluation('R_ipm')], '{:.0f}')
    spread('R en büyük aşım', [analysis.max_excess(e['full']) for e in evaluation('R_ipm')])
    spread('R gerçek PTV max', [e['full']['ptv']['max_gy'] for e in evaluation('R_ipm')])
    for code in ['V1_k2', 'V1_k3', 'V1_k5', 'V1_k10']:
        spread(f'{code} (a) model aşımı', [analysis.max_excess(e['model']) for e in evaluation(code)])
        spread(f'{code} (b) kırpılmış aşım = voxel hatası', [analysis.max_excess(e['clipped']) for e in evaluation(code)])
        spread(f'{code} (c) gerçek aşım', [analysis.max_excess(e['full']) for e in evaluation(code)])
    for code in ['M3_r5', 'M3_r10']:
        spread(f'{code} model hatası %', [e['model_error_pct'] for e in evaluation(code)])
        spread(f'{code} gerçek PTV max', [e['full']['ptv']['max_gy'] for e in evaluation(code)])
    for code in ['M1', 'M3_r5', 'M3_r10']:
        spread(f'{code} D95', [e['full']['ptv']['D95_gy'] for e in evaluation(code)])
        spread(f'{code} V100', [e['full']['ptv']['V100_pct'] for e in evaluation(code)])
        spread(f'{code} aşım', [analysis.max_excess(e['full']) for e in evaluation(code)])
    spread('M1 süre / R', [1 / summary.loc[(p, 'M1'), 'speedup_median'] for p in patients])
    spread('R-naive süre / R', [1 / summary.loc[(p, 'R_naive_ipm'), 'speedup_median'] for p in patients])
    for p in patients:
        sec = {c: summary.loc[(p, c), 'total_sec_median'] for c in ('R_simplex', 'K', 'K_ptv')}
        hist = {c: first.loc[(p, c), 'record'] for c in ('K', 'K_ptv')}
        lines.append(f"{p} simplex ailesi sn: {sec}; K tur {hist['K'].get('n_rounds')}, kısıt {hist['K'].get('n_constraints')} "
                     f"/ R {first.loc[(p, 'R_ipm'), 'record']['n_constraints']}")
    failed = [(p, c) for p in patients for c in NAMES
              if summary.loc[(p, c), 'converged'] and any(not k['ok'] and k['criterion'] != 'max_dose_gy'
              for k in first.loc[(p, c), 'record']['evaluation']['full']['criteria'])]
    lines.append(f'Ortalama / doz-hacim kuralı bozulan (hasta, yöntem): {failed}')
    lines.append('Aynı planı vermeyen tekrar: ' + (analysis.check_determinism(runs).to_string() or 'yok'))
    for patient_id, codes, run in [(DEV, ['P1_R_ipm', 'P1_M1', 'P1_KF_cluster', 'P1_KF_all', 'P1_R_full'], 2),
                                   (LARGEST, ['P2_R_ipm', 'P2_M1', 'P2_KF_all'], 1)]:
        for code in codes:
            r = read_run(patient_id, code, run)
            lines.append(f"{patient_id} {code}: {r['status']}, {total_sec(r):.0f} sn, çözücü amacı (kendi modeli) {r['objective']:.6f}, "
                         f"tur {r.get('n_rounds')}, tam satır {r.get('n_full_max_rows')}, tepe {r['memory']['peak_gb']} GB, "
                         f"nnz {r.get('nnz')}, {r['machine']['cpu_model']}, numpy {r['machine']['numpy']}")
            for h in r.get('history') or []:
                lines.append('     ' + str({k: h[k] for k in ('round', 'solver', 'solve_sec', 'lower_bound', 'violating_full',
                                                             'added', 'max_excess_full_gy', 'ptv_min_full_gy') if k in h}))
    # Yöntemler arasında kıyaslanabilir tek amaç, gerçek dozla hesaplanan; çözücününki her yöntemin kendi modeline ait.
    # Tümörün en düşük dozu R'nin kendi modelinde de yazılır: düşük değerin düzeltmeden gelmediğini gösterir.
    lines.append('Hasta: gerçek dozda amaç R / DC; PTV min (Gy) R kendi modeli / R gerçek doz / DC gerçek doz')
    for patient_id in patients:
        full_id = 'Lung_Patient_' + patient_id.lstrip('LP')
        own, true = {}, {}
        for code in ('R_ipm', 'M1'):
            ev = read_run(full_id, code, 1)['evaluation']
            parts = ev['full_objective_parts']
            true[code] = (parts['body_mean_gy'] + config.LAMBDA_PTV * parts['ptv_mean_deficit_gy']) / 30
            own[code] = {level: ev[level]['ptv']['min_gy'] for level in ('clipped', 'full')}
        lines.append(f"{patient_id}: {true['R_ipm']:.4f} / {true['M1']:.4f}; {own['R_ipm']['clipped']:.2f} / "
                     f"{own['R_ipm']['full']:.2f} / {own['M1']['full']:.2f}")
    path = os.path.join(HERE, 'numbers.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    runs = analysis.load_runs()
    size_table()
    speed_table(runs)
    dose_table(runs)
    structure_table(runs)
    exact_table()
    tradeoff_figure(runs)
    scaling_figure(runs)
    text_numbers(runs)
