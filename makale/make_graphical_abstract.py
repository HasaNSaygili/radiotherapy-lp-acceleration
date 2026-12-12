"""
Grafik özet (graphical abstract): projeyi tek yatay şekilde anlatır. Çözüm yapmaz, kayıtları okur.

Çalıştırma (proje klasöründe):  python makale/make_graphical_abstract.py
Çıktı:  makale/figures/graphical_abstract.pdf ve .png

Düzen, soldan sağa: (1) problemin şeması, (2) dört yöntem için kazanç/bedel kartları,
(3) aynı planın üç düzeyde değerlendirmesi (en büyük hasta); altta üç ana sayı. Bütün sayılar make_results.py ile
aynı kayıtlardan hesaplanır, elle yazılmış sonuç yoktur.
"""
from matplotlib import patches
from matplotlib.lines import Line2D

import make_results as mr          # aynı klasörde; yolları, renkleri ve kayıt okumayı oradan alıyoruz
from make_results import analysis, config, plt

DEV = mr.DEV
PATIENT_KEY = 'LP165'              # analysis tablolarında hasta adı kısa biçimde
CARD = '#f6f5f1'                   # kart zemini (açık, nötr)
MUTED = '#6b6a65'                  # ikincil metin
LINE = '#898781'                   # yardımcı çizgiler


def key_numbers(runs):
    """Şekildeki bütün sayılar: her yöntemin kazancı/bedeli ve üç ana bulgu."""
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    summary = analysis.timing_summary(runs).set_index(['patient', 'code'])
    patients = analysis.patient_order()

    def excess(code):
        # Her hasta için gerçek dozdaki en büyük aşım (Gy)
        return [analysis.max_excess(first.loc[(p, code), 'record']['evaluation']['full']) for p in patients]

    def speedup(code):
        return [summary.loc[(p, code), 'speedup_median'] for p in patients]

    # Omurilik: Tablo V'deki hücre "11.39 (4)" biçiminde; parantez içi = aşan hasta sayısı
    structures = analysis.violations_by_structure(analysis.violations_long(runs))
    cord_patients = int(structures.loc['CORD', 'R_ipm'].split('(')[1].rstrip(')'))
    dc_time = sorted(1 / s for s in speedup('M1'))
    full_lp = mr.total_sec(mr.read_run(DEV, 'P1_R_full', 2))
    fm_cg = mr.total_sec(mr.read_run(DEV, 'P1_KF_all', 2))
    r_evals = [first.loc[(p, 'R_ipm'), 'record']['evaluation'] for p in patients]
    return {
        'clip_min': min(e['clipping_error_pct'] for e in r_evals),
        'clip_max': max(e['clipping_error_pct'] for e in r_evals),
        'r_excess': max(excess('R_ipm')),
        'cord_patients': cord_patients,
        'ds_speed': max(speedup('V1_k10')),
        'ds_excess': (min(excess('V1_k10')), max(excess('V1_k10'))),
        'cg_speed_small': speedup('K')[0],                                   # en küçük hasta
        'cg_unfinished': sum(not summary.loc[(p, 'K'), 'converged'] for p in patients),
        'dc_excess': max(excess('M1')),
        'dc_time': dc_time[len(dc_time) // 2],                               # hastalar arası ortanca kat
        'slr_excess': (min(excess('M3_r5')), max(excess('M3_r5'))),
        'slr_speed_largest': speedup('M3_r5')[-1],
        'fm_cg_gain': full_lp / fm_cg,
        'size_max': max(analysis.patient_sizes().values()),
    }


def card(fig, x, y, w, h, edge=None):
    """Figür koordinatlarında yuvarlak köşeli açık zeminli kart; edge verilirse solda renkli şerit."""
    fig.add_artist(patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.008',
                                          transform=fig.transFigure, facecolor=CARD, edgecolor='none'))
    if edge:
        fig.add_artist(patches.Rectangle((x, y + 0.012), 0.0035, h - 0.024, transform=fig.transFigure,
                                         facecolor=edge, edgecolor='none'))


def header(fig, x, y, number, text):
    """Panel başlığı: numara + başlık, hepsi aynı yükseklikte."""
    fig.text(x, y, number, fontsize=12, fontweight='bold', color=LINE, va='baseline')
    fig.text(x + 0.022, y, text, fontsize=12, fontweight='bold', color=mr.INK, va='baseline')


def problem_panel(fig, n, x0):
    """Problemin şeması: d = A x (A uzun ve dolu), altında model ve kırpma kısayolu."""
    header(fig, x0, 0.80, '1', 'The problem')
    ink = mr.INK
    # Şema: A (satır sayısı >> sütun sayısı), x (beamlet), d (voxel dozu); boyutlar temsilî
    y_mid = 0.585
    shapes = [  # (x, genişlik, yükseklik, etiket, alt yazı)
        (x0 + 0.012, 0.010, 0.25, '$d$', 'dose per\nvoxel'),
        (x0 + 0.075, 0.085, 0.25, '$A$', f'dose matrix\nup to {n["size_max"]:.1f} GB'),
        (x0 + 0.182, 0.010, 0.085, '$x$', 'beamlet\nintensities'),
    ]
    for x, w, h, label, caption in shapes:
        fig.add_artist(patches.Rectangle((x, y_mid - h / 2), w, h, transform=fig.transFigure,
                                         facecolor=ink if label == '$A$' else '#c9c8c2', edgecolor='none'))
        if label == '$A$':
            fig.text(x + w / 2, y_mid, label, fontsize=15, color='white', ha='center', va='center')
        else:
            fig.text(x + w / 2, y_mid + h / 2 + 0.012, label, fontsize=11, color=ink, ha='center', va='bottom')
        fig.text(x + w / 2, y_mid - 0.125 - 0.018, caption, fontsize=7.5, color=MUTED, ha='center', va='top')
    fig.text(x0 + 0.050, y_mid, '=', fontsize=15, color=ink, ha='center', va='center')
    fig.text(x0 + 0.172, y_mid, '·', fontsize=18, color=ink, ha='center', va='center')
    # Model ve kırpma kısayolu
    fig.text(x0, 0.355, 'LP:  min  body dose + $\\lambda$ · tumor shortfall\n'
             '       one hard limit per voxel: 170k–210k rows',
             fontsize=8.5, color=ink, va='top', linespacing=1.5)
    card(fig, x0, 0.215, 0.245, 0.075, edge=mr.STYLE['R'][0])
    fig.text(x0 + 0.014, 0.2525, f'Usual shortcut: drop entries below 1%.\nThe truncated $\\tilde A$ misses '
             f'{n["clip_min"]:.0f}–{n["clip_max"]:.0f}% of the dose.',
             fontsize=8.5, color=ink, va='center', linespacing=1.45)


def method_cards(fig, n, x0):
    """Dört yöntem ailesi: her kartta işaret, ad, fikir, kazanç (+) ve bedel (−)."""
    header(fig, x0, 0.80, '2', 'Four shortcuts, judged by the full matrix')
    items = [
        ('V1', 'DS', 'merge neighboring voxels',
         f'up to {n["ds_speed"]:.0f}× faster', f'hot spots of {n["ds_excess"][0]:.0f}–{n["ds_excess"][1]:.0f} Gy'),
        ('K', 'CG', 'add violated rows on demand',
         f'{n["cg_speed_small"]:.1f}× faster on P36', f'over 1 h on the {n["cg_unfinished"]} largest'),
        ('M1', 'DC', 're-solve with the lost dose',
         f'excess ≤ {n["dc_excess"]:.2f} Gy', f'about {n["dc_time"]:.0f}× the time of R'),
        ('M3', 'SLR', '$\\tilde A$ + low-rank correction',
         ('as fast as R on P165' if abs(n['slr_speed_largest'] - 1) < 0.05
          else f'{n["slr_speed_largest"]:.2f}× the speed of R on P165'),
         f'excess still {n["slr_excess"][0]:.1f}–{n["slr_excess"][1]:.1f} Gy'),
    ]
    w, h, gap = 0.158, 0.215, 0.012
    for i, (family, name, idea, gain, cost) in enumerate(items):
        x = x0 + (i % 2) * (w + gap)
        y = 0.525 - (i // 2) * (h + gap)
        color, marker, _ = mr.STYLE[family]
        card(fig, x, y, w, h)
        fig.add_artist(Line2D([x + 0.022], [y + h - 0.036], marker=marker, markersize=10, color=color,
                              markeredgecolor='white', markeredgewidth=0.6, transform=fig.transFigure, zorder=5))
        fig.text(x + 0.038, y + h - 0.036, name, fontsize=11, fontweight='bold', color=mr.INK, va='center')
        fig.text(x + 0.014, y + h - 0.085, idea, fontsize=8, color=MUTED, va='center')
        fig.text(x + 0.014, y + 0.075, '+  ' + gain, fontsize=8.5, color=mr.INK, va='center')
        fig.text(x + 0.014, y + 0.035, '−  ' + cost, fontsize=8.5, color=mr.INK, va='center')


def level_cells(runs):
    """P165'te R ve DS5 planlarının üç düzeydeki değerleri: (ihlal eden voxel, en büyük aşım Gy)."""
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    rows = []
    for code, name in (('R_ipm', 'R'), ('V1_k5', 'DS5')):
        ev = first.loc[(PATIENT_KEY, code), 'record']['evaluation']
        # R bütün voxel'lerde kırpılmış matrisle çözülüyor: modelin gördüğü doz = (b)
        model = ev.get('model', ev['clipped'])
        cells = [(lvl['n_violating_voxels'], analysis.max_excess(lvl)) for lvl in (model, ev['clipped'], ev['full'])]
        rows.append((code, name, cells))
    return rows


def levels_panel(fig, runs, x0):
    """Aynı planın üç gözle okunuşu: model dozu, kırpılmış doz (bütün voxel'ler), tam doz."""
    header(fig, x0, 0.80, '3', 'Same plan, three views (P165)')
    columns = ['(a) model dose', '(b) truncated,\nall voxels', '(c) full matrix']
    label_w, cell_w, gap, cell_h, top = 0.052, 0.072, 0.006, 0.14, 0.70
    ok, bad = '#e4f3ec', '#fbe6df'                       # durum zemini; metin yine nötr mürekkep
    for j, title in enumerate(columns):
        x = x0 + label_w + j * (cell_w + gap)
        fig.text(x + cell_w / 2, top + 0.012, title, fontsize=7.5, color=MUTED, ha='center', va='bottom')
    for i, (code, name, cells) in enumerate(level_cells(runs)):
        y = top - (i + 1) * cell_h - i * gap
        color, marker, _ = mr.STYLE[analysis.family(code)]
        fig.add_artist(Line2D([x0 + 0.010], [y + cell_h / 2], marker=marker, markersize=9, color=color,
                              markeredgecolor='white', markeredgewidth=0.6, transform=fig.transFigure, zorder=5))
        fig.text(x0 + 0.020, y + cell_h / 2, name, fontsize=10, fontweight='bold', color=mr.INK, va='center')
        for j, (count, excess) in enumerate(cells):
            x = x0 + label_w + j * (cell_w + gap)
            fig.add_artist(patches.FancyBboxPatch((x, y), cell_w, cell_h, boxstyle='round,pad=0,rounding_size=0.006',
                                                  transform=fig.transFigure, facecolor=ok if count == 0 else bad,
                                                  edgecolor='none', zorder=1))
            if count == 0:
                fig.text(x + cell_w / 2, y + cell_h / 2, 'all limits\nhold', fontsize=8, color=mr.INK,
                         ha='center', va='center', linespacing=1.3)
            else:
                fig.text(x + cell_w / 2, y + cell_h * 0.62, f'{count:,} voxels', fontsize=8, color=mr.INK,
                         ha='center', va='center')
                fig.text(x + cell_w / 2, y + cell_h * 0.34, f'+{excess:.0f} Gy', fontsize=10,
                         fontweight='bold', color=mr.INK, ha='center', va='center')
    # Hata kaynakları: (a)→(b) voxel hatası, (b)→(c) kırpma hatası
    bottom = top - 2 * cell_h - gap - 0.035
    for j, label in enumerate(['voxel error', 'truncation error']):
        xa = x0 + label_w + j * (cell_w + gap) + cell_w / 2
        xb = xa + cell_w + gap
        fig.add_artist(patches.FancyArrowPatch((xa, bottom), (xb, bottom), transform=fig.transFigure,
                                               arrowstyle='-|>', mutation_scale=9, color=LINE, linewidth=0.9))
        fig.text((xa + xb) / 2, bottom - 0.022, label, fontsize=7.5, color=MUTED, ha='center', va='top')
    fig.text(x0, bottom - 0.075, 'Cells: voxels over a limit and the largest excess.\n'
             'Both plans satisfy every limit in their own model;\n'
             'only the full matrix shows the violations.', fontsize=8, color=mr.INK, va='top', linespacing=1.4)


def findings(fig, n):
    """Alt şerit: üç ana sayı; sayı nötr renkte, kimlik soldaki renkli şeritte."""
    items = [
        (f'{n["r_excess"]:.0f} Gy', mr.STYLE['R'][0],
         'largest excess of R in the full dose,\nthough all limits hold in its model;\n'
         f'spinal cord: {n["cord_patients"]} of 5 patients'),
        (f'{n["dc_excess"]:.2f} Gy', mr.STYLE['M1'][0],
         'largest excess after three rounds of\ndose correction (DC),\n'
         f'at about {n["dc_time"]:.0f}× the time of R'),
        (f'{n["fm_cg_gain"]:.1f}×', mr.STYLE['R'][0],
         'FM-CG: certified full-matrix optimum,\nfaster than the full LP on P3;\n'
         'no convergence on P165 in 4 h'),
    ]
    x0, w, gap, y, h = 0.025, 0.305, 0.0175, 0.035, 0.13
    for i, (big, color, text) in enumerate(items):
        x = x0 + i * (w + gap)
        card(fig, x, y, w, h, edge=color)
        fig.text(x + 0.018, y + h / 2, big, fontsize=18, fontweight='bold', color=mr.INK, va='center')
        fig.text(x + 0.122, y + h / 2, text, fontsize=8, color=mr.INK, va='center', linespacing=1.4)


def main():
    runs = analysis.load_runs()
    n = key_numbers(runs)
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(0.025, 0.95, 'Accelerating a radiotherapy LP: what each shortcut costs under the full dose matrix',
             fontsize=14, fontweight='bold', color=mr.INK, va='top')
    fig.text(0.025, 0.893, 'One LP with hard organ limits, one solver (HiGHS), five lung patients from PortPy. '
             'Every plan is checked with the full, untruncated dose matrix.',
             fontsize=9, color=MUTED, va='top')
    problem_panel(fig, n, 0.025)
    method_cards(fig, n, 0.31)
    levels_panel(fig, runs, 0.685)
    findings(fig, n)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{mr.HERE}/figures/graphical_abstract.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
    print('şekil: graphical_abstract', n)


if __name__ == '__main__':
    main()
