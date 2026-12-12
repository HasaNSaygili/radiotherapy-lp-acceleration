"""
Grafik özet (graphical abstract): projeyi tek yatay şekilde anlatır. Çözüm yapmaz, kayıtları okur.

Çalıştırma (proje klasöründe):  python makale/make_graphical_abstract.py
Çıktı:  makale/figures/graphical_abstract.pdf ve .png

Üç bölüm, soldan sağa: (1) problem, (2) dört yöntem ailesi, (3) en büyük hastada sonuç;
altta üç ana bulgu. Metindeki sayılar make_results.py ile aynı kayıtlardan hesaplanır.
"""
import make_results as mr          # aynı klasörde; yolları, renkleri ve kayıt okumayı oradan alıyoruz
from make_results import analysis, config, plt

DEV, LARGEST = mr.DEV, mr.LARGEST
PATIENT_KEY = 'LP165'              # analysis tablolarında hasta adı kısa biçimde


def key_numbers(runs):
    """Özet metnindeki sayılar: kırpma hatası, R ve DC'nin en büyük aşımı, DC'nin süresi, FM-CG kazancı."""
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    summary = analysis.timing_summary(runs).set_index(['patient', 'code'])
    patients = analysis.patient_order()

    def evaluation(code):
        return [first.loc[(p, code), 'record']['evaluation'] for p in patients]

    # Omurilik: Tablo V'deki hücre "11.39 (4)" biçiminde; parantez içi = aşan hasta sayısı
    structures = analysis.violations_by_structure(analysis.violations_long(runs))
    cord_patients = int(structures.loc['CORD', 'R_ipm'].split('(')[1].rstrip(')'))
    dc_time = [1 / summary.loc[(p, 'M1'), 'speedup_median'] for p in patients]
    full_lp = mr.total_sec(mr.read_run(DEV, 'P1_R_full', 2))
    fm_cg = mr.total_sec(mr.read_run(DEV, 'P1_KF_all', 2))
    return {
        'clip_min': min(e['clipping_error_pct'] for e in evaluation('R_ipm')),
        'clip_max': max(e['clipping_error_pct'] for e in evaluation('R_ipm')),
        'r_excess': max(analysis.max_excess(e['full']) for e in evaluation('R_ipm')),
        'dc_excess': max(analysis.max_excess(e['full']) for e in evaluation('M1')),
        'dc_time': sorted(dc_time)[len(dc_time) // 2],          # hastalar arası ortanca kat
        'cord_patients': cord_patients,
        'fm_cg_gain': full_lp / fm_cg,
        'size_max': max(analysis.patient_sizes().values()),
    }


def text_panel(ax, title, lines):
    """Eksensiz metin paneli: başlık + satırlar. lines = (metin, renk, işaret) üçlüleri; işaret yoksa None."""
    ax.axis('off')
    ax.text(0, 1.03, title, fontsize=11, fontweight='bold', color=mr.INK, va='bottom', transform=ax.transAxes)
    y = 0.92
    for text, color, marker in lines:
        x = 0.0
        if marker:
            ax.scatter([0.03], [y - 0.025], s=60, color=color, marker=marker, edgecolor='white',
                       linewidth=0.5, transform=ax.transAxes, clip_on=False)
            x = 0.09
        ax.text(x, y, text, fontsize=9, color=mr.INK, va='top', transform=ax.transAxes, linespacing=1.35)
        y -= 0.075 * (text.count('\n') + 1) + 0.07


def result_panel(ax, runs):
    """En büyük hasta: x = R'ye göre hızlanma, y = tam matrisle en büyük aşım (Şekil 1'in tek paneli)."""
    summary = analysis.timing_summary(runs)
    first = analysis.first_repeat(runs).set_index(['patient', 'code'])
    part = summary[(summary['patient'] == PATIENT_KEY) & summary['converged']].set_index('code')
    points = {code: (row['speedup_median'],
                     max(analysis.max_excess(first.loc[(PATIENT_KEY, code), 'record']['evaluation']['full']), 0.01))
              for code, row in part.iterrows() if code != 'M3_r10'}
    ds = [points[c] for c in ('V1_k2', 'V1_k3', 'V1_k5', 'V1_k10')]
    ax.plot(*zip(*ds), color=mr.STYLE['V1'][0], linewidth=1.2, zorder=2)
    labels = {'R_ipm': ('R', (6, -3)), 'R_naive_ipm': ('R-naive', (-12, 8)), 'V1_k2': ('DS2', (-24, 2)),
              'V1_k10': ('DS10', (-30, 2)), 'M1': ('DC', (8, -3)), 'M3_r5': ('SLR5', (8, -3))}
    for code, (x, y) in points.items():
        color, marker, _ = mr.STYLE[analysis.family(code)]
        ax.scatter(x, y, s=55, color=color, marker=marker, edgecolor='white', linewidth=0.6, zorder=3)
        if code in labels:
            text, shift = labels[code]
            ax.annotate(text, (x, y), xytext=shift, textcoords='offset points', fontsize=8.5, color=mr.INK)
    ax.axvline(1, color='#898781', linewidth=0.8, linestyle='--')
    ax.axhline(config.VIOLATION_TOL_GY, color='#898781', linewidth=0.8, linestyle=':')
    ax.text(1.08, 300, 'speed of R', fontsize=7.5, color='#5f5e5a')
    ax.text(0.12, 0.013, 'tolerance 0.01 Gy', fontsize=7.5, color='#5f5e5a')
    ax.text(0.12, 300, 'CG: not finished\nin 1 h', fontsize=8, color=mr.STYLE['K'][0], va='center')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(0.1, 60)
    ax.set_ylim(0.006, 900)
    ax.set_xticks([0.1, 1, 10], labels=['0.1', '1', '10'])
    ax.set_xlabel('Speedup over R  (faster →)', fontsize=9, color=mr.INK)
    ax.set_ylabel('Largest excess over a limit,\nfull dose (Gy)', fontsize=9, color=mr.INK)
    mr.style_axes(ax)
    ax.tick_params(labelsize=8)


def main():
    runs = analysis.load_runs()
    n = key_numbers(runs)
    fig = plt.figure(figsize=(11, 4.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], height_ratios=[1, 0.2], wspace=0.28, hspace=0.35,
                            left=0.02, right=0.98, top=0.86, bottom=0.04)
    fig.suptitle('Accelerating a radiotherapy LP: what each shortcut costs under the full dose matrix',
                 fontsize=13, fontweight='bold', color=mr.INK, x=0.02, ha='left')

    text_panel(fig.add_subplot(grid[0, 0]), '1  The problem', [
        ('Choose beamlet intensities $x \\geq 0$', None, None),
        ('min  body mean dose + $\\lambda$ · tumor shortfall\n'
         's.t.  one maximum-dose row per voxel\n       (170,000 to 210,000 rows)', None, None),
        (f'Full dose matrix $A$: up to {n["size_max"]:.1f} GB', None, None),
        (f'Usual shortcut: drop entries below 1%.\nThe truncated $\\tilde A$ misses '
         f'{n["clip_min"]:.0f} to {n["clip_max"]:.0f}%\nof the dose.', None, None),
    ])
    text_panel(fig.add_subplot(grid[0, 1]), '2  Four ways to shrink it', [
        ('DS: merge neighboring voxels', mr.STYLE['V1'][0], mr.STYLE['V1'][1]),
        ('CG: add violated rows on demand', mr.STYLE['K'][0], mr.STYLE['K'][1]),
        ('DC: re-solve with the lost dose', mr.STYLE['M1'][0], mr.STYLE['M1'][1]),
        ('SLR: $\\tilde A$ + low-rank correction', mr.STYLE['M3'][0], mr.STYLE['M3'][1]),
        ('Same LP, one solver (HiGHS),\nfive lung patients. Every plan is\njudged with the full matrix $A$.',
         None, None),
    ])
    ax = fig.add_subplot(grid[0, 2])
    result_panel(ax, runs)
    ax.set_title(f'3  Largest patient (P165, {n["size_max"]:.1f} GB)', fontsize=11, fontweight='bold',
                 color=mr.INK, loc='left')

    # Alt şerit: üç ana bulgu, her biri kendi rengindeki kutuda
    findings = [
        (f'R satisfies every limit in its model, but exceeds\nlimits by up to {n["r_excess"]:.0f} Gy '
         f'in the full dose\n(spinal cord: {n["cord_patients"]} of 5 patients).', mr.STYLE['R'][0]),
        (f'DC keeps the largest excess at {n["dc_excess"]:.2f} Gy\nor less, at about {n["dc_time"]:.0f} times the time of R.',
         mr.STYLE['M1'][0]),
        (f'FM-CG finds the certified full-matrix optimum\non P3, {n["fm_cg_gain"]:.1f} times faster than the '
         f'full LP,\nbut does not converge on P165 in 4 h.', '#52514e'),
    ]
    for column, (text, color) in enumerate(findings):
        box = fig.add_subplot(grid[1, column])
        box.axis('off')
        box.text(0.0, 0.5, text, fontsize=9, color=mr.INK, va='center', transform=box.transAxes,
                 linespacing=1.3, bbox=dict(boxstyle='round,pad=0.5', facecolor='#f6f5f1', edgecolor=color,
                                            linewidth=1.2))
    for ext in ('pdf', 'png'):
        fig.savefig(f'{mr.HERE}/figures/graphical_abstract.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('şekil: graphical_abstract', n)


if __name__ == '__main__':
    main()
