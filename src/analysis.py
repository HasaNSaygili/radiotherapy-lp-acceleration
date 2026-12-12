"""
Ana deneyin analizi (H9; notebooks/10_analiz).

Sadece kayıtlı sonuçları okur: sonuclar/ham/<hasta>/*.json, sonuclar/hasta_secimi.json,
sonuclar/deney/birimler.json. Çözüm yapmaz, doz hesaplamaz (§11 kural 5) → tam matris ve PortPy
gerekmez, birkaç saniyede çalışır. Bu yüzden experiment/model modüllerini içe aktarmıyor (onlar
PortPy ve highspy ister); oradaki iki küçük bilgi (yöntem sırası, bütçe kuralı) burada da yazılı.

Kurallar (docs/proje_baglam.md §6–7):
- Hızlanma = aynı oturumdaki R'nin süresi / yöntemin süresi. R = o oturumda koşan R_ipm ya da
  R_ipm_anchor_<oturum>. 1'den büyükse yöntem R'den hızlı. Makinenin hızı oranda sadeleşir.
- 1 saatlik bütçeyi aşan ya da zaman aşımına uğrayan koşu "yakınsamadı": süresi ve dozu tablolara
  girmez (kayıtlı planı yarım bir çözüm; ör. LP165 K_ptv'de tümörde 15.332 Gy).
- Plan/doz her tekrarda aynı (check_determinism ile kontrol edilir) → doğruluk tabloları
  1. tekrardan, hızlanma tekrarların ortancası.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import selection
import storage

SUMMARY_DIR = os.path.join(config.RESULTS, 'ozet')
UNITS_FILE = os.path.join(config.RESULTS, 'deney', 'birimler.json')   # experiment.UNITS_FILE ile aynı
ANCHOR_PREFIX = 'R_ipm_anchor_'

# experiment.METHODS ile aynı sıra (tablolarda yöntemler bu sırayla görünür)
METHOD_ORDER = ['R_ipm', 'R_simplex', 'R_naive_ipm', 'V1_k2', 'V1_k3', 'V1_k5', 'V1_k10',
                'K', 'K_ptv', 'M1', 'M3_r5', 'M3_r10']


# ---------------------------------------------------------------------------
# Küçük yardımcılar
# ---------------------------------------------------------------------------
def short_name(patient_id):
    """'Lung_Patient_108' → 'LP108' (tablo başlıkları kısa olsun)."""
    return 'LP' + patient_id.rsplit('_', 1)[1]


def family(code):
    """Yöntem ailesi: 'V1_k5' → 'V1', 'K_ptv' → 'K', 'M3_r10' → 'M3', 'R_simplex' → 'R'."""
    return code.split('_')[0]


def patient_order():
    """Seçilen hastalar, küçükten büyüğe (seçim dosyasındaki sıra), kısa adlarıyla."""
    selected = storage.read_json(selection.SELECTION_FILE)['selected']
    return [short_name(item['patient']) for item in selected]


def patient_sizes():
    """Hasta başına tam matrisin gerçek boyutu (GB; seçim doğrulamasından, §4)."""
    verification = storage.read_json(selection.SELECTION_FILE)['verification']
    return {short_name(p): v['actual_full_gb'] for p, v in verification.items()}


def max_excess(level):
    """Bir doz düzeyinde (model/clipped/full) bütün yapılardaki en büyük aşım (Gy). Negatif = aşım yok."""
    return max(row['max_excess_gy'] for row in level['max_violations'])


def converged(record):
    """
    Koşu süre bütçesi içinde bitti mi? experiment.exceeded_budget ile aynı kural (orada koşarken
    kullanılıyor; burada PortPy'siz okuyabilmek için tekrar yazıldı): zaman aşımı işareti, HiGHS
    'Time limit' durumu ya da toplam süre > bütçe. Son şart 20 Ekim öncesi (3 saatlik) kayıtlar için.
    """
    if record.get('timed_out') or 'time limit' in str(record.get('status', '')).lower():
        return False
    return record['preprocess_sec'] + record['solve_sec'] <= config.METHOD_TIME_BUDGET_SEC


def _cpu(record):
    """İşlemci adının kısası: 'Intel(R) Xeon(R) CPU @ 2.20GHz' → 'Intel', 'AMD EPYC 7B12' → 'AMD'."""
    return record['machine']['cpu_model'].split()[0].replace('(R)', '')


def _sorted(table):
    """Satırları hasta (küçükten büyüğe) ve yöntem (METHOD_ORDER) sırasına dizer."""
    patient_rank = {p: i for i, p in enumerate(patient_order())}
    method_rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    ranks = {'patient': patient_rank, 'code': method_rank}
    return table.sort_values(['patient', 'code'], key=lambda col: col.map(ranks[col.name])).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Kayıtları okuma
# ---------------------------------------------------------------------------
def load_runs():
    """
    Seçilen hastaların bütün kayıtları; satır başına bir koşu. 'record' sütununda kaydın tamamı.
    Her koşuya aynı oturumdaki R'nin süresi (ref_sec) ve hızlanma (speedup) eklenir.
    """
    rows = []
    for item in storage.read_json(selection.SELECTION_FILE)['selected']:
        pattern = os.path.join(config.RESULTS, 'ham', item['patient'], '*_calisma*.json')
        records = [storage.read_json(path) for path in sorted(glob.glob(pattern))]
        # Aynı klasörde pilot kayıtları da var (ör. LP165 P2_*); sadece ana deneyin yöntemleri ve anchor'lar
        rows += [_run_row(r) for r in records
                 if r['code'] in METHOD_ORDER or r['code'].startswith(ANCHOR_PREFIX)]
    runs = pd.DataFrame(rows)
    runs['ref_sec'] = _reference_seconds(runs)
    runs['speedup'] = np.where(runs['converged'], runs['ref_sec'] / runs['total_sec'], np.nan)
    return _sorted(runs)


def _run_row(record):
    """Bir kaydın tablo satırı (analizde gereken alanlar + kaydın kendisi)."""
    return {
        'patient': short_name(record['patient']),
        'code': record['code'],
        'repeat': record['run_no'],
        'session': record.get('session_id', '')[-6:],
        'cpu': _cpu(record),
        'is_anchor': record['code'].startswith(ANCHOR_PREFIX),
        'total_sec': record['preprocess_sec'] + record['solve_sec'],
        'converged': converged(record),
        'record': record,
    }


def _reference_seconds(runs):
    """Her koşu için aynı (hasta, tekrar, oturum) içindeki R'nin süresi (R_ipm ya da anchor)."""
    is_reference = (runs['code'] == 'R_ipm') | runs['is_anchor']
    reference = runs[is_reference].groupby(['patient', 'repeat', 'session'])['total_sec'].first()
    keys = zip(runs['patient'], runs['repeat'], runs['session'])
    return [reference.get(key, np.nan) for key in keys]


def methods_only(runs):
    """Anchor R'ler sadece referans; yöntem tablolarına girmez."""
    return runs[~runs['is_anchor']]


def first_repeat(runs):
    """Doğruluk tabloları için 1. tekrar (plan her tekrarda aynı)."""
    runs = methods_only(runs)
    return runs[runs['repeat'] == 1]


def session_table():
    """Oturumlar: kimlik, işlemci, kalibrasyon testi, hangi birimler (raporda 'deney ortamı' için)."""
    rows = {}
    for unit, info in storage.read_json(UNITS_FILE).items():
        for part in info.get('sessions') or [info]:
            row = rows.setdefault(part['session'][-6:], {
                'oturum': part['session'][-6:], 'işlemci': part['machine']['cpu_model'],
                'matris çarpımı sn': part['calibration']['matmul_sec'],
                'küçük LP sn': part['calibration']['lp_ipm_sec'], 'birimler': []})
            row['birimler'].append(unit.replace('Lung_Patient_', 'LP'))
    table = pd.DataFrame(rows.values())
    table['birimler'] = table['birimler'].str.join(', ')
    return table


# ---------------------------------------------------------------------------
# Kontroller
# ---------------------------------------------------------------------------
def _fingerprint(record):
    """Bir planın gerçek dozdaki özeti: ihlal sayısı, en büyük aşım, PTV min ve max."""
    full = record['evaluation']['full']
    return full['n_violating_voxels'], max_excess(full), full['ptv']['min_gy'], full['ptv']['max_gy']


def check_determinism(runs):
    """
    Aynı yöntemin tekrarları aynı planı mı verdi? Boş tablo = hepsi aynı (beklenen; tekrarlar
    sadece süreyi ölçüyor). Doluysa o yöntemin doz tabloları tekrar seçimine bağlı demektir.
    """
    rows = []
    for (patient, code), group in methods_only(runs).groupby(['patient', 'code']):
        prints = {_fingerprint(record) for record in group['record']}
        if len(prints) > 1:
            rows.append({'hasta': patient, 'yöntem': code, 'farklı sonuçlar': sorted(prints)})
    return pd.DataFrame(rows)


def not_converged(runs):
    """Bütçeyi aşan koşular: neden ve kayıtlı (yarım) planın gerçek dozdaki tümör maksimumu."""
    rows = []
    runs = methods_only(runs)
    for _, run in runs[~runs['converged']].iterrows():
        record = run['record']
        # 20 Ekim öncesi kayıtlar 3 saatlik sınırla koştu: bazıları 'Optimal' bitti ama 1 saati aştı
        timeout = record.get('timed_out') or 'time limit' in str(record.get('status', '')).lower()
        rows.append({'hasta': run['patient'], 'yöntem': run['code'], 'tekrar': run['repeat'],
                     'toplam sn': round(run['total_sec']),
                     'neden': 'zaman aşımı' if timeout else 'bitti ama > 1 sa',
                     'durum': record.get('status'),
                     'tur': record.get('n_rounds'),
                     # zaman aşımında yarım plan (anlamsız); 'bitti ama > 1 sa'da tam plan (R ile aynı)
                     'kayıtlı plan PTV max (c)': record['evaluation']['full']['ptv']['max_gy']})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Süre (S3)
# ---------------------------------------------------------------------------
def timing_summary(runs):
    """
    Hasta × yöntem başına sayısal süre özeti: tekrar sayısı, ortanca toplam süre, hızlanmanın
    ortancası / en küçüğü / en büyüğü. Bir tekrarı bile yakınsamayan yöntemin hızlanması boş.
    """
    grouped = methods_only(runs).groupby(['patient', 'code'])
    summary = grouped.agg(n_repeats=('repeat', 'count'), converged=('converged', 'all'),
                          total_sec_median=('total_sec', 'median'),
                          speedup_median=('speedup', 'median'), speedup_min=('speedup', 'min'),
                          speedup_max=('speedup', 'max')).reset_index()
    summary.loc[~summary['converged'], ['speedup_median', 'speedup_min', 'speedup_max']] = np.nan
    return _sorted(summary)


def timing_table(runs):
    """
    Okunacak tablo: satır = yöntem, sütun = hasta, hücre = 'ortanca (en küçük–en büyük)'.
    Tek tekrarlı yöntemlerde aralık yok; yakınsamayan 'aşım'.
    """
    summary = timing_summary(runs)

    def text(row):
        if not row['converged']:
            return 'aşım'
        value = f"{row['speedup_median']:.2f}"
        if row['n_repeats'] > 1:
            value += f" ({row['speedup_min']:.2f}–{row['speedup_max']:.2f})"
        return value

    summary['hızlanma'] = summary.apply(text, axis=1)
    table = summary.pivot(index='code', columns='patient', values='hızlanma')
    return table.reindex(index=[m for m in METHOD_ORDER if m in table.index], columns=patient_order())


def speedup_by_repeat(runs):
    """
    Birden çok tekrarı olan yöntemlerde her tekrarın hızlanması ve işlemcisi yan yana:
    oturumlar ve işlemciler arasında oran ne kadar oynuyor?
    """
    runs = methods_only(runs)
    repeated = runs.groupby(['patient', 'code'])['repeat'].transform('count') > 1
    runs = runs[repeated].copy()
    runs['value'] = [f'{s:.2f} {cpu}' if ok else f'aşım {cpu}'
                     for s, cpu, ok in zip(runs['speedup'], runs['cpu'], runs['converged'])]
    table = runs.pivot(index=['patient', 'code'], columns='repeat', values='value').reset_index()
    return _sorted(table).rename(columns={'patient': 'hasta', 'code': 'yöntem'})


# ---------------------------------------------------------------------------
# Doğruluk (S1, S2)
# ---------------------------------------------------------------------------
def _accuracy(evaluation):
    """Bir planın gerçek dozdaki (c) özeti."""
    full = evaluation['full']
    ptv = full['ptv']
    failed = [f"{c['structure']} {c['criterion']}" for c in full['criteria']
              if not c['ok'] and c['criterion'] != 'max_dose_gy']
    return {
        'ihlal eden voxel (c)': full['n_violating_voxels'],
        'en büyük aşım (c) Gy': max_excess(full),
        'PTV min': ptv['min_gy'], 'PTV D95': ptv['D95_gy'], 'PTV max': ptv['max_gy'],
        'PTV V100 %': ptv['V100_pct'],
        'vücut ort. Gy': full['body_mean_gy'],
        'kırpma hatası %': evaluation['clipping_error_pct'],
        'model hatası %': evaluation.get('model_error_pct'),
        'ortalama/V ihlali': ', '.join(failed) or '—',
    }


def accuracy_table(runs):
    """Hasta × yöntem: gerçek dozda (tam matris) kurallar ve tümör kapsamı. Yakınsamayan: not."""
    rows = []
    for _, run in first_repeat(runs).iterrows():
        row = {'hasta': run['patient'], 'yöntem': run['code']}
        if run['converged']:
            row.update(_accuracy(run['record']['evaluation']))
        else:
            row['ortalama/V ihlali'] = '1 saatte yakınsamadı'
        rows.append(row)
    return pd.DataFrame(rows)


def error_levels(runs):
    """
    S1: her planın üç dozda ihlal sayısı ve en büyük aşımı: (a) model, (b) kırpılmış, (c) gerçek.
    (a)→(b) = voxel hatası (V1), (b)→(c) = kırpma hatası, M3'te (a)→(c) = matris yaklaşımı hatası.
    Modeli kırpılmış matris olan yöntemlerde (R, K) (a) = (b). M1'in modeli (kırpılmış + Δ)
    kaydedilmiyor; onda da (a) yerine (b) yazılır ve 'model düzeyi' sütununda belirtilir.
    """
    rows = []
    for _, run in first_repeat(runs)[lambda r: r['converged']].iterrows():
        evaluation = run['record']['evaluation']
        has_model = 'model' in evaluation
        row = {'hasta': run['patient'], 'yöntem': run['code'],
               'model düzeyi': 'kendi' if has_model else '= (b)'}
        levels = (('(a)', evaluation.get('model', evaluation['clipped'])),
                  ('(b)', evaluation['clipped']), ('(c)', evaluation['full']))
        for label, level in levels:
            row[f'ihlal {label}'] = level['n_violating_voxels']
            row[f'aşım {label} Gy'] = max_excess(level)
        rows.append(row)
    return pd.DataFrame(rows)


def violations_long(runs):
    """
    S2: gerçek dozda hangi kural, hangi yapıda, ne kadar aşılıyor (1. tekrar, yakınsayanlar).
    Üst sınır kuralları (ihlal eden voxel sayısı + en büyük aşım) ve sağlanmayan ortalama / V kuralları.
    """
    rows = []
    for _, run in first_repeat(runs)[lambda r: r['converged']].iterrows():
        full = run['record']['evaluation']['full']
        base = {'hasta': run['patient'], 'yöntem': run['code']}
        for v in full['max_violations']:
            if v['n_violating'] > 0:
                rows.append(dict(base, yapı=v['structure'], kural=f"max ≤ {v['limit_gy']:g}",
                                 **{'ihlal eden voxel': v['n_violating'], 'voxel sayısı': v['n_voxels'],
                                    'en büyük aşım Gy': v['max_excess_gy']}))
        for c in full['criteria']:
            if not c['ok'] and c['criterion'] != 'max_dose_gy':
                rows.append(dict(base, yapı=c['structure'], kural=f"{c['criterion']} ≤ {c['limit']:g}",
                                 **{'değer': c['value']}))
    return pd.DataFrame(rows)


def violations_by_structure(long_table):
    """
    Yapı × yöntem özeti (üst sınır kuralları): 'en kötü aşım Gy (kaç hastada)'. Hücre boşsa o
    yöntem o yapıda hiçbir hastada sınırı aşmadı.
    """
    max_rows = long_table[long_table['kural'].str.startswith('max')]
    grouped = max_rows.groupby(['yapı', 'yöntem'])
    summary = grouped.agg(worst=('en büyük aşım Gy', 'max'), n_patients=('hasta', 'nunique')).reset_index()
    summary['hücre'] = [f'{w:.2f} ({n})' for w, n in zip(summary['worst'], summary['n_patients'])]
    table = summary.pivot(index='yapı', columns='yöntem', values='hücre')
    return table[[m for m in METHOD_ORDER if m in table.columns]].fillna('')


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
# Renkler: aile başına bir renk, sabit sırayla (dataviz varsayılan paleti, renk körlüğü kontrolünden
# geçti). R referans olduğu için gri. İki renk açık zeminde düşük kontrastlı → her noktada farklı
# işaret şekli ve yazı etiketi var; renk tek başına bilgi taşımıyor.
INK, INK_2, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#fcfcfb'
FAMILY_STYLE = {
    'R':  {'color': INK_2,     'marker': 'o', 'name': 'R (referans ve türevleri)'},
    'V1': {'color': '#2a78d6', 'marker': 's', 'name': 'V1 alt örnekleme'},
    'K':  {'color': '#eb6834', 'marker': '^', 'name': 'K kısıt üretimi'},
    'M1': {'color': '#1baf7a', 'marker': 'D', 'name': 'M1 düzeltme döngüsü'},
    'M3': {'color': '#eda100', 'marker': 'P', 'name': 'M3 seyrek + düşük rank'},
}
SHORT_LABEL = {'R_ipm': 'R', 'R_simplex': 'R_sx', 'R_naive_ipm': 'R_naif', 'V1_k2': 'k2', 'V1_k3': 'k3',
               'V1_k5': 'k5', 'V1_k10': 'k10', 'K': 'K', 'K_ptv': 'K_ptv', 'M1': 'M1',
               'M3_r5': 'r5', 'M3_r10': 'r10'}


def _style_axes(ax):
    """Sade eksen: ince ızgara, üst/sağ çizgi yok, gri yazılar."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, which='major', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)


def _family_handles():
    return [plt.Line2D([], [], linestyle='', marker=style['marker'], markersize=7, color=style['color'],
                       label=style['name']) for style in FAMILY_STYLE.values()]


def _label_points(ax, points):
    """
    Noktalara kısa ad yazar; birbirine çok yakın noktaların (ör. aynı planı veren R, R_sx, K)
    etiketleri üst üste binmesin diye her yeni etiket yakındaki etiketlerin altına kaydırılır.
    points: [(x, y, etiket), ...]; eksenler log ölçekli varsayılır.
    """
    placed = []                                           # (log x, log y, kaydırma)
    for x, y, text in sorted(points, key=lambda p: (-p[1], p[0])):
        lx, ly = np.log10(x), np.log10(y)
        near = [shift for px, py, shift in placed if abs(px - lx) < 0.35 and abs(py - ly) < 0.35]
        shift = min(near) - 9 if near else 3
        placed.append((lx, ly, shift))
        ax.annotate(text, (x, y), xytext=(5, shift), textcoords='offset points', fontsize=7,
                    color=INK_2, va='bottom')


def save_figure(fig, name):
    """figurler/<name>.png ve .pdf (rapor için vektör)."""
    os.makedirs(config.FIGURES, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(config.FIGURES, f'{name}.{ext}'), dpi=200, bbox_inches='tight',
                    facecolor='white')


def plot_tradeoff(runs):
    """
    Ana grafik (S3): hasta başına bir panel. x = hızlanma (R = 1, log), y = gerçek dozda en büyük
    aşım (Gy, log). Sağ alt köşe iyi: hızlı ve doğru. Aşımı tolerans (0,01 Gy) altında kalan
    planlar tolerans çizgisine oturtulur. Yakınsamayanlar panelin altında yazılı.
    """
    summary = timing_summary(runs)
    excess = {(r['patient'], r['code']): max_excess(r['record']['evaluation']['full'])
              for _, r in first_repeat(runs).iterrows()}
    sizes, patients = patient_sizes(), patient_order()
    # 2 × 3 panel: 5 hasta + açıklama paneli (paneller geniş olsun, etiketler sığsın)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharey=True)
    axes = axes.ravel()
    for ax, patient in zip(axes, patients):
        part = summary[summary['patient'] == patient]
        points = []
        for _, row in part[part['converged']].iterrows():
            style = FAMILY_STYLE[family(row['code'])]
            x, y = row['speedup_median'], max(excess[(patient, row['code'])], config.VIOLATION_TOL_GY)
            ax.scatter(x, y, s=44, color=style['color'], marker=style['marker'], edgecolor=SURFACE,
                       linewidth=1, zorder=3)
            points.append((x, y, SHORT_LABEL[row['code']]))
        _label_points(ax, points)
        ax.axvline(1, color=MUTED, linewidth=0.8, linestyle='--')
        ax.axhline(config.VIOLATION_TOL_GY, color=MUTED, linewidth=0.8, linestyle=':')
        failed = part.loc[~part['converged'], 'code'].map(SHORT_LABEL).tolist()
        if failed:
            ax.text(0.03, 0.96, '1 saatte bitmedi: ' + ', '.join(failed), transform=ax.transAxes,
                    fontsize=7.5, color=INK_2, va='top')          # sol üst köşe her panelde boş
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(0.08, 60)
        ax.set_title(f'{patient} — tam matris {sizes[patient]:.1f} GB', fontsize=9.5, color=INK)
        ax.set_xlabel('Hızlanma (R = 1, log)', fontsize=8.5, color=INK_2)
        _style_axes(ax)
    for ax in axes[::3]:
        ax.set_ylabel('Gerçek dozda en büyük aşım (Gy, log)', fontsize=8.5, color=INK_2)
    # Son panel: açıklama
    note = axes[len(patients)]
    note.axis('off')
    note.legend(handles=_family_handles(), loc='upper left', frameon=False, fontsize=8.5, labelcolor=INK_2)
    note.text(0.0, 0.42,
              'Hızlanma = aynı oturumdaki R süresi / yöntem süresi\n'
              '(tekrarların ortancası). Kesikli dikey çizgi: R.\n'
              'Noktalı yatay çizgi: tolerans (0,01 Gy); altı ihlal yok.\n'
              'Sağ alt köşe iyi: hızlı ve gerçek dozda doğru.\n'
              'R, R_sx, R_naif ve yakınsayan K aynı planı verir.',
              transform=note.transAxes, fontsize=8, color=INK_2, va='top')
    fig.tight_layout()
    return fig


SCALING_METHODS = ['R_simplex', 'R_naive_ipm', 'V1_k2', 'V1_k10', 'K', 'K_ptv', 'M1', 'M3_r5']
LINE_STYLE = {'R_simplex': '-', 'R_naive_ipm': ':', 'V1_k2': '-', 'V1_k10': ':', 'K': '-',
              'K_ptv': ':', 'M1': '-', 'M3_r5': '-'}


def plot_scaling(runs):
    """
    Ölçeklenme (S3): x = hastanın tam matris boyutu (GB), y = hızlanma (log). Yöntem başına bir
    çizgi. Yakınsamayan noktalar alttaki 'aşım' şeridinde × ile gösterilir.
    """
    summary = timing_summary(runs)
    sizes = patient_sizes()
    summary['size_gb'] = summary['patient'].map(sizes)
    fail_y = 0.03                                            # 'aşım' şeridinin ortası
    fig, ax = plt.subplots(figsize=(8, 5.2))
    failed_at = {}                                           # hasta boyutu → aşan yöntemler
    for code in SCALING_METHODS:
        part = summary[summary['code'] == code].sort_values('size_gb')
        style = FAMILY_STYLE[family(code)]
        ok = part[part['converged']]
        ax.plot(ok['size_gb'], ok['speedup_median'], color=style['color'], linestyle=LINE_STYLE[code],
                linewidth=2, marker=style['marker'], markersize=6, markeredgecolor=SURFACE)
        for size in part.loc[~part['converged'], 'size_gb']:
            failed_at.setdefault(size, []).append(code)
        if len(ok):
            last = ok.iloc[-1]
            ax.annotate(SHORT_LABEL[code], (last['size_gb'], last['speedup_median']), xytext=(6, 0),
                        textcoords='offset points', fontsize=8, color=INK_2, va='center')
    # Aşanlar: şeritte tek × ve altında adları (renkler üst üste binmesin)
    for size, codes in failed_at.items():
        ax.scatter([size], [fail_y], color=INK_2, marker='x', s=40, zorder=3)
        ax.annotate('\n'.join(SHORT_LABEL[c] for c in codes), (size, fail_y), xytext=(6, 0),
                    textcoords='offset points', fontsize=7, color=INK_2, va='center')
    ax.axhline(1, color=MUTED, linewidth=0.8, linestyle='--')
    ax.axhspan(fail_y * 0.55, fail_y * 1.8, color=GRID, alpha=0.6, zorder=0)
    ax.text(min(sizes.values()), fail_y * 1.9, '1 saatte bitmedi', fontsize=7.5, color=INK_2)
    ax.set_yscale('log')
    ax.set_ylim(fail_y * 0.5, 60)
    ax.set_xlabel('Hastanın tam matris boyutu (GB, yoğun float32)', fontsize=9, color=INK_2)
    ax.set_ylabel('Hızlanma (R = 1, log)', fontsize=9, color=INK_2)
    top = ax.secondary_xaxis('top')                          # hasta adları üst eksende
    top.set_xticks(list(sizes.values()), labels=list(sizes.keys()))
    top.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=8)
    top.spines['top'].set_visible(False)
    _style_axes(ax)
    ax.legend(handles=_family_handles(), loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3,
              frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Kaydetme
# ---------------------------------------------------------------------------
def save_tables(tables):
    """Tabloları sonuclar/ozet/<ad>.csv olarak yazar (Excel Türkçe karakterleri doğru açsın: utf-8-sig)."""
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(os.path.join(SUMMARY_DIR, f'{name}.csv'), encoding='utf-8-sig')
        print(f'Kaydedildi: sonuclar/ozet/{name}.csv')
