"""
Sonuçları kaydetme ve okuma.

Her çözüm iki dosya olur (§11):
    sonuclar/ham/<hasta>/<kod>_calismaN.json    → süreler, boyutlar, değerlendirme (küçük)
    sonuclar/ham/<hasta>/<kod>_calismaN_x.npy   → plan x (beamlet yoğunlukları)

Neden hemen kaydediyoruz: Colab oturumu her an düşebilir. Çözüm 20 dakika sürdüyse
kaybetmek istemeyiz; toplu koşular da kayıtlı olanları atlayarak kaldığı yerden devam eder.
"""
import datetime
import json
import os
import platform
from importlib.metadata import version

import numpy as np
import psutil

import config


# ---------------------------------------------------------------------------
# json yardımcıları
# ---------------------------------------------------------------------------
def _to_python(obj):
    """numpy sayıları ve dizileri json'a doğrudan yazılamaz; sıradan Python'a çevir."""
    if hasattr(obj, 'item') and getattr(obj, 'ndim', 0) == 0:
        return obj.item()       # np.float32(1.5) → 1.5
    if hasattr(obj, 'tolist'):
        return obj.tolist()     # np.array([1, 2]) → [1, 2]
    return str(obj)


def write_json(path, obj):
    """Sözlüğü okunaklı json olarak yazar (Türkçe karakterler korunur)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_python)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Makine bilgisi (§6: aynı Colab, lscpu / free -h kaydı)
# ---------------------------------------------------------------------------
def _cpu_model():
    """İşlemci modeli. Colab'da /proc/cpuinfo'dan okunur; yoksa platform bilgisi."""
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def machine_info():
    """Sonucun hangi makinede, hangi sürümlerle alındığı. Her kayda eklenir."""
    return {
        'cpu_model': _cpu_model(),
        'cpu_count': os.cpu_count(),
        'ram_gb': round(psutil.virtual_memory().total / 1e9, 1),
        'python': platform.python_version(),
        'portpy': version('portpy'),
        'highspy': version('highspy'),
        'numpy': version('numpy'),
        'scipy': version('scipy'),
    }


# ---------------------------------------------------------------------------
# Çözüm kayıtları
# ---------------------------------------------------------------------------
def _run_base(patient_id, code, run_no):
    """Dosya yolunun uzantısız hali: sonuclar/ham/<hasta>/<kod>_calismaN"""
    return os.path.join(config.RESULTS, 'ham', patient_id, f'{code}_calisma{run_no}')


def is_done(patient_id, code, run_no):
    """Bu koşu daha önce kaydedildi mi? (Toplu koşularda bitmişleri atlamak için.)"""
    return os.path.exists(_run_base(patient_id, code, run_no) + '.json')


def save_run(patient_id, code, run_no, result):
    """
    solve(...) sonucunu kaydeder: x ayrı .npy dosyasına, geri kalan her şey json'a.

    Örnek: save_run('Lung_Patient_3', 'R_ipm', 1, result)
    """
    base = _run_base(patient_id, code, run_no)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.save(base + '_x.npy', np.asarray(result['x']))

    # '_' ile başlayan alanlar geçici (ör. V1'in büyük kareli hasta nesnesi); json'a yazılmaz
    record = {key: value for key, value in result.items() if key != 'x' and not key.startswith('_')}
    record.update({
        'patient': patient_id,
        'code': code,
        'run_no': run_no,
        'saved_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'machine': machine_info(),
    })
    write_json(base + '.json', record)
    print(f'Kaydedildi: {base}.json (+ _x.npy)')


def load_run(patient_id, code, run_no):
    """Kayıtlı koşuyu okur: (kayıt sözlüğü, x)."""
    base = _run_base(patient_id, code, run_no)
    return read_json(base + '.json'), np.load(base + '_x.npy')


def add_to_run(patient_id, code, run_no, key, value):
    """
    Kayıtlı koşuya sonradan bir alan ekler (ör. değerlendirme sonucu).

    Neden ayrı: Çözüm biter bitmez kaydediliyor; değerlendirme (tam matris gerekiyor)
    daha sonra yapılıyor. Arada oturum düşerse çözüm yine de elimizde kalıyor.
    """
    path = _run_base(patient_id, code, run_no) + '.json'
    record = read_json(path)
    record[key] = value
    write_json(path, record)
