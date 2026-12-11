"""Sonuçları diske kaydetme: tablolar CSV olarak, önemli rakamlar tek bir JSON özetinde.

outputs/
    grafikler/     PNG grafikler (plots.py yazar)
    tablolar/      sonuç tabloları (CSV, Excel'de Türkçe karakterlerle açılır)
    interaktif/    dashboard ve ağ HTML'leri
    sonuclar.json  bölüm bölüm önemli rakamlar
"""
import datetime
import json

import numpy as np

from . import config as C

_summary = {}


def _clean(v):
    """numpy sayılarını ve benzerlerini JSON'a yazılabilir hâle getirir."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 6)
    return v


def save_table(df, name, index=False):
    """Tabloyu outputs/tablolar/<name>.csv olarak kaydeder ve aynı tabloyu geri döndürür."""
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=index, encoding="utf-8-sig")
    return df


def record(section, **values):
    """Bir bölümün önemli rakamlarını outputs/sonuclar.json içine ekler (her çağrıda dosya güncellenir)."""
    _summary.setdefault(section, {}).update(_clean(values))
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"guncellendi": datetime.datetime.now().isoformat(timespec="seconds"), **_summary}
    with open(C.SUMMARY, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
