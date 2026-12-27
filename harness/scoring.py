"""Скоринг: зазор в лог-шкале, anytime-компонент (AUC кривой сходимости),
агрегация рангами по инстансам."""
from __future__ import annotations

import numpy as np

# Шкала зазора: gap <= 1e-8 -> 1 очко; gap >= 1e2 -> 0 очков.
# Широкое окно (10 порядков) нужно, чтобы разделять команды и на
# мультимодальных задачах, где даже хорошие солверы дают зазор 1..50.
LOG_GAP_MIN, LOG_GAP_MAX = -8.0, 2.0


def continuous_score(gap: float) -> float:
    """0..1: 1 = почти точный оптимум, 0 = зазор >= 100. Лог-шкала."""
    if not np.isfinite(gap):
        return 0.0
    lg = np.log10(max(gap, 0.0) + 1e-8)
    span = LOG_GAP_MAX - LOG_GAP_MIN
    return float(np.clip((LOG_GAP_MAX - lg) / span, 0.0, 1.0))


def anytime_score(history: list[tuple[int, float]], f_opt: float,
                  budget: int) -> float:
    """Площадь под нормированной кривой сходимости (0..1).

    Вознаграждает быстрое достижение хорошего значения, а не только финал.
    Кривая: по оси x — доля израсходованного бюджета, по y — скор текущего
    лучшего значения.
    """
    if not history:
        return 0.0
    pts = [(0, 0.0)]  # до первого вызова ничего не найдено
    for calls, best in history:
        pts.append((calls / budget, continuous_score(best - f_opt)))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        area += (x1 - x0) * (y0 + y1) / 2.0
    return float(np.clip(area, 0.0, 1.0))


def combinatorial_score(value: float, reference: float, worst: float) -> float:
    """0..1 относительно эталона: 1 = не хуже эталона, 0 = на уровне худшего
    (случайного) решения или хуже."""
    if worst <= reference:  # вырожденный случай — все одинаковы
        return 1.0 if value <= reference else 0.0
    s = (worst - value) / (worst - reference)
    return float(np.clip(s, 0.0, 1.0))


def rank_table(per_instance: dict[str, dict[str, float]]) -> list[dict]:
    """per_instance: {instance_name: {team: score}}.
    Возвращает таблицу: команда, средний ранг (1 = лучший), средний скор."""
    teams = sorted({t for inst in per_instance.values() for t in inst})
    ranks = {t: [] for t in teams}
    scores = {t: [] for t in teams}
    for inst, res in per_instance.items():
        ordered = sorted(res.items(), key=lambda kv: -kv[1])
        # ранги с учётом ничьих (средний ранг для равных)
        vals = [v for _, v in ordered]
        for t in teams:
            if t not in res:
                continue
            r = 1 + sum(1 for v in vals if v > res[t]) \
                + 0.5 * sum(1 for v in vals if v == res[t]) - 0.5
            ranks[t].append(r)
            scores[t].append(res[t])
    table = [{
        "team": t,
        "mean_rank": float(np.mean(ranks[t])) if ranks[t] else float("nan"),
        "mean_score": float(np.mean(scores[t])) if scores[t] else float("nan"),
        "instances": len(scores[t]),
    } for t in teams]
    table.sort(key=lambda d: (d["mean_rank"], -d["mean_score"]))
    return table
