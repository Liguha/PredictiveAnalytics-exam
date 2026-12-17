# Поиск аномалий в телеметрии насоса

**Окружение:** `conda_env.yml` (Windows, Python 3.12)

```bash
conda env create -f conda_env.yml
```

Ноутбук: `anomaly_search.ipynb`.

## Решение

Ядро детектора это оконные признаки (60 секунд, шаг 10 секунд) и балл аномальности: для каждого запуска признаки нормируются на медиану первых 5 минут и робастный разброс по всему запуску, после чего считается RMS отклонение. Порог 4.20 выбран как 92-й процентиль баллов на нормальных опорных окнах, метки при этом не использовались. Положительные окна сглаживаются медианой, склеиваются в интервалы и уже они считаются найденными аномалиями.

```python
WINDOW_S, HOP_S, REF_MIN = 60, 10, 5

def score_windows(windows):
    scored = []
    for key, group in windows.groupby("file", sort=False):
        group = group.copy()
        x = group[FEATURE_COLS].to_numpy(float)
        minutes = (group["start"] - group["start"].iloc[0]).dt.total_seconds() / 60
        reference = minutes < REF_MIN
        center = np.median(x[reference], axis=0)
        global_center = np.median(x, axis=0)
        robust_spread = 1.4826 * np.median(np.abs(x - global_center), axis=0)
        scale = np.maximum(robust_spread, 0.02 * x.std(axis=0) + 1e-12)
        z = np.clip((x - center) / scale, -20, 20)
        group["score"] = np.sqrt(np.mean(z ** 2, axis=1))
        group["reference"] = reference
        scored.append(group)
    return pd.concat(scored, ignore_index=True)

W = score_windows(W)
W["score_smooth"] = W.groupby("file")["score"].transform(
    lambda s: s.rolling(3, center=True, min_periods=1).median()
)
THRESHOLD = W.loc[W["reference"], "score_smooth"].quantile(0.92)
W["predicted"] = (W["score_smooth"] >= THRESHOLD).astype(int)
```

## Метрики

| Метрика | Значение |
|---|---:|
| ROC-AUC | 0.914 |
| PR-AUC | 0.882 |
| Precision | 0.759 |
| Recall | 0.776 |
| F1 | 0.768 |
| False alarm rate, окна | 0.128 |
| Обнаружено интервалов | 34 из 34, 100% |
| Медианная задержка | -20 секунд |
| Медианный IoU | 0.78 |
| Ложные эпизоды | 2.16 в час |

Точечные метрики считаются по чистым окнам. На размеченных запусках около 1.8 ложных эпизодов в час, на длинном нормальном baseline около 3 в час из-за медленного дрейфа.

## Выводы

- Детектор находит все 34 размеченных интервала и уверенно ранжирует аномальные окна.
- Главное ограничение это ложные срабатывания при медленном дрейфе, особенно на длинном baseline.
- Для внедрения нужны адаптивная опора, многошкальные окна и порог под стоимость пропуска и ложной тревоги.

`conda_env.lock.yml` это полный экспорт окружения, оставлен для справки.
