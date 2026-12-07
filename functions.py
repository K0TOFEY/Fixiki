"""Расчёты и чтение данных для Flask-дашборда."""

import importlib.util
import logging
import socket
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import binom, mannwhitneyu, spearmanr
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

MAX_MISSING = 0.50  # Удаляем датчик, если больше половины значений пустые.
MIN_UNIQUE = 1  # Удаляем константы.
TRAIN_SHARE = 0.80  # Первые 80% по времени — учебный период.
MODEL_FIT_SHARE = 0.60  # Первые 60% — обучение; следующие 20% — выбор порога.
TOP_COUNT = 15  # Число датчиков в каждом рейтинге.
TREE_COUNT = 400  # Число деревьев в лесу.
MIN_LEAF = 5  # Минимум изделий в листе дерева.
RANDOM_SEED = 42  # Постоянное состояние генератора.
MIN_GROUP_ROWS = 3  # Минимум изделий каждого класса для сравнения.
MIN_BORDER_ROWS = 8  # Минимум годных изделий для расчёта границы.
MIN_CORRELATION_ROWS = 5  # Минимум пар для корреляции.
MAD_SCALE = 1.4826  # Переводим MAD в оценку сигмы.
MODEL_FEATURE_COUNT = 10
MODEL_REFERENCE_SENSORS = [
    "sensor_059", "sensor_103", "sensor_247", "sensor_519", "sensor_477",
    "sensor_205", "sensor_129", "sensor_033", "sensor_341", "sensor_021",
]
MODEL_FEATURE_VALIDATION_SHARE = 0.20
MODEL_MIN_FEATURE_VALIDATION_ROWS = 20
MODEL_LOGISTIC_C = 0.01  # Более сильная регуляризация для устойчивости на малой выборке.
MODEL_COST_LOGISTIC_C = 0.1
MODEL_COST_POSITIVE_WEIGHT = 16
MODEL_MIN_VALIDATION_PRECISION = 0.25
MODEL_COST_COMPARISON_PRECISION = 0.20
MODEL_UNDERSAMPLE_MIN_PRECISION = 0.10
MODEL_UNDERSAMPLE_RATIOS = (1, 2, 4)
MODEL_UNDERSAMPLE_LEAVES = (2, 5, 8)
MODEL_UNDERSAMPLE_TREES = 100
MIN_TARGET_RECALL = 0.50  # На валидации нужно находить не меньше половины брака.
MODEL_BOOTSTRAPS = 500  # Повторы для интервала ROC-AUC.
MODEL_LOW = 0.005  # Нижний квантиль обрезки признаков.
MODEL_HIGH = 0.995  # Верхний квантиль обрезки признаков.
logger = logging.getLogger(__name__)
RECENT_COUNT = 20  # Размер окна актуальных измерений.
SIGNAL_WINDOW = 20  # Окно раннего сигнала по доле брака.
RULE_N = 5  # Сколько браков нужно для правила N из M.
RULE_M = 20  # Размер окна правила N из M.
CUSUM_RUN_LENGTH = 300  # Целевая частота ложной тревоги CUSUM.
CUSUM_SIMULATIONS = 3000  # Повторы калибровки CUSUM.
WEEK_ALPHA = 0.01  # Граница недели соответствует коридору 99%.


def load_inputs(features_path=None, labels_path=None, csv_path=None):
    """Читает CSV либо пару файлов, проверяет метки и упорядочивает строки по времени."""
    if csv_path:
        source = pd.read_csv(csv_path)
        if "datetime" not in source or "label" not in source:
            raise ValueError("CSV должен содержать столбцы datetime и label.")
        times = pd.to_datetime(source.pop("datetime"), dayfirst=True)
        labels = pd.to_numeric(source.pop("label"))
        sensors = source.apply(pd.to_numeric, errors="coerce")
    else:
        if not features_path or not labels_path:
            raise ValueError("Нужен CSV либо оба файла датчиков и меток.")
        sensors = read_features(features_path)
        labels, times = read_labels(labels_path)
    if not set(labels.unique()).issubset({-1, 1}):
        raise ValueError("Допустимые метки: 1 (брак) и -1 (годное).")
    if len(sensors) != len(labels):
        raise ValueError("Число строк датчиков и меток не совпадает.")
    labels = pd.DataFrame({"label": labels.to_numpy(), "datetime": times})
    order = np.argsort(pd.to_datetime(labels["datetime"]).to_numpy(), kind="stable")
    return sensors.iloc[order].reset_index(drop=True), labels.iloc[order].reset_index(drop=True)


def read_features(path):
    """Читает датчики из файла без заголовка; пустые значения остаются NaN."""
    with open(path, encoding="utf-8") as source:
        rows = [line.split() for line in source.read().splitlines()]
    frame = pd.DataFrame(rows).apply(pd.to_numeric, errors="coerce")
    frame.columns = ["sensor_" + str(index).zfill(3) for index in range(frame.shape[1])]
    return frame


def read_labels(path):
    """Читает метку и дату из каждой строки labels.data."""
    with open(path, encoding="utf-8") as source:
        rows = source.read().splitlines()
    labels = []
    times = []
    for row in rows:
        parts = row.split('"')
        labels.append(int(parts[0].strip()))
        times.append(pd.to_datetime(parts[1], format="%d/%m/%Y %H:%M:%S"))
    return pd.Series(labels), pd.Series(times)


def clean_sensors(sensors):
    """Удаляет датчики с пропусками выше 50% и с одним или нулём значений."""
    missing = sensors.isna().mean()
    unique = sensors.nunique(dropna=True)
    remove_missing = list(missing[missing > MAX_MISSING].index)
    remove_unique = [name for name in unique[unique <= MIN_UNIQUE].index if name not in remove_missing]
    removed = remove_missing + remove_unique
    clean = sensors.drop(columns=removed)
    rows = []
    for name in removed:
        reason = "Пропусков больше 50%" if name in remove_missing else "0–1 уникальных значений"
        rows.append([name, reason, missing[name], unique[name]])
    table = pd.DataFrame(rows, columns=["Датчик", "Причина", "Пропусков", "Уникальных значений"])
    return clean, missing, remove_missing, remove_unique, table


def correct_p_values(p_values):
    """Поправляет p-значения методом Бенджамини—Хохберга."""
    count, order = len(p_values), np.argsort(p_values)
    values = np.array(p_values)[order] * count / np.arange(1, count + 1)
    values = np.minimum.accumulate(values[::-1])[::-1]
    adjusted = np.empty(count)
    adjusted[order] = np.minimum(values, 1)
    return adjusted


def mann_ranking(sensors, bad, split):
    """Ранжирует датчики тестом Манна—Уитни на заданном прошлом отрезке."""
    rows = []
    p_values = []
    for name in sensors.columns:
        good = sensors[name].iloc[:split][bad[:split] == 0].dropna()
        defect = sensors[name].iloc[:split][bad[:split] == 1].dropna()
        if len(good) < MIN_GROUP_ROWS or len(defect) < MIN_GROUP_ROWS:
            rows.append([name, 0.5, 1.0])
            p_values.append(1.0)
        else:
            test = mannwhitneyu(defect, good, alternative="two-sided")
            auc = test.statistic / (len(good) * len(defect))
            rows.append([name, max(auc, 1 - auc), test.pvalue])
            p_values.append(test.pvalue)
    result = pd.DataFrame(rows, columns=["Датчик", "AUC", "p"])
    result["q"] = correct_p_values(p_values)
    return result.sort_values(["AUC", "q"], ascending=[False, True]).head(TOP_COUNT)


def forest_ranking(sensors, bad, split, *, evaluate_auc=True):
    """Обучает лес на прошлом и возвращает важность признаков и AUC проверки."""
    train = sensors.iloc[:split]
    medians = train.median().fillna(0)
    model = RandomForestClassifier(n_estimators=TREE_COUNT, class_weight="balanced",
                                   min_samples_leaf=MIN_LEAF, random_state=RANDOM_SEED)
    model.fit(train.fillna(medians), bad[:split])
    ranking = pd.DataFrame({"Датчик": sensors.columns, "Важность": model.feature_importances_})
    ranking = ranking.sort_values("Важность", ascending=False).head(TOP_COUNT)
    score = None
    if evaluate_auc:
        test = sensors.iloc[split:].fillna(medians)
        if len(test) and len(np.unique(bad[split:])) == 2:
            score = roc_auc_score(bad[split:], model.predict_proba(test)[:, 1])
    return ranking, score


def choose_direction(good, defect, center):
    """Выбирает сторону датчика, где в опорной истории чаще был брак."""
    if len(defect) < MIN_GROUP_ROWS:
        return 1
    if defect.median() != center:
        return 1 if defect.median() > center else -1
    high = (defect > center).mean() - (good > center).mean()
    low = (defect < center).mean() - (good < center).mean()
    return -1 if low > high else 1


def make_borders(sensors, bad, split):
    """Считает односторонние робастные границы 2σ и 3σ по годным изделиям."""
    rows = []
    for name in sensors.columns:
        values = sensors[name].iloc[:split]
        good = values[(bad[:split] == 0) & values.notna()]
        defect = values[(bad[:split] == 1) & values.notna()]
        if len(good) < MIN_BORDER_ROWS:
            continue
        center = good.median()
        sigma = MAD_SCALE * np.median(np.abs(good.to_numpy() - center))
        if sigma <= 0 or not np.isfinite(sigma):
            continue
        direction = choose_direction(good, defect, center)
        rows.append([name, center, sigma, direction,
                     center + direction * 2 * sigma, center + direction * 3 * sigma])
    return pd.DataFrame(rows, columns=["Датчик", "Центр", "Сигма", "Направление", "Жёлтая", "Красная"])


def make_correlations(sensors, names, bad):
    """Считает попарные корреляции Спирмена между датчиками, временем и меткой."""
    frame = sensors[names].copy()
    frame["Время"] = np.arange(len(frame))
    frame["Брак (0/1)"] = bad
    return frame.corr(method="spearman", min_periods=MIN_CORRELATION_ROWS).fillna(0)


def make_weekly_data(sensors, labels, bad, borders, names):
    """Собирает недельные доли брака, медианы датчиков и выходы за жёлтые границы."""
    frame = pd.DataFrame({"Дата": labels["datetime"], "Брак": bad}).set_index("Дата")
    weekly = frame.resample("W-MON")["Брак"].agg(["sum", "count"])
    weekly["Доля"] = weekly["sum"] / weekly["count"]
    dates = labels["datetime"].dt.to_period("W").astype(str)
    heat = sensors[names].copy()
    heat["Неделя"] = dates
    for name in names:
        border = borders[borders["Датчик"] == name].iloc[0]
        direction = border["Направление"]
        zone = direction * (heat[name] - border["Центр"]) / border["Сигма"] >= 2
        heat[name] = zone.where(heat[name].notna())
    heatmap = heat.groupby("Неделя")[names].mean().T
    medians = sensors[names[:6]].copy()
    medians["Неделя"] = dates
    return weekly.reset_index(), heatmap, medians.groupby("Неделя")[names[:6]].median().reset_index()


def _ranked_model_sensors(clean, bad, train_end):
    if len(np.unique(bad[:train_end])) != 2 or not len(clean.columns):
        return []
    mann = mann_ranking(clean, bad, train_end)
    forest, _ = forest_ranking(clean, bad, train_end, evaluate_auc=False)
    mann_ranks = {
        name: rank for rank, name in enumerate(mann["Датчик"], start=1)
    }
    forest_ranks = {
        name: rank for rank, name in enumerate(forest["Датчик"], start=1)
    }
    candidates = set(mann_ranks) | set(forest_ranks)
    missing_rank = TOP_COUNT + 1
    combined_ranks = {
        name: (
            mann_ranks.get(name, missing_rank)
            + forest_ranks.get(name, missing_rank)
        ) / 2
        for name in candidates
    }
    return sorted(candidates, key=lambda name: (combined_ranks[name], name))[
        :MODEL_FEATURE_COUNT
    ]


def _feature_validation_metrics(clean, bad, names, train_end, validation_start):
    fitted = fit_logistic(clean, bad, names, validation_start)
    scores, _ = score_logistic(
        clean.iloc[validation_start:train_end], names, fitted
    )
    targets = bad[validation_start:train_end]
    return roc_auc_score(targets, scores), average_precision_score(targets, scores)


def model_sensors(clean, bad, train_end):
    """Select ranked features, falling back when they lose on an internal time split."""
    validation_start = int(train_end * (1 - MODEL_FEATURE_VALIDATION_SHARE))
    validation_bad = bad[validation_start:train_end]
    if (
        train_end - validation_start < MODEL_MIN_FEATURE_VALIDATION_ROWS
        or len(np.unique(bad[:validation_start])) != 2
        or len(np.unique(validation_bad)) != 2
        or not set(MODEL_REFERENCE_SENSORS).issubset(clean.columns)
    ):
        return _ranked_model_sensors(clean, bad, train_end)

    ranked_for_validation = _ranked_model_sensors(
        clean, bad, validation_start
    )
    if len(ranked_for_validation) < MODEL_FEATURE_COUNT:
        return _ranked_model_sensors(clean, bad, train_end)

    ranked_metrics = _feature_validation_metrics(
        clean, bad, ranked_for_validation, train_end, validation_start
    )
    reference_metrics = _feature_validation_metrics(
        clean, bad, MODEL_REFERENCE_SENSORS, train_end, validation_start
    )
    if all(
        reference >= ranked
        for reference, ranked in zip(reference_metrics, ranked_metrics)
    ):
        return MODEL_REFERENCE_SENSORS.copy()
    return _ranked_model_sensors(clean, bad, train_end)


def fit_logistic(sensors, bad, names, end, *, c=MODEL_LOGISTIC_C,
                 class_weight="balanced"):
    """Учится на прошлом: обрезает выбросы, заполняет пропуски и масштабирует признаки."""
    train = sensors[names].iloc[:end]
    lower = train.quantile(MODEL_LOW)
    upper = train.quantile(MODEL_HIGH)
    train = train.clip(lower=lower, upper=upper, axis="columns")
    medians = train.median().fillna(0)
    scaler = StandardScaler()
    model = LogisticRegression(class_weight=class_weight, C=c,
                               max_iter=1000, random_state=RANDOM_SEED)
    model.fit(scaler.fit_transform(train.fillna(medians)), bad[:end])
    return {"model": model, "low": lower, "high": upper, "medians": medians,
            "scaler": scaler}


def score_logistic(sensors, names, fitted):
    """Возвращает относительный балл и вклад каждого датчика."""
    values = sensors[names].clip(lower=fitted["low"], upper=fitted["high"], axis="columns")
    scaled = fitted["scaler"].transform(values.fillna(fitted["medians"]))
    scores = fitted["model"].decision_function(scaled)
    contributions = pd.DataFrame(scaled * fitted["model"].coef_[0], columns=names, index=sensors.index)
    return scores, contributions


def wilson_interval(defects, count):
    """Возвращает 95% интервал Уилсона для исторической доли брака."""
    if count == 0:
        return np.nan, np.nan
    rate = defects / count
    denominator = 1 + 1.96 ** 2 / count
    center = (rate + 1.96 ** 2 / (2 * count)) / denominator
    margin = 1.96 * np.sqrt(rate * (1 - rate) / count + 1.96 ** 2 / (4 * count ** 2)) / denominator
    return max(0, center - margin), min(1, center + margin)


def auc_interval(bad, scores):
    """Считает ROC-AUC и бутстрэп-интервал, сохраняя число обоих классов."""
    if len(np.unique(bad)) != 2:
        return None, [None, None]
    good_rows = np.flatnonzero(bad == 0)
    defect_rows = np.flatnonzero(bad == 1)
    random = np.random.default_rng(RANDOM_SEED)
    values = []
    for _ in range(MODEL_BOOTSTRAPS):
        sample = np.r_[random.choice(good_rows, len(good_rows), replace=True),
                       random.choice(defect_rows, len(defect_rows), replace=True)]
        values.append(roc_auc_score(bad[sample], scores[sample]))
    return roc_auc_score(bad, scores), np.quantile(values, [0.025, 0.975]).tolist()


def rolling_auc(sensors, bad, names, split):
    """Проверяет несколько последовательных отрезков, не перемешивая время."""
    scores = []
    targets = []
    folds = np.array_split(np.arange(split, len(bad)), min(4, len(bad) - split))
    for fold in folds:
        if len(fold) and len(np.unique(bad[:fold[0]])) == 2:
            fitted = fit_logistic(sensors, bad, names, int(fold[0]))
            fold_scores, _ = score_logistic(sensors.iloc[fold], names, fitted)
            scores.extend(fold_scores)
            targets.extend(bad[fold])
    auc, interval = auc_interval(np.array(targets), np.array(scores)) if targets else (None, [None, None])
    return auc, interval, len(targets)


def precision_at_minimum_recall_threshold(targets, scores):
    """Максимальная точность при полноте брака 50%"""
    targets = np.asarray(targets)
    scores = np.asarray(scores)
    if (
        targets.ndim != 1
        or scores.ndim != 1
        or len(targets) != len(scores)
        or not len(targets)
        or not set(np.unique(targets)).issubset({0, 1})
        or len(np.unique(targets)) != 2
    ):
        raise ValueError("Для выбора порога нужны годные изделия и брак.")

    eligible = []
    for candidate in np.unique(scores):
        predictions = scores >= candidate
        true_good, false_alarm, missed_defect, found_defect = confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).ravel()
        recall = found_defect / (found_defect + missed_defect)
        precision = found_defect / (found_defect + false_alarm)
        if recall >= MIN_TARGET_RECALL:
            eligible.append(
                (
                    precision,
                    recall,
                    float(candidate),
                    true_good,
                    false_alarm,
                    missed_defect,
                    found_defect,
                )
            )
    if not eligible:
        raise ValueError("Не удалось подобрать порог с полнотой брака не ниже 50%.")
    (
        precision,
        recall,
        threshold,
        true_good,
        false_alarm,
        missed_defect,
        found_defect,
    ) = max(eligible, key=lambda row: (row[0], row[1], row[2]))
    defect_count = int(np.sum(targets))
    return threshold, {
        "threshold": threshold,
        "count": len(targets),
        "defects": defect_count,
        "precision": precision,
        "recall": recall,
        "alerts": int(found_defect + false_alarm),
        "false_alarms": int(false_alarm),
        "false_alarm_rate": float(false_alarm / (false_alarm + true_good)),
        "missed_defect": int(missed_defect),
        "found_defect": int(found_defect),
    }


def precision_constrained_threshold(targets, scores, minimum_precision):
    """Максимизирует полноту при заданной минимальной точности на валидации."""
    targets = np.asarray(targets)
    scores = np.asarray(scores)
    if not len(targets) or len(np.unique(targets)) != 2:
        raise ValueError("Для выбора порога нужны годные изделия и брак.")
    eligible = []
    for candidate in np.unique(scores):
        predictions = scores >= candidate
        true_good, false_alarm, missed_defect, found_defect = confusion_matrix(
            targets, predictions, labels=[0, 1]
        ).ravel()
        precision = found_defect / (found_defect + false_alarm) if found_defect + false_alarm else 0
        if precision >= minimum_precision:
            recall = found_defect / (found_defect + missed_defect)
            eligible.append((recall, precision, float(candidate),
                             true_good, false_alarm, missed_defect, found_defect))
    if not eligible:
        raise ValueError(
            f"На валидации не найден порог с точностью не ниже {minimum_precision:.0%}."
        )
    recall, precision, threshold, true_good, false_alarm, missed_defect, found_defect = max(
        eligible, key=lambda row: (row[0], row[1], row[2])
    )
    return threshold, {
        "threshold": threshold,
        "count": len(targets),
        "defects": int(np.sum(targets)),
        "precision": precision,
        "recall": recall,
        "alerts": int(found_defect + false_alarm),
        "false_alarms": int(false_alarm),
        "false_alarm_rate": float(false_alarm / (false_alarm + true_good))
        if false_alarm + true_good else 0,
        "missed_defect": int(missed_defect),
        "found_defect": int(found_defect),
    }


def classification_metrics(targets, predictions):
    """Сводит бинарные метрики и матрицу ошибок при заданном пороге."""
    true_good, false_alarm, missed_defect, found_defect = confusion_matrix(
        targets, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": accuracy_score(targets, predictions),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "precision": precision_score(targets, predictions, zero_division=0),
        "recall": recall_score(targets, predictions, zero_division=0),
        "f1": f1_score(targets, predictions, zero_division=0),
        "true_good": int(true_good),
        "false_alarm": int(false_alarm),
        "missed_defect": int(missed_defect),
        "found_defect": int(found_defect),
        "alerts": int(found_defect + false_alarm),
        "false_alarm_rate": float(false_alarm / (false_alarm + true_good))
        if false_alarm + true_good else 0,
    }


def fit_undersampled_forest(values, bad, end, ratio, min_leaf, seed):
    """Обучает случайный лес после уменьшения числа годных только внутри train."""
    train_bad = bad[:end]
    defects = np.flatnonzero(train_bad == 1)
    good = np.flatnonzero(train_bad == 0)
    if not len(defects) or not len(good):
        raise ValueError("Для обучения нужны годные изделия и брак.")
    sampled_good = np.random.default_rng(seed).choice(
        good, size=min(len(good), ratio * len(defects)), replace=False
    )
    train_indices = np.sort(np.r_[defects, sampled_good])
    model = RandomForestClassifier(
        n_estimators=MODEL_UNDERSAMPLE_TREES,
        max_features="sqrt",
        min_samples_leaf=min_leaf,
        n_jobs=1,
        random_state=seed,
    )
    model.fit(values.iloc[train_indices], train_bad[train_indices])
    return model


def make_model(clean, bad, split, names=None):
    """Обучает модель, выбирает порог на валидации и проверяет на последних 20%."""
    fit_end = int(len(bad) * MODEL_FIT_SHARE)
    names = names if names is not None else model_sensors(clean, bad, fit_end)
    if len(names) < MODEL_FEATURE_COUNT or len(np.unique(bad[:fit_end])) != 2:
        return {"available": False, "reason": "Недостаточно ключевых датчиков или меток."}
    if len(np.unique(bad[fit_end:split])) != 2:
        return {"available": False, "reason": "В промежуточных 20% нет обоих классов для выбора порога."}
    fitted = fit_logistic(clean, bad, names, fit_end)
    scores, contributions = score_logistic(clean, names, fitted)
    if len(np.unique(bad[split:])) != 2:
        return {"available": False, "reason": "В последних 20% нет обоих классов для проверки."}
    threshold, threshold_selection = precision_at_minimum_recall_threshold(
        bad[fit_end:split], scores[fit_end:split]
    )
    test_bad = bad[split:]
    test_scores = scores[split:]
    test_predictions = (test_scores >= threshold).astype(int)
    default_predictions = (test_scores >= 0).astype(int)
    majority_class = int(np.bincount(test_bad).argmax())
    auc, interval = auc_interval(test_bad, test_scores)
    false_rate, hit_rate, _ = roc_curve(test_bad, test_scores)
    metrics = classification_metrics(test_bad, test_predictions)
    metrics.update({
        "count": len(test_bad),
        "defects": int(test_bad.sum()),
        "majority_label": -1 if majority_class == 0 else 1,
        "majority_accuracy": accuracy_score(
            test_bad, np.full_like(test_bad, majority_class)
        ),
    })
    default_metrics = classification_metrics(test_bad, default_predictions)
    reference = scores[-min(300, len(scores)):]
    elevated, high = np.quantile(reference, [0.80, 0.95])
    levels = ["Высокий" if score > high else "Повышенный" if score > elevated else "Обычный" for score in scores]
    rows = []
    for level in ["Обычный", "Повышенный", "Высокий"]:
        group = bad[split:][np.array([value == level for value in levels[split:]])]
        low, top = wilson_interval(int(group.sum()), len(group))
        rows.append([level, float(group.mean()) if len(group) else np.nan, len(group), low, top])
    summary = pd.DataFrame(rows, columns=["Уровень риска", "Доля брака", "Изделий", "Нижняя 95%", "Верхняя 95%"])
    rolling, rolling_interval, rolling_count = rolling_auc(clean, bad, names, split)
    return {"available": True, "sensors": names,
            "scores": scores, "contributions": contributions,
            "levels": levels, "summary": summary, "metrics": metrics,
            "threshold_selection": threshold_selection, "fit_end": fit_end,
            "default_metrics": default_metrics,
            "auc": auc, "interval": interval,
            "curve": pd.DataFrame({"Ложные срабатывания": false_rate, "Найденный брак": hit_rate}),
            "rolling_auc": rolling, "rolling_interval": rolling_interval, "rolling_count": rolling_count}


def make_model_comparison(clean, bad, split, names=None):
    """Сравнивает градиентный бустинг и XGBoost на одинаковых временных отрезках."""
    fit_end = int(len(bad) * MODEL_FIT_SHARE)
    names = names if names is not None else model_sensors(clean, bad, fit_end)
    if len(names) < MODEL_FEATURE_COUNT or len(np.unique(bad[:fit_end])) != 2:
        return {"available": False, "reason": "Недостаточно ключевых датчиков или меток."}
    if len(np.unique(bad[fit_end:split])) != 2:
        return {"available": False, "reason": "В промежуточных 20% нет обоих классов для выбора порога."}
    if len(np.unique(bad[split:])) != 2:
        return {"available": False, "reason": "В последних 20% нет обоих классов для проверки."}

    try:
        from xgboost import XGBClassifier
    except ModuleNotFoundError as error:
        if error.name != "xgboost":
            raise
        xgb_classifier = None
    else:
        xgb_classifier = XGBClassifier

    train = clean[names].iloc[:fit_end]
    lower = train.quantile(MODEL_LOW)
    upper = train.quantile(MODEL_HIGH)
    medians = train.clip(lower=lower, upper=upper, axis="columns").median().fillna(0)
    values = clean[names].clip(lower=lower, upper=upper, axis="columns").fillna(medians)
    sample_weight = compute_sample_weight("balanced", bad[:fit_end])

    model_specs = [
        ("Градиентный бустинг", GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=2,
            min_samples_leaf=5, subsample=0.8, random_state=RANDOM_SEED,
        )),
        ("XGBoost", xgb_classifier(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1, tree_method="hist", n_jobs=1,
            random_state=RANDOM_SEED, eval_metric="logloss",
        ) if xgb_classifier else None),
    ]
    results = []
    for name, model in model_specs:
        if model is None:
            results.append({
                "name": name,
                "available": False,
                "reason": "XGBoost не установлен. Установите зависимости из requirements.txt.",
            })
            continue
        model.fit(values.iloc[:fit_end], bad[:fit_end], sample_weight=sample_weight)
        validation_scores = model.predict_proba(values.iloc[fit_end:split])[:, 1]
        threshold, threshold_selection = precision_at_minimum_recall_threshold(
            bad[fit_end:split], validation_scores
        )
        test_scores = model.predict_proba(values.iloc[split:])[:, 1]
        test_bad = bad[split:]
        metrics = classification_metrics(
            test_bad, (test_scores >= threshold).astype(int)
        )
        metrics.update({"count": len(test_bad), "defects": int(test_bad.sum())})
        default_metrics = classification_metrics(
            test_bad, (test_scores >= 0.5).astype(int)
        )
        results.append({
            "name": name,
            "available": True,
            "threshold": threshold,
            "threshold_selection": threshold_selection,
            "metrics": metrics,
            "default_metrics": default_metrics,
            "default_threshold": 0.5,
            "auc": roc_auc_score(test_bad, test_scores),
        })

    return {"available": True, "fit_end": fit_end, "split": split, "models": results}


def _automl_autogluon(train, train_bad, validation, test):
    from autogluon.tabular import TabularPredictor

    with tempfile.TemporaryDirectory(prefix="fixiki-autogluon-") as path:
        train_data = train.copy()
        train_data["label"] = train_bad
        predictor = TabularPredictor(
            label="label",
            problem_type="binary",
            eval_metric="roc_auc",
            path=path,
            verbosity=0,
        )
        fit_options = {}
        if importlib.util.find_spec("torch") is None:
            fit_options["excluded_model_types"] = ["NN_TORCH", "FASTAI"]
        predictor.fit(
            train_data,
            time_limit=30,
            presets="medium_quality",
            num_cpus=1,
            num_gpus=0,
            **fit_options,
        )
        validation_scores = predictor.predict_proba(validation)[1].to_numpy()
        test_scores = predictor.predict_proba(test)[1].to_numpy()
    return validation_scores, test_scores


def _automl_pycaret(train, train_bad, validation, test):
    from pandas.io.formats.style import Styler

    if not hasattr(Styler, "applymap") and hasattr(Styler, "map"):
        # PyCaret 3 uses the Styler method removed in pandas 3.
        setattr(Styler, "applymap", Styler.map)

    import sklearn.utils

    if not hasattr(sklearn.utils, "_print_elapsed_time"):
        from sklearn.utils._user_interface import _print_elapsed_time

        # PyCaret 3 imports this helper from its old sklearn.utils namespace.
        setattr(sklearn.utils, "_print_elapsed_time", _print_elapsed_time)

    from pycaret.classification import compare_models, setup

    train_data = train.copy()
    train_data["label"] = train_bad
    setup(
        data=train_data,
        target="label",
        session_id=RANDOM_SEED,
        fold_strategy="timeseries",
        fold=3,
        data_split_shuffle=False,
        data_split_stratify=False,
        fold_shuffle=False,
        n_jobs=1,
        html=False,
        verbose=False,
        memory=False,
    )
    model = compare_models(sort="AUC", n_select=1, budget_time=1, verbose=False)
    return (
        model.predict_proba(validation)[:, 1],
        model.predict_proba(test)[:, 1],
    )


def _automl_mljar(train, train_bad, validation, test):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from supervised.automl import AutoML

    with tempfile.TemporaryDirectory(prefix="fixiki-mljar-") as path:
        automl = AutoML(
            mode="Perform",
            total_time_limit=30,
            algorithms="auto",
            eval_metric="auc",
            results_path=path,
            validation_strategy={
                "validation_type": "kfold",
                "k_folds": 3,
                "shuffle": False,
            },
            golden_features=False,
            features_selection=False,
            train_ensemble=True,
        )
        automl.fit(train, train_bad)
        validation_scores = automl.predict_proba(validation)[:, 1]
        test_scores = automl.predict_proba(test)[:, 1]
    return validation_scores, test_scores


def _automl_h2o(train, train_bad, validation, test):
    import h2o
    from h2o.automl import H2OAutoML

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    try:
        h2o.init(
            ip="127.0.0.1",
            port=port,
            nthreads=1,
            max_mem_size="2G",
            verbose=False,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "Для H2O AutoML требуется установленная Java (JRE или JDK)."
        ) from error
    try:
        train_data = h2o.H2OFrame(train)
        train_data["label"] = h2o.H2OFrame(pd.DataFrame({"label": train_bad}))[
            "label"
        ].asfactor()
        validation_data = h2o.H2OFrame(validation)
        test_data = h2o.H2OFrame(test)
        automl = H2OAutoML(
            max_runtime_secs=30,
            seed=RANDOM_SEED,
            sort_metric="AUC",
            nfolds=3,
            verbosity="warn",
        )
        automl.train(x=list(train.columns), y="label", training_frame=train_data)
        validation_scores = automl.leader.predict(validation_data)["p1"].as_data_frame().iloc[:, 0].to_numpy()
        test_scores = automl.leader.predict(test_data)["p1"].as_data_frame().iloc[:, 0].to_numpy()
    finally:
        h2o.shutdown(prompt=False)
    return validation_scores, test_scores


def _automl_flaml(train, train_bad, validation, test):
    from flaml import AutoML

    automl = AutoML()
    automl.fit(
        X_train=train,
        y_train=train_bad,
        task="classification",
        metric="roc_auc",
        time_budget=30,
        eval_method="holdout",
        split_type="time",
        split_ratio=0.2,
        n_jobs=1,
        seed=RANDOM_SEED,
        verbose=0,
    )
    return (
        automl.predict_proba(validation)[:, 1],
        automl.predict_proba(test)[:, 1],
    )


def _automl_tpot(train, train_bad, validation, test):
    from tpot import TPOTClassifier

    automl = TPOTClassifier(
        generations=None,
        population_size=20,
        max_time_mins=0.5,
        max_eval_time_mins=0.25,
        scorers=["roc_auc"],
        cv=TimeSeriesSplit(n_splits=3),
        n_jobs=1,
        processes=False,
        random_state=RANDOM_SEED,
        verbose=0,
    )
    automl.fit(train, train_bad)
    if not hasattr(automl, "predict_proba"):
        raise RuntimeError("Выбранный TPOT-пайплайн не поддерживает predict_proba.")
    return (
        automl.predict_proba(validation)[:, 1],
        automl.predict_proba(test)[:, 1],
    )


AUTOML_RUNNERS = [
    ("AutoGluon", "autogluon", "autogluon.tabular", _automl_autogluon),
    ("PyCaret", "pycaret", "pycaret", _automl_pycaret),
    ("MLJAR", "supervised", "mljar-supervised", _automl_mljar),
    ("H2O AutoML", "h2o", "h2o", _automl_h2o),
    ("FLAML", "flaml", "flaml", _automl_flaml),
    ("TPOT", "tpot", "tpot", _automl_tpot),
]


def make_automl_comparison(clean, bad, split, names=None):
    """Runs optional AutoML packages on the same chronological model splits."""
    fit_end = int(len(bad) * MODEL_FIT_SHARE)
    names = names if names is not None else model_sensors(clean, bad, fit_end)
    if len(names) < MODEL_FEATURE_COUNT or len(np.unique(bad[:fit_end])) != 2:
        reason = "Недостаточно ключевых датчиков или меток."
        return {
            "available": False,
            "reason": reason,
            "fit_end": fit_end,
            "split": split,
            "models": [
                {"name": name, "available": False, "reason": reason}
                for name, _, _, _ in AUTOML_RUNNERS
            ],
        }
    if len(np.unique(bad[fit_end:split])) != 2:
        reason = "В промежуточных 20% нет обоих классов для выбора порога."
        return {
            "available": False,
            "reason": reason,
            "fit_end": fit_end,
            "split": split,
            "models": [
                {"name": name, "available": False, "reason": reason}
                for name, _, _, _ in AUTOML_RUNNERS
            ],
        }
    if len(np.unique(bad[split:])) != 2:
        reason = "В последних 20% нет обоих классов для проверки."
        return {
            "available": False,
            "reason": reason,
            "fit_end": fit_end,
            "split": split,
            "models": [
                {"name": name, "available": False, "reason": reason}
                for name, _, _, _ in AUTOML_RUNNERS
            ],
        }

    train = clean[names].iloc[:fit_end].copy()
    lower = train.quantile(MODEL_LOW)
    upper = train.quantile(MODEL_HIGH)
    medians = train.clip(lower=lower, upper=upper, axis="columns").median().fillna(0)
    values = (
        clean[names]
        .clip(lower=lower, upper=upper, axis="columns")
        .fillna(medians)
        .reset_index(drop=True)
    )
    train = values.iloc[:fit_end].reset_index(drop=True)
    validation = values.iloc[fit_end:split].reset_index(drop=True)
    test = values.iloc[split:].reset_index(drop=True)
    train_bad = bad[:fit_end]
    validation_bad = bad[fit_end:split]
    test_bad = bad[split:]
    results = []

    for name, import_name, package, runner in AUTOML_RUNNERS:
        try:
            validation_scores, test_scores = runner(
                train, train_bad, validation, test
            )
            if (
                len(validation_scores) != len(validation_bad)
                or len(test_scores) != len(test_bad)
                or not np.isfinite(validation_scores).all()
                or not np.isfinite(test_scores).all()
            ):
                raise ValueError("Модель вернула некорректные оценки.")
            threshold, threshold_selection = precision_at_minimum_recall_threshold(
                validation_bad, validation_scores
            )
            metrics = classification_metrics(
                test_bad, (test_scores >= threshold).astype(int)
            )
            metrics.update({"count": len(test_bad), "defects": int(test_bad.sum())})
            default_metrics = classification_metrics(
                test_bad, (test_scores >= 0.5).astype(int)
            )
            results.append({
                "name": name,
                "available": True,
                "threshold": threshold,
                "threshold_selection": threshold_selection,
                "metrics": metrics,
                "default_metrics": default_metrics,
                "default_threshold": 0.5,
                "auc": roc_auc_score(test_bad, test_scores),
            })
        except ModuleNotFoundError as error:
            logger.warning("Для AutoML-платформы %s не найден модуль %s.", name, error.name)
            reason = (
                f"Пакет {package} не установлен. Установите: pip install {package}."
                if error.name in {import_name, import_name.split(".")[0]}
                else f"Не найден модуль {error.name}, необходимый для {name}."
            )
            results.append({
                "name": name,
                "available": False,
                "reason": reason,
            })
        except Exception as error:
            logger.exception("AutoML-платформа %s завершилась с ошибкой.", name)
            results.append({
                "name": name,
                "available": False,
                "reason": f"Не удалось выполнить AutoML: {error}",
            })

    available = any(model["available"] for model in results)
    comparison = {
        "available": available,
        "fit_end": fit_end,
        "split": split,
        "models": results,
    }
    if not available:
        comparison["reason"] = "Ни один AutoML-инструмент не удалось запустить."
    return comparison


def make_cusum_threshold(rate):
    """Калибрует порог CUSUM по симуляциям с целевой частотой ложной тревоги 1/300."""
    rate = min(max(rate, 0.0001), 0.5)
    target = min(max(rate * 2, rate + 0.01), 0.5)
    random = np.random.default_rng(RANDOM_SEED)
    counts = random.binomial(1, rate, size=(CUSUM_SIMULATIONS, CUSUM_RUN_LENGTH))
    change = counts * np.log(target / rate) + (1 - counts) * np.log((1 - target) / (1 - rate))
    current = np.zeros(CUSUM_SIMULATIONS)
    maximum = np.zeros(CUSUM_SIMULATIONS)
    for column in range(CUSUM_RUN_LENGTH):
        current = np.maximum(0, current + change[:, column])
        maximum = np.maximum(maximum, current)
    return float(np.quantile(maximum, 1 - 1 / CUSUM_RUN_LENGTH)), target


def make_online_signals(bad, rate):
    """Строит CUSUM и правило 5 из 20 для последовательности изделий."""
    threshold, target = make_cusum_threshold(rate)
    increment = bad * np.log(target / rate) + (1 - bad) * np.log((1 - target) / (1 - rate))
    cusum = np.zeros(len(bad))
    alarms = np.zeros(len(bad), dtype=bool)
    total = 0
    for index in range(len(bad)):
        total = max(0, total + increment[index])
        cusum[index] = total
        if total >= threshold:
            alarms[index] = True
            total = 0
    recent_bad = pd.Series(bad).rolling(RULE_M, min_periods=RULE_M).sum().to_numpy()
    rule_alarm = recent_bad >= RULE_N
    active = False
    for index in range(len(rule_alarm)):
        if rule_alarm[index] and active:
            rule_alarm[index] = False
        elif rule_alarm[index]:
            active = True
        else:
            active = False
    return {"cusum": cusum, "cusum_alarm": alarms, "threshold": threshold,
            "rule_alarm": rule_alarm, "rule_count": recent_bad}


def make_attention(data, index):
    """Показывает ключевые датчики, их зоны и частоту брака за жёлтой границей."""
    rows = []
    for name in data["keys"]:
        value = data["clean"].loc[index, name]
        border = data["borders"][data["borders"]["Датчик"] == name].iloc[0]
        signed = border["Направление"] * (value - border["Центр"]) / border["Сигма"] if pd.notna(value) else np.nan
        if pd.notna(signed) and signed >= 2:
            mask = border["Направление"] * (data["clean"][name] - border["Центр"]) / border["Сигма"] >= 2
            count = int(mask.sum())
            defects = int(data["bad"][mask.to_numpy()].sum())
            zone = "красная" if signed >= 3 else "жёлтая"
            boundary = border["Красная"] if signed >= 3 else border["Жёлтая"]
            rows.append([name, zone, value, boundary, signed, defects / count if count else 0, count, index])
    return pd.DataFrame(rows, columns=["Датчик", "Зона", "Значение", "Граница", "Сигмы", "Доля брака", "Изделий", "Номер изделия"])


def check_manual_value(data, name, value):
    """Сравнивает ручное значение с границей и добавляет историческую частоту брака."""
    border = data["borders"][data["borders"]["Датчик"] == name].iloc[0]
    sigma = border["Направление"] * (value - border["Центр"]) / border["Сигма"]
    zone = "Высокая" if sigma >= 3 else "Повышенная" if sigma >= 2 else "Обычная"
    mask = border["Направление"] * (data["clean"][name] - border["Центр"]) / border["Сигма"] >= 2
    count = int(mask.sum())
    rate = float(data["bad"][mask.to_numpy()].mean()) if count else np.nan
    return [name, value, zone, round(sigma, 2), rate, count]


def make_growth_periods(weekly, rate):
    """Находит последовательные недели выше верхней биномиальной границы."""
    weekly = weekly.copy()
    weekly["Верхняя граница"] = binom.ppf(0.99, weekly["count"], rate) / weekly["count"]
    weekly["Выше границы"] = weekly["Доля"] > weekly["Верхняя граница"]
    periods = []
    start = None
    quiet = 0
    for index, row in weekly.iterrows():
        if row["Выше границы"] and start is None:
            start = index
        if start is not None and row["Выше границы"]:
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet == 2 or index == weekly.index[-1]:
                periods.append({"start": start, "end": index - quiet})
                start = None
                quiet = 0
    if start is not None:
        periods.append({"start": start, "end": weekly.index[-1]})
    return periods


def report_alarm(times, bad, frequency, rate, start):
    """Возвращает первую дату, когда агрегированный отчёт превысил коридор."""
    frame = pd.DataFrame({"Дата": times, "Брак": bad}).set_index("Дата")
    report = frame.resample(frequency)["Брак"].agg(["sum", "count"])
    report["end"] = report.index + pd.tseries.frequencies.to_offset(frequency)
    report["upper"] = binom.ppf(0.99, report["count"], rate)
    for _, row in report.iterrows():
        if row["end"] >= start and row["sum"] > row["upper"]:
            return row["end"]
    return None


def extra_defects(bad, times, start, detected, rate):
    """Считает превышение фактического брака над базовым до обнаружения."""
    if detected is None:
        return None
    mask = (times >= start) & (times <= detected)
    return int(bad[mask].sum() - mask.sum() * rate)


def late_detection(data):
    """Собирает шкалы и сроки дневного, недельного, месячного и раннего сигналов."""
    times = data["labels"]["datetime"]
    bad = data["bad"]
    periods = make_growth_periods(data["weekly"], data["ordinary"])
    online = make_online_signals(bad, data["ordinary"])
    rows = []
    for period in periods:
        first_week = data["weekly"].loc[period["start"], "Дата"]
        last_week = data["weekly"].loc[period["end"], "Дата"]
        start = times[(times >= first_week - pd.Timedelta(days=6)) & (times <= first_week)].min()
        end = times[(times >= last_week - pd.Timedelta(days=6)) & (times <= last_week)].max()
        starts = np.flatnonzero(times >= start)
        start_index = int(starts[0]) if len(starts) else len(bad)
        detected = {"День": report_alarm(times, bad, "D", data["ordinary"], start),
                    "Неделя": report_alarm(times, bad, "W-MON", data["ordinary"], start),
                    "Месяц": report_alarm(times, bad, "MS", data["ordinary"], start),
                    "CUSUM": first_alarm(times, online["cusum_alarm"], start_index),
                    "5 из 20": first_alarm(times, online["rule_alarm"], start_index)}
        row = {"Начало": start, "Конец": end}
        for method, date in detected.items():
            row[method] = date
            row[method + " · лишний брак"] = extra_defects(bad, times, start, date, data["ordinary"])
        rows.append(row)
    return {"periods": periods, "table": pd.DataFrame(rows), "online": online}


def first_alarm(times, alarms, start):
    """Ищет первое срабатывание после начала периода роста."""
    found = np.flatnonzero(alarms[start:])
    return times.iloc[start + int(found[0])] if len(found) else None


def calculate(sensors, labels):
    """Считает показатели, рейтинги, датчики, модель и сигналы для всех страниц."""
    bad = (labels["label"].to_numpy() == 1).astype(int)
    split = int(len(sensors) * TRAIN_SHARE)
    clean, missing, remove_missing, remove_unique, removed = clean_sensors(sensors)
    mann = mann_ranking(clean, bad, split)
    forest, forest_auc = forest_ranking(clean, bad, split)
    keys = list(dict.fromkeys(mann["Датчик"].tolist() + forest["Датчик"].tolist()))
    borders = make_borders(clean, bad, split)
    keys = [name for name in keys if name in borders["Датчик"].tolist()]
    dates = labels["datetime"].iloc[:split]
    daily = pd.DataFrame({"Дата": dates, "Брак": bad[:split]}).set_index("Дата").resample("D")["Брак"].mean()
    ordinary = float(daily.median())
    weekly, heatmap, medians = make_weekly_data(clean, labels, bad, borders, keys)
    model_fit_end = int(len(bad) * MODEL_FIT_SHARE)
    model_features = model_sensors(clean, bad, model_fit_end)
    result = {"sensors": sensors, "clean": clean, "labels": labels, "bad": bad,
              "missing": missing, "remove_missing": remove_missing, "remove_unique": remove_unique,
              "removed": removed, "mann": mann, "forest": forest, "keys": keys, "borders": borders,
              "weekly": weekly, "heatmap": heatmap, "medians": medians, "ordinary": ordinary,
              "correlations": make_correlations(clean, keys, bad), "split": split,
              "forest_auc": forest_auc, "model_features": model_features,
              "model": make_model(clean, bad, split, model_features)}
    result["late"] = late_detection(result)
    return result
