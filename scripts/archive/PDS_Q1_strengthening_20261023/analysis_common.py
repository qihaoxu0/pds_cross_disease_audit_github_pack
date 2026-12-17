"""Side-effect-free loaders and fixed-weight metrics for the new sensitivity analyses."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'PDS_text_research_20261021'
COHORT_SHA = '4109962f0869de404526b6d50671d520754900ac5fc2ade93119b4d5eee6b03d'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def writej(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def rawload(raw):
    text = raw.decode('utf-8-sig')
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_data():
    path = BASE / 'cohort.jsonl'
    assert sha(path) == COHORT_SHA
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    src = ROOT / 'sources/training_search_20261021/downloaded_records'
    raw = {'test': rawload((src / 'TCM_SD_test.json').read_bytes())}
    with zipfile.ZipFile(src / 'TCM_SD_TCM_SD_train_dev.zip') as archive:
        raw.update({key: rawload(archive.read(key + '.json')) for key in ['train', 'dev']})
    for row in rows:
        split, index = row['row_id'].split(':')
        record = raw[split][int(index)]
        assert record['syndrome'] == row['original_syndrome']
        fields = [str(record.get(key, '') or '') for key in ['chief_complaint', 'description', 'detection']]
        assert '\n'.join(fields) == row['text']
        row['exam'] = fields[2]
    return rows


def scenarios(rows):
    result = [('internal_group_split',
               [i for i, r in enumerate(rows) if r['group_split'] == 'train'],
               [i for i, r in enumerate(rows) if r['group_split'] == 'dev'],
               [i for i, r in enumerate(rows) if r['group_split'] == 'test'])]
    for domain in sorted({r['domain'] for r in rows}):
        test = [i for i, r in enumerate(rows) if r['domain'] == domain]
        forbidden = {rows[i]['dependence_group'] for i in test}
        source = [i for i, r in enumerate(rows) if r['domain'] != domain and r['dependence_group'] not in forbidden]
        result.append(('holdout_' + domain,
                       [i for i in source if rows[i]['group_split'] == 'train'],
                       [i for i in source if rows[i]['group_split'] == 'dev'], test))
    for name, train, dev, test in result:
        groups = [{rows[i]['dependence_group'] for i in part} for part in [train, dev, test]]
        assert not any(groups[a] & groups[b] for a, b in [(0, 1), (0, 2), (1, 2)]), name
    return result


def group_weights(rows):
    counts = Counter(r['dependence_group'] for r in rows)
    return np.array([1. / counts[r['dependence_group']] for r in rows])


def balanced_training_weights(rows):
    base = group_weights(rows)
    y = np.array([r['target'] for r in rows])
    weights = base.copy()
    for label in [0, 1]:
        weights[y == label] *= base.sum() / (2 * base[y == label].sum())
    return weights * len(rows) / weights.sum()


class FixedScoreMetrics:
    """Precompute score tie bins; bootstrap changes only evaluation weights."""
    def __init__(self, y, score, threshold):
        self.y = np.asarray(y, dtype=int)
        self.score = np.asarray(score, dtype=float)
        assert np.isfinite(self.score).all()
        self.unique, self.bin = np.unique(self.score, return_inverse=True)
        self.pred = self.score >= threshold

    def __call__(self, weight):
        w = np.asarray(weight, dtype=float)
        pos = np.bincount(self.bin, weights=w * self.y, minlength=len(self.unique))
        neg = np.bincount(self.bin, weights=w * (1 - self.y), minlength=len(self.unique))
        positive, negative = pos.sum(), neg.sum()
        auc = float(np.sum(pos * (np.cumsum(neg) - neg + .5 * neg)) / (positive * negative)) if positive and negative else None
        pc, nc = np.cumsum(pos[::-1]), np.cumsum(neg[::-1])
        precision = np.divide(pc, pc + nc, out=np.zeros_like(pc), where=(pc + nc) > 0)
        ap = float(np.sum(pos[::-1] * precision) / positive) if positive else None
        tp = float(w[self.pred & (self.y == 1)].sum())
        fp = float(w[self.pred & (self.y == 0)].sum())
        fn, tn = float(positive - tp), float(negative - fp)
        positive_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        negative_f1 = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.
        return {'AUROC': auc, 'AP': ap, 'macro_F1': .5 * (positive_f1 + negative_f1),
                'PDS_precision': tp / (tp + fp) if tp + fp else 0.,
                'PDS_recall': tp / positive if positive else None,
                'specificity': tn / negative if negative else None,
                'prevalence': float(positive / w.sum()),
                'confusion_weighted': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}}


def dev_threshold(y, score, weight):
    candidates = np.unique(np.r_[np.quantile(score, np.linspace(0, 1, 101)), np.nextafter(max(score), np.inf)])
    best = None
    for threshold in candidates:
        value = FixedScoreMetrics(y, score, threshold)(weight)['macro_F1']
        key = (value, -abs(float(threshold) - float(np.median(score))))
        if best is None or key > best[0]:
            best = (key, float(threshold))
    return best[1]


def group_bootstrap(rows, systems, reps=1000, seed=20261023):
    groups = sorted({r['dependence_group'] for r in rows})
    lookup = {g: i for i, g in enumerate(groups)}
    which = np.array([lookup[r['dependence_group']] for r in rows])
    base = group_weights(rows)
    rng = np.random.default_rng(seed)
    keys = ['AUROC', 'AP', 'macro_F1', 'PDS_precision', 'PDS_recall', 'specificity']
    arrays = {name: {key: [] for key in keys} for name in systems}
    for _ in range(reps):
        mult = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        weights = base * mult[which]
        for name, system in systems.items():
            values = system(weights)
            for key in keys:
                arrays[name][key].append(np.nan if values[key] is None else values[key])
    intervals = {}
    for name in arrays:
        intervals[name] = {}
        for key in keys:
            values = np.array(arrays[name][key])
            valid = values[np.isfinite(values)]
            intervals[name][key] = {'valid': len(valid), 'percentile_95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else None}
    return intervals, arrays
