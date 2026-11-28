"""Refit original scSurv in each of five historical-cohort patient folds."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import run_paper_scsurv_100 as baseline
from run_paper_scsurv_100 import BASE, OUT as ARCHIVE, ROOT, read, save, sha, stamp

OUT = ROOT / 'outputs/exploratory_old_423_20261118/full_model_cross_validation'
SEEDS = tuple(range(100, 105))
LABELS = ('train', 'validation', 'test')


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'experiment_protocol.json').exists():
        return verify_protocol()

    import numpy as np
    from sklearn.model_selection import StratifiedKFold, train_test_split

    archived = baseline.verify_contract()
    with (BASE / 'patient_clinical.csv').open(encoding='utf-8-sig', newline='') as stream:
        patients = list(csv.DictReader(stream))
    ids = [row['sample_id'] for row in patients]
    events = np.array([int(row['event']) for row in patients])
    assert len(ids) == len(set(ids)) == 423 and int(events.sum()) == 219

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    folds = {}
    for fold, ((fit, test), seed) in enumerate(zip(splitter.split(events, events), SEEDS)):
        val_seed = 2026 + fold
        train, validation = train_test_split(fit, test_size=.2, stratify=events[fit], random_state=val_seed)
        indices = dict(zip(LABELS, (train.tolist(), validation.tolist(), test.tolist())))
        assert sorted(sum(indices.values(), [])) == list(range(len(ids)))
        folds[str(seed)] = {
            'fold': fold + 1,
            'indices': indices,
            'sample_ids': {name: [ids[i] for i in indices[name]] for name in LABELS},
            'event_counts': {name: int(events[indices[name]].sum()) for name in LABELS},
            'validation_seed': val_seed,
            'torch_seed': 2026111500 + seed,
        }
    assert sorted(i for fold in folds.values() for i in fold['indices']['test']) == list(range(len(ids)))

    archive_protocol = ARCHIVE / 'experiment_protocol.json'
    protocol = {
        'created_Asia_Shanghai': stamp(),
        'target_folds': 5,
        'bulk_split_seeds': list(SEEDS),
        'outer_split_seed': 2026,
        'folds': folds,
        'evaluation': archived['evaluation'],
        'primary_paper_sha256': archived['primary_paper_sha256'],
        'input_sha256': archived['input_sha256'],
        'code_sha256': {
            **archived['code_sha256'],
            str(Path(baseline.__file__).relative_to(ROOT)): archived['run_script_sha256'],
            str(archive_protocol.relative_to(ROOT)): sha(archive_protocol),
            str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
        },
        'scope': 'Historical 423-patient exploratory baseline. Fresh VAE, deconvolution and Cox fits in every fold.',
        'expression_scope': 'Same fixed old 5000-gene input. The author deconvolution fits all bulk expression including test folds. Test survival outcomes are not used to train or early-stop the Cox head.',
        'historical_limit': 'The old cohort omits 32 valid follow-up records. This is an internal patient-outcome check in this cohort.',
        'state_scope': 'Evaluates the original scSurv risk score, without reclustering or refitting the exploratory patient subtypes.',
    }
    save(OUT / 'experiment_protocol.json', protocol)
    return verify_protocol()


def verify_protocol():
    protocol = read(OUT / 'experiment_protocol.json')
    for relative, digest in {**protocol['input_sha256'], **protocol['code_sha256']}.items():
        assert sha(ROOT / relative) == digest, relative
    assert sha(baseline.PAPER) == protocol['primary_paper_sha256']
    return protocol


def run_fold(seed, path):
    import numpy as np
    import torch
    import scsurv.dataset as dataset

    fold = verify_protocol()['folds'][str(seed)]

    def use_frozen_fold(manager, bulk_seed, _validation_fraction, _test_fraction, events):
        assert seed == bulk_seed
        for name, indices in fold['indices'].items():
            assert int(np.asarray(events)[indices].sum()) == fold['event_counts'][name]
            setattr(manager, f'{name}_idx', torch.tensor(indices, dtype=torch.long))

    dataset.BulkDataManager.bulk_split = use_frozen_fold
    baseline.OUT = OUT
    baseline.verify_contract = verify_protocol
    baseline.run_seed(seed, path)
    saved = read(path / 'patient_split.json')
    assert saved['indices'] == fold['indices'] and saved['sample_ids'] == fold['sample_ids']
    assert read(path / 'verification_results.json')['all_passed']
    assert read(path / 'saved_result_verification.json')['passed']
    save(path / 'fold_verification.json', {'passed': True, 'fold': fold['fold'],
                                          'split_exactly_matches_frozen_plan': True})


def write_summary(paths, folds):
    import numpy as np
    import pandas as pd

    predictions = []
    rows = []
    for path, fold in zip(paths, folds):
        metrics = read(path / 'survival_metrics.json')['results']['test']
        scores = pd.read_csv(path / 'patient_risk_scores.csv', index_col='sample_id', float_precision='round_trip')
        train = scores.loc[scores.split.eq('train'), 'risk_score'].to_numpy()
        test = scores.loc[fold['sample_ids']['test'], ['survival_times', 'event', 'risk_score', 'high_risk_train_median']].copy()
        test['fold'] = fold['fold']
        test['risk_training_percentile'] = (test.risk_score.to_numpy()[:, None] >= train[None, :]).mean(axis=1)
        predictions.append(test)
        row = {'fold': fold['fold'], 'path': str(path.relative_to(OUT)),
               'patients': len(test), 'events': int(test.event.sum()), 'C_index': metrics['c_index'],
               'logrank_p': metrics['logrank_p_train_median_cut']}
        row.update({f'AUC_{int(auc["years"])}y': auc['auc'] for auc in metrics['auc']})
        rows.append(row)

    oof = pd.concat(predictions, verify_integrity=True)
    assert len(oof) == 423 and oof.event.sum() == 219
    oof.to_csv(OUT / 'out_of_fold_predictions.csv', encoding='utf-8-sig')
    pd.DataFrame(rows).to_csv(OUT / 'test_metrics_by_fold.csv', index=False, encoding='utf-8-sig')
    values = np.asarray([row['C_index'] for row in rows])
    protocol = verify_protocol()
    save(OUT / 'cross_validation_summary.json', {
        'scope': protocol['scope'],
        'expression_scope': protocol['expression_scope'],
        'historical_limit': protocol['historical_limit'],
        'state_scope': protocol['state_scope'],
        'test_predictions': len(oof),
        'mean_test_C_index': float(values.mean()),
        'sd_test_C_index': float(values.std(ddof=1)),
        'folds': rows,
        'raw_scores': 'Scores from separate Cox fits can have different offsets and scale. Summarize within-fold C-index.',
    })


def batch():
    import msvcrt

    protocol = initialize()
    with (OUT / 'coordinator.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        paths = []
        folds = [protocol['folds'][str(seed)] for seed in SEEDS]
        for seed, fold in zip(SEEDS, folds):
            parent = OUT / f'fold_{fold["fold"]:02}'
            parent.mkdir(exist_ok=True)
            attempts = sorted(parent.glob('attempt_*'))
            complete = [path for path in attempts if (path / 'fold_verification.json').exists()]
            if complete:
                assert len(complete) == 1 and read(complete[0] / 'fold_verification.json')['passed']
                paths.append(complete[0])
                continue
            path = parent / f'attempt_{len(attempts) + 1:02}'
            path.mkdir()
            status = {'target': 5, 'completed': len(paths), 'current_fold': fold['fold'],
                      'current_attempt': str(path.relative_to(OUT)), 'coordinator_pid': os.getpid()}
            save(OUT / 'batch_status.json', {'updated_Asia_Shanghai': stamp(), 'phase': 'running', **status})
            child = [sys.executable, '-X', 'utf8', '-u', str(Path(__file__)), '--fold-seed', str(seed), '--run-dir', str(path)]
            with (path / 'stdout.log').open('w', encoding='utf8') as stdout, (path / 'stderr.log').open('w', encoding='utf8') as stderr:
                result = subprocess.run(child, cwd=ROOT, stdout=stdout, stderr=stderr)
            if result.returncode:
                save(OUT / 'batch_status.json', {'updated_Asia_Shanghai': stamp(), 'phase': 'failed',
                                                'exit_code': result.returncode, 'stderr': str(path / 'stderr.log'), **status})
                raise RuntimeError(f'Fold {fold["fold"]} stopped. See {path / "stderr.log"}')
            assert read(path / 'fold_verification.json')['passed']
            paths.append(path)
        write_summary(paths, folds)
        save(OUT / 'batch_status.json', {'updated_Asia_Shanghai': stamp(), 'phase': 'complete', 'completed': len(paths), 'target': 5})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--init', action='store_true')
    mode.add_argument('--fold-seed', type=int, choices=SEEDS)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.init:
        initialize()
        print('Verified archived source and input. Frozen five mutually exclusive test folds.')
    elif args.fold_seed is not None:
        if args.run_dir is None:
            parser.error('--run-dir required with --fold-seed')
        run_fold(args.fold_seed, args.run_dir)
    else:
        batch()
