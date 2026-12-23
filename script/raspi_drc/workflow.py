"""Synthetic per-output and multi-output A/B/A2 using shared analysis."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np
from scipy.io.wavfile import write

from .backend import MockBackend
from .model import atomic_json, fingerprint, load
from .paths import CONFIG_DIR, RUNS_DIR
from .filters import update_profile
from .level_search import search_level
from .measurement import measure_repeats, output_plan
from .feedback import evaluate, residual_candidate

from .numerics import core


def run(config, output, destination, progress=lambda stage: None):
    if config["measurement"]["positions"] != ["driver_center"]:
        raise ValueError("模擬測定は固定1点のみ対応")
    row = output_plan(config, [output])[0]
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    backend = MockBackend(config)
    metadata = dict(simulated=True, output=output, settings_hash=fingerprint(config), complete=False)
    atomic_json(destination/'run.json', metadata)
    lo, hi = row['measurement_hz']
    duration = config['measurement']['duration_s']
    calibration = (np.array([20, 20000]), np.zeros(2))
    def update(stage):
        atomic_json(destination/'progress.json', dict(simulated=True, stage=stage))
        progress(stage)

    def measure(label):
        update(label)
        def capture(repeat, stem):
            y, peak = backend.capture(x, output)
            write(stem.with_suffix('.wav'), core.FS, y.astype(np.float32))
            return y, dict(output_peak_dbfs=float(core.db(peak)))
        magnitude, mask, spread, _ = measure_repeats(
            destination, label, x, marker, p1, p2, [lo,hi], duration,
            calibration, config['quality'], config['measurement']['repeats'], capture)
        return magnitude, mask, spread


    try:
        update('模擬マイク・初期レベル確認')
        limits = config['measurement'].get('level_search')
        mic_cap = 10**(limits['mic_peak_max_dbfs']/20) if limits else .98
        ambient = backend.ambient(core.FS)
        if (len(ambient) != core.FS or not np.isfinite(ambient).all()
                or np.std(ambient) <= 1e-12 or np.max(abs(ambient)) >= mic_cap):
            raise ValueError('模擬マイク入力異常')
        def probe(level):
            tone = core.sweep(lo, hi, .45, level, .025)
            short = np.zeros(3*core.FS, np.float32)
            short[core.FS:core.FS+len(tone)] = tone
            recording, peak = backend.capture(short, output)
            if len(recording) != len(short):
                raise ValueError('レベル試験の録音長不正')
            result = core.analyze_short(recording, tone, 1)
            result['output_peak_dbfs'] = float(core.db(peak))
            return result

        attempts = []
        def level_progress(state):
            if state['state'] != 'testing':
                attempts.append(state)
                atomic_json(destination/'preflight.json', dict(state, attempts=attempts))
            atomic_json(destination/'progress.json', dict(simulated=True, stage='測定レベル試験', level=state))
            progress('測定レベル試験')

        if limits is None:
            # Older configurations have no approved automatic escalation limits.
            preflight = probe(row['initial_dbfs'])
            atomic_json(destination/'preflight.json', preflight)
            if preflight['snr_db'] < config['quality']['snr_db']:
                raise ValueError('初期レベルのSNR不足・増音条件未設定')
            selected_level = row['initial_dbfs']
        else:
            selected_level = search_level(probe, row['initial_dbfs'], row['measurement_max_dbfs'],
                                          row['measurement_max_dbfs'], config['quality']['snr_db'],
                                          limits, .45, level_progress)
        metadata['measurement_level_dbfs'] = selected_level
        atomic_json(destination/'run.json', metadata)
        x, marker, p1, p2 = core.make_signal(lo, hi, duration, selected_level)
        a = measure('A')
        mags, band = core.extract({('center', output): a}, *row['correction_hz'], config)
        errors, anchor = core.errors(mags, band, config)
        update('設計')
        filters, predicted = core.fit_peq(errors, band, config)
        atomic_json(destination/'candidate.json', dict(simulated=True, filters=filters))
        backend.apply_filters(output, filters)
        b = measure('B')
        backend.filters.clear()
        a2 = measure('A2')
        for measurement in (b, a2):
            core.extract({('center', output): measurement}, *row['correction_hz'], config)
        comparison = evaluate(a[0], b[0], a2[0], band, config, anchor, filters)
        accepted = comparison['accepted']
        if accepted:
            backend.apply_filters(output, filters)
        feedback = residual_candidate(b[0] if accepted else a[0], band, config, anchor, filters if accepted else [])
        result = dict(simulated=True, **comparison, feedback=feedback,
                      best_filters=filters if accepted else [], frequency_hz=core.GRID[band].tolist(),
                      before=(a[0]-anchor[0])[band].tolist(), target=core.target(config)[band].tolist(),
                      predicted=(a[0]-anchor[0]+predicted)[band].tolist(), after=(b[0]-anchor[0])[band].tolist())
        atomic_json(destination/'report.json', result)
        metadata.update(complete=True, accepted=accepted)
        atomic_json(destination/'run.json', metadata)
        update('完了')
        return result
    except Exception as exc:
        backend.filters.clear()
        atomic_json(destination/'failure.json', dict(simulated=True, reason=str(exc)))
        raise
    finally:
        backend.mute()


def run_all(config, destination, progress=lambda stage: None):
    """Run the existing protected A/B/A2 workflow for every approved output."""
    outputs = output_plan(config)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    metadata = dict(simulated=True, settings_hash=fingerprint(config), complete=False,
                    outputs=[row['id'] for row in outputs])
    atomic_json(destination/'run.json', metadata)
    result = dict(simulated=True, batch=True, complete=False, outputs=[], total_outputs=len(outputs))
    try:
        for index, row in enumerate(outputs, 1):
            channel = row['physical_channel']
            def update(stage):
                message = f'{index}/{len(outputs)} · {row["name"]} (DAC {channel}) · {stage}'
                atomic_json(destination/'progress.json', dict(simulated=True, stage=message,
                            output=row['id'], physical_channel=channel, completed_outputs=index-1))
                progress(message)
            update('準備')
            measured = run(config, row['id'], destination/f'ch{channel}', update)
            summary = {key:measured[key] for key in ('accepted', 'before_db', 'after_db', 'improvement_db', 'baseline_drift_db', 'best_filters')}
            result['outputs'].append(dict(summary, id=row['id'], name=row['name'], physical_channel=channel,
                                          measurement_hz=row['measurement_hz'], correction_hz=row['correction_hz'],
                                          report_path=f'ch{channel}/report.json'))
            atomic_json(destination/'report.json', result)
        result['complete'] = True
        metadata['complete'] = True
        atomic_json(destination/'report.json', result)
        atomic_json(destination/'run.json', metadata)
        atomic_json(destination/'progress.json', dict(simulated=True, stage='完了', completed_outputs=len(outputs)))
        return result
    except (Exception, KeyboardInterrupt) as error:
        atomic_json(destination/'failure.json', dict(simulated=True, reason=str(error)))
        atomic_json(destination/'progress.json', dict(simulated=True, stage='停止', completed_outputs=len(result['outputs'])))
        raise


def main():
    parser = argparse.ArgumentParser(description='音出しを行わない模擬A/B/A2')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--output', default='out1')
    selection.add_argument('--all', action='store_true', help='全有効出力を順番に模擬測定・比較')
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--publish', action='store_true', help='採用した模擬PEQを保存')
    args = parser.parse_args()
    destination = args.destination or RUNS_DIR/'raspi_mock'/(
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    config = load(CONFIG_DIR/'mock_settings.json')
    if args.all:
        if args.publish:
            parser.error('一括測定の候補は各出力の結果に保存します')
        result = run_all(config, destination, lambda stage: print(stage, flush=True))
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return
    result = run(config, args.output, destination,
                 lambda stage: print(stage, flush=True))
    if args.publish and result['accepted']:
        update_profile(config, args.output, result['best_filters'])
    print(json.dumps({key: result[key] for key in ('accepted', 'before_db', 'after_db', 'improvement_db')}),
          flush=True)


if __name__ == '__main__':
    main()
