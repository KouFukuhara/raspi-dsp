"""Compact read-only status for automation and human monitoring."""
import argparse
import json
import time
from urllib.request import urlopen

BASE = 'http://127.0.0.1:8765'


def _read(path):
    with urlopen(BASE + path, timeout=5) as response:
        return json.load(response)


def summarize(status, live):
    progress = status.get('progress') or {}
    report = status.get('report') or {}
    outputs = report.get('outputs') or report.get('initial_outputs') or []
    reference = report.get('virtual_references') or {}
    combined = report.get('manual_full_comparison') or report.get('combined') or {}
    return dict(
        run_id=status.get('id'), running=bool(status.get('running')),
        pending=status.get('pending'), position=progress.get('position'),
        stage=progress.get('stage'), output=progress.get('output'),
        repeat=progress.get('repeat'), reason=progress.get('reason'),
        complete=report.get('complete'), resolution=status.get('resolution'),
        failure=status.get('failure'),
        outputs=[{key:row.get(key) for key in
                  ('id','accepted','before_db','after_db','improvement_db','reason')}
                 for row in outputs],
        reference={position:{'valid_outputs':sum(
            all(t.get('phase_bins',0)>0 for t in row.get('trials',[]))
            and bool(row.get('trials')) for row in value.get('outputs',[])),
            'group_baseline_measured':bool(value.get('group_baseline_measured'))}
            for position,value in reference.items()},
        combined=[{key:row.get(key) for key in
                   ('id','accepted','before_db','after_db','improvement_db','baseline_drift_db','reason')}
                  for row in combined.get('groups',[])],
        dsp={key:live.get(key) for key in ('state','muted','clipped_samples','configuration_hash')},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true', help='Report significant changes until measurement ends')
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    previous = None
    while True:
        result = summarize(_read('/api/hat/status'), _read('/api/live'))
        # Repeat counter and transient mute changes do not trigger log lines.
        event = {key:value for key,value in result.items() if key not in ('repeat','dsp')}
        event['dsp'] = {key:value for key,value in result['dsp'].items() if key in ('state','clipped_samples')}
        if event != previous or not args.watch:
            print(json.dumps(result,ensure_ascii=False,separators=(',',':')),flush=True)
            previous=event
        if not args.watch or not result['running']:
            return
        time.sleep(max(1., min(args.interval,60.)))


if __name__ == '__main__':
    main()
