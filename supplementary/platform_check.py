"""Hash freshly generated rows against the reference run, ignoring only wall clocks."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def project(source,part):
    single=part=='bay'
    path=source/'code'/('perception_clearing' if single else 'compound_stress')
    fields=('stage','seed','regime','sensor','method','protocol') if single else ('sc','ep','sensor','arm')
    clocks=('planner_ms','policy_ms','dep_search_ms') if single else ()
    files=sorted((path/'rows').glob('*.json'))
    if len(files)!=(840 if single else 50):
        raise ValueError(f'Incomplete {part} shard list ({len(files)})')
    data={}
    for f in files:
        x=json.loads(f.read_bytes())
        for row in x if single else x['episodes']:
            key=encode([row[k] for k in fields]).decode()
            if key in data:
                raise ValueError('Duplicate '+key)
            for k in clocks:
                row.pop(k)
            data[key]=row
    if len(data)!=(37320 if single else 1800):
        raise ValueError(f'Wrong number of {part} keys')
    results=dict(records=len(data),digest=sha256(encode(data)).hexdigest())
    if single:
        traces={p.name:sha256(p.read_bytes()).hexdigest() for p in (path/'online').glob('*.json')}
        if len(traces)!=260:
            raise ValueError('Incomplete online recordings')
        results.update(traces=len(traces),trace_digest=sha256(encode(traces)).hexdigest())
    return results

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path,help='Experiment directory containing code/ and its raw outputs')
    parser.add_argument('--part',choices=['bay','compound','both'],default='both')
    args=parser.parse_args()
    report=json.loads(Path(__file__).with_name('platforms.json').read_bytes())
    mismatch=False
    for name in ['bay','compound'] if args.part=='both' else [args.part]:
        actual=project(args.run,name)
        matches=[k for k in ('linux','macos') if actual==report[name][k]]
        print(name,actual,'matches',matches)
        mismatch |= 'linux' not in matches
    if mismatch:
        raise SystemExit('Fresh rows differ from the Linux reference. See platforms.json for observed differences.')

if __name__=='__main__':
    main()
