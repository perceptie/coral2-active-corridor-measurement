"""Share independently restartable episode shards among non-overlapping CPU lanes."""
from radio_audit import *
import fcntl
def worker(idx):
    if idx==0 and int(sys.argv[1])==46 and not (ROOT/"parity.json").exists():
        raise FileNotFoundError("The historical comparison needs the released parity.json")
    total=0
    for job in jobs(['strict','radio2','radio1','radio0','stop']):
        g,e=job
        p=ROOT/'shards'/f'{g}_{e}.json'
        if p.exists():continue
        with (ROOT/'tmp'/f'{g}_{e}.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if p.exists():continue
            do(job);total+=1
    return total
if __name__=='__main__':
    n=int(sys.argv[1])
    execute(worker,range(n),n)
