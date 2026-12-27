"""Rebuild passive probes from an uninstrumented source for an optional comparison."""
import argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('source',type=Path,help='Uninstrumented radio source')
parser.add_argument('output',type=Path,help='New file for the instrumented code')
args=parser.parse_args()
s=args.source.read_text()
def insert(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)
insert('protocol,changed,front):','protocol,changed,front,audit=None):')
insert("            goal=(int(m),int(k[j]),int(v.epoch[m]),'primary')", """            # Record only accepted moves from a still-valid commitment.
            # The original eligibility, improvement test and command remain unchanged.
            if audit is not None and own_live and not blocked and m!=old:
                if lease and current.expiry<now:
                    audit.append('expired')
                else:
                    audit.append('opportunity')
            goal=(int(m),int(k[j]),int(v.epoch[m]),'primary')""")
insert('        self.source_msg={};self.belief_cache={}', '''        self.source_msg={};self.belief_cache={}
        self.direct=defaultdict(set)
        self.singlehop=defaultdict(set)
        self.eligible_swaps=defaultdict(set)
        self.revision_triggers=Counter()''')
insert('        self.belief_ids.add(msg.seq)','''        self.belief_ids.add(msg.seq)
        self.source_msg[msg.seq]=msg''')
insert('            t=time.perf_counter_ns()\n            proposal=', '''            audit=[]
            t=time.perf_counter_ns()
            proposal=''')
insert('self.proto,changed,self.front)','self.proto,changed,self.front,audit)')
insert("            if self.state[i]==1 and cause in self.belief_ids:self.blast[cause].add(i)", """            if self.state[i]==1:
                assert cause in self.belief_ids
                self.blast[cause].add(i)
                if isinstance(msg,Belief):
                    assert cause==msg.seq
                    self.singlehop[cause].add(i)
                    if audit==['opportunity']:
                        self.eligible_swaps[cause].add(i)
                        if self.proto==PROTOCOLS[-1]:
                            # Fail on an out-of-neighborhood decision before counting;
                            # do not truncate or project lease decisions onto the cap.
                            assert m==msg.bay and self.front[msg.bay,i]
                            self.direct[cause].add(i)
                        elif m==msg.bay and self.front[msg.bay,i]:
                            # Ungated controls: report both the comparable subset
                            # and all one-hop swaps in the update log.
                            self.direct[cause].add(i)
                        self.revision_triggers['live_swap']+=1
                    elif audit==['expired']:
                        self.revision_triggers['expired']+=1
                    else:self.revision_triggers['other_one_hop']+=1
                elif msg is None:self.revision_triggers['local']+=1
                else:self.revision_triggers['intent']+=1""")
with args.output.open('x') as f:
    f.write(s)
