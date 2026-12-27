"""Event-driven addressed radio with local epoch/lease checks at physical service start."""
import numpy as np
from hybmatch_dispatch import PARAMS
from fleet_core.radio import Radio, POINTS, PROTOCOLS, radio_roll

OPERATING = {'Loose':(.20,.45,.10),'Balanced':(.50,.72,.25),'Strict':(1.,1.,.50)}
LeaseRadio = Radio
def run_episode(scenario, episode, *, point=(3.,.15), setting='Balanced', split='test', n=9, m=18,
                protocol='Lease-Frontier-CORAL', env_factory=Radio, slot_factory=None):
    params = dict(PARAMS)
    params['repair'],params['ttl_service'],params['ttl_guard'] = OPERATING[setting]
    def factory(*args):
        env=env_factory(*args)
        if slot_factory is not None:
            env.slot_factory=slot_factory
        return env
    return radio_roll(scenario,episode,protocol,point,params,split,n,m,env_factory=factory)

