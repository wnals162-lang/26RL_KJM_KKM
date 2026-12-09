"""Full/random power baselines and a TRAIN-only coordinate teacher."""
from __future__ import annotations
import numpy as np

class UnsupportedBaseline(ValueError):pass

def choose(env,method,rng=None):
    rng=np.random.default_rng(0) if rng is None else rng
    n,a=env.n_agents,env.n_actions
    if env.config.get('power_policy','discrete')!='discrete':
        raise UnsupportedBaseline('Only the declared 41-level discrete power domain is supported')
    levels=np.asarray(env.config['power_levels_w'],float)
    guarded=bool(env.config.get('actuator_guard_enabled',False))
    mask=np.asarray(env.action_mask(),dtype=bool) if guarded else np.ones((n,a),dtype=bool)
    if mask.shape!=(n,a) or not mask.any(-1).all():raise ValueError('Nonempty legal actions required')
    legal=[np.flatnonzero(row) for row in mask]
    maximum=np.asarray([indices[int(np.argmax(levels[indices%len(levels)]))] for indices in legal],int)
    if method=='maximum':return maximum,False,dict(csi='none_for_power',actuator_guard_applied=guarded)
    if method=='random':
        actions=np.asarray([rng.choice(indices) for indices in legal]) if guarded else rng.integers(a,size=n)
        return actions,False,dict(csi='none_for_power',actuator_guard_applied=guarded)
    if method=='coordinate':
        current=maximum.copy();evaluations=0
        for _ in range(int(env.config.get('coordinate_sweeps',3))):
            previous=current.copy()
            for agent in range(n):
                indices=legal[agent]
                batch=np.repeat(current[None,:],len(indices),axis=0);batch[:,agent]=indices
                result=env.evaluate_actions(batch,return_details=True);evaluations+=len(indices)
                current=batch[int(np.argmax(result['utility']))]
            if np.array_equal(previous,current):break
        return current,False,dict(csi='global_current',oracle=True,candidate_evaluations=evaluations,
            actuator_guard_applied=guarded)
    raise UnsupportedBaseline('Only maximum/random evaluation and coordinate teacher are supported')
