"""UMiPower-control study: matched 80k discrete comparisons with a separate teacher ablation."""
from __future__ import annotations
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from itertools import cycle
from pathlib import Path
import numpy as np
from . import ROOT
from .configuration import base_config,profile,model_cases,implementation,digest
from .json_io import atomic_json_save as save,atomic_json_once as once


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure(root,name,sealed=False):
    cfg=base_config(name)
    protocol=dict(schema_version=1,profile=profile(name),physical_and_learning_defaults=cfg,
        cases=model_cases(cfg,name),implementation=implementation(),
        topology='4 physical sites / 7 directional sectors, site A:1/2/7 B:4/5 C:3 D:6',
        selection_metric='maximum complete-bank post-warmup VALIDATION PF utility among initial and trained checkpoints; no incumbent fallback or extra throughput/EE gate; TEST never selects',
        source_scope='independently generated local TRAIN/VAL/TEST; no parent project or pretrained policy dependency',
        service_reference='independent all-10W greedy-PF trajectory; reward compares causal EMAs; evaluation compares matching complete measured windows',
        actuator_guard='disabled for both new policies; 0..10W available including exact OFF; soft power/slew costs retained',
        policy_comparison='shared DQN, DDQN and MAPPO-GRU start randomly with equal physical PPO/Q interaction budgets and 41 discrete actions; MAPPO-GRU+BC is an added-resource teacher initialization treatment',
        constrained_learning='same service_guarded_pf objective and common TRAIN-calibrated reward scale for all four; no tail/efficiency residual, adaptive dual or incumbent gate',
        teacher_scope='only mappo_gru_bc receives 10 TRAIN episodes x 1000 teacher slots and 10 epochs of actor-only BC; no VAL/TEST demonstrations; teacher cost is separate from the matched RL budget',
        value_learning='Q replay and target networks versus PPO TRAIN-only PopArt; same execution observation but GRU memory and central critic add structure/training information; not a pure same-architecture algorithm comparison',
        checkpoint_schedule='same five nominal candidates: zero RL slots (random initial or post-BC), 25%, 50%, 75%, 100%; full-bank VAL PF maximum, duplicate weight states evaluated once',
        budget_scope='RL budget is physical slots, not sevenfold agent transitions; teacher generation, BC optimizer steps, calibration, validation and TEST are reported as additional costs',
        channel_scope='3GPP UMi large-scale and element patterns; reduced narrowband clustered fast fading, not full SCM',
        external_logging=False,test_generated_after_selection=True)
    once(root/'protocol.json',protocol)
    if not sealed and ((root/'selection_locked.json').exists() or (root/'data/test').exists()):
        raise ValueError('Study sealed: training/selection cannot be changed after TEST exists')
    return protocol


def bank_hashes(root,splits):
    rows=[r for r in read(root/'data/manifest.json') if r['split'] in splits]
    return {r['path']:sha(root/'data'/r['path']) for r in rows}


def check(name='pilot'):
    import torch,h5py,matplotlib
    from .topology import make_topology
    from .antenna import element_positions
    cfg=base_config(name)
    assert make_topology(cfg)['site_positions'].shape==(4,3)
    assert element_positions(cfg).shape==(16,3)
    print('Runtime OK: four sites, seven sectors, 140 UEs, 4x4 ports, 3.5 GHz.')
    print('DQN/DDQN/MAPPO-GRU random starts; optional TRAIN-only actor BC. No external dataset or checkpoint is required.')



def plan(name):
    p=profile(name);cases=model_cases(base_config(name),name)
    return dict(profile=p,models=[c['label'] for c in cases],
        training_physical_steps=len(cases)*len(p['training_seeds'])*p['steps'],
        channel_shape=[base_config(name)["episode_slots"],7,140,16],uncompressed_H_bytes_per_episode=base_config(name)["episode_slots"]*7*140*16*8,
        generated_train_episodes=len(p['train_channel_seeds']),frozen_reference_models=0,
        new_channel_episodes=sum(len(p[k]) for k in ('train_channel_seeds','validation_channel_seeds','test_channel_seeds')),
        extra_cost='Channel generation, calibration, checkpoint validation, baselines and TEST are additional',
        teacher_physical_steps=base_config(name)['teacher_episodes']*base_config(name)['teacher_slots_per_episode'],
        teacher_agent_examples=base_config(name)['teacher_episodes']*base_config(name)['teacher_slots_per_episode']*7,
        teacher_cache_scope='one TRAIN-only demonstration cache shared by BC seeds; not consumed by non-BC cases',
        teacher_pretrain_epochs=base_config(name)['teacher_pretrain_epochs'],
        trainable_models=len(cases),training_agent_transitions=len(cases)*len(p['training_seeds'])*p['steps']*7,
        all_random_initialization=False,cold_start_models=[c['label'] for c in cases if not c['config']['teacher_pretrain']],
        bc_models=[c['label'] for c in cases if c['config']['teacher_pretrain']],actions_per_agent=41,
        nominal_checkpoint_steps=[0,*range(p['steps']//4,p['steps']+1,p['steps']//4)],
        expected_test_rows=len(cases)*len(p['training_seeds'])+2,
        no_experiment_started=True)


def shared_train_rows(data_root,cfg):
    from .datasets import _contained,_validate_episode
    data_root=Path(data_root).resolve();rows=read(data_root/'manifest_train.json')
    if [row['seed'] for row in rows]!=cfg['train_channel_seeds']:raise ValueError('TRAIN seed declaration changed')
    for row in rows:
        expected='train_'+str(rows.index(row)).zfill(3)+'_seed'+str(row['seed'])
        if row['split']!='train' or row['episode_id']!=expected or row['path']!='train/'+expected+'.h5':
            raise ValueError('TRAIN manifest must contain local generated episodes')
        actual=_validate_episode(_contained(data_root,data_root/row['path']),row['seed'],expected,'train',request=cfg)
        if any(row.get(key)!=value for key,value in actual.items()):raise ValueError('TRAIN episode metadata changed')
    return rows



def reference_plan(root):
    # Existing Previous experimental results remain contextual evidence, never a warm-start or
    # an extra evaluated family in this matched-budget experiment.
    return []


def validate_references(plan):
    if plan!=[]:raise ValueError('Power-control study does not declare previous-policy TEST references')


def reference_job(spec):
    return evaluation_job(spec)


def merge_data(root,name,include_test=False):
    from .datasets import _validate_episode,_contained
    cfg=base_config(name);data_root=root/'data'
    train=shared_train_rows(data_root,cfg)
    if read(data_root/'manifest_train.json')!=train:raise ValueError('Local TRAIN provenance changed')
    if include_test and not (root/'selection_locked.json').exists():raise ValueError('TEST needs model selection lock')
    rows=list(train)
    for split in ('validation','test') if include_test else ('validation',):
        entries=read(data_root/f'manifest_{split}.json')
        if [r['seed'] for r in entries]!=cfg[f'{split}_channel_seeds']:raise ValueError('Fresh channel seeds differ')
        for i,r in enumerate(entries):
            eid=f"{split}_{i:03d}_seed{r['seed']}"
            if r['episode_id']!=eid or r['path']!=f'{split}/{eid}.h5' or r['split']!=split:
                raise ValueError('Only local generated split paths are allowed')
            details=_validate_episode(_contained(data_root,data_root/r['path']),r['seed'],eid,split,request=cfg)
            if any(r.get(k)!=v for k,v in details.items()):raise ValueError('Channel manifest metadata differs')
        rows.extend(entries)
    if len({r['seed'] for r in rows})!=len(rows):raise ValueError('Physical channel seed leakage')
    save(data_root/'manifest.json',rows)
    return rows


def prepare(root,name):
    from .datasets import generate_split
    ensure(root,name);cfg=base_config(name)
    once(root/'generation_config.json',cfg)
    generate_split(cfg,root/'data','train',cfg['train_channel_seeds'])
    generate_split(cfg,root/'data','validation',cfg['validation_channel_seeds'])
    merge_data(root,name)
    prepare_service(root,cfg,['train','validation'])
    prepare_teacher(root,name)


def service_config(root,cfg):
    resolved=dict(cfg,service_reference_root=str((Path(root)/'service_reference').resolve()))
    if cfg.get('teacher_pretrain',False):
        resolved['teacher_dataset_path']=str((Path(root)/'teacher/coordinate_train.npz').resolve())
    else:
        resolved.pop('teacher_dataset_path',None)
    return resolved


def prepare_teacher(root,name):
    from umi.data_io import read_bank
    from power_control.distillation import collect_teacher_dataset
    cases=[case for case in model_cases(base_config(name),name) if case['config'].get('teacher_pretrain',False)]
    if len(cases)!=1:raise ValueError('Power-control study requires exactly one teacher-initialized treatment')
    cfg=service_config(root,cases[0]['config'])
    bank=read_bank(Path(root)/'data',lazy=True,splits=['train'])
    try:
        metadata=collect_teacher_dataset(cfg,bank['train'],cfg['teacher_dataset_path'])
        once(Path(root)/'teacher/manifest.json',metadata)
        print(f"TRAIN teacher ready: {metadata.get('physical_steps','cached')} physical steps; VALIDATION/TEST excluded",flush=True)
    finally:bank.close()


def teacher_hashes(root):
    directory=Path(root)/'teacher'
    return {p.name:sha(p) for p in sorted(directory.glob('*')) if p.is_file() and p.suffix in ('.json','.npz')}


def prepare_service(root,cfg,splits):
    from umi.data_io import read_bank
    from .service_reference import ensure_reference
    bank=read_bank(Path(root)/'data',lazy=True,splits=splits)
    try:
        for split in splits:
            for ep in bank[split]:
                ensure_reference(cfg,ep,Path(root)/'service_reference')
                print(f"Service reference ready: {ep['episode_id']}",flush=True)
    finally:bank.close()


def service_hashes(root):
    directory=Path(root)/'service_reference'
    return {p.name:sha(p) for p in sorted(directory.glob('*')) if p.is_file() and p.suffix in ('.json','.npz')}


def calibrate(root,name,case_cfg):
    from umi.data_io import read_bank
    from power_control.environment import ResearchEnv
    # One TRAIN-only dense-grid calibration for both policy representations.
    canonical=service_config(root,dict(base_config(name),power_policy='discrete',reward_name='service_guarded_pf',reward='service_guarded_pf',reward_scale=1.))
    identity={k:v for k,v in canonical.items() if k not in ('reward_scale','protocol_sha256')}
    path=root/'scales'/f'{digest(identity)[:16]}.json'
    if path.exists():return read(path)['scale']
    cfg=dict(canonical,reward_scale=1.)
    bank=read_bank(root/'data',lazy=True,splits=['train']);values=[];ids=[]
    try:
        for ep in bank['train'][:int(cfg.get('calibration_episodes',3))]:
            env=ResearchEnv(cfg,ep);obs,_=env.reset(seed=int(ep['seed']));rng=np.random.default_rng(731)
            ids.append(ep['episode_id'])
            try:
                for slot in range(min(int(cfg.get('calibration_slots',1000)),env.n_slots)):
                    action=np.asarray([rng.choice(np.flatnonzero(mask)) for mask in obs['action_mask']])
                    obs,_,t,tr,info=env.step(action)
                    if slot>=min(int(cfg.get('evaluation_warmup_slots',300)),env.n_slots-1):
                        values.extend(info['raw_rewards'])
                    if t or tr:break
            finally:env.close()
    finally:bank.close()
    a=np.asarray(values,float);scale=max(float(np.percentile(np.abs(a),95)),1e-3)
    save(path,dict(source_split='train',episode_ids=ids,configuration_sha256=digest(identity),scale=scale,raw_mean=float(a.mean()),raw_std=float(a.std()),
        raw_p01=float(np.percentile(a,1)),raw_p99=float(np.percentile(a,99)),
        rule='one fixed post-warmup TRAIN 95th absolute percentile divisor per objective; no evaluation fitting or clipping'))
    return scale


def weight_hash(path):
    import hashlib,torch
    payload=torch.load(path,map_location='cpu',weights_only=True);h=hashlib.sha256()
    for key in ('network_state_dict','actor_state_dict','critic_state_dict'):
        for name,value in sorted(payload.get(key,{}).items()):
            h.update((key+name+str(tuple(value.shape))).encode());h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def select_candidate(candidates,cfg):
    floor=float(cfg.get('service_validation_sector_floor',.9))
    if cfg.get('validation_selection')=='pf_utility':
        chosen=max(candidates,key=lambda c:c['metrics']['pf_utility'])
        return chosen,chosen['metrics']['worst_episode_sector_ratio']>=floor
    if not cfg.get('service_guard_enabled',False):
        return max(candidates,key=lambda c:c['metrics']['pf_utility']),True
    tail=float(cfg.get('service_validation_p05_floor_mbps',0.))
    def score(candidate):
        metrics=candidate['metrics']
        return min(metrics['worst_episode_sector_ratio']/floor,
            metrics['worst_episode_p05_ue_mbps']/tail if tail>0 else float('inf'))
    eligible=[c for c in candidates if score(c)>=1.]
    if eligible:return max(eligible,key=lambda c:c['metrics']['pf_utility']),True
    return max(candidates,key=lambda c:(score(c),c['metrics']['pf_utility'])),False


def train_job(spec):
    from umi.data_io import read_bank
    from power_control.environment import ResearchEnv
    from power_control.learning import train,load_policy
    from power_control.evaluation import evaluate
    import torch
    torch.set_num_threads(1)
    root=Path(spec['root']);cfg=spec['config'];out=root/'cases'/spec['case_id']/f"seed{spec['seed']}"
    once(out.parent/'config.json',cfg);record=out/'selected.json'
    if record.exists():
        saved=read(record)
        if saved['config']!=cfg or sha(saved['checkpoint'])!=saved['checkpoint_sha256']:
            raise ValueError('Completed model/configuration changed')
        print(f"Reused {spec['label']} seed{spec['seed']}",flush=True);return saved
    bank=read_bank(root/'data',lazy=True,splits=['train','validation'])
    try:
        episodes=cycle(bank['train'])
        result=train(lambda:ResearchEnv(cfg,next(episodes)),lambda:ResearchEnv(cfg,bank['validation'][0]),cfg,out,seed=spec['seed'])
        paths=[result['checkpoint'],result['last_checkpoint'],*result['validation_checkpoint_paths']]
        if result.get('pretrained_checkpoint'):paths.insert(0,result['pretrained_checkpoint'])
        if result.get('initialized_checkpoint'):paths.insert(0,result['initialized_checkpoint'])
        candidates=[];seen=set()
        for path in paths:
            state=weight_hash(path)
            if state in seen:continue
            seen.add(state);policy=load_policy(path)
            if policy.metadata['config']!=cfg:raise ValueError('Checkpoint state/action/objective configuration differs')
            summary,_=evaluate(cfg,bank['validation'],policy=policy,prefix=out/'validation'/Path(path).stem)
            candidates.append(dict(checkpoint=str(Path(path).resolve()),checkpoint_sha256=sha(path),metrics=summary,
                training_steps=int(policy.metadata.get('training_steps',0)),is_initial=path==result.get('initialized_checkpoint'),
                is_pretrained=path==result.get('pretrained_checkpoint')))
        chosen,eligible=select_candidate(candidates,cfg)
        record_value=dict(**chosen,config=cfg,case_id=spec['case_id'],label=spec['label'],seed=spec['seed'],selection_split='validation',
            validation_service_eligible=eligible,untrained_initial_selected=bool(chosen.get('is_initial')),
            teacher_only_selected=bool(chosen.get('is_pretrained')),
            initialization='TRAIN teacher actor BC' if cfg.get('teacher_pretrain',False) else 'random',
            selection_rule='maximum full-bank VALIDATION PF utility across common nominal checkpoints; zero RL candidate is random initial or post-BC; service eligibility diagnostic; no incumbent fallback' if cfg.get('validation_selection')=='pf_utility' else 'legacy gate selection')
        save(out/'validation_candidates.json',candidates);save(record,record_value)
        print(f"Selected {spec['label']} seed{spec['seed']}: VAL PF={chosen['metrics']['pf_utility']:.4f}",flush=True)
        return record_value
    finally:bank.close()


def baseline_plan(root,cfg,oracles=False,name='pilot'):
    if oracles:raise ValueError('Power-control study declares only PF Full power and PF Random power baselines')
    specs=[]
    def add(method,label,config):
        specs.append(dict(root=str(root),config=config,method=method,label=label,case_id='baseline.'+label,seed=0))
    for method in ('pf_full','pf_random'):
        add(method,method+'_grid025',dict(cfg,reward_name='pf_utility_increment',reward='pf_utility_increment',
            service_guard_enabled=False,actuator_guard_enabled=False,primaldual_learning=False,power_policy='discrete',reward_scale=1.))
    return specs


def train_all(root,name,workers=2,oracles=False):
    if oracles:raise ValueError('Power-control study supports only the two predeclared Full/Random baselines')
    protocol=ensure(root,name)
    if read(root/'generation_config.json')!=base_config(name):raise ValueError('Channel generation configuration changed')
    data=bank_hashes(root,('train','validation'));once(root/'development_channels_sha256.json',data)
    specs=[];cases=[]
    for case in protocol['cases']:
        cfg=service_config(root,case['config']);cfg['reward_scale']=calibrate(root,name,cfg)
        cfg['protocol_sha256']=sha(root/'protocol.json');cid=digest(cfg)[:16]
        cases.append({**case,'case_id':cid,'config':cfg})
        specs.extend(dict(root=str(root),case_id=cid,label=case['label'],config=cfg,seed=s) for s in profile(name)['training_seeds'])
    once(root/'training_plan.json',specs)
    for case in cases:once(root/'cases'/case['case_id']/'config.json',case['config'])
    service_development=service_hashes(root)
    teacher_development=teacher_hashes(root)
    once(root/'development_service_sha256.json',service_development)
    once(root/'teacher_inputs_sha256.json',teacher_development)
    selected=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(train_job,specs):selected.append(result)
    validation_cases=[]
    for case in cases:
        chosen=[r for r in selected if r['case_id']==case['case_id']]
        if len(chosen)!=len(profile(name)['training_seeds']):raise ValueError('Incomplete seed bank')
        scores=[s['metrics']['pf_utility'] for s in chosen]
        validation_cases.append(dict(**case,selected=chosen,seed_rows=[s['metrics'] for s in chosen],
            score_mean=float(np.mean(scores)),score_std=float(np.std(scores,ddof=1)) if len(scores)>1 else 0.,status='complete'))
    save(root/'validation_cases.json',validation_cases)
    # All declared methods are retained for TEST. No case is discarded to force a gain.
    once(root/'final_selection.json',dict(cases=validation_cases,test_used=False))
    cfg=service_config(root,base_config(name))
    once(root/'baseline_test_plan.json',baseline_plan(root,cfg,oracles,name))
    once(root/'reference_test_plan.json',reference_plan(root))
    once(root/'selection_locked.json',dict(implementation=implementation(),protocol_sha256=sha(root/'protocol.json'),
        selection_sha256=sha(root/'final_selection.json'),baseline_plan_sha256=sha(root/'baseline_test_plan.json'),
        reference_plan_sha256=sha(root/'reference_test_plan.json'),
        generation_config_sha256=sha(root/'generation_config.json'),development_channels_sha256=data,
        development_service_sha256=service_development,
        teacher_inputs_sha256=teacher_development,
        test_seeds=profile(name)['test_channel_seeds'],
        model_sha256={s['checkpoint']:s['checkpoint_sha256'] for s in selected},test_generated_after_selection=True))
    report(root)


def verify_lock(root,name):
    ensure(root,name,sealed=True);lock=read(root/'selection_locked.json')
    expected=(('protocol_sha256','protocol.json'),('selection_sha256','final_selection.json'),
              ('baseline_plan_sha256','baseline_test_plan.json'),('generation_config_sha256','generation_config.json'),
              ('reference_plan_sha256','reference_test_plan.json'))
    if lock['implementation']!=implementation():raise ValueError('Implementation changed after model selection')
    for field,path in expected:
        if lock[field]!=sha(root/path):raise ValueError(f'Sealed declaration changed: {path}')
    for path,value in lock['model_sha256'].items():
        if sha(path)!=value:raise ValueError('Selected model weights changed')
    if bank_hashes(root,('train','validation'))!=lock['development_channels_sha256']:
        raise ValueError('Development channel bytes changed after selection')
    for path,value in lock['development_service_sha256'].items():
        if sha(Path(root)/'service_reference'/path)!=value:raise ValueError('Service reference changed after selection')
    if teacher_hashes(root)!=lock['teacher_inputs_sha256']:raise ValueError('Frozen TRAIN teacher dataset changed')
    if lock['test_seeds']!=profile(name)['test_channel_seeds']:raise ValueError('TEST seeds changed')
    validate_references(read(root/'reference_test_plan.json'))
    return lock


def evaluation_config(spec):
    cfg=dict(spec['config'])
    if spec.get('method') in ('rr_full','pf_full','pf_random'):
        cfg.update(scheduler='round_robin' if spec['method']=='rr_full' else 'greedy',joint_scheduling=False)
    return cfg


def validate_cached_evaluation(root,spec):
    prefix=Path(root)/'raw/test'/f"{spec['case_id']}_seed{spec['seed']}"
    prior=read(str(prefix)+'.json')
    if prior.get('declaration')!=spec or prior.get('config')!=evaluation_config(spec):
        raise ValueError('Completed TEST artifact has a different sealed declaration/configuration')
    summary=prior['summary']
    if prior.get('summary_sha256')!=digest(summary):raise ValueError('Completed TEST summary checksum changed')
    if prior.get('raw_sha256')!=sha(str(prefix)+'.npz'):raise ValueError('Completed TEST raw data changed')
    for field in ('case_id','label','seed'):
        if summary.get(field)!=spec[field]:raise ValueError('Completed TEST summary identity differs')
    if summary.get('status')!='complete' or summary.get('split')!='test':
        raise ValueError('Completed TEST summary status/split differs')
    if summary.get('channel_seeds')!=read(Path(root)/'selection_locked.json')['test_seeds']:
        raise ValueError('Completed TEST physical episodes differ')
    return summary


def validate_result_pool(root,rows,specs,references):
    expected={(s['case_id'],int(s['seed'])):s for s in [*specs,*references]}
    identities=[(r.get('case_id'),r.get('seed')) for r in rows]
    if len(expected)!=len(specs)+len(references) or len(rows)!=len(expected) or len(set(identities))!=len(rows) or set(identities)!=set(expected):
        raise ValueError('TEST result pool is incomplete, duplicated or differs from the frozen comparison pool')
    for row in rows:
        spec=expected[(row['case_id'],int(row['seed']))]
        if row.get('status')=='unsupported':
            if 'method' not in spec or not row.get('reason') or any(row.get(k)!=v for k,v in spec.items()):
                raise ValueError('Unsupported TEST row differs from its frozen baseline declaration')
        elif row!=validate_cached_evaluation(root,spec):
            raise ValueError('Saved TEST result summary differs from its validated artifact')


def evaluation_job(spec):
    from umi.data_io import read_bank
    from power_control.evaluation import evaluate
    from power_control.learning import load_policy
    from power_control.baselines import UnsupportedBaseline
    import torch
    torch.set_num_threads(1)
    root=Path(spec['root']);cfg=spec['config'];prefix=root/'raw/test'/f"{spec['case_id']}_seed{spec['seed']}"
    saved=Path(str(prefix)+'.json')
    if saved.exists() and Path(str(prefix)+'.npz').exists() and read(saved).get('artifact_stage')!='trajectory_only':
        return validate_cached_evaluation(root,spec)
    bank=read_bank(root/'data',lazy=True,splits=['test'])
    try:
        if 'method' in spec:policy=None
        else:
            if sha(spec['checkpoint'])!=spec['checkpoint_sha256']:raise ValueError('Frozen model changed')
            policy=load_policy(spec['checkpoint'])
            if policy.metadata['config']!=cfg:raise ValueError('Model configuration differs from its declaration')
        try:
            summary,_=evaluate(cfg,bank['test'],policy=policy,baseline=spec.get('method'),prefix=prefix,
                service_reference_root=root/'service_reference',service_metrics_config=read(root/'generation_config.json'))
        except UnsupportedBaseline as e:return dict(status='unsupported',reason=str(e),**spec)
        summary.update(status='complete',case_id=spec['case_id'],label=spec['label'],seed=spec['seed'],
            algorithm='baseline' if 'method' in spec else cfg['algorithm'],split='test',track=spec.get('track','umi_pf'),
            optimized_reward_name=cfg['reward_name'])
        actual_config=read(saved)['config']
        if actual_config!=evaluation_config(spec):raise ValueError('Executed evaluation configuration differs from its declaration')
        save(saved,dict(artifact_stage='sealed_test',summary=summary,config=actual_config,declaration=spec,raw_sha256=sha(str(prefix)+'.npz'),summary_sha256=digest(summary)))
        return summary
    finally:bank.close()


def test_all(root,name,workers=2):
    from .datasets import generate_split
    verify_lock(root,name);cfg=read(root/'generation_config.json')
    generate_split(cfg,root/'data','test',cfg['test_channel_seeds']);merge_data(root,name,include_test=True)
    prepare_service(root,cfg,['test'])
    once(root/'test_channels_sha256.json',bank_hashes(root,('test',)))
    once(root/'test_service_sha256.json',service_hashes(root))
    chosen=read(root/'final_selection.json')['cases']
    specs=[dict(root=str(root),config=c['config'],case_id=c['case_id'],label=c['label'],seed=s['seed'],
        checkpoint=s['checkpoint'],checkpoint_sha256=s['checkpoint_sha256']) for c in chosen for s in c['selected']]
    specs+=read(root/'baseline_test_plan.json');once(root/'test_plan.json',specs)
    references=read(root/'reference_test_plan.json')
    if (root/'completion.json').exists():
        validate_result_pool(root,read(root/'test_results.json'),specs,references)
        report(root);return
    rows=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(evaluation_job,specs):
            rows.append(row);save(root/'test_results.json',rows)
            print(f"TEST {row['label']} seed{row['seed']}: {row.get('pf_utility',row['status'])}",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(reference_job,references):
            rows.append(row);save(root/'test_results.json',rows)
            print(f"REFERENCE {row['label']} seed{row['seed']}: {row['pf_utility']}",flush=True)
    verify_lock(root,name)
    if read(root/'test_channels_sha256.json')!=bank_hashes(root,('test',)):raise ValueError('TEST channel bytes changed')
    if read(root/'test_service_sha256.json')!=service_hashes(root):raise ValueError('Service reference bytes changed')
    validate_result_pool(root,rows,specs,references)
    save(root/'completion.json',dict(test_complete=True,rows=len(rows),test_reselection=False))
    report(root)


def report(root):
    from .reporting import generate
    return generate(root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['check','plan','prepare','train','test','report','all'])
    p.add_argument('--profile',choices=['smoke','pilot','full'],default='pilot');p.add_argument('--out')
    p.add_argument('--workers',type=int,choices=[1,2,3],default=2);p.add_argument('--oracles',action='store_true')
    a=p.parse_args();root=Path(a.out).resolve() if a.out else ROOT/'results'/a.profile
    if a.phase=='check':check(a.profile)
    elif a.phase=='plan':print(json.dumps(plan(a.profile),indent=2))
    elif a.phase=='prepare':prepare(root,a.profile)
    elif a.phase=='train':train_all(root,a.profile,a.workers,a.oracles)
    elif a.phase=='test':test_all(root,a.profile,a.workers)
    elif a.phase=='report':report(root)
    else:
        if not (root/'selection_locked.json').exists():
            prepare(root,a.profile);train_all(root,a.profile,a.workers,a.oracles)
        test_all(root,a.profile,a.workers)


if __name__=='__main__':main()
