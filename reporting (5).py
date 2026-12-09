"""Analysis-only UMi artifacts from frozen validation and TEST summary files.

No channel generation, model loading, training, selection or network access is
performed. Every reported number comes from supplied persisted metrics. TEST
figures separate optimization objectives, CSI access and discrete/continuous
action scopes; all declared cases remain in their original order.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from power_control.reporting import (
    _csv,_number,_statistics,_mean_std,_safe_text,_relative,
    _plotter,_save,_matched_figure,_cdf_figure,_convergence_figures,
)
from . import ROOT


def _read(path,default):
    path=Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else default


def _context(row,config=None):
    config={} if config is None else config
    algorithm=str(row.get('algorithm',config.get('algorithm','unspecified')))
    return dict(
        optimized_reward_name=row.get('optimized_reward_name',config.get('reward_name',row.get('reward_name','unspecified'))),
        reward_name=row.get('reward_name',config.get('reward_name','unspecified')),
        algorithm=algorithm,
        csi_access=row.get('csi_access',
            'unspecified' if algorithm=='baseline' else 'global_current' if algorithm.startswith('central_') else 'local_top_k'),
        action_scope=row.get('action_scope','joint_UE_group_power' if config.get('joint_scheduling',False) else 'fixed_PF_group_power'),
        oracle=bool(row.get('oracle',False)))


def _condition(row):
    return tuple(str(row.get(key,'unspecified')) for key in
                 ('optimized_reward_name','action_scope','csi_access'))


def _panel_condition(row):
    return _condition(row)



def _groups(rows):
    groups={}
    for row in rows:
        key=(row.get('case_id'),row.get('label'),row.get('algorithm'),*_condition(row),bool(row.get('oracle',False)))
        groups.setdefault(key,[]).append(row)
    output=[]
    for key,values in groups.items():
        seeds=[row.get('seed') for row in values]
        known=[seed for seed in seeds if seed is not None]
        if len(known)!=len(set(known)):
            raise ValueError('Duplicate seed rows cannot be counted as independent samples: '+str(key[0]))
        metrics=_statistics(values)
        # Aggregate all saved service metrics in addition to the common metric list.
        # Aggregate all scalar numerical metrics while keeping booleans/seed IDs separate.
        for name in {name for row in values for name,value in row.items()
                     if isinstance(value,(int,float)) and not isinstance(value,bool) and name!='seed'}:
            data=np.asarray([row[name] for row in values if isinstance(row.get(name),(int,float)) and not isinstance(row.get(name),bool)],float)
            if not len(data) or not np.isfinite(data).all():continue
            metrics.update({name+'_mean':float(data.mean()),name+'_std':float(data.std(ddof=1)) if len(data)>1 else None,name+'_n':len(data)})
            if name in ('network_mbps','p05_ue_mbps','energy_efficiency_mbit_j'):
                # The declared study uses three training seeds. Missing seeds
                # are reported as partial data, not a fabricated full-study CI.
                half=4.30265272975*float(data.std(ddof=1))/np.sqrt(3) if len(data)==3 else None
                metrics.update({name+'_ci95_lower':float(data.mean()-half) if half is not None else None,
                    name+'_ci95_upper':float(data.mean()+half) if half is not None else None})
        output.append(dict(case_id=key[0],label=key[1],algorithm=key[2],optimized_reward_name=key[3],
            reward_name=values[0].get('reward_name',key[3]),action_scope=key[4],csi_access=key[5],oracle=key[6],
            track=values[0].get('track','umi_pf'),
            seed_n=len(known) if len(known)==len(values) else None,seed_count=len(values),
            seeds=known,row_n=len(values),**metrics))
    return output


def _validation(root):
    cases=_read(root/'validation_cases.json',[])
    if not isinstance(cases,list):raise ValueError('validation_cases.json must contain a list')
    rows=[]
    for case in cases:
        config=case.get('config',{})
        selected=case.get('selected',[])
        source=case.get('seed_rows',[]) or [item.get('metrics',{}) for item in selected]
        for index,metrics in enumerate(source):
            seed=metrics.get('seed')
            if seed is None and index<len(selected):seed=selected[index].get('seed')
            chosen=selected[index] if index<len(selected) else {}
            rows.append(dict(metrics,**_context(metrics,config),case_id=case['case_id'],
                label=case.get('label',case['case_id']),seed=seed,split='validation',track='umi_pf',
                actor_recurrent=bool(config.get('actor_recurrent',False)),
                sharing_reward=config.get('sharing_reward'),training_steps=chosen.get('training_steps'),
                training_budget_steps=config.get('training_steps'),
                selected_checkpoint=Path(chosen.get('checkpoint','')).name,
                selected_initialization=_checkpoint_initialization(config,chosen)))
    return cases,rows


def _checkpoint_initialization(config,chosen):
    recorded=chosen.get('checkpoint_initialization')
    if recorded:return recorded
    teacher=bool(config.get('teacher_pretrain',False))
    if chosen.get('training_steps')==0:return 'teacher_bc' if teacher else 'random'
    return 'trained_after_bc' if teacher else 'trained_from_scratch'


def _algorithm_design(root,cases,protocol):
    """Read configuration/JSON metadata only; never instantiate a learner."""
    # Frozen protocol IDs describe uncalibrated defaults. The actual jobs add
    # reward_scale, paths and protocol hashes, so their resolved IDs differ.
    # Read the persisted job plan before declarations or a partial selection.
    plan=_read(root/'training_plan.json',[])
    declared=[];seen={}
    for job in plan:
        case_id=job['case_id']
        item=dict(case_id=case_id,label=job.get('label',case_id),config=job.get('config',{}))
        if case_id in seen:
            if seen[case_id]!=item:raise ValueError('Resolved training case configuration differs across seeds')
            continue
        seen[case_id]=item;declared.append(item)
    source='training_plan.json' if declared else 'validation_cases.json'
    declared=declared or cases
    if not declared:
        declared=protocol.get('cases',[]);source='protocol.json (declared only)'
    if not declared:
        declared=[dict(case_id=path.parent.name,label=path.parent.name,config=_read(path,{}))
                  for path in sorted((root/'cases').glob('*/config.json'))]
        source='cases/*/config.json'
    if not declared:
        # A preview is a declared plan, not evidence of initialized/trained runs.
        from .configuration import base_config,model_cases
        declared=model_cases(base_config('pilot'),'pilot');source='configuration preview (not run evidence)'
    profile=protocol.get('profile',{})
    seeds=profile.get('training_seeds',[42,43,44])
    planned_steps=profile.get('steps',80000)
    rows=[]
    for case in declared:
        case_id=case['case_id'];cfg=_read(root/'cases'/case_id/'config.json',{}) or case.get('config',{})
        steps=int(cfg.get('training_steps',planned_steps));summaries={}
        for path in sorted((root/'cases'/case_id).glob('seed*/summary.json')):
            summary=_read(path,{})
            summaries[path.parent.name.removeprefix('seed')]=summary
        recurrent=bool(cfg.get('actor_recurrent',False));algorithm=cfg.get('algorithm','unspecified')
        counts={seed:summary.get('metadata',{}).get('network_parameters') for seed,summary in summaries.items()
                if summary.get('metadata',{}).get('network_parameters') is not None}
        teacher=bool(cfg.get('teacher_pretrain',False))
        teacher_steps=int(cfg.get('teacher_episodes',10))*int(cfg.get('teacher_slots_per_episode',1000)) if teacher else 0
        pretraining={seed:summary.get('metadata',{}).get('teacher_pretraining',{}) for seed,summary in summaries.items()}
        selected={path.parent.name.removeprefix('seed'):_read(path,{})
                  for path in sorted((root/'cases'/case_id).glob('seed*/selected.json'))}
        rows.append(dict(case_id=case_id,label=case.get('label',case_id),algorithm=algorithm,
            actor_memory='GRU64 (additional memory treatment)' if recurrent else 'feed-forward',
            hidden_sizes=cfg.get('hidden_sizes',[128,128]),recurrent_size=cfg.get('recurrent_size',64) if recurrent else 0,
            critic_access='centralized' if algorithm=='mappo' else 'Q network',
            gamma=cfg.get('gamma',.99),learning_rate=cfg.get('learning_rate',3e-4),
            training_seeds=seeds,training_seed_n=len(seeds),physical_steps_per_seed=steps,
            agent_transitions_per_seed=steps*int(cfg.get('n_bs',7)),
            initialization='TRAIN teacher BC actor; random critic; no parent warm start' if teacher else 'random initialization; no teacher or parent warm start',
            teacher_pretrain=teacher,teacher_physical_steps=teacher_steps,
            teacher_agent_samples=teacher_steps*int(cfg.get('n_bs',7)),
            bc_epochs=int(cfg.get('teacher_pretrain_epochs',10)) if teacher else 0,
            teacher_cost_scope='shared TRAIN demonstrations plus per-seed actor-only BC; additional to equal RL budgets' if teacher else 'no demonstration or BC use',
            configuration_source=source,
            action_levels_w=cfg.get('power_levels_w',[i*.25 for i in range(41)]),
            state_mode=cfg.get('state_mode','enriched'),use_agent_id=cfg.get('use_agent_id',True),
            scheduler=cfg.get('scheduler','greedy'),fixed_pf_ues=cfg.get('rank',4),
            completed_seed_n=len(summaries),network_parameters_by_seed=counts,
            optimizer_steps_by_seed={seed:s.get('optimizer_steps') for seed,s in summaries.items()},
            updates_by_seed={seed:s.get('updates') for seed,s in summaries.items()},
            actual_physical_steps_by_seed={seed:s.get('training_steps',s.get('steps')) for seed,s in summaries.items()},
            bc_optimizer_steps_by_seed={seed:metadata.get('optimizer_steps') for seed,metadata in pretraining.items() if metadata},
            selected_training_steps_by_seed={seed:row.get('training_steps') for seed,row in selected.items()},
            selected_checkpoint_by_seed={seed:Path(row.get('checkpoint','')).name for seed,row in selected.items()},
            config_json=cfg))
    return rows


def _validation_progress(root,figures,plt,warnings):
    """Plot retained whole-bank candidate evaluations at their recorded steps."""
    rows=[]
    for path in sorted((root/'cases').glob('*/seed*/validation_candidates.json')):
        candidates=_read(path,[])
        for candidate in candidates:
            step=_number(candidate.get('training_steps'))
            value=_number(candidate.get('metrics',{}).get('pf_utility'))
            if step is None or value is None:
                warnings.append('Skipped VAL progress candidate without physical training_steps/PF: '+str(path.relative_to(root)))
                continue
            rows.append(dict(case_id=path.parents[1].name,seed=path.parent.name.removeprefix('seed'),
                training_steps=step,pf_utility=value,source=str(path.relative_to(root))))
    if not rows:return rows,None
    fig,ax=plt.subplots(figsize=(10,5))
    runs=defaultdict(list)
    for row in rows:runs[(row['case_id'],row['seed'])].append(row)
    for (case,seed),values in sorted(runs.items()):
        values=sorted(values,key=lambda row:row['training_steps'])
        ax.plot([r['training_steps'] for r in values],[r['pf_utility'] for r in values],
                marker='o',linewidth=1,label=f'{case}; seed{seed}')
    ax.set(xlabel='Physical training environment interactions',ylabel='Whole-bank VALIDATION PF utility',
        title='Retained candidate evaluations only; straight lines connect observed points')
    ax.legend(fontsize=7,loc='best')
    return rows,_save(fig,figures/'validation_pf_progress.png',plt)


def _validation_figure(grouped,figures,plt):
    rows=[row for row in grouped if row.get('pf_utility_n',0)]
    if not rows:return None
    fig,axes=plt.subplots(1,2,figsize=(15,max(4,.5*len(rows)+2)))
    labels=[str(row['label'])+f" (n={row['seed_n'] if row['seed_n'] is not None else '?'})"
            +'\n'+str(row['optimized_reward_name']) for row in rows]
    for ax,key,title in zip(axes,('pf_utility','network_mbps'),
                            ('Common validation PF utility','Validation throughput (Mbit/s)')):
        valid=[i for i,row in enumerate(rows) if _number(row.get(key+'_mean')) is not None]
        ax.barh(valid,[rows[i][key+'_mean'] for i in valid],
            xerr=[rows[i].get(key+'_std') or 0. for i in valid],capsize=3,color='#087f8c')
        ax.set_yticks(np.arange(len(rows)),labels);ax.invert_yaxis();ax.set_xlabel(title)
    fig.suptitle('UMi VALIDATION — training objectives labelled; sample SD across training seeds\n'
                 'Checkpoint selection only; no TEST-based ranking',fontsize=11)
    return _save(fig,figures/'validation_metrics.png',plt)


def emit_notebook(root):
    """Read-only nbformat-4 analysis with no experiment/installation commands."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def cell(kind,source):
        result=dict(cell_type=kind,metadata={},source=source.splitlines(keepends=True),
                    id=hashlib.sha256((kind+'\n'+source).encode()).hexdigest()[:12])
        if kind=='code':result.update(execution_count=None,outputs=[])
        return result
    cells=[
        cell('markdown','# Power-control saved-results analysis\n\n'
             'This notebook only reads saved metrics, trajectories and generated figures. It does not train, generate '
             'channels, select checkpoints, install packages, or access the network.\n\n'
             '[Final report](FINAL_REPORT.md) · [Model improvements](../../MODEL_IMPROVEMENTS_KO.md) · '
             '[Primary-source evidence](../../references/paper_evidence.json) · [Topology](../../assets/topology.png)\n\n'
             'Four declared methods share 41 power actions, enriched local observations plus agent ID, '
             'the TRAIN bank, and physical interaction budgets. GRU64 is an additional memory treatment. '
             'DQN, DDQN and MAPPO-GRU start randomly; only MAPPO-GRU-BC uses TRAIN teacher actor pretraining. Teacher demonstrations and BC have extra cost beyond equal RL interaction budgets.\n\n'
             'Physics: four sites, seven directional sectors, 140 UEs, 4×4 single-polarization array ports, '
             '0.5 wavelength spacing, 7° downtilt, 3.5 GHz. The clustered narrowband approximation is not a full 3GPP SCM.\n'),
        cell('code',"from pathlib import Path\nimport csv, json\nimport numpy as np\n"
             "from IPython.display import display, Markdown, Image\n"
             "ROOT = Path.cwd()\n"
             "if not (ROOT / 'FINAL_REPORT.md').exists():\n"
             "    candidates = [p.parent for p in ROOT.glob('results/*/FINAL_REPORT.md')]\n"
             "    if len(candidates) != 1:\n"
             "        raise FileNotFoundError('Open the notebook in its result directory or set ROOT explicitly.')\n"
             "    ROOT = candidates[0]\n"
             "PROJECT_ROOT = (ROOT / '../..').resolve()\n"
             "display(Markdown((ROOT / 'FINAL_REPORT.md').read_text(encoding='utf-8')))\n"),
        cell('code',"def read_csv(name):\n"
             "    with (ROOT / name).open(newline='', encoding='utf-8-sig') as handle:\n"
             "        return list(csv.DictReader(handle))\n"
             "validation = read_csv('validation_group.csv')\n"
             "test = read_csv('test_group.csv')\n"
             "unsupported = read_csv('unsupported.csv')\n"
             "design = read_csv('algorithm_design.csv')\n"
             "display(design)\n"
             "display(validation)\n"
             "display(test)\n"
             "display(unsupported)\n"),
        cell('markdown','## Evidence figures\n\n'
             'TEST panels separate the optimized reward, action scope and CSI access. Cross-panel comparisons do not '
             'have equal information or action costs. Error bars are sample standard deviations, not confidence '
             'intervals. Per-UE CDF samples within episodes/seeds are correlated.\n'),
        cell('code',"manifest = json.loads((ROOT / 'report_manifest.json').read_text(encoding='utf-8'))\n"
             "for name in manifest['generated_files']:\n"
             "    if name.endswith('.png'):\n"
             "        display(Markdown('### ' + name))\n"
             "        display(Image(filename=str(ROOT / name)))\n"
             "topology = PROJECT_ROOT / 'assets' / 'topology.png'\n"
             "if topology.exists():\n"
             "    display(Image(filename=str(topology)))\n"),
        cell('code',"paths = sorted((ROOT / 'raw' / 'test').glob('*.npz'))\n"
             "if not paths:\n"
             "    print('Fresh UMi TEST trajectories: pending')\n"
             "for path in paths:\n"
             "    with np.load(path, allow_pickle=False) as data:\n"
             "        values = data.get('ue_mean_mbps')\n"
             "        print(path.name, 'episode x UE:', None if values is None else values.shape)\n"),
    ]
    notebook=dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(
        kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3')))
    path=root/'UMi_Results.ipynb';path.write_text(json.dumps(notebook,ensure_ascii=False,indent=2),encoding='utf-8')
    return path


def generate(root):
    """Write saved-result analysis only; never run or select a policy."""
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    figures=root/'figures';figures.mkdir(exist_ok=True)
    warnings=[];generated=[]
    protocol=_read(root/'protocol.json',{})
    cases,validation_rows=_validation(root)
    validation_groups=_groups(validation_rows)
    raw_test=_read(root/'test_results.json',[])
    if not isinstance(raw_test,list):raise ValueError('test_results.json must contain flat summary rows')
    test=[];unsupported=[]
    for row in raw_test:
        if row.get('status')=='unsupported':unsupported.append(row);continue
        if row.get('split')!='test' or row.get('track') not in ('umi_pf',):
            warnings.append('Excluded non-UMi TEST row: '+str(row.get('case_id','unknown')));continue
        test.append(dict(row,**_context(row)))
    test_groups=_groups(test);design=_algorithm_design(root,cases,protocol)
    intervals=[]
    for group in test_groups:
        for metric in ('network_mbps','p05_ue_mbps','energy_efficiency_mbit_j'):
            if group.get(metric+'_mean') is None:continue
            intervals.append(dict(case_id=group['case_id'],label=group['label'],metric=metric,
                n_training_seeds=group.get(metric+'_n'),mean=group[metric+'_mean'],
                sample_sd=group.get(metric+'_std'),ci95_lower=group.get(metric+'_ci95_lower'),
                ci95_upper=group.get(metric+'_ci95_upper'),
                scope='Approximate t df=2, conditional on fixed TEST bank' if group.get(metric+'_n')==3
                    else 'No declared three-seed CI for single-run or incomplete group'))
    seed_fields=('case_id','label','seed','algorithm','optimized_reward_name','reward_name','split','track','csi_access','action_scope','oracle')
    group_fields=('case_id','label','algorithm','optimized_reward_name','csi_access','action_scope','oracle','seed_n','row_n')
    for name,rows,fields in (
        ('validation_seed.csv',validation_rows,seed_fields),('validation_group.csv',validation_groups,group_fields),
        ('test_seed.csv',test,seed_fields),('test_group.csv',test_groups,group_fields),
        ('test_confidence_intervals.csv',intervals,('case_id','label','metric','n_training_seeds','mean','sample_sd','ci95_lower','ci95_upper','scope')),
        ('algorithm_design.csv',design,('case_id','label','algorithm','actor_memory','teacher_pretrain',
            'physical_steps_per_seed','agent_transitions_per_seed','training_seeds','completed_seed_n')),
        ('unsupported.csv',unsupported,('case_id','label','method','status','reason','split'))):
        generated.append(_csv(root/name,rows,fields))
    plt=_plotter(root/'.plot_cache');plots=[]
    chart=_validation_figure(validation_groups,figures,plt)
    if chart:plots.append(chart)
    plots.extend(_convergence_figures(root,figures,plt,warnings))
    progress,chart=_validation_progress(root,figures,plt,warnings)
    generated.append(_csv(root/'validation_progress.csv',progress,('case_id','seed','training_steps','pf_utility','source')))
    if chart:plots.append(chart)
    conditions=defaultdict(list);raw_conditions=defaultdict(list)
    for row in test_groups:conditions[_panel_condition(row)].append(row)
    for row in test:raw_conditions[_panel_condition(row)].append(row)
    for condition,rows in conditions.items():
        chart=_matched_figure(condition,rows,figures,plt)
        if chart:plots.append(chart)
        chart=_cdf_figure(root,condition,raw_conditions[condition],figures,plt,warnings)
        if chart:plots.append(chart)
    generated.extend(plots)
    complete=_read(root/'completion.json',{}).get('test_complete') is True
    cfg=_read(root/'generation_config.json',{}) or protocol.get('physical_and_learning_defaults',{})
    if not cfg and cases:cfg=cases[0].get('config',{})
    n=int(cfg.get('n_bs',7));users=int(cfg.get('ues_per_cell',20))
    physical=dict(sites=int(cfg.get('n_sites',4)),sectors=n,ues=n*users,
        ports=int(cfg.get('n_antennas',16)),rows=int(cfg.get('array_rows',4)),cols=int(cfg.get('array_cols',4)),
        spacing=float(cfg.get('antenna_spacing_lambda',.5)),tilt=float(cfg.get('downtilt_deg',7.)),
        carrier_ghz=float(cfg.get('carrier_hz',3.5e9))/1e9)
    p=protocol.get('profile',{});steps=int(p.get('steps',80000));seeds=p.get('training_seeds',[42,43,44])
    planned=len(design)*len(seeds)*steps
    teacher_manifest=_read(root/'teacher/manifest.json',{})
    lines=['# Power-control 공정 비교 및 교사 사전학습 절제 실험','',
        '저장된 VALIDATION/TEST 기록만 분석합니다. 보고서 생성은 학습·채널 생성·모델 재선택을 수행하지 않습니다.','',
        '[실험 설계·실행 안내](../../README.md) · '
        '[분석 노트북](UMi_Results.ipynb) · [토폴로지](../../assets/topology.png)','',
        '## 실행 상태','',
        f'- VALIDATION 설정: **{len(cases)}개**, 저장된 학습 시드별 평가: **{len(validation_rows)}행**.',
        f'- 새 UMi TEST 평가: **{len(test)}행**, 지원되지 않는 비교: **{len(unsupported)}건**.',
        f'- TEST 완료 표시(`completion.json`): **{complete}**.','',
        '주 비교는 **DQN, DDQN, MAPPO-GRU**의 교사 없는 학습입니다. '
        '**MAPPO-GRU-BC**는 같은 recurrent MAPPO에 TRAIN 교사 사전학습만 추가하는 절제 실험입니다. '
        '기존 가중치·replay/optimizer를 이어받지 않고 새로운 실행에서 시작합니다. '
        '과거에 공개한 TEST를 새 VALIDATION 또는 TEST로 재사용하지 않습니다.','',
        'Pilot은 **80k**, Full은 **160k**의 동일 RL 물리 슬롯 예산을 방법·학습 시드마다 제공합니다. '
        'Pilot VAL602001~602010 / TEST603001~603005, Full VAL612001~612010 / TEST613001~613010은 새 bank입니다. '
        'TRAIN221001~221020은 로컬에서 생성하며 학습 시드는 42·43·44입니다.','',
        '## 구성·실제 완료 기록·추가 교사 비용','',
        '[실제 실행 메타데이터](algorithm_design.csv). resolved training_plan/config와 summary.json을 읽으며 '
        '선언 당시 protocol case ID로 실제 완료 기록을 놓치지 않습니다. 모델·체크포인트는 로드하지 않습니다.','',
        '| 방법 | actor | 교사 BC | 시드당 RL 물리 슬롯 | 시드당 agent transition | 완료 시드 n |',
        '|---|---|---|---:|---:|---:|']
    for row in design:
        lines.append('| '+' | '.join(_safe_text(row[key]) for key in ('label','actor_memory','teacher_pretrain',
            'physical_steps_per_seed','agent_transitions_per_seed','completed_seed_n'))+' |')
    lines+=['',f'현재 프로필 계획은 **{len(design)}방법 × {len(seeds)}시드 × {steps:,} = {planned:,} RL 물리 슬롯**입니다. '
        '한 슬롯의 7개 에이전트 기록을 별도 물리 슬롯으로 중복 계산하지 않습니다. '
        'optimizer update·replay 재사용·실행시간과 파라미터 수는 별도로 보고하므로 같은 계산비용이라고 주장하지 않습니다.','',
        'BC군만 **TRAIN 10에피소드 × 1,000슬롯의 공유 교사 시범 10k**와 **시드별 actor-only BC 10 epochs**를 추가합니다. '
        '70k agent labels를 70k 독립 물리 슬롯으로 세지 않습니다. 교사 데이터 생성과 BC 업데이트는 동일 RL 예산 외의 추가 비용입니다. '
        '비BC군은 시범 데이터나 교사 가중치를 사용하지 않습니다. '
        '교사는 전역 현재 CSI의 coordinate 탐색을 사용하고 학생은 정의된 지역 관측·이웃 피드백으로 모방합니다. '
        'critic은 BC로 학습하지 않으며 학습·평가 시 교사 탐색을 actor 대신 실행하지 않습니다.','',
        '교사 데이터 준비 상태: '+('저장된 TRAIN 시범 '+str(teacher_manifest.get('physical_steps','기록 없음'))+' 물리 슬롯' if teacher_manifest else '대기 중; 아직 생성한 증거 없음')+'.','',
        '모든 군은 **0:0.25:10W의 41개 이산 전력**, 같은 service_guarded_pf 보상·배율, '
        '고정 greedy-PF 4UE 선택·ZF, enriched local 관측과 sector ID를 사용합니다. '
        'GRU64의 과거 정보·추가 용량과 MAPPO 중앙 critic의 학습 정보는 MLP Q-network와 다릅니다. '
        '이는 같은 실행 관측과 환경 상호작용 예산에서의 방법 비교이며 순수한 동일 구조 알고리즘 효과로 확대하지 않습니다.','']
    if not validation_rows:lines+=['**새 학습 및 VALIDATION 결과는 아직 대기 중입니다. 구성 설명과 미리보기는 성능 결과가 아닙니다.**','']
    if not test:lines+=['**새 UMi TEST 결과는 아직 대기 중입니다. 성능 수치를 생성하거나 보간하지 않았습니다.**','']
    elif not complete:lines+=['**TEST 결과는 일부만 저장된 상태입니다. 남은 평가와 최종 완료가 대기 중입니다.**','']
    lines+=['## 물리 모델과 범위','',
        f"물리 사이트 **{physical['sites']}개**, 방향성 섹터 **{physical['sectors']}개**, UE **{physical['ues']}개**입니다. "
        f"배열은 **{physical['rows']}×{physical['cols']}={physical['ports']}개 단일편파 포트**, "
        f"간격 **{physical['spacing']:g}λ**, downtilt **{physical['tilt']:g}°**, 반송파 **{physical['carrier_ghz']:g} GHz**입니다.",
        'A: 섹터1·2·7, B:4·5, C:3, D:6 배치를 유지합니다. 섹터 총전력을 rank4 스트림에 균등 분배합니다. '
        'UMi 대규모 특성·소자 패턴과 축약 협대역 clustered 근사이며 완전한 3GPP SCM 또는 실제 장비 검증이 아닙니다.','']
    if (ROOT/'assets/topology.png').is_file():lines+=['![4사이트 7섹터](../../assets/topology.png)','']
    lines+=['## 평가·선택·통계','',
        '초기 300슬롯을 제외한 700슬롯에서 미선택·OFF의 0도 포함합니다. '
        'UE별 구간 평균을 5개 TEST 에피소드×140UE에 걸쳐 모은 5백분위가 주 p05이며 하위 5% 평균과 다릅니다. '
        'EE는 네트워크 평균 Mbit/s / 7섹터 총 평균 송신전력 W입니다. PA·회로·냉각 전력은 제외합니다.','',
        '`±`는 학습 시드 간 **표본표준편차(ddof=1)**이며 **신뢰구간이 아닙니다**. '
        '채널·UE·슬롯을 독립 학습 시드로 세지 않습니다. 기준선 1회에는 seed SD를 추정하지 않습니다. '
        '[근사 95% CI](test_confidence_intervals.csv)는 완료된 n=3 학습 시드에 한해 '
        'mean ±4.30265×SD/√3(Student-t, df=2)로 계산합니다. '
        '고정 TEST bank에 조건부이며 독립·정규성 가정과 작은 표본의 한계가 있습니다. '
        '기준선 1회나 미완료 그룹에는 3시드 CI를 만들지 않습니다.','',
        '모든 군에서 초기 0 및 고정된 1/4·1/2·3/4·최종 RL 예산 체크포인트를 전체 VAL bank로 평가합니다. '
        'Pilot은 **0·20k·40k·60k·80k**, Full은 **0·40k·80k·120k·160k**입니다. '
        '최대 공통 측정구간 PF utility를 선택하며 98% gate·tail gate·incumbent fallback은 없습니다. '
        'TEST로 모델을 다시 고르지 않습니다. '
        '0스텝은 비BC군에서는 학습되지 않은 무작위 정책, BC군에서는 이미 교사를 모방한 초기 정책입니다. '
        '둘을 모두 무학습 정책이라고 부르지 않고 선택된 training_steps와 checkpoint 종류를 표시합니다.','',
        '## VALIDATION 체크포인트 평가','']
    if validation_groups:
        lines+=['| 설정 | 학습 시드 n | PF utility | 전체 Mbps | UE p05 Mbps |','|---|---:|---:|---:|---:|']
        for row in validation_groups:
            lines.append('| '+_safe_text(row['label'])+' | '+str(row['seed_n'])+' | '
                +' | '.join(_mean_std(row,key) for key in ('pf_utility','network_mbps','p05_ue_mbps'))+' |')
        lines+=['','![VALIDATION 비교](figures/validation_metrics.png)','',
            '| 방법 | 학습 seed | 선택된 training_steps | 선택 모델 성격 |','|---|---:|---:|---|']
        for row in validation_rows:
            lines.append('| '+_safe_text(row['label'])+' | '+str(row['seed'])+' | '+str(row['training_steps'])+' | '+_safe_text(row['selected_initialization'])+' |')
        lines.append('')
    else:lines+=['VALIDATION 평가 대기 중.','']
    lines+=['## 새 TEST 비교','',
        '주 비교의 네 설정은 교사 유무를 명시합니다. Full power와 Random power는 같은 PF 스케줄러의 두 기준선입니다. '
        '비교는 해당 새 TEST bank 내부에서 수행하며 과거 버전의 다른 TEST 평균과 직접 개선율을 만들지 않습니다.','']
    from power_control.reporting import _group_token
    for condition,rows in conditions.items():
        lines+=['### '+_safe_text(' / '.join(condition)),'',
            '| 방법 | n | PF utility | 전체 Mbps | UE p05 Mbps | 총전력 W | EE Mbit/J | 결정 ms |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in rows:
            lines.append('| '+_safe_text(row['label'])+' | '+str(row['seed_n'])+' | '
                +' | '.join(_mean_std(row,key) for key in ('pf_utility','network_mbps','p05_ue_mbps','total_power_w','energy_efficiency_mbit_j','inference_ms'))+' |')
        lines.append('')
        token=_group_token(condition)
        for prefix in ('test_metrics_','test_throughput_cdf_'):
            chart=figures/(prefix+token+'.png')
            if chart in plots:lines+=['![UMi TEST 조건별 그림]('+_relative(chart,root)+')','']
    service=[row for row in test_groups if row.get('worst_episode_sector_ratio_n',0)]
    lines+=['## 서비스 부족 및 전력 행동','',
        '같은 채널의 독립 all-10W PF 기준에 대한 섹터90%·UE80% 부족은 soft 비용입니다. '
        '3Mbps 미달 비율은 평가 진단이며 학습 하한·강제 복귀·선택 gate가 아닙니다. '
        '최소1W·최대OFF길이·하드slew 제한은 없고 41단계 전체를 선택할 수 있습니다.','']
    if service:
        lines+=['| 방법 | n | 최악 EP·섹터 비율 | 섹터 부족 비율 | UE 부족 비율 | 0W 비율 | 중간 전력 비율 | 10W 비율 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for row in service:
            lines.append('| '+_safe_text(row['label'])+' | '+str(row['seed_n'])+' | '+' | '.join(_mean_std(row,key) for key in (
                'worst_episode_sector_ratio','sector_target_violation_fraction','ue_target_violation_fraction','mute_fraction','intermediate_power_fraction','maximum_power_fraction'))+' |')
        lines+=['','| 방법 | 최악 EP p05 Mbps | UE 3Mbps 미달 비율 | 평균 절대 변화 W | 0.25W 초과 변경 비율 |',
            '|---|---:|---:|---:|---:|']
        for row in service:
            lines.append('| '+_safe_text(row['label'])+' | '+' | '.join(_mean_std(row,key) for key in (
                'worst_episode_p05_ue_mbps','absolute_ue_floor_violation_fraction','mean_absolute_power_step_w','meaningful_power_switch_fraction'))+' |')
    else:lines+=['서비스·행동 평가 대기 중.','']
    lines+=['','## 학습 궤적과 결론의 범위','',
        '저장된 central reward·손실과 전체 VAL 후보 지표만 그립니다. 미관측 평가·중간 성능을 생성하지 않습니다. '
        'BC0과 random0은 다른 초기 상태이며, 추가 교사 비용·GRU 기억·중앙 critic 정보도 해석에 포함합니다. '
        'DQN loss와 PPO policy/value loss의 절대 크기를 직접 비교하지 않습니다. '
        '유한한 학습 곡선이 수렴·전역 최적성·개별 UE QoS를 보장하지는 않습니다. '
        '교사 없음 세 군의 방법 비교와 같은 MAPPO-GRU의 BC 추가 효과를 구분해서 해석합니다.','']
    for chart in plots:
        if chart.name.startswith('convergence_'):lines+=['![학습 궤적]('+_relative(chart,root)+')','']
    if progress:lines+=['![실제 VAL 체크포인트](figures/validation_pf_progress.png)','']
    if unsupported:
        lines+=['## 지원되지 않는 비교','']+['- '+_safe_text(row.get('reason','unspecified')) for row in unsupported]+['']
    if warnings:lines+=['## 자료 제한','']+['- '+_safe_text(warning) for warning in warnings]+['']
    report=root/'FINAL_REPORT.md';report.write_text('\n'.join(lines),encoding='utf-8')
    generated.extend([report,emit_notebook(root)])
    manifest=dict(track='umi_pf',schema_version=1,validation_cases=len(cases),validation_seed_rows=len(validation_rows),
        test_seed_rows=len(test),test_complete=complete,validation_pending=not bool(validation_rows),
        test_pending=not bool(test) or not complete,unsupported_cases=len(unsupported),physical=physical,
        algorithm_design_cases=len(design),validation_progress_rows=len(progress),
        reference_seed_rows=0,
        teacher_dataset_present=bool(teacher_manifest),teacher_physical_steps=teacher_manifest.get('physical_steps'),
        warnings=warnings,generated_files=[_relative(chart,root) for chart in generated],
        behavior='analysis only; no training, channel generation, reselection or network calls')
    (root/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
