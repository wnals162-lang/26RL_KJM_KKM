"""UMi large-scale propagation and an explicit reduced narrowband ray model.

Exact components: TR 38.901 v17.0.0 Tables 7.4.1-1/7.4.2-1 UMi LOS/NLOS
pathloss, LOS probability, LOS/NLOS shadow standard deviations, and Table
7.3-1 element patterns. Fast fading is a project-specific reduced cluster/ray
model, NOT a complete or calibrated implementation of section 7.5 SCM/CDL.

Omissions include polarization/XPR, correlated LSP draws, 3GPP angular/delay
coupling and full cluster counts, spatial consistency between different UEs,
frequency selectivity, blockage, O2I and moving UE geometry. Position is frozen
within an episode; pedestrian velocity changes ray phases through Doppler.
Co-located sectors share site-to-UE propagation conditions and ray processes.
"""
from __future__ import annotations

import numpy as np

from .antenna import C0,array_response,unit_directions
from .topology import make_topology,generate_ue_positions

PRIMARY_SOURCE='https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/17.00.00_60/tr_138901v170000p.pdf'
MODEL_NAME='3GPP UMi large-scale + 3D element pattern + reduced narrowband clustered Doppler rays'


def los_probability(distance_2d_m):
    d=np.asarray(distance_2d_m,float)
    if np.any(d<0) or not np.isfinite(d).all():raise ValueError('Require finite nonnegative 2D distance')
    safe=np.maximum(d,18.)
    return np.where(d<=18.,1.,18./safe+(1.-18./safe)*np.exp(-d/36.))


def umi_pathloss_db(distance_2d_m,carrier_hz=3.5e9,bs_height_m=10.,ue_height_m=1.5):
    """Return (LOS,NLOS) median loss before shadow, with effective height hE=1m."""
    d,hbs,hue=np.broadcast_arrays(np.asarray(distance_2d_m,float),np.asarray(bs_height_m,float),np.asarray(ue_height_m,float))
    fc=float(carrier_hz)
    if (not np.isfinite(fc) or not .5e9<=fc<=100e9 or
        not np.isfinite(np.r_[d.ravel(),hbs.ravel(),hue.ravel()]).all() or
        np.any(d<10.-1e-8) or np.any(d>5000.) or np.any(hbs!=10.) or np.any(hue<1.5) or np.any(hue>22.5)):
        raise ValueError('UMi applicability: fc0.5..100GHz, d2D10..5000m, hBS10m, hUE1.5..22.5m')
    ghz=fc/1e9;d3=np.sqrt(d*d+(hbs-hue)**2)
    breakpoint=4*(hbs-1.)*(hue-1.)*fc/C0
    first=32.4+21*np.log10(d3)+20*np.log10(ghz)
    second=32.4+40*np.log10(d3)+20*np.log10(ghz)-9.5*np.log10(breakpoint**2+(hbs-hue)**2)
    los=np.where(d<=breakpoint,first,second)
    nlos=np.maximum(los,35.3*np.log10(d3)+22.4+21.3*np.log10(ghz)-.3*(hue-1.5))
    return los,nlos


def _positive_int(config,key,default):
    value=config.get(key,default)
    if isinstance(value,bool) or int(value)!=value or int(value)<1:raise ValueError(key+' must be a positive integer')
    return int(value)


def prepare_episode(config,seed,episode_id='train_000'):
    """Prepare immutable ray data without allocating the full T-by-channel bank.

    Public metadata is legacy-compatible except that H is absent. Private
    `_ray_coefficients` has axes (sector,UE,ray,element); `_ray_doppler_hz`
    has axes (sector,UE,ray). `iter_channel_blocks` consumes these two arrays.
    The `channel_metadata` dictionary records approximations and dimensions.
    """
    cfg=dict(config)
    scenario=str(cfg.get('scenario','UMi')).lower().replace('-','').replace(' ','')
    if scenario not in ('umi','umistreetcanyon'):raise ValueError('This generator implements only the UMi outdoor scenario')
    cfg.setdefault('n_bs',7);cfg.setdefault('ues_per_cell',20)
    cfg.setdefault('array_rows',4);cfg.setdefault('array_cols',4)
    cfg.setdefault('n_antennas',int(cfg['array_rows'])*int(cfg['array_cols']))
    cfg.setdefault('carrier_hz',3.5e9);cfg.setdefault('antenna_spacing_lambda',.5)
    cfg.setdefault('downtilt_deg',7.);cfg.setdefault('bs_height_m',10.);cfg.setdefault('ue_height_m',1.5)
    cfg.setdefault('min_distance_m',10.);cfg.setdefault('site_isd_m',200.)
    cfg.setdefault('episode_slots',1000);cfg.setdefault('slot_duration_s',.001)
    cfg.setdefault('cluster_count',8);cfg.setdefault('rays_per_cluster',4);cfg.setdefault('ue_speed_mps',3/3.6)
    steps=_positive_int(cfg,'episode_slots',1000)
    clusters=_positive_int(cfg,'cluster_count',8);subrays=_positive_int(cfg,'rays_per_cluster',4)
    if clusters*subrays>256:raise ValueError('Reduced model caps diffuse rays at256 per site-UE link')
    dt=float(cfg['slot_duration_s']);speed=float(cfg['ue_speed_mps'])
    if not np.isfinite([dt,speed]).all() or dt<=0 or speed<0:raise ValueError('Require positive slot duration and nonnegative speed')
    rng=np.random.default_rng(int(seed))
    layout=make_topology(cfg)
    site=np.asarray(layout['site_positions'],float)
    sector=np.asarray(layout['sector_positions'],float)
    mapping=np.asarray(layout['sector_to_site'],int)
    azimuth=np.asarray(layout['sector_azimuth_deg'],float)
    ue=generate_ue_positions(cfg,sector,rng)
    diff=ue[None,:,:]-site[:,None,:]
    d2=np.linalg.norm(diff[...,:2],axis=-1);distance=np.linalg.norm(diff,axis=-1)
    los_loss,nlos_loss=umi_pathloss_db(d2,cfg['carrier_hz'],site[:,None,2],ue[None,:,2])
    los=rng.random(d2.shape)<los_probability(d2)
    median=np.where(los,los_loss,nlos_loss)
    shadow=rng.normal(size=d2.shape)*np.where(los,4.,7.82)
    loss=median+shadow;beta=10.**(-loss/10.)
    nsite,nuser=d2.shape;diffuse=clusters*subrays
    departure_az=np.arctan2(diff[...,1],diff[...,0]);departure_el=np.arctan2(diff[...,2],d2)
    # These spread/count/delay defaults are reduced-model parameters, not a
    # claim to reproduce the joint distributions in TR38.901 Table7.5-6.
    az_spread=np.where(los,float(cfg.get('los_az_spread_deg',15.)),float(cfg.get('nlos_az_spread_deg',35.)))
    el_spread=np.where(los,float(cfg.get('los_el_spread_deg',5.)),float(cfg.get('nlos_el_spread_deg',10.)))
    if not np.isfinite(np.r_[az_spread.ravel(),el_spread.ravel()]).all() or np.any(az_spread<0) or np.any(el_spread<0):
        raise ValueError('Angular spreads must be finite and nonnegative')
    center_az=departure_az[...,None]+np.deg2rad(az_spread)[...,None]*rng.normal(size=(nsite,nuser,clusters))
    center_el=departure_el[...,None]+np.deg2rad(el_spread)[...,None]*rng.normal(size=(nsite,nuser,clusters))
    ray_az=np.repeat(center_az,subrays,axis=-1)+np.deg2rad(2.)*rng.normal(size=(nsite,nuser,diffuse))
    ray_el=np.repeat(center_el,subrays,axis=-1)+np.deg2rad(1.)*rng.normal(size=(nsite,nuser,diffuse))
    ray_el=np.clip(ray_el,-np.pi/2,np.pi/2)
    directions=unit_directions(ray_az,ray_el)
    direct_directions=diff/distance[...,None]
    delay_scale=np.where(los,50e-9,100e-9)
    delays=rng.exponential(size=(nsite,nuser,clusters))*delay_scale[...,None]
    cluster_power=np.exp(-delays/delay_scale[...,None])
    cluster_power/=cluster_power.sum(-1,keepdims=True)
    ray_power=np.repeat(cluster_power/subrays,subrays,axis=-1)
    k_db=rng.normal(float(cfg.get('los_k_mean_db',9.)),float(cfg.get('los_k_std_db',5.)),size=d2.shape)
    k=np.where(los,10.**(k_db/10.),0.)
    phase=rng.uniform(-np.pi,np.pi,size=(nsite,nuser,diffuse))
    diffuse_gain=np.sqrt(ray_power/(1+k[...,None]))*np.exp(1j*phase)
    direct_gain=np.sqrt(k/(1+k))*np.exp(2j*np.pi*distance/(C0/float(cfg['carrier_hz'])))
    velocity_az=rng.uniform(-np.pi,np.pi,size=nuser)
    velocity=np.column_stack((speed*np.cos(velocity_az),speed*np.sin(velocity_az),np.zeros(nuser)))
    wavelength=C0/float(cfg['carrier_hz'])
    # Arrival-angle surrogate for diffuse Doppler. It shares the propagation
    # process between co-located panels, and does not move the UE geometry.
    doppler=np.einsum('surc,uc->sur',directions,velocity)/wavelength
    direct_doppler=np.einsum('suc,uc->su',direct_directions,velocity)/wavelength
    coefficients=np.empty((7,nuser,diffuse+1,int(cfg['n_antennas'])),complex)
    frequencies=np.empty((7,nuser,diffuse+1),float)
    for s in range(7):
        j=mapping[s]
        amplitude=np.sqrt(beta[j])[:,None,None]
        coefficients[s,:,:diffuse]=amplitude*diffuse_gain[j,:, :,None]*array_response(directions[j],cfg,azimuth[s])
        coefficients[s,:,diffuse]=np.sqrt(beta[j])[:,None]*direct_gain[j,:,None]*array_response(direct_directions[j],cfg,azimuth[s])
        frequencies[s,:,:diffuse]=doppler[j];frequencies[s,:,diffuse]=direct_doppler[j]
    coefficients.flags.writeable=False;frequencies.flags.writeable=False
    metadata=dict(model=MODEL_NAME,primary_source=PRIMARY_SOURCE,standard_version='TR38.901v17.0.0',
        standard_components=['UMi LOS probability','UMi LOS/NLOS pathloss and shadow sigma','3D antenna element power pattern'],
        simplified_components=['fixed reduced cluster count/angular spreads/delay scales','narrowband single-polarization ray sum',
            'frozen geometry with Doppler phases','independent different-UE LSPs; co-located-sector site sharing'],
        full_3gpp_scm=False,cluster_count=clusters,rays_per_cluster=subrays,diffuse_rays=diffuse,
        polarization_count=1,element_ports=int(cfg['n_antennas']),array_shape=[int(cfg['array_rows']),int(cfg['array_cols'])],
        spacing_lambda=float(cfg['antenna_spacing_lambda']),spacing_m=float(cfg['antenna_spacing_lambda'])*wavelength,
        downtilt_deg=float(cfg['downtilt_deg']),downtilt_type='mechanical panel and element-pattern orientation',
        temporal_model='fixed-geometry sum of sinusoidal Doppler rays',ue_speed_mps=speed,
        per_drop_channel_renormalized=False,array_gain_not_multiply_counted=True,large_scale_amplitude_applied_once=True,
        site_sharing='LOS, shadow, median pathloss, ray powers/directions/phases and Doppler shared by co-located sectors',
        geometry_moved=False,steps=steps)
    return dict(bs_positions=sector,site_positions=site,sector_to_site=mapping,sector_centers=np.asarray(layout['sector_centers']),
        sector_azimuth_deg=azimuth,ue_positions=ue,serving_cell=np.repeat(np.arange(7),int(cfg['ues_per_cell'])),
        pathloss_db=loss[mapping],shadowing_db=shadow[mapping],beta=beta[mapping],
        site_los=los,site_median_pathloss_db=median,site_shadowing_db=shadow,site_beta=beta,
        ue_velocity_mps=velocity,site_cluster_delays_s=delays,site_cluster_power=cluster_power,
        seed=int(seed),episode_id=str(episode_id),config=cfg,axis_order='time,bs,ue,antenna',
        channel_metadata=metadata,_ray_coefficients=coefficients,_ray_doppler_hz=frequencies)


def iter_channel_blocks(prepared,block_slots=32):
    """Yield (slice,complex64 Hblock) with bounded memory and fixed ray data."""
    if isinstance(block_slots,bool) or int(block_slots)!=block_slots or block_slots<1:raise ValueError('Positive integer block size required')
    coefficients=np.asarray(prepared['_ray_coefficients'])
    frequencies=np.asarray(prepared['_ray_doppler_hz'])
    steps=int(prepared['config']['episode_slots']);dt=float(prepared['config']['slot_duration_s'])
    for start in range(0,steps,int(block_slots)):
        stop=min(steps,start+int(block_slots))
        times=np.arange(start,stop,dtype=float)*dt
        phase=np.exp(2j*np.pi*times[:,None,None,None]*frequencies[None])
        values=np.einsum('tsur,surm->tsum',phase,coefficients,optimize=True)
        yield slice(start,stop),np.asarray(values,dtype=np.complex64)


def generate_episode(config,seed,episode_id='train_000'):
    """Compatibility convenience; use prepare/iter for streaming long banks."""
    prepared=prepare_episode(config,seed,episode_id)
    cfg=prepared['config']
    values=np.empty((int(cfg['episode_slots']),7,7*int(cfg['ues_per_cell']),int(cfg['n_antennas'])),np.complex64)
    for indices,block in iter_channel_blocks(prepared):values[indices]=block
    return {**{key:value for key,value in prepared.items() if not key.startswith('_')},'H':values}
