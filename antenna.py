"""Single-polarization 4x4 panel with mechanical orientation and physical h.

The element power pattern follows 3GPP TR 38.901 v17.0.0 Table 7.3-1
(65 degree horizontal/vertical beamwidths, 30 dB attenuation, 8 dBi peak).
The 16 entries are independently digitized element ports. Array gain arises
from coherent precoding; it is NOT multiplied into each element a second time.
"""
from __future__ import annotations

import numpy as np

C0=299_792_458.0


def panel_basis(azimuth_deg=0.,downtilt_deg=7.):
    """Columns are forward, horizontal, up axes in global xyz coordinates.

    Positive downtilt rotates the forward direction below the horizon. This
    rotates the physical panel AND its element pattern, not just a phase mask.
    """
    az,tilt=np.deg2rad([azimuth_deg,downtilt_deg])
    if not np.isfinite([az,tilt]).all():raise ValueError('Panel angles must be finite')
    ca,sa,ct,st=np.cos(az),np.sin(az),np.cos(tilt),np.sin(tilt)
    return np.array([[ct*ca,-sa,st*ca],[ct*sa,ca,st*sa],[-st,0.,ct]])


def unit_directions(azimuth_rad,elevation_rad):
    az,el=np.broadcast_arrays(np.asarray(azimuth_rad,float),np.asarray(elevation_rad,float))
    return np.stack((np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)),axis=-1)


def element_gain_db(directions,azimuth_deg=0.,downtilt_deg=7.):
    """Element gain, including the fixed 7-degree panel orientation, in dBi."""
    directions=np.asarray(directions,float)
    if directions.shape[-1:]!=(3,) or not np.isfinite(directions).all():
        raise ValueError('Directions must be finite xyz unit vectors')
    lengths=np.linalg.norm(directions,axis=-1)
    if np.any(lengths<=0):raise ValueError('Direction vectors may not be zero')
    local=(directions/lengths[...,None])@panel_basis(azimuth_deg,downtilt_deg)
    az=np.rad2deg(np.arctan2(local[...,1],local[...,0]))
    elevation=np.rad2deg(np.arcsin(np.clip(local[...,2],-1,1)))
    horizontal=np.minimum(12*(az/65.)**2,30.)
    vertical=np.minimum(12*(elevation/65.)**2,30.)
    return 8.-np.minimum(horizontal+vertical,30.)


def element_positions(config,azimuth_deg=0.,downtilt_deg=None):
    """Centered panel-element xyz offsets in meters, vertical-major order."""
    rows=int(config.get('array_rows',4));cols=int(config.get('array_cols',4))
    spacing=float(config.get('antenna_spacing_lambda',.5))
    fc=float(config.get('carrier_hz',3.5e9))
    if rows<1 or cols<1 or not np.isfinite([spacing,fc]).all() or min(spacing,fc)<=0:
        raise ValueError('Require positive array dimensions, carrier and spacing')
    if int(config.get('n_antennas',rows*cols))!=rows*cols:
        raise ValueError('n_antennas must equal array_rows*array_cols for single-polarized element ports')
    tilt=float(config.get('downtilt_deg',7.) if downtilt_deg is None else downtilt_deg)
    basis=panel_basis(azimuth_deg,tilt)
    v,h=np.meshgrid(np.arange(rows)-(rows-1)/2,np.arange(cols)-(cols-1)/2,indexing='ij')
    return (h.reshape(-1,1)*basis[:,1]+v.reshape(-1,1)*basis[:,2])*(spacing*C0/fc)


def array_response(directions,config,azimuth_deg=0.):
    """Physical channel h for each direction, including element field gain.

    The simulator receives h.conj()@w. Therefore the phase of this stored h is
    minus k*r dot direction; no unit-norm division removes physical array gain.
    """
    directions=np.asarray(directions,float)
    if directions.shape[-1:]!=(3,) or not np.isfinite(directions).all():
        raise ValueError('Directions must end in xyz')
    lengths=np.linalg.norm(directions,axis=-1)
    if np.any(lengths<=0):raise ValueError('Direction vectors may not be zero')
    unit=directions/lengths[...,None]
    tilt=float(config.get('downtilt_deg',7.))
    positions=element_positions(config,azimuth_deg,tilt)
    phase=-(2*np.pi*float(config.get('carrier_hz',3.5e9))/C0)*(unit@positions.T)
    amplitude=10.**(element_gain_db(unit,azimuth_deg,tilt)/20.)
    return amplitude[...,None]*np.exp(1j*phase)
