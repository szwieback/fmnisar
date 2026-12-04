"""Geocoded chips of one NISAR RSLC: full-resolution SLC, phase variance, sub-look coherence, H/alpha.

A lon/lat box (default: the whole scene) is put on one UTM grid at --posting and cut into
--chip-size x --chip-size pixel chips. Each chip is processed on its own radar extent with its
own chip-centre Doppler centroid and gets two GeoTIFFs on the same grid:

  <product>_r<row>_c<col>_slc.tif       complex, one band per polarization: the full-aperture
                                        RSLC, demodulated by the chip Doppler centroid
                                        (baseband), geocoded with geocode_slc, not flattened
  <product>_r<row>_c<col>_products.tif  float, bands:
      phase_variance_<pol>   circular variance 1 - |mean phasor| of adjacent sub-look phase
                             differences (products.diffphase_statistics), in [0, 1]
      coherence_mean_<pol>   mean coherence magnitude over all sub-look pairs
      entropy, alpha         polarimetric H/alpha from the full aperture: dual-pol (Cloude 2007)
                             for two channels, quad-pol (Cloude and Pottier 1997) for four.
                             alpha in radians.

Each product has its own number of azimuth sub-apertures (--*-looks) and its own square
estimation window (--*-window, radar pixels). The window is applied GCOV style: the covariance
matrix is averaged over the radar window, its entries are area-projected onto the map grid and
the product is formed there (geocode.geocode_covariance). Chips outside the scene are skipped;
chips partly outside keep NaN where there is no data.

    PYTHONPATH=. conda run --no-capture-output -n fmnisar python scripts/geocode_rslc_chips.py \
        RSLC.h5 dem.tif --tec NISAR_ANC_TEC.json --bbox -118.10 34.76 -118.00 34.82
"""
import argparse
import math
from pathlib import Path

import h5py
import isce3
import numpy as np
from osgeo import ogr

from geocode import (_transform, box_geogrid, chip_extent_for_geogrid, chip_radar_grid, geocode_complex,
                     geocode_covariance, ionosphere_azimuth_correction, ionosphere_range_correction,
                     write_geotiff)
from ioput import get_available_pols, load_orbit, read_block
from polarimetry import dualpol_h_alpha_from_matrix, quadpol_h_alpha_from_matrix
from products import diffphase_statistics, mean_coherence
from subaperture import AzimuthSubaperture, SubapertureMetaData
from subaperture_chip import SubapertureChip

_freq = 'A'


def scene_bbox(rslc_path) -> tuple:
    """(lon_min, lat_min, lon_max, lat_max) envelope of the RSLC bounding polygon."""
    with h5py.File(rslc_path, 'r') as fh:
        wkt = fh['science/LSAR/identification/boundingPolygon'][()].decode()
    lon0, lon1, lat0, lat1 = ogr.CreateGeometryFromWkt(wkt).GetEnvelope()
    return lon0, lat0, lon1, lat1


def chip_geogrids(grid, chip_size: int) -> dict:
    """{(row, col): chip geogrid} tiling grid from its north-west corner in whole chips."""
    tiles = {}
    for row in range(math.ceil(grid.length / chip_size)):
        for col in range(math.ceil(grid.width / chip_size)):
            x0 = grid.start_x + col * chip_size * grid.spacing_x
            y0 = grid.start_y + row * chip_size * grid.spacing_y
            tiles[row, col] = isce3.product.GeoGridParameters(
                x0, y0, grid.spacing_x, grid.spacing_y, chip_size, chip_size, grid.epsg)
    return tiles


def nan_outside(product_fn, cov: np.ndarray) -> tuple:
    """product_fn(cov) with NaN where the covariance (N, N, ny, nx) has no data."""
    n = cov.shape[0]
    valid = np.all(np.isfinite(cov), axis=(0, 1))
    # identity at invalid pixels so the eigen-decomposition runs; reset to NaN afterwards
    outputs = product_fn(np.where(valid, cov, np.eye(n)[:, :, None, None]))
    return tuple(np.where(valid, out, np.nan) for out in outputs)


def process_chip(rslc_path, geogrid, stem: str, folder_out, meta, pols, orbit, dem_raster, dem,
                 srange_lut, az_lut, args) -> bool:
    """Process and write one chip; False if the chip is outside the scene."""
    windows = (args.pv_window, args.coh_window, args.ha_window)
    # radar extent that fills the chip, padded for the largest estimation window
    try:
        extent = chip_extent_for_geogrid(rslc_path, geogrid, orbit, dem, srange_lut,
                                         looks=(max(windows), max(windows)), az_time_correction=az_lut)
    except ValueError:
        return False
    radar_grid = chip_radar_grid(rslc_path, extent)
    geo = (radar_grid, geogrid, orbit, dem_raster, srange_lut, az_lut)
    az_time = meta.az_time[extent.az_start:extent.az_stop]
    slant_range = meta.slant_range[extent.rg_start:extent.rg_stop]

    full, bands, names = {}, [], []
    for pol in pols:
        # sub-look stack per distinct number of sub-apertures: equally spaced, de-weighted, baseband
        stacks = {}
        for n_sub in {args.pv_looks, args.coh_looks}:
            sub = AzimuthSubaperture(meta, n_subapertures=n_sub, overlap=args.overlap,
                                     demodulate_subaperture=True, remodulate_to_full_dc=False,
                                     deweight_spectrum=True)
            chip = SubapertureChip(sub, rslc_path, extent, freq=_freq, pol=pol)
            # de-weighting area clamped so cropped RSLCs smaller than the default still work
            deweight_area = tuple(min(d, n) for d, n in zip((8192, 1024), chip.scene_shape))
            stacks[n_sub] = chip.process(deweight_area=deweight_area)
        # full aperture: the RSLC itself, demodulated by the same Doppler centroid phase as the looks
        full[pol] = chip.read() * np.exp(-1j * chip.doppler_centroid.phase(az_time, slant_range))

        # phase variance: spread of the adjacent sub-look phase differences
        cov = geocode_covariance(stacks[args.pv_looks], args.pv_window, *geo)
        _, phase_variance = diffphase_statistics(cov)
        # mean coherence magnitude over all sub-look pairs
        cov = geocode_covariance(stacks[args.coh_looks], args.coh_window, *geo)
        power = np.real(np.einsum('ii...->i...', cov))
        coherence_mean = mean_coherence(np.abs(cov) / np.sqrt(power[:, None] * power[None, :]))
        bands += [phase_variance, coherence_mean]
        names += [f'phase_variance_{pol}', f'coherence_mean_{pol}']

    # full-resolution SLC, one band per polarization
    try:
        slc, mask = geocode_complex(np.stack([full[p] for p in pols]), *geo)
    except ValueError:
        return False
    slc[:, mask == 255] = np.nan

    # polarimetric H/alpha from the full-aperture channels
    if len(pols) == 4:
        # Pauli vector, cross-pol term from the HV/VH mean (reciprocity)
        k = np.stack([full['HH'] + full['VV'], full['HH'] - full['VV'], full['HV'] + full['VH']]) / np.sqrt(2)
        entropy, alpha, _ = nan_outside(quadpol_h_alpha_from_matrix,
                                        geocode_covariance(k, args.ha_window, *geo))
    else:
        # co-pol first, then cross-pol
        entropy, alpha, _ = nan_outside(dualpol_h_alpha_from_matrix,
                                        geocode_covariance(np.stack([full[p] for p in pols]), args.ha_window, *geo))
    bands += [entropy, alpha]
    names += ['entropy', 'alpha']

    # repr keeps full float precision: the Doppler centroid multiplies absolute time (~1e4 s)
    common = dict(rslc=Path(rslc_path).name, frequency=_freq, az_start=extent.az_start,
                  rg_start=extent.rg_start, ionosphere_correction=args.tec.name if args.tec else 'none')
    write_geotiff(folder_out / f'{stem}_slc.tif', slc, geogrid, list(pols),
                  dict(common, baseband=True, flatten=False,
                       chip_doppler_centroid_hz=repr(chip.doppler_centroid_hz),
                       az_time_epoch=radar_grid.ref_epoch.isoformat()))
    write_geotiff(folder_out / f'{stem}_products.tif', np.stack(bands).astype(np.float32), geogrid, names,
                  dict(common, overlap=args.overlap, alpha_units='rad',
                       h_alpha='quad-pol' if len(pols) == 4 else 'dual-pol',
                       phase_variance_looks=args.pv_looks, phase_variance_window=args.pv_window,
                       coherence_looks=args.coh_looks, coherence_window=args.coh_window,
                       h_alpha_window=args.ha_window,
                       products_from='area-projected sliding-window covariance'))
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('rslc', type=Path)
    parser.add_argument('dem', type=Path, help='ellipsoid-height WGS84 lon/lat DEM GeoTIFF covering the box')
    parser.add_argument('--tec', type=Path, help='NISAR_ANC_TEC JSON for the scene; required unless --no-ionosphere')
    parser.add_argument('--no-ionosphere', action='store_true', help='geocode without the TEC corrections')
    parser.add_argument('--bbox', type=float, nargs=4, metavar=('LON0', 'LAT0', 'LON1', 'LAT1'),
                        help='box to tile; default is the whole scene')
    parser.add_argument('--posting', type=float, default=10.0, help='map posting [m]')
    parser.add_argument('--chip-size', type=int, default=128, help='chip side [map pixels]')
    parser.add_argument('--out', type=Path, default=Path('data/processed/rslc_chips'))
    parser.add_argument('--overlap', type=float, default=0.2, help='fractional sub-band overlap of the sub-apertures')
    parser.add_argument('--pv-looks', type=int, default=3, help='phase variance: azimuth sub-apertures (>= 3)')
    parser.add_argument('--pv-window', type=int, default=9, help='phase variance: window side [radar pixels]')
    parser.add_argument('--coh-looks', type=int, default=3, help='sub-look coherence: azimuth sub-apertures')
    parser.add_argument('--coh-window', type=int, default=9, help='sub-look coherence: window side [radar pixels]')
    parser.add_argument('--ha-window', type=int, default=9, help='H/alpha: window side [radar pixels]')
    args = parser.parse_args()
    if args.tec is None and not args.no_ionosphere:
        parser.error('pass --tec, or --no-ionosphere to geocode without the correction')
    if args.no_ionosphere:
        args.tec = None
    if args.pv_looks < 3:
        # two sub-apertures give one phase difference, whose circular variance is always 0
        parser.error('--pv-looks must be at least 3')

    # polarizations: co-pol before cross-pol for dual-pol, all four for quad-pol
    with h5py.File(args.rslc, 'r') as fh:
        pols = sorted(get_available_pols(fh, _freq))
    if len(pols) not in (2, 4):
        parser.error(f'H/alpha needs dual-pol or quad-pol data, found {pols}')
    if len(pols) == 2 and pols[0][0] != pols[1][0]:
        parser.error(f'dual-pol H/alpha needs a co/cross pair on one transmit polarization, found {pols}')
    if len(pols) == 2:
        pols = sorted(pols, key=lambda p: p[0] != p[1])

    orbit = load_orbit(args.rslc)
    dem_raster = isce3.io.Raster(str(args.dem))
    dem = isce3.geometry.DEMInterpolator(dem_raster)  # loads the raster on construction
    # ionospheric slant range and azimuth corrections from the TEC file; empty LUTs mean none
    if args.tec:
        srange_lut = ionosphere_range_correction(args.rslc, args.tec, orbit, args.dem)
        az_lut = ionosphere_azimuth_correction(args.rslc, args.tec, orbit)
    else:
        srange_lut, az_lut = isce3.core.LUT2d(), isce3.core.LUT2d()
    meta = SubapertureMetaData.load_from_rslc_path(args.rslc, freq=_freq)

    # one grid for the whole box, cut into chips
    grid = box_geogrid(*(args.bbox or scene_bbox(args.rslc)), args.posting)
    tiles = chip_geogrids(grid, args.chip_size)
    # the DEM must cover every chip: a chip it misses would otherwise be counted as outside the scene
    n = args.chip_size * args.posting
    to_lonlat = _transform(grid.epsg, 4326)
    corners = np.array([to_lonlat.TransformPoint(g.start_x + i * n, g.start_y - j * n)[:2]
                        for g in tiles.values() for i in (0, 1) for j in (0, 1)])
    dem_lon = dem.x_start + np.array([0, dem.width - 1]) * dem.delta_x
    dem_lat = dem.y_start + np.array([0, dem.length - 1]) * dem.delta_y
    if (corners[:, 0].min() < dem_lon.min() or corners[:, 0].max() > dem_lon.max()
            or corners[:, 1].min() < dem_lat.min() or corners[:, 1].max() > dem_lat.max()):
        parser.error(f'DEM (lon {dem_lon.min():.4f} to {dem_lon.max():.4f}, lat {dem_lat.min():.4f} to '
                     f'{dem_lat.max():.4f}) does not cover the chips (lon {corners[:, 0].min():.4f} to '
                     f'{corners[:, 0].max():.4f}, lat {corners[:, 1].min():.4f} to {corners[:, 1].max():.4f})')
    # product name through the acquisition start time (cycle, track, frame, mode, date)
    product = '_'.join(args.rslc.stem.split('_')[:12])
    folder_out = args.out / product
    folder_out.mkdir(parents=True, exist_ok=True)
    print(f'{product}: pols {pols}, EPSG:{grid.epsg} at {args.posting} m, {len(tiles)} chips of '
          f'{args.chip_size} x {args.chip_size} px')

    n_written = 0
    for (row, col), geogrid in tiles.items():
        n_written += process_chip(args.rslc, geogrid, f'{product}_r{row:03d}_c{col:03d}', folder_out,
                                  meta, pols, orbit, dem_raster, dem, srange_lut, az_lut, args)
    print(f'{n_written} chips written to {folder_out}, {len(tiles) - n_written} outside the scene')


if __name__ == '__main__':
    main()
