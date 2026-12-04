"""Turn one NISAR RSLC AOI into the terrain-corrected layout Juan's window-selection scripts read.

Our code replaces sarpyx and SNAP: subaperture.py makes 3 equally spaced, demodulated, non-overlapping
looks (de-weighted, as sarpyx does), geocode.py puts the full aperture and the looks on a 10 m UTM grid
(isce3 geocode_slc), and polarimetry.dualpol_h_alpha gives the W-specific Entropy/Alpha that Juan gets
from SNAP's H-Alpha step. Juan's scripts then make the other features and run the selection
(scripts/esa_validation_framework/run_juan_selection_on_experiment.py).

Juan's scripts hard-code Sentinel-1 names, so the outputs are labelled to pass them:
  HH -> VV, HV -> VH; swath folder IW1; AOI folder S1IW_AOI_<number>.
The real names are kept in nisar_labels.txt beside the bands.

Writes, under --experiment-root:
  <product>/<aoi>/IW1/L3/tc/<product>_<aoi>_TC.data/{i,q}_IW1_{VV,VH}[_SA1..3].img (ENVI, float32)
  <product>/<aoi>/IW1/L3/features/W<W>/<product>_<aoi>_TC.data/{Alpha,Entropy}_PDEC_W<W>.tif

    PYTHONPATH=. ~/miniforge3/envs/fmnisar/bin/python scripts/esa_validation_framework/process_nisar_aoi_for_juan.py \
        --rslc scratch/fmsar/data/cr_crops/NISAR_L1_PR_RSLC_025_..._sub.h5 \
        --dem data/processed/rosamond_dem_nisar_aoi.tif --bbox -118.114 34.782 -118.015 34.821 \
        --aoi-id S1IW_AOI_900001 --experiment-root data/processed/nisar_window_selection/experiment
"""
import argparse
from pathlib import Path

import isce3
import numpy as np
from osgeo import gdal, osr
from scipy.ndimage import uniform_filter

from geocode import (box_geogrid, chip_extent_for_geogrid, chip_radar_grid, geocode_complex,
                     ionosphere_azimuth_correction, ionosphere_range_correction, sublook_centroids_hz)
from ioput import load_orbit
from polarimetry import dualpol_h_alpha
from subaperture import AzimuthSubaperture, SubapertureMetaData
from subaperture_chip import SubapertureChip

N_LOOKS = 3
POSTING_M = 10.0
WINDOWS = (3, 5, 7, 9, 15)
SWATH = 'IW1'                         # placeholder: Juan's path parser needs an IW<n> folder
POL_LABEL = {'HH': 'VV', 'HV': 'VH'}  # placeholder: Juan's regexes only accept VV/VH


def geo_srs(epsg: int) -> str:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    return srs.ExportToWkt()


def write_band(path: Path, data: np.ndarray, geogrid, driver: str) -> None:
    """One float32 band on the geogrid (ENVI or GTiff), NaN as no-data."""
    ds = gdal.GetDriverByName(driver).Create(str(path), geogrid.width, geogrid.length, 1, gdal.GDT_Float32)
    ds.SetGeoTransform((geogrid.start_x, geogrid.spacing_x, 0.0, geogrid.start_y, 0.0, geogrid.spacing_y))
    ds.SetProjection(geo_srs(geogrid.epsg))
    band = ds.GetRasterBand(1)
    band.WriteArray(data.astype(np.float32))
    band.SetNoDataValue(float('nan'))
    ds = None


def h_alpha_same_grid(copol: np.ndarray, crosspol: np.ndarray, win: int) -> tuple:
    """Dual-pol entropy and alpha [deg] from a win x win boxcar, on the input grid (NaN where incomplete).

    Like SNAP's H-Alpha on the TC product: the 2x2 matrix is averaged on the map grid. Windows that
    touch a gap or the grid edge are NaN.
    """
    invalid = ~(np.isfinite(copol) & np.isfinite(crosspol))
    entropy, alpha, _ = dualpol_h_alpha(np.where(invalid, 0, copol), np.where(invalid, 0, crosspol),
                                        looks=(win, win), stride=1)
    half = win // 2
    out_h = np.full(copol.shape, np.nan, dtype=np.float32)
    out_a = np.full(copol.shape, np.nan, dtype=np.float32)
    out_h[half:half + entropy.shape[0], half:half + entropy.shape[1]] = entropy
    out_a[half:half + alpha.shape[0], half:half + alpha.shape[1]] = np.degrees(alpha)
    # any gap pixel inside the window invalidates the estimate
    touched = uniform_filter(invalid.astype(np.float32), size=win, mode='constant', cval=1.0) > 0
    out_h[touched] = np.nan
    out_a[touched] = np.nan
    return out_h, out_a


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--rslc', type=Path, required=True)
    parser.add_argument('--dem', type=Path, required=True, help='ellipsoid-height DEM covering the box')
    parser.add_argument('--bbox', type=float, nargs=4, required=True, metavar=('LON0', 'LAT0', 'LON1', 'LAT1'))
    parser.add_argument('--aoi-id', required=True, help='S1IW_AOI_<number> label for Juan\'s scripts')
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--n-looks', type=int, default=N_LOOKS, help='number of azimuth looks (written to L<n>)')
    parser.add_argument('--overlap', type=float, default=0.0,
                        help='fractional sub-band overlap; non-zero is written to L<n>_ov<percent>')
    parser.add_argument('--tec', type=Path, default=None,
                        help='NISAR_ANC_TEC JSON; applies the ionospheric corrections in geocoding')
    args = parser.parse_args()

    # product folder: granule name through the start time
    product = '_'.join(args.rslc.stem.split('_')[:12])
    tc_name = f'{product}_{args.aoi_id}_TC'
    l_name = f'L{args.n_looks}' + (f'_ov{round(args.overlap * 100)}' if args.overlap else '')
    l_dir = args.experiment_root / product / args.aoi_id / SWATH / l_name
    tc_data = l_dir / 'tc' / f'{tc_name}.data'
    tc_data.mkdir(parents=True, exist_ok=True)

    # output grid, then the radar extent that fills it
    geogrid = box_geogrid(*args.bbox, POSTING_M)
    orbit = load_orbit(args.rslc)
    dem_raster = isce3.io.Raster(str(args.dem))
    dem = isce3.geometry.DEMInterpolator(dem_raster)
    # ionospheric slant range and azimuth corrections from the TEC file; empty LUTs mean none
    if args.tec:
        srange_lut = ionosphere_range_correction(args.rslc, args.tec, orbit, args.dem)
        az_lut = ionosphere_azimuth_correction(args.rslc, args.tec, orbit)
    else:
        srange_lut, az_lut = isce3.core.LUT2d(), isce3.core.LUT2d()
    extent = chip_extent_for_geogrid(args.rslc, geogrid, orbit, dem, srange_lut, az_time_correction=az_lut)
    grid = chip_radar_grid(args.rslc, extent)
    print(f'{product} {args.aoi_id}: geogrid EPSG:{geogrid.epsg} {geogrid.length} x {geogrid.width} at '
          f'{POSTING_M} m, radar extent {extent}')

    meta = SubapertureMetaData.load_from_rslc_path(args.rslc)
    geo = {}
    for pol, label in POL_LABEL.items():
        # looks: equally spaced, non-overlapping, de-weighted, demodulated to baseband
        sub = AzimuthSubaperture(meta, n_subapertures=args.n_looks, overlap=args.overlap, demodulate_subaperture=True,
                                 remodulate_to_full_dc=False, deweight_spectrum=True)
        chip = SubapertureChip(sub, args.rslc, extent, pol=pol)
        deweight_area = tuple(min(d, n) for d, n in zip((8192, 1024), chip.scene_shape))
        looks = chip.process(deweight_area=deweight_area)
        # full aperture: the RSLC itself, demodulated by the same Doppler centroid phase as the looks
        t = meta.az_time[extent.az_start:extent.az_stop]
        r = meta.slant_range[extent.rg_start:extent.rg_stop]
        full = chip.read() * np.exp(-1j * chip.doppler_centroid.phase(t, r))
        centroids, bandwidth = sublook_centroids_hz(sub)
        print(f'{pol}: chip DC {chip.doppler_centroid_hz:.1f} Hz, look centres {np.round(centroids, 1)} Hz '
              f'from DC, look bandwidth {bandwidth:.1f} Hz')

        stack, mask = geocode_complex(np.stack([full, *looks]), grid, geogrid, orbit, dem_raster, srange_lut, az_lut)
        stack[:, mask == 255] = np.nan
        print(f'{pol}: {np.mean(mask != 255) * 100:.1f}% of map pixels covered')
        geo[pol] = stack
        for k, band in enumerate(stack):
            name = f'{SWATH}_{label}' + (f'_SA{k}' if k else '')
            write_band(tc_data / f'i_{name}.img', band.real, geogrid, 'ENVI')
            write_band(tc_data / f'q_{name}.img', band.imag, geogrid, 'ENVI')

    (tc_data / 'nisar_labels.txt').write_text(
        f'rslc {args.rslc.name}\nfrequency A\nVV = HH, VH = HV\nswath IW1 is a placeholder\n'
        f'looks: {args.n_looks}, overlap {args.overlap}, de-weighted, demodulated (subaperture.py)\nbbox {args.bbox}\n'
        f'ionospheric correction: {args.tec.name if args.tec else "none"}\n')

    # W-specific dual-pol Entropy/Alpha from the full aperture, where Juan's H/alpha step puts them
    for win in WINDOWS:
        feature_dir = l_dir / 'features' / f'W{win}' / f'{tc_name}.data'
        feature_dir.mkdir(parents=True, exist_ok=True)
        entropy, alpha = h_alpha_same_grid(geo['HH'][0], geo['HV'][0], win)
        write_band(feature_dir / f'Entropy_PDEC_W{win}.tif', entropy, geogrid, 'GTiff')
        write_band(feature_dir / f'Alpha_PDEC_W{win}.tif', alpha, geogrid, 'GTiff')
        print(f'W{win}: entropy median {np.nanmedian(entropy):.3f}, alpha median {np.nanmedian(alpha):.1f} deg')
    print(f'wrote {tc_data}')


if __name__ == '__main__':
    main()
