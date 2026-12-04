"""Process one Sentinel-1 IW SLC and AOI the way Juan's notebook package does, into his L3 layout.

Follows ZACH_SARPYX_NOTEBOOK_PACKAGE/example_full_iw_subapertures.ipynb (sarpyx main, its graphs and
do_subaps settings) instead of sarpyx's s1_tops recipe used by process_s1_subaperture_aoi.py:

  graph1.xml on the full swath (Split all bursts, orbit, complex calibration, deramp/demod, deburst)
  -> do_subaps per polarization (force_dask=True, chunk_cols=64, update_dim=True, notebook IW options)
  -> graph2.xml terrain correction of the full swath product (10 m, Copernicus 30 m DEM)
  -> AOI crop of the terrain-corrected product (SNAP Subset on the map grid)

Differences from the notebook, needed to feed Juan's feature scripts:
  - graph1 runs with its own VV,VH selection rather than one polarization per run, and do_subaps
    is called once per polarization with explicit safe_swath and safe_polarization; Juan's H/alpha
    step needs both polarizations in one TC product.
  - the AOI crop is a SNAP Subset with the AOI polygon, not a rasterio pixel window, so the crop
    keeps SNAP metadata for the H/alpha step. It cuts the full-swath map grid without resampling.
  - no H-Alpha decomposition here: Juan's generate_halpha_features.py computes it from the TC product.

Outputs:
  <experiment-root>/<product>/<aoi>/<swath>/L3/tc/<product>_<aoi>_SUB_TC.dim
Intermediates (full-swath deburst and TC products) go to <work-root>/<product>/<aoi>/<swath>.
"""
import argparse
import shutil
import subprocess  # nosec B404
import xml.etree.ElementTree as ET
from pathlib import Path

import dask
import geopandas as gpd
import sarpyx.processor.core.subaperture_full_img as subap  # direct import; the package lazy loader pulls in torch
from sarpyx.snapflow.engine import GPT

GRAPH_DIR = Path(__file__).resolve().parent / 'ZACH_SARPYX_NOTEBOOK_PACKAGE' / 'xml_iw'
POLARIZATIONS = ('VV', 'VH')
MAP_PROJECTION = 'AUTO:42001'


def aoi_wkt(gpkg: Path, aoi_id: str) -> str:
    """WKT polygon of one AOI from Juan's geopackage (EPSG:4326)."""
    aois = gpd.read_file(gpkg)
    rows = aois[aois['aoi_id'] == aoi_id]
    if len(rows) != 1:
        raise ValueError(f'expected one polygon for {aoi_id} in {gpkg.name}, found {len(rows)}')
    return rows.geometry.iloc[0].wkt


def run_gpt(cmd: list, dim: Path) -> None:
    """Run one gpt graph the way the notebook does, unless a finished run already wrote dim.

    SNAP writes the .dim header before the band data, so the .dim alone does not show the product
    is complete. A <name>.done marker is written after gpt returns and is what a rerun checks.
    """
    done = dim.with_suffix('.done')
    if done.exists():
        print(f'{dim.name}: already written')
        return
    cmd = [str(c) for c in cmd]
    print('Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)  # nosec B603
    done.touch()


def band_names(dim: Path) -> set:
    return {node.findtext('BAND_NAME') for node in ET.parse(dim).findall('.//Spectral_Band_Info')}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--safe', type=Path, required=True, help='unzipped S1 IW SLC .SAFE directory')
    parser.add_argument('--aoi-id', required=True)
    parser.add_argument('--swath', required=True, choices=['IW1', 'IW2', 'IW3'])
    parser.add_argument('--aoi-gpkg', type=Path, required=True)
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--n-subapertures', type=int, default=3)
    parser.add_argument('--gpt-path', required=True)
    parser.add_argument('--snap-userdir', default=None)
    parser.add_argument('--gpt-memory', default='16G')
    parser.add_argument('--gpt-parallelism', type=int, default=4)
    parser.add_argument('--delete-work', action='store_true',
                        help='delete this AOI\'s full-swath intermediates once its TC crop is verified')
    parser.add_argument('--radar-crop-buffer-deg', type=float, default=None,
                        help='crop the full-swath subaperture product to the AOI box plus this margin (deg) in radar '
                             'geometry before terrain correction, instead of terrain-correcting the full swath')
    args = parser.parse_args()

    # the SNAP graphs come with Juan's notebook package and are not part of this repository
    for graph in ('graph1.xml', 'graph2.xml'):
        if not (GRAPH_DIR / graph).is_file():
            raise SystemExit(f'SNAP graph not found: {GRAPH_DIR / graph}')
    # memory and user directory (orbit and DEM cache) for the gpt calls made here
    gpt_opts = [f'-J-Xmx{args.gpt_memory}']
    if args.snap_userdir:
        gpt_opts.append(f'-J-Dsnap.userdir={Path(args.snap_userdir).expanduser().as_posix()}')

    product = args.safe.name.removesuffix('.SAFE')
    n_looks = args.n_subapertures
    l_dir = args.experiment_root / product / args.aoi_id / args.swath / f'L{n_looks}'
    tc_name = f'{product}_{args.aoi_id}_SUB_TC'
    tc_dim = l_dir / 'tc' / f'{tc_name}.dim'
    if tc_dim.exists():
        print(f'SKIP {product} {args.aoi_id}: {tc_dim} exists')
        return
    work_dir = args.work_root / product / args.aoi_id / args.swath
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f'{product} {args.aoi_id} {args.swath}: notebook chain in {work_dir}')

    # 1. graph1 on the full swath, all bursts, both polarizations as the graph selects them
    pre_base = work_dir / f'{args.swath}_PRE'
    pre_dim = pre_base.with_suffix('.dim')
    run_gpt([args.gpt_path, GRAPH_DIR / 'graph1.xml', f'-Pinput={(args.safe / "manifest.safe").resolve()}',
             f'-Poutput={pre_base}', f'-Psubswath={args.swath}', *gpt_opts], pre_dim)

    # 2. sub-apertures of the full image, per polarization, with the notebook's settings
    dask.config.set(scheduler='threads', num_workers=1)
    for pol in POLARIZATIONS:
        expected = {f'{iq}_{args.swath}_{pol}_SA{k}' for iq in ('i', 'q') for k in range(1, n_looks + 1)}
        if expected.issubset(band_names(pre_dim)):
            print(f'{pol}: sub-aperture bands already in {pre_dim.name}')
            continue
        subap.do_subaps(
            dim_path=str(pre_dim), safe_path=str(args.safe.resolve()),
            numberofLooks=n_looks, n_decompositions=[n_looks],
            DownSample=True, byte_order=1, prefix='', VERBOSE=False,
            force_dask=True, chunk_cols=64, update_dim=True,
            tops_iw_mode=True, safe_swath=args.swath, safe_polarization=pol,
            iw_apply_spectrum_normalization=False, iw_energy_compensation=True,
            iw_flip_output=True, iw_row_equalization=False,
            iw_doppler_centroid_correction=True, iw_dc_smooth_win=129,
            iw_equal_energy_split=True, iw_crosslook_row_balance=True,
            iw_crosslook_row_balance_smooth_win=257, iw_crosslook_row_balance_clip=1.5,
        )
        # do_subaps logs DIM update failures rather than raising; check the bands
        missing = expected - band_names(pre_dim)
        if missing:
            raise RuntimeError(f'DIM metadata is missing subaperture bands: {sorted(missing)}')
        print(f'{pol}: sub-aperture bands written')

    # 3. optional radar-geometry crop (subapertures already formed on the full swath), then graph2 terrain correction
    # the crop setting goes in the intermediate names, so a rerun with another setting does not reuse them
    tc_source, crop_tag = pre_dim, ''
    if args.radar_crop_buffer_deg is not None:
        crop_tag = f'_AOI{args.radar_crop_buffer_deg:g}'.replace('.', 'p')
        aoi = gpd.read_file(args.aoi_gpkg)
        x0, y0, x1, y1 = aoi[aoi['aoi_id'] == args.aoi_id].geometry.iloc[0].buffer(args.radar_crop_buffer_deg).bounds
        region = f'POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))'
        tc_source = work_dir / f'{args.swath}_PRE{crop_tag}.dim'
        run_gpt([args.gpt_path, 'Subset', f'-Ssource={pre_dim}', f'-PgeoRegion={region}', '-PcopyMetadata=true',
                 '-t', tc_source, *gpt_opts], tc_source)
    full_tc_base = work_dir / f'{args.swath}{crop_tag}_TC'
    run_gpt([args.gpt_path, GRAPH_DIR / 'graph2.xml', f'-Pinput={tc_source}', f'-Poutput={full_tc_base}',
             f'-PmapProjection={MAP_PROJECTION}', *gpt_opts], full_tc_base.with_suffix('.dim'))

    # 4. AOI crop of the terrain-corrected product on its own map grid
    op = GPT(product=full_tc_base.with_suffix('.dim'), outdir=l_dir / 'tc', gpt_path=args.gpt_path,
             snap_userdir=args.snap_userdir, memory=args.gpt_memory, parallelism=args.gpt_parallelism,
             timeout=None)
    if op.subset(geo_region=aoi_wkt(args.aoi_gpkg, args.aoi_id), copy_metadata=True,
                 output_name=tc_name) is None:
        raise RuntimeError(f'Subset failed: {op.last_error_summary()}')

    # every polarization must reach the crop with all its looks, or the features are empty
    n_sa = len(list(tc_dim.with_suffix('.data').glob('[iq]_*_SA*.img')))
    n_expected = 2 * len(POLARIZATIONS) * n_looks
    if n_sa != n_expected:
        raise RuntimeError(f'{tc_dim.name} has {n_sa} sub-aperture bands, expected {n_expected}')
    print(f'wrote {tc_dim} with {n_sa} sub-aperture bands')
    if args.delete_work:
        shutil.rmtree(work_dir)


if __name__ == '__main__':
    main()
