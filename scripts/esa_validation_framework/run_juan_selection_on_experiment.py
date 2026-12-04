"""Run Juan's feature, WorldCover, metric, review and map steps on an experiment tree we wrote ourselves.

For trees from process_nisar_aoi_for_juan.py, which already hold the TC looks and the W-specific
Entropy/Alpha, so Juan's SNAP H/alpha step is skipped. Same settings as juan_evaluation_framework_driver.py.
Juan's WorldCover script only looks for S1* product folders, so its AOI search is pointed at */S1IW_AOI_*;
nothing else in his code is changed.

    ~/miniforge3/envs/sarpyx/bin/python scripts/esa_validation_framework/run_juan_selection_on_experiment.py \
        data/processed/nisar_window_selection
"""
import argparse
import subprocess  # nosec B404
import sys
from pathlib import Path

FRAMEWORK = Path(__file__).resolve().parents[2] / 'validation framework subapertures'
CODE = FRAMEWORK / 'code' / 'subap_config_analysis'
WINDOWS = (3, 5, 7, 9, 15)
STACK_KINDS = ('feature_stack', 'feature_stack_no_phase_variance')
TILE_CACHE = Path(__file__).resolve().parents[2] / 'data/processed/esa_validation_framework/worldcover_tiles'


def run(cmd: list) -> None:
    cmd = [str(c) for c in cmd]
    print('+', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)  # nosec B603


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('output_dir', type=Path, help='folder holding experiment/')
    parser.add_argument('--skip-features', action='store_true',
                        help='feature tifs already exist (e.g. noise-free synthetic stacks); do not regenerate')
    parser.add_argument('--no-landcover', action='store_true',
                        help='no WorldCover clip or land-cover stratification (synthetic scenes); no feature maps')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    experiment = out / 'experiment'
    landcover_index = out / 'worldcover_index.csv'

    # Juan's coherence, phase difference and phase variance features, per TC product and window
    # Juan's metric, review and map steps keep only folders named exactly L3 (--only-l 3)
    skipped = sorted({p.name for p in experiment.glob('*/*/IW*/L*') if p.name != 'L3'})
    if skipped:
        print(f'not in the selection (look folders other than L3): {skipped}')
    tc_dirs = [] if args.skip_features else sorted(experiment.glob('*/*/IW*/L3/tc/*_TC.data'))
    print(f'{len(tc_dirs)} TC products to make features from')
    for tc in tc_dirs:
        for w in WINDOWS:
            run([sys.executable, CODE / 'generate_subap_features.py', '--input-root', tc,
                 '--output-root', tc.parents[1] / 'features' / f'W{w}', '--win-size', w, '--quiet'])

    # WorldCover clip on the feature grid, with Juan's functions
    landcover_args = []
    if not args.no_landcover:
        sys.path.insert(0, str(FRAMEWORK / 'reference_data'))
        import download_worldcover_aoi_clips as wc
        wc.find_aoi_dirs = lambda root: sorted(p for p in root.glob('*/S1IW_AOI_*') if p.is_dir())
        wc.run(argparse.Namespace(
            input_root=experiment, tile_cache=TILE_CACHE, index_csv=landcover_index, product_aoi=[],
            landcover_subdir='landcover', clip_name='worldcover_clip.tif', buffer_degrees=0.0, retries=3,
            force=False, quiet=False, native_worldcover_grid=False, allow_insecure_ssl=False))
        landcover_args = ['--landcover-min-fraction', 0.6, '--landcover-index', landcover_index]

    for kind in STACK_KINDS:
        review_dir = out / 'review' / kind
        review_dir.mkdir(parents=True, exist_ok=True)
        run([sys.executable, CODE / 'compute_window_selection_metrics.py', '--input-root', experiment,
             '--process-kinds', kind, '--only-l', 3, '--patch-size', 128, *landcover_args,
             '--output-xlsx', review_dir / 'window_selection_metrics.xlsx'])
        run([sys.executable, CODE / 'review_window_selection.py', '--metrics-xlsx',
             review_dir / 'window_selection_metrics.xlsx', '--output-dir', review_dir, '--kinds', kind,
             '--only-l', 3, '--per-pol-png', 'configuration_selection_per_pol.png',
             '--agg-png', 'configuration_selection_aggregated.png'])
    if not args.no_landcover:
        run([sys.executable, CODE / 'plot_aoi_feature_maps.py', '--input-root', experiment,
             '--landcover-index', landcover_index, '--output-dir', out / 'feature_maps', '--only-l', 3])
    print(f'done: {out}')


if __name__ == '__main__':
    main()
