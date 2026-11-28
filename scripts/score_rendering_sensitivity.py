"""Saved-state genome display relabeling; no simulation or source-data writes."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.score_food_movement_followup_vision import read_json, save_json, sha256, write_csv, require
from scripts.coralai_rendering import (render_rotation_rgb, render_genome_rgb, scoring_image,
    renderer_metadata, ROTATION_RGB, GENOME_RGB)

FOLLOWUP = ROOT / 'results/week14/food_movement_followup'
COHORTS = {'exploratory': (ROOT/'results/week14/food_movement_batch', FOLLOWUP/'original_vision_scoring'),
           'confirmation': (FOLLOWUP/'confirmation', FOLLOWUP/'confirmation_vision_scoring')}
VARIANTS = ['historical_rotation', 'screenshot_baseline', *[f'permutation_{p}' for p in range(5)]]


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def pixel_hash(image):
    return hashlib.sha256(np.asarray(image).tobytes()).hexdigest()


def load_array(path, update):
    with np.load(path, allow_pickle=False) as source:
        require(int(source['completed_update']) == update, 'Frame update mismatch')
        state = source['state']
    require(state.dtype == np.float32 and state.shape == (1, 14, 400, 400), 'Unexpected state format')
    state.setflags(write=False)
    return state


def relabel(genomes, mapping):
    """Return a display plane; preserve every negative identifier and the input."""
    result = genomes.copy()
    alive = genomes >= 0
    keys = np.array(mapping['ids'])
    require(np.equal(genomes[alive], np.floor(genomes[alive])).all(), 'Nonintegral genome ID')
    indices = np.searchsorted(keys, genomes[alive])
    require((indices < len(keys)).all(), 'Unmapped genome ID')
    require(np.equal(keys[indices], genomes[alive]).all(), 'Unmapped genome ID')
    result[alive] = np.asarray(mapping['targets'])[indices]
    return result


def render(state, mapping=None, historical=False):
    """Compatibility interface for the study's two explicitly distinct baselines."""
    if historical:
        return render_rotation_rgb(state)
    return render_genome_rgb(state, None if mapping is None else relabel(state[0, 13], mapping))


def variants(state, group):
    yield 'historical_rotation', render(state, historical=True)
    yield 'screenshot_baseline', render(state)
    for p in range(5):
        yield f'permutation_{p}', render(state, {'ids': group['ids'], 'targets': group['permutations'][str(p)]})


def png_hash(image):
    stream = io.BytesIO(); image.save(stream, format='PNG')
    return hashlib.sha256(stream.getvalue()).hexdigest()


def verify_images(state, images, screenshot):
    before = hashlib.sha256(state.tobytes()).hexdigest()
    baseline = np.asarray(images['screenshot_baseline'])
    with Image.open(screenshot) as original:
        require(np.array_equal(baseline, np.asarray(original.convert('RGB'))), 'Baseline screenshot pixel mismatch')
    empty = state[0, 13].T < 0
    for name, image in images.items():
        if not name.startswith('permutation_'): continue
        array = np.asarray(image)
        require(np.array_equal(array[..., :2], baseline[..., :2]), 'Non-genome RGB channel changed')
        require(np.array_equal(array[empty], baseline[empty]), 'Empty-cell appearance changed')
    require(hashlib.sha256(state.tobytes()).hexdigest() == before, 'State array mutated')


def prepare(output):
    from scripts.analyze_food_movement_followup import tree_digest
    output.mkdir(parents=True, exist_ok=False)
    original_protocol = read_json(FOLLOWUP/'protocol.json')
    selected = [{'cohort': c, 'seed': 1101 if c == 'exploratory' else 1106,
                 'condition': condition, 'completed_update': u}
                for c in COHORTS for condition in ('fixed', 'faster') for u in (50, 1000)]
    metadata = {m: read_json(FOLLOWUP/'original_vision_scoring'/f'{m}_metadata.json') for m in ('clip', 'siglip')}
    clip_snapshot = Path(metadata['clip']['snapshot'])
    metadata['clip']['file_sha256'] = {p.name: sha256(p) for p in clip_snapshot.iterdir() if p.is_file()}
    protocol = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'prompt': 'branching colonies',
        'purpose': 'Direct rendering intervention on fixed saved states; no new simulations.',
        'variants': VARIANTS, 'permutation_seeds': list(range(5)), 'completed_updates': list(range(50, 1001, 50)),
        'cohorts': {c: str(paths[0].relative_to(ROOT)) for c, paths in COHORTS.items()},
        'renderer_finding': 'Historical follow-up scores use channels 0/1/12 (energy/infra/rotation), max+1e-8 normalization. Raw screenshots use 0/1/13 (energy/infra/genome), independent min/max normalization. These are different baselines.',
        'mapping': 'For each cohort and simulation seed, sort the union of living genome IDs across every condition and all 21 saved snapshots including update0. PCG64 default_rng(permutation_seed).permutation(ids) assigns one bijection reused across that group. Negative IDs remain unchanged.',
        'normalization': 'Relabel only a copied genome display plane before original per-frame min/max normalization. This is a blue intensity channel, not a conventional categorical palette. A fixed ID mapping can change the per-frame extrema; displayed intensities need not be fixed across time. R/G and empty cells stay pixel-exact before resize. LANCZOS may spread blue differences into neighboring empty pixels in the 224px inference image.',
        'historical_control': 'Changing only genome display IDs leaves the actual historical rotation renderer pixel-identical; verify all 600 frames under all five mappings. Score its original input for comparison with saved scores, separately from the screenshot experiment.',
        'models': original_protocol['vision']['models'], 'preprocessing': original_protocol['vision']['rendering'],
        'renderers': {name: renderer_metadata(name, (400, 400)) for name in (ROTATION_RGB, GENOME_RGB)},
        'scoring': 'Same prompt, CLIP -ASAL target loss (cosine); SigLIP raw logits, no sigmoid. CPU float32, highest CLIP matmul precision; SigLIP eager/use_fast=False/max_length64. RGB224 LANCZOS for both, then unchanged model normalization.',
        'batch_sizes': {'clip': 1, 'siglip': 7}, 'repeat_controls': 'Repeat all seven unchanged images at completed_update50 in every run (30 batches/model).',
        'analysis': '20 repeated observations/run; aggregate within run, then report runs, matched seed pairs and cohorts separately. Signed/absolute frame changes, run-mean changes, variability over five mappings. No independent-frame significance tests.',
        'near_ties': {'clip': 1e-6, 'siglip': 1e-4, 'rule': 'Use max(frozen tolerance, 2*maximum unchanged-repeat difference). Numerical thresholds, not scientific significance cutoffs. Report reversal magnitudes.'},
        'gallery_subset_selected_before_scoring': selected, 'additional_extreme_examples': False,
        'source_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': {p: sha256(ROOT/p) for p in ('scripts/score_rendering_sensitivity.py',
            'scripts/compare_trail_reference.py', 'scripts/coralai_rendering.py', 'scripts/score_food_movement_followup_vision.py',
            'scripts/clip_scoring.py', 'foundation_models/clip.py', 'asal_metrics.py',
            'external/coralai/experiments/coral_dev/headless_coral.py')},
        'execution_models': metadata}
    require(original_protocol['vision']['prompt'] == protocol['prompt'], 'Prompt mismatch')
    for c, (_, scoring) in COHORTS.items():
        for m in metadata:
            other = read_json(scoring/f'{m}_metadata.json')
            require((other['prompt'], other['revision']) == (metadata[m]['prompt'], metadata[m]['revision']), 'Model/prompt mismatch')
    # Freeze before loading model weights or computing any new score.
    save_json(output/'protocol.json', protocol)
    disk = shutil.disk_usage(ROOT)
    require(disk.free > 100_000_000, 'Need 100 MB free for streamed compact evidence')
    preflight = {'free_bytes': disk.free, 'estimated_additional_bytes_upper_bound': 40_000_000,
                 'new_dependencies_or_model_downloads': False,
                 'protected_trees_before': {c: tree_digest(p[0]) for c, p in COHORTS.items()}}
    # Follow-up tree additionally includes both historical scoring directories/reports.
    preflight['protected_trees_before']['followup'] = tree_digest(FOLLOWUP)
    save_json(output/'preflight.json', preflight)
    mappings, frames = {}, []
    for cohort, (batch, scoring) in COHORTS.items():
        manifest = read_json(batch/'batch_manifest.json')
        union = {}
        for entry in manifest['planned_runs']:
            key = str(entry['seed']); union.setdefault(key, set())
            run = batch/'runs'/entry['run_id']/'run'
            for u in range(0, 1001, 50):
                state = load_array(run/f'frame_states/update_{u:07d}.npz', u)
                ids = np.unique(state[0, 13])
                require(np.equal(ids, np.floor(ids)).all(), 'Noninteger IDs')
                require(np.array_equal(ids[ids < 0], [-1]), 'Expected -1 empty-cell identifier')
                union[key].update(int(x) for x in ids if x >= 0)
        for seed, ids in union.items():
            ids = sorted(ids)
            mappings[f'{cohort}:{seed}'] = {'ids': ids, 'permutations': {str(p): np.random.default_rng(p).permutation(ids).tolist() for p in range(5)}}
        old = {m: {(r['run_id'], int(r['completed_update'])): r for r in read_csv(scoring/f'{m}_per_frame.csv')} for m in metadata}
        for entry in manifest['planned_runs']:
            run = batch/'runs'/entry['run_id']/'run'
            group = mappings[f'{cohort}:{entry["seed"]}']
            for u in protocol['completed_updates']:
                state_path = run/f'frame_states/update_{u:07d}.npz'
                shot = run/f'screenshots/step_{u:07d}.png'
                state = load_array(state_path, u)
                images = dict(variants(state, group))
                verify_images(state, images, shot)
                oldrows = {m: rows[(entry['run_id'], u)] for m, rows in old.items()}
                digest = sha256(state_path)
                hist_png = png_hash(scoring_image(images['historical_rotation']))
                for row in oldrows.values():
                    require(row['source_state_sha256'] == digest, 'Historical source hash mismatch')
                    require(row['rendered_png_sha256'] == hist_png, 'Historical scoring image mismatch')
                for p in range(5):
                    mapping = {'ids': group['ids'], 'targets': group['permutations'][str(p)]}
                    require(pixel_hash(render(state, mapping, historical=True)) == pixel_hash(images['historical_rotation']), 'Historical renderer uses genome display unexpectedly')
                record = {'cohort': cohort, **entry, 'completed_update': u, 'state': str(state_path.relative_to(ROOT)),
                    'state_sha256': digest, 'screenshot': str(shot.relative_to(ROOT)), 'screenshot_sha256': sha256(shot),
                    'historical_scoring_png_sha256': hist_png, 'prior_clip': float(oldrows['clip']['clip_alignment']),
                    'prior_siglip': float(oldrows['siglip']['siglip_logit']),
                    'pixels_sha256': {k: pixel_hash(v) for k, v in images.items()}}
                frames.append(record)
    require(len(frames) == 600, 'Expected all 600 frames')
    save_json(output/'mappings.json', mappings)
    save_json(output/'frames.json', frames)
    save_json(output/'render_validation.json', {'frames': 600, 'baseline_screenshot_pixel_matches': 600,
        'historical_scoring_png_hash_matches': 600, 'historical_mapping_invariance_checks': 3000,
        'permutation_R_G_and_empty_pixel_checks': 3000, 'read_only_state_arrays': True,
        'mapping_groups': len(mappings), 'snapshot_union_includes_update0': True})
    gallery = Image.new('RGB', (7*224, len(selected)*256+36), '#11161f')
    draw = ImageDraw.Draw(gallery); font = ImageFont.load_default(size=13)
    draw.text((8, 5), 'Predetermined states | historical rotation control; screenshot baseline; genome display permutations 0..4', font=font, fill='white')
    for row, choice in enumerate(selected):
        frame = next(f for f in frames if all(f[k] == v for k, v in choice.items()))
        state = load_array(ROOT/frame['state'], frame['completed_update'])
        for col, (label, image) in enumerate(variants(state, mappings[f'{frame["cohort"]}:{frame["seed"]}'])):
            x,y=col*224,36+row*256
            gallery.paste(scoring_image(image),(x,y))
            draw.text((x+3,y+224),f'{frame["cohort"]} {frame["seed"]} {frame["condition"]} u{frame["completed_update"]}',font=font,fill='white')
            draw.text((x+3,y+239),label,font=font,fill='#c7d3dc')
    gallery.save(output/'representative_gallery.png')
    print('Prepared 600 frames, 10 mapping groups, 7 rendering references; no scores computed.', flush=True)


def score(output, model_name):
    protocol = read_json(output/'protocol.json'); mappings = read_json(output/'mappings.json')
    frames = read_json(output/'frames.json')
    dest = output/f'{model_name}_per_frame.csv'
    require(not dest.exists() and not dest.with_suffix('.partial').exists(), f'Refusing existing scoring output: {dest}')
    model_info = protocol['execution_models'][model_name]
    snapshot = Path(model_info['snapshot']); started = time.perf_counter()
    if model_name == 'clip':
        import jax
        from scripts.clip_scoring import ClipScorer
        require(sha256(snapshot/'flax_model.msgpack') == model_info['weights_sha256'], 'CLIP weight mismatch')
        for name, digest in model_info['file_sha256'].items():
            require(sha256(snapshot/name) == digest, f'CLIP model/processor hash mismatch: {name}')
        scorer = ClipScorer('cpu', model_path=snapshot); text = scorer.text_embeddings([protocol['prompt']])
        loss = jax.jit(lambda image: scorer.losses([image], text)[0,0])
        def infer(images):
            return [-float(jax.device_get(loss(np.asarray(im, dtype=np.float32)/255))) for im in images]
        packages = ('jax','jaxlib','flax','transformers','numpy','Pillow')
    else:
        import torch
        from transformers import AutoModel, AutoProcessor
        for name, digest in model_info['file_sha256'].items():
            require(sha256(snapshot/name) == digest, f'SigLIP hash mismatch: {name}')
        torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
        processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, use_fast=False)
        model = AutoModel.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.float32,
                   attn_implementation='eager', use_safetensors=True).to('cpu').eval()
        def infer(images):
            inputs = processor(text=[protocol['prompt']], images=images, padding='max_length',
                     max_length=64, truncation=True, return_tensors='pt')
            with torch.inference_mode(): return model(**inputs).logits_per_image[:,0].tolist()
        packages = ('torch','transformers','numpy','Pillow','sentencepiece')
    repeats=[]
    with dest.with_suffix('.partial').open('w',newline='') as stream:
        fields=['cohort','run_id','condition','seed','completed_update','variant','score','baseline_score',
                'delta','abs_delta','historical_score','previous_score','historical_minus_previous']
        writer=csv.DictWriter(stream,fields); writer.writeheader()
        for index, frame in enumerate(frames):
            require(sha256(ROOT/frame['state']) == frame['state_sha256'], 'Source state changed')
            state=load_array(ROOT/frame['state'],frame['completed_update'])
            images=dict(variants(state,mappings[f'{frame["cohort"]}:{frame["seed"]}']))
            require({k:pixel_hash(v) for k,v in images.items()} == frame['pixels_sha256'], 'Rendering changed after protocol preparation')
            resized=[scoring_image(im) for im in images.values()]
            values=infer(resized)
            require(np.isfinite(values).all(),'Nonfinite scores')
            for label,value in zip(images,values):
                writer.writerow({**{k:frame[k] for k in fields[:5]},'variant':label,'score':value,
                    'baseline_score':values[1],'delta':value-values[1],'abs_delta':abs(value-values[1]),
                    'historical_score':values[0],'previous_score':frame[f'prior_{model_name}'],
                    'historical_minus_previous':values[0]-frame[f'prior_{model_name}']})
            if frame['completed_update'] == 50:
                again=infer(resized)
                repeats.extend({'cohort':frame['cohort'],'run_id':frame['run_id'],'variant':label,
                    'first':a,'repeated':b,'abs_difference':abs(a-b)} for label,a,b in zip(images,values,again))
            if (index+1)%20 == 0:
                stream.flush(); print(f'[{model_name}] {index+1}/600 frames, {(index+1)*7} scores',flush=True)
    dest.with_suffix('.partial').replace(dest)
    write_csv(output/f'{model_name}_repeat_controls.csv',repeats,list(repeats[0]))
    save_json(output/f'{model_name}_execution.json',{'model':model_info,'prompt':protocol['prompt'],
        'versions':{p:version(p) for p in packages},'python':sys.executable,'batch_size':protocol['batch_sizes'][model_name],
        'seconds':time.perf_counter()-started,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'n_scores':4200,'repeat_scores':len(repeats),'repeat_max_abs_difference':max(r['abs_difference'] for r in repeats),
        'protocol_sha256':sha256(output/'protocol.json'),'mappings_sha256':sha256(output/'mappings.json'),
        'frames_sha256':sha256(output/'frames.json'),'script_sha256':sha256(Path(__file__))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','score','run'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--model',choices=('clip','siglip'))
    args=parser.parse_args(); output=args.output_dir.resolve()
    if args.action in ('prepare','run'): prepare(output)
    if args.action == 'score':
        require(args.model is not None,'--model required'); score(output,args.model)
    if args.action == 'run':
        protocol=read_json(output/'protocol.json')
        env=os.environ.copy(); env.update(HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
            MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',JAX_PLATFORMS='cpu',MPLCONFIGDIR=str(ROOT/'.cache/matplotlib'))
        for m in ('clip','siglip'):
            subprocess.run([protocol['execution_models'][m]['python'],'-B',str(Path(__file__).resolve()),
                'score','--model',m,'--output-dir',str(output)],cwd=ROOT,env=env,check=True)


if __name__ == '__main__': main()
