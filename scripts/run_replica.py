import os
import ast
import argparse
import numpy as np
import open3d as o3d
from collections import defaultdict
from glob import glob
from shutil import copyfile


parser = argparse.ArgumentParser(
    description="Run and evaluate HI-SLAM2 on all Replica scenes."
)
parser.add_argument(
    "--output",
    default="outputs/replica",
    help="Root directory for all Replica outputs.",
)
parser.add_argument(
    "--config",
    default="config/replica_config.yaml",
    help="HI-SLAM2 configuration file passed to demo.py.",
)
parser.add_argument(
    "--utility-probe",
    action="store_true",
    help="Collect the required one-step gradient-utility validation.",
)
parser.add_argument(
    "--utility-probe-only",
    action="store_true",
    help="Collect utility validation without applying auxiliary loss.",
)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument(
    "--gradient-score-mode",
    choices=("score_GRA", "positive_gradient_dot"),
    default=None,
)
parser.add_argument(
    "--mapping-keyframe-policy",
    choices=("auxiliary_top1", "top1_replace", "top2_replace"),
    default=None,
)
parser.add_argument(
    "--gradient-redundancy-lambda",
    type=float,
    default=None,
)
parser.add_argument(
    "--disable-keyframe-selection",
    action="store_true",
)
parser.add_argument(
    "--scenes",
    nargs="+",
    choices=(
        "room0", "room1", "room2",
        "office0", "office1", "office2", "office3", "office4",
    ),
    default=None,
)
args = parser.parse_args()

out = args.output
os.makedirs(f'{out}/meshes', exist_ok=True)
seqs = sorted(glob('data/Replica/ro*')) + sorted(glob('data/Replica/off*'))
if args.scenes is not None:
    selected_scenes = set(args.scenes)
    seqs = [
        seq for seq in seqs
        if os.path.basename(seq) in selected_scenes
    ]
metrics = defaultdict(float)
for seq in seqs:
    name = os.path.basename(seq)
    os.makedirs(f'{out}/{name}', exist_ok=True)
    print(name, out)

    # run HI-SLAM2
    cmd = f'python demo.py --imagedir {seq}/colors --gtdepthdir {seq}/depths '
    cmd += f'--config {args.config} --calib calib/replica.txt --output {out}/{name}'
    cmd += f' --seed {args.seed}'
    if args.gradient_score_mode is not None:
        cmd += f' --gradient-score-mode {args.gradient_score_mode}'
    if args.mapping_keyframe_policy is not None:
        cmd += (
            ' --mapping-keyframe-policy '
            f'{args.mapping_keyframe_policy}'
        )
    if args.gradient_redundancy_lambda is not None:
        cmd += (
            ' --gradient-redundancy-lambda '
            f'{args.gradient_redundancy_lambda}'
        )
    if args.disable_keyframe_selection:
        cmd += ' --disable-keyframe-selection'
    if args.utility_probe:
        cmd += ' --utility-probe'
    if args.utility_probe_only:
        cmd += ' --utility-probe-only'
    cmd += f' > {out}/{name}/log.txt'
    if not os.path.exists(f'{out}/{name}/traj_full.txt'):
        os.system(cmd)

    if args.utility_probe_only:
        continue

    # eval ate
    if not os.path.exists(f'{out}/{name}/ape.txt') or len(open(f'{out}/{name}/ape.txt').readlines()) < 10:
        os.system(f'evo_ape tum {seq}/traj_tum.txt {out}/{name}/traj_full.txt -vas --save_results {out}/{name}/evo.zip --no_warnings > {out}/{name}/ape.txt')
        os.system(f'unzip -q {out}/{name}/evo.zip -d {out}/{name}/evo')
    ATE = float([i for i in open(f'{out}/{name}/ape.txt').readlines() if 'rmse' in i][0][-10:-1]) * 100
    metrics['ATE full'] += ATE
    print(f'- full ATE: {ATE:.4f}')

    # eval render
    psnr = ast.literal_eval(open(f'{out}/{name}/psnr/after_opt/final_result.json').read())
    print(f"- psnr : {psnr['mean_psnr']:.3f}, ssim: {psnr['mean_ssim']:.3f}, lpips: {psnr['mean_lpips']:.3f}")
    metrics['PSNR'] += psnr['mean_psnr']
    metrics['SSIM'] += psnr['mean_ssim']
    metrics['LPIPS'] += psnr['mean_lpips']

    # run tsdf fusion
    w = 2
    weight = f'w{w:.1f}'
    if not os.path.exists(f'{out}/{name}/tsdf_mesh_{weight}.ply'):
        os.system(f'python tsdf_integrate.py --result {out}/{name} --voxel_size 0.006 --weight {w} > /dev/null')
        ply = o3d.io.read_triangle_mesh(f'{out}/{name}/tsdf_mesh_{weight}.ply')
        ply = ply.transform(np.load(f'{out}/{name}/evo/alignment_transformation_sim3.npy'))
        o3d.io.write_triangle_mesh(f'{out}/{name}/tsdf_mesh_{weight}_aligned.ply', ply)
        copyfile(f'{out}/{name}/tsdf_mesh_{weight}_aligned.ply', f'{out}/meshes/{name}.ply')
    
    # eval 3d recon
    if not os.path.exists(f'{out}/{name}/eval_recon_{weight}.txt'):
        os.system(f'python scripts/eval_recon.py {out}/{name}/tsdf_mesh_{weight}_aligned.ply data/Replica/gt_mesh_culled/{name}.ply --eval_3d --save {out}/{name}/eval_recon_{weight}.txt > /dev/null')
    result = ast.literal_eval(open(f'{out}/{name}/eval_recon_{weight}.txt').read())
    metrics['accu'] += result['mean precision']
    metrics['comp'] += result['mean recall']
    metrics['compr'] += result['recall']
    print(f"- acc: {result['mean precision']:.3f}, comp: {result['mean recall']:.3f}, comp rat: {result['recall']:.3f}\n")

for r in metrics:
    print(f'{r}: \t {metrics[r]/len(seqs):.4f}')
