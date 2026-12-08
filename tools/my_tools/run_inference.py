import os
import argparse

from mmseg.apis import init_model, inference_model
from mmseg.visualization import SegLocalVisualizer
import mmcv


DEFAULT_EXP_NAME = 'segformer_b0_suim_boundary_hardclass_w01'
DEFAULT_MODULE = 'module_b'


def parse_args():
    parser = argparse.ArgumentParser(description='Run inference and save visualizations')
    parser.add_argument('--exp-name', default=DEFAULT_EXP_NAME, help='Experiment name')
    parser.add_argument('--module', default=DEFAULT_MODULE, help='Module folder name')
    parser.add_argument('--exp-root', default='experiments', help='Experiments root dir')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-images', type=int, default=0, help='Max images to infer (0=all)')
    return parser.parse_args()


def main():
    args = parse_args()

    exp_dir = os.path.join(args.exp_root, args.module, args.exp_name)
    work_dir = os.path.join('work_dirs', args.module, args.exp_name)

    config = None
    for src_dir in (exp_dir, work_dir):
        if os.path.isdir(src_dir):
            configs = [f for f in os.listdir(src_dir) if f.endswith('.py')]
            if configs:
                config = os.path.join(src_dir, configs[0])
                break

    if config is None:
        raise FileNotFoundError(
            f"No config .py found in {exp_dir} or {work_dir}\n"
            f"Run post_process.py first to copy files from work_dirs to experiments."
        )

    os.makedirs(exp_dir, exist_ok=True)

    checkpoint = None
    for ckpt_dir in (os.path.join(exp_dir, "checkpoints"), work_dir):
        if not os.path.isdir(ckpt_dir):
            continue
        checkpoints = sorted(
            f for f in os.listdir(ckpt_dir)
            if f.startswith("best_mIoU") and f.endswith(".pth"))
        if checkpoints:
            checkpoint = os.path.join(ckpt_dir, checkpoints[0])
            break
    if checkpoint is None:
        raise FileNotFoundError(
            f"No best_mIoU checkpoint in {os.path.join(exp_dir, 'checkpoints')} "
            f"or {work_dir}")

    save_dir = os.path.join(exp_dir, "vis")
    overlay_dir = os.path.join(save_dir, "overlay")
    pred_dir = os.path.join(save_dir, "pred")
    os.makedirs(overlay_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)


    img_dir = "data/SUIM/JPEGImages"
    val_file = "data/SUIM/splits/val.txt"
    with open(val_file) as f:
        val_ids = [line.strip() for line in f]
    img_list = [f"{img_id}.jpg" for img_id in val_ids]

    if args.max_images > 0:
        img_list = img_list[:args.max_images]

    print(f"Exp:       {args.exp_name}")
    print(f"Checkpoint: {checkpoint}")
    print(f"Images:     {len(img_list)}")
    print(f"Save to:    {save_dir}")

    model = init_model(config, checkpoint, device=args.device)

    for img_name in img_list:
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            print(f"[!] Missing: {img_path}")
            continue

        result = inference_model(model, img_path)
        img = mmcv.imread(img_path)


        pred_mask = result.pred_sem_seg.data.squeeze().cpu().numpy()
        pred_save = os.path.join(pred_dir, img_name.replace('.jpg', '.png'))
        mmcv.imwrite(pred_mask.astype('uint8'), pred_save)


        visualizer = SegLocalVisualizer(
            vis_backends=[dict(type='LocalVisBackend')],
            save_dir=save_dir,
        )
        visualizer.dataset_meta = model.dataset_meta
        visualizer.add_datasample(
            name=img_name,
            image=img,
            data_sample=result,
            draw_gt=False,
            draw_pred=True,
            show=False,
            out_file=os.path.join(overlay_dir, img_name),
        )

        print(f"  {img_name}")

    print(f"\nDone! Results in {save_dir}")


if __name__ == '__main__':
    main()
