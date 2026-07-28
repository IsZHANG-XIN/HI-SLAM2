import csv
import os
import cv2
import numpy as np
import torch


ADAPTIVE_FIELDS = [
    "frame_or_iteration","num_keyframes","valid_prior_ratio","flow_conf_mean",
    "depth_cov_mean","depth_cov_median","depth_cov_p90","mono_error_mean",
    "mono_error_median","mono_conf_mean","alpha_mono_mean","alpha_mono_p90",
    "alpha_mono_max","alpha_map_mean","alpha_map_p90","map_valid_ratio",
    "dz_abs_mean","dscale_update_abs_mean","nan_count"]
MAP_FIELDS = [
    "tstamp","num_total_gaussians","num_stable_gaussians","stable_gaussian_ratio",
    "map_valid_ratio_full","map_valid_ratio_low","rgb_error_mean","normal_cos_mean",
    "relative_depth_error_mean","map_conf_mean","map_conf_p90",
    "n_touched_mean_if_available","feedback_time_ms","excluded_self_gaussians"]


class UncertaintyLogger:
    def __init__(self, output_dir, config):
        self.cfg = config.get("Diagnostics", {})
        self.active = bool(self.cfg.get("active", True))
        self.log_every = max(1, int(self.cfg.get("log_every", 1)))
        self.save_csv = bool(self.cfg.get("save_csv", True))
        self.root = os.path.join(output_dir, "diagnostics")
        if self.active:
            os.makedirs(self.root, exist_ok=True)

    def _append(self, filename, fields, row):
        if not (self.active and self.save_csv):
            return
        path = os.path.join(self.root, filename)
        exists = os.path.exists(path)
        with open(path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            if not exists: writer.writeheader()
            writer.writerow({key: row.get(key, 0) for key in fields})

    def log_adaptive(self, iteration, num_keyframes, stats):
        if iteration % self.log_every: return
        self._append("adaptive_jdsa.csv", ADAPTIVE_FIELDS,
                     {"frame_or_iteration":iteration,"num_keyframes":num_keyframes,**stats})

    def log_map(self, stats):
        self._append("map_feedback.csv", MAP_FIELDS, stats)

    @staticmethod
    def _color(value):
        x = torch.as_tensor(value).detach().float().cpu().numpy()
        x = np.nan_to_num(x)
        if x.ndim == 3: x = x.mean(0)
        lo, hi = np.percentile(x, 2), np.percentile(x, 98)
        y = np.clip((x-lo)/(hi-lo+1e-6),0,1)
        return cv2.applyColorMap((255*y).astype(np.uint8), cv2.COLORMAP_TURBO)

    def save_maps(self, tstamp, maps):
        if not self.active: return
        folder = os.path.join(self.root, "maps", str(int(tstamp)))
        os.makedirs(folder, exist_ok=True)
        for name, value in maps.items():
            cv2.imwrite(os.path.join(folder, name+".png"), self._color(value))
