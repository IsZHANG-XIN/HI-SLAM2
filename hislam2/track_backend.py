import torch
from factor_graph import FactorGraph


class TrackBackend:
    def __init__(self, net, video, config):
        self.video = video
        self.update_op = net.update

        self.backend_thresh = config["backend_thresh"]
        self.backend_radius = config["backend_radius"]
        self.backend_nms = config["backend_nms"]

        self.pose_unc_cfg = video.config.get("Tracking", {}).get("pose_uncertainty", {})
    @torch.no_grad()
    def __call__(self, steps=12, estimate_uncertainty=False):
        """ main update """
        torch.cuda.empty_cache()

        t = self.video.counter.value
        graph = FactorGraph(self.video, self.update_op, corr_impl="alt", max_factors=min(1e4, 20*t))
        graph.add_proximity_factors(rad=self.backend_radius, 
                                    nms=self.backend_nms, 
                                    thresh=self.backend_thresh, backend=True)

        graph.update_lowmem(steps=steps)
        if estimate_uncertainty:
            args={k:self.pose_unc_cfg[k] for k in ("include_inactive","weight_threshold","damping","max_condition_number","pixel_samples","min_valid_pixels","min_edges","edge_chunk_size") if k in self.pose_unc_cfg}
            graph.estimate_pose_uncertainty(torch.arange(t,device="cuda"),**args)
            u=self.video.pose_unc_px[:t][self.video.pose_unc_valid[:t]]
            print(f"[POSE-UNC-FULLBA] keyframes={t} valid={len(u)} median_px={float(u.median()) if len(u) else 0:.4f} max_px={float(u.max()) if len(u) else 0:.4f}")
        graph.clear_edges()
        self.video.dirty[:t] = True
