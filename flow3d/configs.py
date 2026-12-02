from dataclasses import dataclass


@dataclass
class FGLRConfig:
    means: float = 1.6e-4
    opacities: float = 1e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2
    motion_coefs: float = 1e-2


@dataclass
class BGLRConfig:
    means: float = 1.6e-4
    opacities: float = 5e-2
    scales: float = 5e-3
    quats: float = 1e-3
    colors: float = 1e-2


@dataclass
class MotionLRConfig:
    rots: float = 1.6e-4
    transls: float = 1.6e-4

@dataclass
class CameraScalesLRConfig:
    camera_scales: float = 1e-4

@dataclass
class CameraPoseLRConfig:
    Rs: float = 1e-3
    ts: float = 1e-3

@dataclass
class SceneLRConfig:
    fg: FGLRConfig
    bg: BGLRConfig
    motion_bases: MotionLRConfig
    camera_poses: CameraPoseLRConfig
    camera_scales: CameraScalesLRConfig


@dataclass
class LossesConfig:
    w_rgb: float = 1.0
    w_depth_reg: float = 0.5
    w_depth_const: float = 0.1
    w_depth_grad: float = 1
    w_track: float = 2.0
    w_mask: float = 1.0
    w_smooth_bases: float = 0.1
    w_smooth_tracks: float = 2.0
    w_scale_var: float = 0.01
    w_z_accel: float = 1.0

    # w_smooth_bases: float = 0.0
    # w_smooth_tracks: float = 0.0
    # w_scale_var: float = 0.0
    # w_z_accel: float = 0.0


@dataclass
class PriorConfig:
    """Relational motion priors (flow3d/relational_prior.py).

    All weights default to 0, which leaves Shape of Motion unchanged.
    Lengths are relative: *_factor x median kNN distance, residuals / fg_scale^2.
    """

    # Level 1: Charbonnier TV on motion weights over the kNN graph.
    w_tv: float = 0.0
    tv_k: int = 8
    tv_eps: float = 1e-3
    tv_max_dist_factor: float = 3.0
    tv_start_epoch: int = 0
    knn_every_epochs: int = 10
    # Same weights within each bone (one bone = one rigid motion):
    # mean_i Charbonnier_L1(w_i - stopgrad(wbar_bone(i))).
    w_bone: float = 0.0
    bone_start_epoch: int = 150  # after densify/cull stops, like joints
    bone_eps: float = 1e-3
    # Level 2: joints between adjacent bones.
    w_joint: float = 0.0
    w_hinge: float = 0.0
    joint_start_epoch: int = 150
    bone_every_epochs: int = 25
    bone_tau: float = 0.1
    bone_n_min: int = 200
    adj_min_edges: int = 20
    beta_rel: float = 1e-2
    gm_c: float = 0.05
    # Joint classification thresholds (doc section 6 table).
    rot_eps: float = 0.0076  # 2(1 - cos 5deg): eigenvalue of H0/T for ~5deg
    res_eps: float = 4e-4  # (2% of fg radius)^2
    hinge_ratio: float = 0.05  # lambda_1 < ratio * lambda_2 => hinge
    # Bone <-> static background contact.
    static_contact: bool = True
    contact_dist_factor: float = 2.0
    contact_frames: int = 8

    # ---- How bones are found.
    # "weights": connected components of kNN edges with ||dw||_1 <= bone_tau (original).
    # "motion":  bottom-up motion-based bones (flow3d/motion_bones.py, MotionSplicer-
    #            style unify). Discovery starts at bone_start_epoch / joint_start_epoch,
    #            the bone / rigidity / joint terms only once bones are stable (below).
    bone_source: str = "weights"
    mb_opaque_thresh: float = 0.5
    mb_vis_tol: float = 0.1
    mb_min_vis_frames: int = 10
    mb_num_patches: int = 120
    mb_merge_factor: float = 2.0
    mb_min_bone: int = 30
    mb_seed: int = 0
    # Motion bones: enforcement starts once two consecutive rebuilds agree
    # (adjusted Rand index >= stable_ari) or at enforce_fallback_epoch. Only
    # "stable" bones (overlap IoU >= stable_iou with a bone of the previous rebuild,
    # >= stable_min_points members) get the bone / rigidity / joint terms.
    stable_ari: float = 0.7
    stable_iou: float = 0.5
    stable_min_points: int = 100
    enforce_fallback_epoch: int = 250
    # Bone term only on opaque Gaussians (opacity > mb_opaque_thresh); the bone mean
    # is then taken over opaque members only (transparent filler can't dominate it).
    bone_opaque_only: bool = False
    # Within-bone rigidity: neighbouring opaque Gaussians of the same bone keep their
    # distance. Charbonnier on (d_ij(t) - mean_t d_ij) / mean_t d_ij over rigid_frames
    # random frames per step, rigid_k nearest neighbours per Gaussian.
    w_rigid: float = 0.0
    rigid_k: int = 8
    rigid_frames: int = 4
    rigid_eps: float = 0.01
    # TV only inside bones (no smoothing across bone boundaries -> sharp steps at joints).
    tv_cut_at_bones: bool = False
    # Fixed motion bones: labels.npz written by scripts/split_bones_by_motion.py on a
    # checkpoint with the SAME fg Gaussians (e.g. the one training resumes from). Bones
    # are loaded instead of discovered, never change, and are enforced immediately
    # (bones with >= stable_min_points opaque members). Needs bone_source="motion".
    bone_labels_file: str = ""


@dataclass
class OptimizerConfig:
    max_steps: int = 5000
    ## Adaptive gaussian control
    warmup_steps: int = 200
    control_every: int = 100
    reset_opacity_every_n_controls: int = 30
    stop_control_by_screen_steps: int = 4000
    stop_control_steps: int = 4000
    ### Densify.
    densify_xys_grad_threshold: float = 0.0002
    densify_scale_threshold: float = 0.01
    densify_screen_threshold: float = 0.05
    stop_densify_steps: int = 15000
    ### Cull.
    cull_opacity_threshold: float = 0.1
    cull_scale_threshold: float = 0.5
    cull_screen_threshold: float = 0.15
