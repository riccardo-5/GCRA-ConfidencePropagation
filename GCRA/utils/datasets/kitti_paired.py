import os
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    class Dataset:
        pass

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

ABSOLUTE_PATH = os.path.dirname(os.path.abspath(__file__))
UTILS_PATH = os.path.dirname(ABSOLUTE_PATH)


def safe_sparse_quantize(coords, feats=None, labels=None, voxel_size=0.05, ignore_label=-1):
    """
    Quantizes 3D continuous coordinates into a regular voxel grid with resolution voxel_size.
    Guarantees returning (quant_coords, quant_feats, quant_labels, unique_map, inverse_map).
    - unique_map: index into original points for each unique voxel (shape V)
    - inverse_map: index into unique voxels for every original point (shape N)
    """
    is_torch = torch is not None and isinstance(coords, torch.Tensor)
    device = coords.device if is_torch else None
    
    if is_torch:
        coords_np = coords.detach().cpu().numpy()
        feats_np = feats.detach().cpu().numpy() if feats is not None else None
        labels_np = labels.detach().cpu().numpy() if labels is not None else None
    else:
        coords_np = np.asarray(coords)
        feats_np = np.asarray(feats) if feats is not None else None
        labels_np = np.asarray(labels) if labels is not None else None

    # Compute discrete integer grid coordinates
    grid_coords = np.floor(coords_np / voxel_size).astype(np.int32)

    # Use MinkowskiEngine if available for speed and exact kernel compatibility
    if ME is not None:
        try:
            # ME.utils.sparse_quantize returns (coords, [feats], [labels], unique_map, inverse_map)
            out = ME.utils.sparse_quantize(
                coords_np,
                feats_np,
                labels=labels_np,
                ignore_label=ignore_label,
                quantization_size=voxel_size,
                return_index=True,
                return_inverse=True
            )
            if len(out) == 5:
                q_coords, q_feats, q_labels, u_map, inv_map = out
            elif len(out) == 4:
                q_coords, q_feats, u_map, inv_map = out
                q_labels = labels_np[u_map] if labels_np is not None else None
            elif len(out) == 3:
                q_coords, u_map, inv_map = out
                q_feats = feats_np[u_map] if feats_np is not None else None
                q_labels = labels_np[u_map] if labels_np is not None else None
            else:
                raise ValueError("Unexpected return length from ME.utils.sparse_quantize")
                
            if is_torch:
                to_t = lambda arr, dt=None: (arr.to(device=device, dtype=dt) if isinstance(arr, torch.Tensor) else torch.from_numpy(arr).to(device=device, dtype=dt)) if arr is not None else None
                q_coords = to_t(q_coords)
                q_feats = to_t(q_feats)
                q_labels = to_t(q_labels)
                u_map = to_t(u_map, torch.long)
                inv_map = to_t(inv_map, torch.long)
            else:
                q_coords = q_coords.cpu().numpy() if (torch is not None and isinstance(q_coords, torch.Tensor)) else q_coords
                q_feats = q_feats.cpu().numpy() if (torch is not None and isinstance(q_feats, torch.Tensor)) else q_feats
                q_labels = q_labels.cpu().numpy() if (torch is not None and isinstance(q_labels, torch.Tensor)) else q_labels
                u_map = u_map.cpu().numpy() if (torch is not None and isinstance(u_map, torch.Tensor)) else u_map
                inv_map = inv_map.cpu().numpy() if (torch is not None and isinstance(inv_map, torch.Tensor)) else inv_map
            return q_coords, q_feats, q_labels, u_map, inv_map
        except Exception:
            pass

    # High-performance NumPy / CPU fallback
    # np.unique with axis=0 returns unique rows, indices of first occurrences, and inverse mapping
    unique_coords, unique_map, inverse_map = np.unique(
        grid_coords, axis=0, return_index=True, return_inverse=True
    )
    
    quant_feats = feats_np[unique_map] if feats_np is not None else None
    quant_labels = labels_np[unique_map] if labels_np is not None else None

    if is_torch:
        unique_coords = torch.from_numpy(unique_coords).to(device)
        quant_feats = torch.from_numpy(quant_feats).to(device) if quant_feats is not None else None
        quant_labels = torch.from_numpy(quant_labels).to(device) if quant_labels is not None else None
        unique_map = torch.from_numpy(unique_map).to(device).long()
        inverse_map = torch.from_numpy(inverse_map).to(device).long()

    return unique_coords, quant_feats, quant_labels, unique_map, inverse_map


class SemanticKITTIPairedDataset(Dataset):
    """
    Sequential SemanticKITTI Dataset that loads temporal pairs of scans (P_{t-s}, P_t)
    along with vehicle poses and relative SE(3) transformation matrix T_{t <- t-s}.
    """
    def __init__(self,
                 dataset_path='data/SemanticKITTI/data/sequences',
                 sequence='08',
                 phase='train',
                 frame_step_s=15,
                 min_ego_distance=10.0,
                 voxel_size=0.05,
                 use_intensity=False,
                 augment_data=False,
                 mapping_path='_resources/semantic-kitti.yaml',
                 ignore_label=-1,
                 num_classes=7):
        super().__init__()
        self.dataset_path = dataset_path
        self.phase = phase
        self.frame_step_s = frame_step_s
        self.min_ego_distance = min_ego_distance
        self.voxel_size = voxel_size
        self.use_intensity = use_intensity
        self.augment_data = augment_data
        self.ignore_label = ignore_label
        self.num_classes = num_classes

        # Setup sequence list
        if isinstance(sequence, (list, tuple)):
            self.sequences = [f"{int(s):02d}" if isinstance(s, int) or s.isdigit() else str(s) for s in sequence]
        elif isinstance(sequence, (int, str)):
            s_str = f"{int(sequence):02d}" if isinstance(sequence, int) or str(sequence).isdigit() else str(sequence)
            self.sequences = [s_str]
        else:
            self.sequences = ['08']

        # Load label mapping
        self.mapping_path = mapping_path
        full_mapping_path = mapping_path
        if not os.path.isabs(full_mapping_path):
            # Check utils/_resources or dataset_path
            p1 = os.path.join(UTILS_PATH, mapping_path)
            p2 = os.path.join(ABSOLUTE_PATH, mapping_path)
            if os.path.isfile(p1):
                full_mapping_path = p1
            elif os.path.isfile(p2):
                full_mapping_path = p2

        if yaml is not None and os.path.isfile(full_mapping_path):
            with open(full_mapping_path, 'r') as f:
                self.mapping_config = yaml.safe_load(f)
            remap_dict = self.mapping_config.get("learning_map", {})
            max_key = max(remap_dict.keys()) if remap_dict else 300
            self.remap_lut = np.zeros(max_key + 100, dtype=np.int32)
            self.remap_lut.fill(self.ignore_label)
            for k, v in remap_dict.items():
                self.remap_lut[k] = v
        else:
            self.remap_lut = None

        # Calibration and poses per sequence
        self.calibrations = {}
        self.poses = {}
        self.metadata_valid = {}
        self.samples = []  # List of tuples: (seq, t_frame_idx)

        self._load_metadata()

    def _load_metadata(self):
        for seq in self.sequences:
            seq_dir = os.path.join(self.dataset_path, seq)
            if not os.path.isdir(seq_dir):
                continue

            calib_file = os.path.join(seq_dir, 'calib.txt')
            poses_file = os.path.join(seq_dir, 'poses.txt')

            calibration_valid = os.path.isfile(calib_file)
            if calibration_valid:
                calib = self.parse_calibration(calib_file)
                calibration_valid = 'Tr' in calib
            else:
                calib = {'Tr': np.eye(4, dtype=np.float32)}
            self.calibrations[seq] = calib

            poses_valid = os.path.isfile(poses_file) and calibration_valid
            if poses_valid:
                poses = self.parse_poses(poses_file, calib)
            else:
                poses = None
            self.poses[seq] = poses
            self.metadata_valid[seq] = bool(calibration_valid and poses is not None and len(poses) > 0)

            velo_dir = os.path.join(seq_dir, 'velodyne')
            if os.path.isdir(velo_dir):
                scan_files = sorted([f for f in os.listdir(velo_dir) if f.endswith('.bin')])
                for fname in scan_files:
                    stem = os.path.splitext(fname)[0]
                    if stem.isdigit():
                        self.samples.append((seq, int(stem)))

    @staticmethod
    def parse_calibration(calib_file):
        """
        Parses calib.txt and extracts Tr (camera to velodyne transformation matrix 4x4).
        """
        calib = {}
        with open(calib_file, 'r') as f:
            for line in f:
                if not line.strip() or ':' not in line:
                    continue
                key, content = line.strip().split(':', 1)
                values = [float(v) for v in content.strip().split()]
                if key == 'Tr':
                    tr = np.eye(4, dtype=np.float32)
                    tr[:3, :4] = np.array(values, dtype=np.float32).reshape(3, 4)
                    calib['Tr'] = tr
                else:
                    mat = np.eye(4, dtype=np.float32)
                    if len(values) == 12:
                        mat[:3, :4] = np.array(values, dtype=np.float32).reshape(3, 4)
                    elif len(values) == 16:
                        mat = np.array(values, dtype=np.float32).reshape(4, 4)
                    calib[key] = mat
        return calib

    @staticmethod
    def parse_poses(poses_file, calibration):
        """
        Parses poses.txt and converts camera poses to Velodyne LiDAR frame:
        T_{world <- velo}^(k) = T_{cam <- velo}^(-1) * P_{cam}^(k) * T_{cam <- velo}
        """
        poses = []
        Tr = calibration.get('Tr', np.eye(4, dtype=np.float32))
        Tr_inv = np.linalg.inv(Tr)

        with open(poses_file, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                values = [float(v) for v in line.strip().split()]
                pose_cam = np.eye(4, dtype=np.float32)
                pose_cam[:3, :4] = np.array(values, dtype=np.float32).reshape(3, 4)
                pose_velo = Tr_inv @ pose_cam @ Tr
                poses.append(pose_velo)
        return np.asarray(poses, dtype=np.float32)

    def find_past_frame_idx(self, seq, t_idx):
        """
        Finds the corresponding past frame index (t - s) in the same sequence.
        Supports both fixed frame_step_s and distance-based sampling (min_ego_distance).
        """
        # The first frame has no temporal predecessor; never pair it with itself.
        if t_idx <= 0:
            return None
        poses = self.poses.get(seq)

        # Distance-based ego-motion sampling if poses are available and min_ego_distance > 0
        if self.min_ego_distance > 0.0 and poses is not None and len(poses) > t_idx:
            curr_pos = poses[t_idx][:3, 3]
            max_lookback = max(self.frame_step_s * 3, self.frame_step_s)
            min_idx = max(0, t_idx - max_lookback)

            # Search backwards within bounded temporal window for distance >= min_ego_distance
            for k in range(t_idx - 1, min_idx - 1, -1):
                past_pos = poses[k][:3, 3]
                dist = np.linalg.norm(curr_pos - past_pos)
                if dist >= self.min_ego_distance:
                    return k
            # Fall back only to a genuinely earlier frame.
            return t_idx - self.frame_step_s if t_idx - self.frame_step_s >= 0 else None

        # Default step-based delta; None means no valid temporal context.
        return t_idx - self.frame_step_s if t_idx - self.frame_step_s >= 0 else None

    def load_point_cloud(self, pcd_path):
        if not os.path.isfile(pcd_path):
            raise FileNotFoundError(f"Point cloud file not found: {pcd_path}")
        pcd = np.fromfile(pcd_path, dtype=np.float32).reshape((-1, 4))
        raw_coords = pcd[:, :3].copy()
        if self.use_intensity:
            raw_feats = pcd[:, 3:4].copy()
        else:
            raw_feats = np.ones((raw_coords.shape[0], 1), dtype=np.float32)
        return raw_coords, raw_feats

    def load_labels(self, label_path, num_points):
        if not os.path.isfile(label_path):
            return np.full((num_points,), self.ignore_label, dtype=np.int64)
        raw_label = np.fromfile(label_path, dtype=np.uint32)
        sem_label = raw_label & 0xFFFF  # Lower 16 bits encode semantic label
        if self.remap_lut is not None:
            max_lut = len(self.remap_lut)
            clipped_sem = np.clip(sem_label, 0, max_lut - 1)
            mapped_labels = self.remap_lut[clipped_sem].astype(np.int64)
        else:
            mapped_labels = sem_label.astype(np.int64)
        return mapped_labels

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, frame_t = self.samples[idx]
        frame_tm_s = self.find_past_frame_idx(seq, frame_t)
        temporal_pair_valid = (
            frame_tm_s is not None and self.metadata_valid.get(seq, False)
            and self.poses.get(seq) is not None
            and frame_t < len(self.poses[seq]) and frame_tm_s < len(self.poses[seq])
        )
        if not temporal_pair_valid:
            frame_tm_s = frame_t

        seq_dir = os.path.join(self.dataset_path, seq)
        pcd_path_t = os.path.join(seq_dir, 'velodyne', f"{frame_t:06d}.bin")
        label_path_t = os.path.join(seq_dir, 'labels', f"{frame_t:06d}.label")

        pcd_path_tm_s = os.path.join(seq_dir, 'velodyne', f"{frame_tm_s:06d}.bin")
        label_path_tm_s = os.path.join(seq_dir, 'labels', f"{frame_tm_s:06d}.label")

        # 1. Load raw coordinates and features
        raw_coords_t, raw_feats_t = self.load_point_cloud(pcd_path_t)
        raw_coords_tm_s, raw_feats_tm_s = self.load_point_cloud(pcd_path_tm_s)

        # 2. Load ground-truth labels if present
        raw_labels_t = self.load_labels(label_path_t, raw_coords_t.shape[0])
        raw_labels_tm_s = self.load_labels(label_path_tm_s, raw_coords_tm_s.shape[0])

        # 3. Retrieve poses and calculate relative transformation T_{t <- t-s}
        poses = self.poses.get(seq)
        if poses is not None and frame_t < len(poses) and frame_tm_s < len(poses):
            pose_t = poses[frame_t]
            pose_tm_s = poses[frame_tm_s]
            # T_{t <- t-s} = (T_{world <- velo}^(t))^(-1) * T_{world <- velo}^(t-s)
            rel_pose = np.linalg.inv(pose_t) @ pose_tm_s
        else:
            # Missing poses must not be interpreted as a valid identity motion.
            pose_t = np.eye(4, dtype=np.float32)
            pose_tm_s = np.eye(4, dtype=np.float32)
            rel_pose = np.eye(4, dtype=np.float32)
            temporal_pair_valid = False

        # Optional rigid augmentation on frame t (keeping rel_pose aligned)
        if self.augment_data:
            angle = np.random.uniform(-np.pi, np.pi)
            c, s = np.cos(angle), np.sin(angle)
            T_aug = np.array([
                [c, -s, 0.0, 0.0],
                [s,  c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float32)
            if np.random.rand() < 0.5:
                T_aug[0, :] *= -1.0
            raw_coords_t = raw_coords_t @ T_aug[:3, :3].T
            rel_pose = T_aug @ rel_pose

        # 4. Voxelization with return_index=True and return_inverse=True
        (voxel_coords_t, voxel_feats_t, voxel_labels_t,
         unique_map_t, inverse_map_t) = safe_sparse_quantize(
            raw_coords_t, raw_feats_t, labels=raw_labels_t,
            voxel_size=self.voxel_size, ignore_label=self.ignore_label
        )

        (voxel_coords_tm_s, voxel_feats_tm_s, voxel_labels_tm_s,
         unique_map_tm_s, inverse_map_tm_s) = safe_sparse_quantize(
            raw_coords_tm_s, raw_feats_tm_s, labels=raw_labels_tm_s,
            voxel_size=self.voxel_size, ignore_label=self.ignore_label
        )

        # Package into clean dictionary (convert to Torch tensors if PyTorch is available)
        to_tensor_fn = torch.from_numpy if torch is not None else lambda x: x

        return {
            # Raw continuous points and features
            "raw_coords_t": to_tensor_fn(raw_coords_t).float() if torch else raw_coords_t,
            "raw_feats_t": to_tensor_fn(raw_feats_t).float() if torch else raw_feats_t,
            "raw_coords_tm_s": to_tensor_fn(raw_coords_tm_s).float() if torch else raw_coords_tm_s,
            "raw_feats_tm_s": to_tensor_fn(raw_feats_tm_s).float() if torch else raw_feats_tm_s,

            # Relative ego-motion transformation T_{t <- t-s}
            "rel_pose_tm_s_to_t": to_tensor_fn(rel_pose).float() if torch else rel_pose,
            "pose_t": to_tensor_fn(pose_t).float() if torch else pose_t,
            "pose_tm_s": to_tensor_fn(pose_tm_s).float() if torch else pose_tm_s,

            # Quantized voxels for MinkowskiEngine
            "coordinates_t": to_tensor_fn(voxel_coords_t).int() if torch else voxel_coords_t,
            "features_t": to_tensor_fn(voxel_feats_t).float() if torch else voxel_feats_t,
            "labels_t": to_tensor_fn(voxel_labels_t).long() if torch else voxel_labels_t,
            "raw_labels_t": to_tensor_fn(raw_labels_t).long() if torch else raw_labels_t,
            "unique_map_t": to_tensor_fn(unique_map_t).long() if torch else unique_map_t,
            "inverse_map_t": to_tensor_fn(inverse_map_t).long() if torch else inverse_map_t,

            "coordinates_tm_s": to_tensor_fn(voxel_coords_tm_s).int() if torch else voxel_coords_tm_s,
            "features_tm_s": to_tensor_fn(voxel_feats_tm_s).float() if torch else voxel_feats_tm_s,
            "labels_tm_s": to_tensor_fn(voxel_labels_tm_s).long() if torch else voxel_labels_tm_s,
            "raw_labels_tm_s": to_tensor_fn(raw_labels_tm_s).long() if torch else raw_labels_tm_s,
            "unique_map_tm_s": to_tensor_fn(unique_map_tm_s).long() if torch else unique_map_tm_s,
            "inverse_map_tm_s": to_tensor_fn(inverse_map_tm_s).long() if torch else inverse_map_tm_s,

            # Metadata
            "seq_id": seq,
            "frame_t": frame_t,
            "frame_tm_s": frame_tm_s,
            "temporal_pair_valid": temporal_pair_valid,
        }
