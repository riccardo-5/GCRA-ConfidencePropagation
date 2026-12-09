try:
    import torch
except ImportError:
    torch = None

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None


class CollateFN:
    def __init__(self, device=None):
        self.device = device

    def __call__(self, list_data):
        r"""
        Collation function for MinkowskiEngine.SparseTensor that creates batched
        coordinates given a list of dictionaries.
        """

        list_data = [(torch.from_numpy(d["coordinates"]).to(self.device), d["features"].to(self.device), d["labels"]) for d in list_data]

        coordinates_batch, features_batch, labels_batch = ME.utils.SparseCollation(dtype=torch.float32,
                                                                                   device=self.device)(list_data)
        return {"coordinates": coordinates_batch,
                "features": features_batch,
                "labels": labels_batch}


class CollateMixed:
    def __init__(self, device=None):
        self.device = device

    def __call__(self, list_data):
        r"""
        Collation function for MinkowskiEngine.SparseTensor that creates batched
        coordinates given a list of dictionaries.
        """
        actual_matches_list = [d["matches"] for d in list_data]
        next_matches_list = [d["next_matches"] for d in list_data]

        matches_list = [None] * (len(actual_matches_list)+len(next_matches_list))
        matches_list[::2] = actual_matches_list
        matches_list[1::2] = next_matches_list

        matches = torch.cat(matches_list)

        match_idx0 = torch.where(matches == 0)[0]
        match_idx1 = torch.where(matches == 1)[0]

        next_list_data = [(d["next_coordinates"].to(self.device), d["next_features"].to(self.device), d["next_labels"].to(self.device)) for d in list_data]
        actual_list_data = [(d["coordinates"].to(self.device), d["features"].to(self.device), d["labels"].to(self.device)) for d in list_data]

        batch_list = [None] * (len(next_list_data)+len(actual_list_data))
        batch_list[::2] = actual_list_data
        batch_list[1::2] = next_list_data

        coordinates_batch, features_batch, labels_batch = ME.utils.SparseCollation(dtype=torch.float32)(batch_list)

        return {"coordinates": coordinates_batch,
                "features": features_batch,
                "labels": labels_batch,
                "matches": matches,
                "fwd_match": match_idx0,
                "bck_match": match_idx1}


class CollateSeparated:
    def __init__(self, device=None):
        self.device = device

    def __call__(self, list_data):
        r"""
        Collation function for MinkowskiEngine.SparseTensor that creates batched
        coordinates given a list of dictionaries.
        """

        matches_list0 = []
        matches_list1 = []
        num_data = len(list_data)

        list_data0 = []
        list_data1 = []

        list_num_pts0 = []
        list_num_pts1 = []

        list_all = []
        list_selected = []

        list_global0 = []
        list_global1 = []

        start_pts0 = 0
        start_pts1 = 0

        for d in range(num_data):

            # shift for minkowski forward and append
            matches_list0.append(list_data[d]["matches0"] + start_pts0)
            matches_list1.append(list_data[d]["matches1"] + start_pts1)

            start_pts0 += list_data[d]["num_pts0"]
            start_pts1 += list_data[d]["num_pts1"]

            list_num_pts0.append(list_data[d]["num_pts0"])
            list_num_pts1.append(list_data[d]["num_pts1"])

            list_data0.append((list_data[d]["coordinates"].to(self.device), list_data[d]["features"].to(self.device), list_data[d]["labels"].to(self.device)))
            list_data1.append((list_data[d]["next_coordinates"].to(self.device), list_data[d]["next_features"].to(self.device), list_data[d]["next_labels"].to(self.device)))

            list_all.append(list_data[d]["coordinates_all"].to(self.device))

            list_selected.append(list_data[d]["sampled_idx"].to(self.device))

            list_global0.append(list_data[d]["global_pts"].to(self.device))
            list_global1.append(list_data[d]["global_next_pts"].to(self.device))


        # concatenate
        matches_list0 = torch.cat(matches_list0)
        matches_list1 = torch.cat(matches_list1)

        # concatenate
        list_global0 = torch.cat(list_global0)
        list_global1 = torch.cat(list_global1)

        # sparse collation for t0
        coordinates_batch0, features_batch0, labels_batch0 = ME.utils.SparseCollation(dtype=torch.float32,
                                                                                       device=self.device)(list_data0)
        # sparse collation for t1
        coordinates_batch1, features_batch1, labels_batch1 = ME.utils.SparseCollation(dtype=torch.float32,
                                                                                       device=self.device)(list_data1)

        return {"coordinates0": coordinates_batch0,
                "features0": features_batch0,
                "labels0": labels_batch0,

                "coordinates1": coordinates_batch1,
                "features1": features_batch1,
                "labels1": labels_batch1,

                "matches0": matches_list0,
                "matches1": matches_list1,

                "num_pts0": list_num_pts0,
                "num_pts1": list_num_pts1,

                "coordinates_all": list_all,
                "sampled_idx": list_selected,

                "global_pts0": list_global0,
                "global_pts1": list_global1}


class CollateStream:
    def __init__(self, device=None):
        self.device = device

    def __call__(self, list_data):
        r"""
        Collation function for MinkowskiEngine.SparseTensor that creates batched
        coordinates given a list of dictionaries.
        """

        batch_data = []
        batch_global = []

        for d in list_data:
            batch_data.append((d["coordinates"], d["features"], d["labels"]))
            batch_global.append(d['global_points'])

        coordinates_batch, features_batch, labels_batch = ME.utils.SparseCollation(dtype=torch.float32,
                                                                                   device=self.device)(batch_data)
        return {"coordinates": coordinates_batch,
                "features": features_batch,
                "labels": labels_batch,
                "global_points": batch_global}


class CollateTemporalPair:
    """
    Collation function for temporal scan pairs (P_{t-s}, P_t).
    Batches voxel coordinates for MinkowskiEngine with batch index in the first column,
    and organizes raw coordinates, poses, and inverse/unique maps per batch element.
    """
    def __init__(self, device=None):
        self.device = device

    def __call__(self, list_data):
        batch_size = len(list_data)

        list_coords_t = []
        list_feats_t = []
        list_labels_t = []

        list_coords_tm_s = []
        list_feats_tm_s = []
        list_labels_tm_s = []

        raw_coords_t_list = []
        raw_feats_t_list = []
        raw_coords_tm_s_list = []
        raw_feats_tm_s_list = []

        unique_map_t_list = []
        inverse_map_t_list = []
        unique_map_tm_s_list = []
        inverse_map_tm_s_list = []

        rel_poses = []
        poses_t = []
        poses_tm_s = []
        seq_ids = []
        frames_t = []
        frames_tm_s = []
        temporal_pair_valid = []

        for b_idx, d in enumerate(list_data):
            coords_t = d["coordinates_t"]
            coords_tm_s = d["coordinates_tm_s"]

            if torch is not None and isinstance(coords_t, torch.Tensor):
                b_col_t = torch.full((coords_t.shape[0], 1), b_idx, dtype=coords_t.dtype)
                batched_coords_t = torch.cat([b_col_t, coords_t], dim=1)

                b_col_tm_s = torch.full((coords_tm_s.shape[0], 1), b_idx, dtype=coords_tm_s.dtype)
                batched_coords_tm_s = torch.cat([b_col_tm_s, coords_tm_s], dim=1)
            else:
                import numpy as np
                b_col_t = np.full((coords_t.shape[0], 1), b_idx, dtype=coords_t.dtype)
                batched_coords_t = np.concatenate([b_col_t, coords_t], axis=1)

                b_col_tm_s = np.full((coords_tm_s.shape[0], 1), b_idx, dtype=coords_tm_s.dtype)
                batched_coords_tm_s = np.concatenate([b_col_tm_s, coords_tm_s], axis=1)

            list_coords_t.append(batched_coords_t)
            list_feats_t.append(d["features_t"])
            list_labels_t.append(d["labels_t"])

            list_coords_tm_s.append(batched_coords_tm_s)
            list_feats_tm_s.append(d["features_tm_s"])
            list_labels_tm_s.append(d["labels_tm_s"])

            raw_coords_t_list.append(d["raw_coords_t"])
            raw_feats_t_list.append(d["raw_feats_t"])
            raw_coords_tm_s_list.append(d["raw_coords_tm_s"])
            raw_feats_tm_s_list.append(d["raw_feats_tm_s"])

            unique_map_t_list.append(d["unique_map_t"])
            inverse_map_t_list.append(d["inverse_map_t"])
            unique_map_tm_s_list.append(d["unique_map_tm_s"])
            inverse_map_tm_s_list.append(d["inverse_map_tm_s"])

            rel_poses.append(d["rel_pose_tm_s_to_t"])
            poses_t.append(d["pose_t"])
            poses_tm_s.append(d["pose_tm_s"])

            seq_ids.append(d["seq_id"])
            frames_t.append(d["frame_t"])
            frames_tm_s.append(d["frame_tm_s"])
            temporal_pair_valid.append(bool(d.get("temporal_pair_valid", False)))

        if torch is not None and isinstance(list_coords_t[0], torch.Tensor):
            batched_coords_t = torch.cat(list_coords_t, dim=0)
            batched_feats_t = torch.cat(list_feats_t, dim=0)
            batched_labels_t = torch.cat(list_labels_t, dim=0)

            batched_coords_tm_s = torch.cat(list_coords_tm_s, dim=0)
            batched_feats_tm_s = torch.cat(list_feats_tm_s, dim=0)
            batched_labels_tm_s = torch.cat(list_labels_tm_s, dim=0)

            rel_poses = torch.stack(rel_poses, dim=0)
            poses_t = torch.stack(poses_t, dim=0)
            poses_tm_s = torch.stack(poses_tm_s, dim=0)

            if self.device is not None:
                batched_coords_t = batched_coords_t.to(self.device)
                batched_feats_t = batched_feats_t.to(self.device)
                batched_labels_t = batched_labels_t.to(self.device)
                batched_coords_tm_s = batched_coords_tm_s.to(self.device)
                batched_feats_tm_s = batched_feats_tm_s.to(self.device)
                batched_labels_tm_s = batched_labels_tm_s.to(self.device)
                rel_poses = rel_poses.to(self.device)
                poses_t = poses_t.to(self.device)
                poses_tm_s = poses_tm_s.to(self.device)
        else:
            import numpy as np
            batched_coords_t = np.concatenate(list_coords_t, axis=0)
            batched_feats_t = np.concatenate(list_feats_t, axis=0)
            batched_labels_t = np.concatenate(list_labels_t, axis=0)
            batched_coords_tm_s = np.concatenate(list_coords_tm_s, axis=0)
            batched_feats_tm_s = np.concatenate(list_feats_tm_s, axis=0)
            batched_labels_tm_s = np.concatenate(list_labels_tm_s, axis=0)
            rel_poses = np.stack(rel_poses, axis=0)

        return {
            "batch_size": batch_size,
            "coordinates_t": batched_coords_t,
            "features_t": batched_feats_t,
            "labels_t": batched_labels_t,
            "coordinates_tm_s": batched_coords_tm_s,
            "features_tm_s": batched_feats_tm_s,
            "labels_tm_s": batched_labels_tm_s,
            "raw_coords_t": raw_coords_t_list,
            "raw_feats_t": raw_feats_t_list,
            "raw_coords_tm_s": raw_coords_tm_s_list,
            "raw_feats_tm_s": raw_feats_tm_s_list,
            "unique_map_t": unique_map_t_list,
            "inverse_map_t": inverse_map_t_list,
            "unique_map_tm_s": unique_map_tm_s_list,
            "inverse_map_tm_s": inverse_map_tm_s_list,
            "rel_pose_tm_s_to_t": rel_poses,
            "pose_t": poses_t,
            "pose_tm_s": poses_tm_s,
            "seq_id": seq_ids,
            "frame_t": frames_t,
            "frame_tm_s": frames_tm_s,
            "temporal_pair_valid": temporal_pair_valid,
        }

