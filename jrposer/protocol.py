"""The selected IMUPoser configurations, not all mathematical combinations."""
JOINTS = [0, 1, 2, 15, 20, 21]
SENSOR_NAMES = ["Pelvis", "LeftHip", "RightHip", "Head", "LeftWrist", "RightWrist"]
SPARSE_COMBOS = {
    "lw_rw_h": [4, 5, 3], "rw_lp_rp": [5, 1, 2], "lw_rw_rp": [4, 5, 2],
    "lw_rp_h": [4, 2, 3], "rw_rp_h": [5, 2, 3], "lw_lp_rp": [4, 1, 2],
    "lw_rw_lp": [4, 5, 1], "lw_lp_h": [4, 1, 3], "rw_lp_h": [5, 1, 3],
    "lw_rw": [4, 5], "lw_lp": [4, 1], "lw_rp": [4, 2], "lw_h": [4, 3],
    "rw_lp": [5, 1], "rw_rp": [5, 2], "rw_h": [5, 3], "lp_rp": [1, 2],
    "lp_h": [1, 3], "rp_h": [2, 3],
    "lw": [4], "rw": [5], "lp": [1], "rp": [2], "h": [3],
}
TRAIN_COMBOS = {"global": [1, 2, 3, 4, 5], **SPARSE_COMBOS}


def window_starts(ranges, seq_len):
    """Include the last complete window without crossing segment boundaries."""
    if seq_len <= 0:
        raise ValueError("seq_len must be positive")
    return [start for left, right in ranges for start in range(left, right - seq_len + 1)]
