# JRPoser

**JRPoser: Activity-conditioned Joint Relevance for Sparse-IMU-based Full-body Pose Estimation**

Bryan Bo Cao, Ranjith Merugu, and Shubham Jain<br>
Stony Brook University

**WACV 2027 Oral.** [Session 6H: Human Pose, Motion & Person Re-ID](https://wacv.thecvf.com/virtual/2027/session/2841) | [Official oral listing](https://wacv.thecvf.com/Conferences/2027/Orals)

## Overview

![JRPoser architecture: BiLSTM activity recognition and joint relevance estimation guide TinyMamba pose estimation.](assets/jrposer-overview.png)

1. **Activity Recognizer (HAR)** predicts activity probabilities from sparse IMU signals.
2. **Joint Relevance Estimator (JRE)** uses IMU features and activity probabilities to predict a joint relevance map (JRMap).
3. **Pose Estimator (PE)** combines IMU features, activity probabilities, and the JRMap to estimate joint rotations.

## Release and licenses

We provide code and activity annotations, **not motion data or SMPL assets**. Obtain [DIP-IMU](https://dip.is.tue.mpg.de/index.html), [IMUPoser](https://github.com/FIGLAB/IMUPoser#5-imuposer-dataset), and [SMPL](https://smpl.is.tue.mpg.de/) from their providers. We have not obtained motion-data redistribution permission; our annotations do not grant it.

**Licenses:** [DIP-IMU](https://dip.is.tue.mpg.de/license.html) permits specified noncommercial uses and requires written permission for redistribution. [IMUPoser's software license](https://github.com/FIGLAB/IMUPoser/blob/main/LICENSE) restricts use to internal noncommercial research and limits distribution; its dataset page grants no explicit redistribution permission. Obtain author permission before sharing IMUPoser motion data. See [code attribution](NOTICE.md).

## Data preparation

Keep the providers' released `.pkl` recordings and subject folders unchanged:

```text
data/raw/
  DIP_IMU/
    s_01/*.pkl
    ...
    s_10/*.pkl
  IMUPoser/
    P1/*.pkl
    ...
    P10/*.pkl
```

Provider loading code: [DIP-IMU recordings](https://github.com/FIGLAB/IMUPoser/blob/main/scripts/1.%20Preprocessing/1.%20preprocess_all.py#L118-L137), [IMUPoser walkthrough](https://github.com/FIGLAB/IMUPoser/blob/main/scripts/3.%20Dataset%20Walkthrough.ipynb). [DIP's training loader](https://github.com/eth-ait/dip18/blob/master/train_and_eval/dataset.py#L40-L45) reads prepared NumPy files instead.

Prepare a new local copy using the [activity intervals](annotations/activity_intervals.csv):

```bash
python -m pip install numpy torch

# Read-only checks; --bounds-policy clip explicitly uses available frames only.
python tools/prepare_datasets.py \
  --dip-root data/raw/DIP_IMU --imuposer-root data/raw/IMUPoser \
  --bounds-policy clip --check-only

# Write to a NEW directory; existing output is never overwritten.
python tools/prepare_datasets.py \
  --dip-root data/raw/DIP_IMU --imuposer-root data/raw/IMUPoser \
  --bounds-policy clip --output data/dataset_work
```

Load only trusted pickle files. Positive ends are exclusive; `-1` includes the final frame. `--bounds-policy clip` shortens out-of-range annotations; omit it to reject them. The manifest records bounds and source hashes. Outputs are never overwritten; retry failed runs in a new directory.

Default coverage is listed below; `--profile all-annotated` includes every annotation. For one dataset, add `--dataset DIP_IMU` or `IMUPoser` and supply its raw root. Source coordinate frames are preserved; outputs are not bitwise historical exports. See [annotation notes](annotations/README.md).

Expected local outputs:

```text
data/dataset_work/
  DIP_IMU_IMUPoser_act_Labels_fps_25.csv
  processed_DIP_IMU/{train,test}/s_XX/Axx/F.../
  processed_IMUPoser/{train,test}/p_XX/Axx/F.../
```

Each 25-fps segment contains `acc.pt`, `ori.pt`, `pose.pt`, `vrot.pt`, and `segment_meta.json`. Preparation needs no SMPL asset. IMUPoser subject names become `p_01`-`p_10`.

## Dataset splits and labels

DIP-IMU-A and IMUPoser-A add curated activity labels to the original datasets; they are not the original benchmark annotations.

| Dataset | CLI name | Training subjects | Test subjects |
| --- | --- | --- | --- |
| DIP-IMU-A | `DIP_IMU` | `s_01`-`s_08` | `s_09`-`s_10` |
| IMUPoser-A | `IMUPoser` | `p_01`-`p_08` | `p_09`-`p_10` |

### Activity coverage

The 34-label vocabulary below reflects the **original experiment export**. ✅ = present in the split; ❌ = absent. Expanded rebuilds may differ.

| Act ID | Activity | Category | Symmetric | DIP-IMU-A train | DIP-IMU-A test | IMUPoser-A train | IMUPoser-A test |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 0 | Clapping | Upper Body | ✅ | ❌ | ❌ | ✅ | ✅ |
| 1 | RightArmRaises | Upper Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 2 | LeftArmRaises | Upper Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 3 | BothArmsRaises | Upper Body | ✅ | ✅ | ✅ | ✅ | ✅ |
| 4 | RightArmSwings | Upper Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 5 | LeftArmSwings | Upper Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 6 | BothArmsSwings | Upper Body | ✅ | ✅ | ✅ | ✅ | ✅ |
| 7 | BothArmsCrossingOnTorso | Upper Body | ✅ | ✅ | ✅ | ✅ | ✅ |
| 8 | BothArmsCrossingBehindHead | Upper Body | ✅ | ✅ | ✅ | ✅ | ✅ |
| 9 | RightLegRaises | Lower Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 10 | LeftLegRaises | Lower Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 11 | Squats | Lower Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 12 | RightLegLunges | Lower Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 13 | LeftLegLunges | Lower Body | ❌ | ✅ | ✅ | ✅ | ✅ |
| 14 | WalkingStraight | Locomotion | ✅ | ✅ | ✅ | ✅ | ✅ |
| 15 | WalkingInCircle | Locomotion | ❌ | ✅ | ✅ | ✅ | ✅ |
| 16 | SidestepsCrossingLegs | Locomotion | ❌ | ✅ | ✅ | ✅ | ✅ |
| 17 | SidestepsTouchingFeet | Locomotion | ❌ | ✅ | ✅ | ✅ | ✅ |
| 18 | HeadMovements | Upper Body | ❌ | ❌ | ❌ | ✅ | ✅ |
| 19 | RightHandWaving | Upper Body | ❌ | ❌ | ❌ | ✅ | ✅ |
| 20 | LeftHandWaving | Upper Body | ❌ | ❌ | ❌ | ✅ | ✅ |
| 21 | RightLegHopping | Lower Body | ❌ | ❌ | ❌ | ✅ | ✅ |
| 22 | LeftLegHopping | Lower Body | ❌ | ❌ | ❌ | ✅ | ✅ |
| 23 | JoggingStraight | Locomotion | ❌ | ❌ | ❌ | ✅ | ✅ |
| 24 | JoggingInCircle | Locomotion | ❌ | ❌ | ❌ | ✅ | ✅ |
| 25 | SittingAndInteraction | Interaction | ❌ | ✅ | ✅ | ✅ | ✅ |
| 26 | JumpingJacks | Freestyle | ❌ | ✅ | ✅ | ✅ | ✅ |
| 27 | Tennis | Freestyle | ❌ | ✅ | ❌ | ✅ | ✅ |
| 28 | Basketball | Freestyle | ❌ | ✅ | ❌ | ✅ | ✅ |
| 29 | Boxing | Freestyle | ❌ | ❌ | ❌ | ✅ | ✅ |
| 30 | RightKicking | Freestyle | ❌ | ❌ | ❌ | ✅ | ✅ |
| 31 | Pushups | Freestyle | ✅ | ❌ | ❌ | ✅ | ✅ |
| 32 | Skipping | Freestyle | ❌ | ❌ | ❌ | ❌ | ❌ |
| 33 | Golf | Freestyle | ❌ | ❌ | ❌ | ❌ | ❌ |

### Joint and sensor alignment

IDs are zero-based; `-` indicates no corresponding measured sensor.

| SMPL joint ID | SMPL joint | Mesh vertex ID | DIP-IMU sensor ID / name | IMUPoser location ID / name |
| ---: | --- | ---: | --- | --- |
| 0 | Pelvis | 3484 | 1 / Spine2 | - |
| 1 | Left hip | 1479 | 9 / lhip | 2 / left front pocket |
| 2 | Right hip | 4951 | 10 / rhip | 3 / right front pocket |
| 3 | Spine1 | 3502 | 2 / belly | - |
| 4 | Left knee | 3473 | 11 / lknee | - |
| 5 | Right knee | 6871 | 12 / rknee | - |
| 6 | Spine2 | 3016 | - | - |
| 7 | Left ankle | 3326 | 15 / lankle | - |
| 8 | Right ankle | 6726 | 16 / rankle | - |
| 9 | Spine3 | 3505 | - | - |
| 10 | Left foot | 3340 | - | - |
| 11 | Right foot | 6741 | - | - |
| 12 | Neck | 829 | - | - |
| 13 | Left collar | 667 | 3 / lchest | - |
| 14 | Right collar | 4155 | 4 / rchest | - |
| 15 | Head | 411 | 0 / head | 4 / head |
| 16 | Left shoulder | 707 | 5 / lshoulder | - |
| 17 | Right shoulder | 4195 | 6 / rshoulder | - |
| 18 | Left elbow | 1751 | 7 / lelbow | - |
| 19 | Right elbow | 5220 | 8 / relbow | - |
| 20 | Left wrist | 2279 | 13 / lwrist | 0 / left wrist |
| 21 | Right wrist | 5740 | 14 / rwrist | 1 / right wrist |
| 22 | Left hand | 2213 | - | - |
| 23 | Right hand | 5674 | - | - |

**Sensor order:** original IMUPoser channels are `[left wrist, right wrist, left pocket, right pocket, head]`, as documented in its [dataset walkthrough](https://github.com/FIGLAB/IMUPoser/blob/main/scripts/3.%20Dataset%20Walkthrough.ipynb) and [`imuName2idx` configuration](https://github.com/FIGLAB/IMUPoser/blob/main/src/imuposer/config.py). Our preparer maps them to SMPL joints `[20, 21, 1, 2, 15]`. JRPoser's candidate slots are `[pelvis, left hip, right hip, head, left wrist, right wrist]` at joints `[0, 1, 2, 15, 20, 21]`; IMUPoser's missing pelvis slot is zero-padded. Use `--imuposer-order pocket-first` only for legacy inputs that you have explicitly verified were reordered.

## Prepare HSIC JRMaps

Generate one activity-level 6x6 target from training rotations only:

```bash
python tools/prepare_jrmaps.py \
  --data-root data/dataset_work --dataset both --output data/jrmaps
```

Uses unbiased RBF HSIC on up to 2,048 deterministically sampled training frames per activity. Negative targets are clipped to zero; raw scores and provenance are retained. No sigmoid/softmax is applied. Choose a new output directory for each run.

## Train JRPoser

For the pinned model environment, use Python 3.10:

```bash
conda env create -f environment.yml
conda activate jrposer
python -m pip install -e .

python tools/train_jrposer.py \
  --data-root data/dataset_work --jrmap-root data/jrmaps \
  --dataset both --tag jrposer
```

Trains BiLSTM HAR, BiLSTM JRE (HSIC-target MSE), then one TinyMamba PE per dataset with HAR/JRE frozen. Use a unique tag; defaults are in `configs/default.json`. Individual stages: `python -m jrposer train --help`.

This clean retraining recipe does **not guarantee paper scores**. It uses 25 selected training masks and 24 sparse evaluation masks, excluding padded frames from losses. TinyMamba uses static diagonal states, not selective Mamba. CPU smoke test: add `--device cpu --epochs 1 --hidden 16 --batch-size 2 --max-batches 1 --combo lw_rw_h`.

## Evaluate

### Obtain SMPL

1. [Register and sign in on the official SMPL website](https://smpl.is.tue.mpg.de/), accepting the applicable model license.
2. Open **Downloads** and obtain **SMPL for Python**. Extract the standard 24-joint **male SMPL** `.pkl` model, not SMPL+H or SMPL-X.
3. Copy that male model into `models/SMPL_male.pkl` in this repository (rename the downloaded file if needed), or pass its existing path with `--smpl-file`.

SMPL is needed only for evaluation; keep the licensed asset local.

Install the optional evaluation dependencies:

```bash
python -m pip install -e '.[evaluation]'

python tools/evaluate_jrposer.py \
  --dataset DIP_IMU --data-root data/dataset_work \
  --model runs/jrposer_pe_dipimu/best.pth \
  --smpl-file models/SMPL_male.pkl --run eval_dipimu

python tools/evaluate_jrposer.py \
  --dataset IMUPoser --data-root data/dataset_work \
  --model runs/jrposer_pe_imuposer/best.pth \
  --smpl-file models/SMPL_male.pkl --run eval_imuposer
```

`runs/<run>/metrics.tsv` and `metrics.json` report mean/std for MPJPE, MPJRE, root rotation, GAE, mesh vertex position error (MPJVE), root-aligned variants, and jitter. Units: cm, degrees, and `10^2 m/s^3` for jitter. Evaluation uses mean-shape SMPL, overlapping-window weighting, and valid frames only.

Partial smoke test: add `--max-segments 1 --max-windows 1 --combo lw_rw_h --batch-size 1`. Generated data and runs are ignored by Git.

## Tests

```bash
python -m unittest discover -s tests -v
```

## References

Please cite JRPoser and the source datasets you use. AMASS is listed as a related resource; this annotation release covers DIP-IMU and IMUPoser only.

1. Huang et al. **Deep Inertial Poser: Learning to Reconstruct Human Pose from Sparse Inertial Measurements in Real Time.** SIGGRAPH Asia, 2018. [Paper](https://arxiv.org/abs/1810.04703) | [Code](https://github.com/eth-ait/dip18).
2. Mollyn et al. **IMUPoser: Full-Body Pose Estimation using IMUs in Phones, Watches, and Earbuds.** CHI, 2023. [Paper](https://doi.org/10.1145/3544548.3581392) | [Code](https://github.com/FIGLAB/IMUPoser).
3. Naureen Mahmood, Nima Ghorbani, Nikolaus F. Troje, Gerard Pons-Moll, and Michael J. Black. **AMASS: Archive of Motion Capture as Surface Shapes.** ICCV, 2019. [Project and citation](https://amass.is.tue.mpg.de/).

## Citation

```bibtex
@inproceedings{cao2027jrposer,
  title={JRPoser: Activity-conditioned Joint Relevance for Sparse-IMU-based Full-body Pose Estimation},
  author={Cao, Bryan Bo and Merugu, Ranjith and Jain, Shubham},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  pages={10947--10958},
  year={2027}
}
```
