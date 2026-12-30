# Phase B — Checkpoint provenance and references

Audit date: 2026-12-30. Inspected 0a64df186362becdea842166a11521f0a70641fc, plus the five distinct experimental commits from Phase A. No inference, training, dataset or parameter changes. Evidence is split into **verified source code**, **strong candidate origin**, and **unverified binary/training history**.

## 1. Source model: what is known

- [Project README](https://github.com/riccardo-5/GCRA-ConfidencePropagation/blob/0a64df186362becdea842166a11521f0a70641fc/GCRA/README.md) links a Drive file. The [experiment configuration](https://github.com/riccardo-5/GCRA-ConfidencePropagation/blob/0a64df186362becdea842166a11521f0a70641fc/GCRA/configs/adaptation/temporal_tta_synth4d2kitti.yaml) names a source checkpoint under `source/synth4dkitti/epoch=99-step=12499.ckpt`. Architecture: MinkUNet18, one input feature, seven output classes, 0.05 m voxels.
- GIPSO (Saltori et al., ECCV 2022, [paper](https://doi.org/10.1007/978-3-031-19827-4_33)) is a **strong candidate upstream for the source model**. Its [adaptation config](https://github.com/saltoricristiano/gipso-sfouda/blob/main/configs/adaptation/synth4d2kitti_adaptation.yaml) specifies exactly the same checkpoint filename and source subdirectory, architecture, voxel size, input and output channel counts. Its [source training config](https://github.com/saltoricristiano/gipso-sfouda/blob/main/configs/source/synth4dkitti_source.yaml) names SyntheticKITTI / Synth4D, 100 epochs, 7 classes, and a SemanticKITTI target path with validate_target=false. These are configuration facts, not the historical log of the binary used here.
- Compared via GitHub: `models/resnet.py` has the same Git blob in both repositories. `models/minkunet.py` differs only by an inline explanatory comment on LAYERS (no executable-code change). The upstream [README](https://github.com/saltoricristiano/gipso-sfouda) documents source checkpoints and Synth4D training/validation split downloads. The released archive link differs from this project's Drive link. Neither link's bytes could be inspected in this session. Filename, architecture and matching source code alone cannot establish binary identity.
- Synth4D was introduced by GIPSO. It is generated with CARLA, with a KITTI-compatible and nuScenes-compatible configuration, each containing 20k annotated point clouds. The official released split is not evidence that the actual checkpoint was trained on exactly that split.
- Project `prepare_t4.py` uses an expected original SHA-256 of `752ed814827ad1a80370a0904d80e24f935721f85fe8843501db569b08219910` in independent run branches (09/10), not in the earlier 08 runs. Earlier notebook output identifies the cache using the same original hash. The file is not tracked in Git. Its converted named-tensor state dict is cached under the original SHA filename; the filename is **not** the converted binary's SHA. Conversion checks keys, dtypes and tensor equality on a round trip, when conversion runs. Logged conversion had 290 named tensors; the history also reports skipped legacy training metadata.
- All five experimental revisions have the same YAML config and label-map Git blobs, and record a SHA-256 of the converted weights in `manifest.json`. Phase A's six PR reports contain only aggregate metric tables; no manifest hashes are present. Exact all-run binary equality must still be checked in Drive (the CPU audit below does this). Numerical source agreement and exact repeat rows support reproducibility but are not a substitute for hash comparison.
- Loader prefers teacher-prefixed tensors where present, falls back according to the existing cleaning logic, requires >=90% model-key coverage and no unexpected keys, uses eval mode, no weight updates during the reported GPU inference. Do not claim 100% loading or a particular prefix was used without actual key audit.

## 2. Dataset and evaluation ontology

[Official KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) releases trajectories for 00–10. [Official SemanticKITTI config](https://github.com/PRBonn/semantic-kitti-api/blob/master/config/semantic-kitti.yaml) assigns 08 to validation, 09/10 to training, and 11–21 to hidden-label test. Our evaluation uses the **first 200 scans each of 08, 09, 10**; this is not the official test split. 08 is development, 10 informed the method selection, 09 is a subsequent frozen-parameter evaluation. "Independent sequence" means separate from development in this project's experiment order, not proven disjoint from source-model training.

The GIPSO and GCRA maps have the same seven output IDs and inverse map, but the **evaluation domain differs**. Comparison of both actual YAML files gives 17/34 raw semantic IDs changed: all 17 were ignored (-1) by GIPSO and assigned a class by GCRA.

| GCRA target ID | Added raw IDs previously ignored by GIPSO |
|---|---|
| 0 vehicle | 11, 13, 15, 16, 18, 20, 256, 257, 258, 259 |
| 1 pedestrian | 31, 32, 253, 255 |
| 4 terrain | 49 |
| 5 manmade | 52, 99 |

This is not a request to change the map; the same map was used for every reported experiment. The results are comparable internally, but not directly to GIPSO's published seven-class scores or official 19-class SemanticKITTI scores. The increased set of evaluated raw IDs could affect per-class prevalence and error. The aggregate data do not allow recalculation with the upstream map. See [evidence.json](evidence.json) for exact IDs and Git blob identifiers.

KITTI official poses, KISS-ICP odometry and SuMa reference poses are distinct. See Phase A README: pairing uses KITTI even under KISS-ICP; alternative pose results therefore do not establish fully KITTI-free operation. KITTI scans and SemanticKITTI labels are used as evaluation inputs, not evidence of checkpoint training.

## 3. Bibliography and thesis positioning

Use [references.bib](references.bib) with the following roles:
- **GIPSO** (`saltori2022gipso`): source-model lineage candidate, Synth4D, geometric propagation and online adaptation background. The present method is frozen-network inference, not a reproduction of GIPSO's online weight adaptation.
- **ConUDA** (`li2025conuda`): verified prior work by Wanmeng Li, Simone Mosco, Daniel Fusaro and Alberto Pretto; confidence-guided pseudo-label sampling in UDA. Not the alleged GCRA 2026 manuscript.
- **Minkowski convolutions** (`choy2019minkowski`): sparse backbone/engine; not a claim that the experiment uses a 4D temporal convolution.
- **KITTI / SemanticKITTI** (`geiger2012kitti`, `behley2019semantickitti`): acquisition, odometry and labels respectively.
- **KISS-ICP** (`vizzo2023kiss`): alternative alignment, version 1.2.3 in our protocol. No superiority assumed; also cite **SuMa** (`behley2018suma`) if discussing the initial pose audit.
- **Calibration** (`guo2017calibration`): ECE as a reference metric, not temperature scaling implementation.
- **Test-time augmentation** (`shanmugam2021tta`): related evidence that averaging views can change correct predictions to incorrect ones. Image classification, not a LiDAR benchmark.

The GCRA manuscript referenced in the project conversation (Li, Fusaro, Mosco, Pretto, 2026; GMCS/G-DAS/RDP) was not uniquely identified by searches using those author names, the acronym and method terms. The project LICENSE names Wanmeng Li (2026), but copyright does not verify publication metadata. Do not fabricate a BibTeX entry, cite a guessed title/DOI, quote its tables, or treat ConUDA as the same publication. Obtain the actual manuscript or DOI from the supervisor; if unpublished, cite it as such only with confirmed title, authors and status. Upstream GIPSO root LICENSE is GPL-3.0 and project GCRA/LICENSE is MIT; this audit identifies the difference, not a legal determination about the code lineage. Confirm attribution/licensing with supervisor before redistribution outside the existing workflow.

## 4. Remaining verification (no GPU)

The public literature and code comparison is complete. Binary lineage remains **unverified**. No Google Drive connector is active in this session; the web reader could not retrieve the two binary links. The original source checkpoint, converted-cache file and run manifests are on the user's Drive. The provided `audit_checkpoint.py` can independently verify local byte identity across all six manifests, without pickle deserialization, Torch, CUDA or model inference. It saves only an audit JSON; it does not upload data to GitHub. Optionally compare a separately obtained trusted upstream checkpoint using `--upstream /path/to/epoch=99-step=12499.ckpt`. Even a matching file cannot by itself prove exact historical training membership beyond documented release provenance.

Run from a CPU Colab with repository and Drive mounted:

```python
!python /content/GCRA-ConfidencePropagation/GCRA/thesis_results/provenance/audit_checkpoint.py --drive /content/drive/MyDrive/GCRA
```

If all runs match the converted file and the original matches the expected SHA, checkpoint identity *within the project* is corroborated. If any manifest is missing or different, investigate before claiming identity. A matching upstream original plus release documentation would substantially strengthen lineage; absent that, use the qualified wording below.

## 5. Suggested thesis wording (Italian)

> La pipeline impiega una rete MinkUNet18 preaddestrata a sette macroclassi, mantenuta congelata durante l'inferenza. Nome del checkpoint, configurazione e struttura del modello sono coerenti con il modello sorgente Synth4D-KITTI distribuito nell'ambito di GIPSO (Saltori et al., ECCV 2022), ma l'identità binaria con il rilascio originale e lo split effettivo di addestramento non sono stati verificati indipendentemente. I risultati riguardano 200 scansioni per ciascuna delle sequenze 08, 09 e 10, con una mappatura semantica specifica del progetto; non costituiscono un risultato sul test ufficiale di SemanticKITTI né un confronto quantitativo diretto con GIPSO. Tutte le varianti sono confrontate sullo stesso protocollo e modello congelato; l'indipendenza rispetto ai dati di addestramento originali resta non dimostrata.

No algorithm/checkpoint/parameter or historical result changed. Phase C qualitative/timing experiments can proceed without resolving authorship, but resolve the GCRA manuscript and checkpoint lineage before final thesis submission.
