# Physics vs global intensity augmentation for cine cardiac MRI segmentation

Code for the CMRxRecon physics study in the PhD of Mark Umakha (University of Benin) and the manuscript
*"Does MRI physics improve cine cardiac segmentation? Physics-rendered synthesis and physics-based augmentation
compared with global intensity augmentation using measured tissue and acquisition parameters"* (submitted to
Magnetic Resonance in Medicine).

Every experiment fixed its design, primary endpoint, seeds and analysis in its script docstring, and wrote a
`plan.json` with the script's SHA-256 hash before any result existed.

## Main findings

- With measured T1, T2 and PD and a known cine protocol (TR 3.6 ms, TE 1.6 ms, flip angle 44°), physics did not
  outperform simple global gamma/contrast augmentation, in segmenter training or in the image generator.
- Global augmentation was the only clearly significant robustness gain (+0.031 Dice on external ACDC).
- Calibrating the bSSFP forward model (blood T1/T2 from literature plus an inflow term) cut its contrast error
  from 0.90 to 0.22 and improved generated images, but not segmentation (−0.005, 95% CI −0.013 to +0.002).

## Repository layout

All modules live in `code/` and import each other by name, so run scripts from that folder.

| File | What it does |
| --- | --- |
| `cmrx_config.py` | Paths, frozen settings (geometry, generator and segmenter hyperparameters, seeds) |
| `cmrx_lib.py` | Data loading, k-space reconstruction, alignment, geometry, tissue fits, Dice, statistics |
| `cmrx_torch.py` | U-Net, diffusion generator (DDPM/DDIM), segmenter training and prediction |
| `cmrx_stream.py` | Streams the CMRxRecon archive from Synapse and keeps only the needed files |
| `cmrx_smoke.py` | Smoke test on synthetic data |
| `cmrx_freeze.py` | Writes the freeze record (hashes) before results |
| `cmrx_01_prepare.py` | Step 01: inventory, label check, T1/T2/PD fits, split, cine slices |
| `cmrx_02_physics_check.py` | Step 02: H0, does the forward model predict cine contrast? |
| `cmrx_03_generate.py` | Step 03: mask-conditioned diffusion generators, with and without a Bloch loss |
| `cmrx_04_segment.py` | Step 04: segmenters trained on real plus synthetic images |
| `cmrx_05_analyse.py` | Step 05: pre-registered analysis of steps 03–04 |
| `cmrx_06_lowdata.py` | Step 06: 10 and 20 real training patients |
| `cmrx_07_contrast_aug.py` | Step 07: global vs per-tissue vs physics (bSSFP) contrast augmentation |
| `cmrx_08_mapping_physics.py` | Step 08: voxel-wise MOLLI physics synthesis from measured maps |
| `cmrx_09_global_plus_physics.py` | Step 09: physics added to global augmentation, M&Ms test |
| `cmrx_10_molli_lowreal_synth.py` | Step 10: 20% real MOLLI plus 80% Bloch-physics synthetic images |
| `cmrx_11a_multicoil.py` | Step 11a: coil maps, noise and SNR from multi-coil cine k-space |
| `cmrx_11_physics_fixed.py` | Step 11: calibrated forward model rendering generated parameter maps |

## Data

Data are not included. CMRxRecon 2023 is on Synapse (syn53183714) after registration and certification;
the stream script asks for your Synapse personal access token at run time and does not store it. External test
sets: ACDC, CMRxMotion and the M&Ms held-out set, each from its challenge website.

## Running

Written for Google Colab with Google Drive mounted at `/content/drive`. Default paths are in `cmrx_config.py`
(override the root with the `CMRX_ROOT` environment variable).

```bash
pip install -r requirements.txt
cd code
CMRX_SMOKE=1 python cmrx_smoke.py          # quick check on synthetic data
python cmrx_01_prepare.py                   # then steps 02 to 11 in order
```

Steps 03–04 and 07–11 are resumable. Step 11 needs the output of step 11a (a CPU runtime is enough for 11a)
and of step 08 (`mapping_slices.npz`). Timings: about 1.5 h on an A100 for most steps; step 11 about 2.5 h.

## Statistics

Paired patient-level differences in macro Dice (LV, MYO, RV); two-level bootstrap over patients and seeds
(10,000 replicates, 95% intervals); exact sign-flip tests (Monte Carlo when n > 20), Holm-adjusted across
primaries. A primary endpoint is met only if adjusted p < 0.05 and the interval's lower bound is above 0.

## Citation

See `CITATION.cff`. Please cite the manuscript once published.

## Licence

MIT, see `LICENSE`.
