# LLM-G-Code-Generator

**Code, dataset, and evaluation scripts for the paper:**
*"A Framework for Parameter-to-G-Code Generation in Additive Manufacturing Using Domain-Adapted Code Large Language Models"*

This repository provides a three-phase workflow for generating single-layer spur-gear G-Code directly from compact design parameters `(module, teeth_count, bore_diameter)` using domain-adapted Code Large Language Models (Code LLMs), together with four-level evaluation (model prediction, structural completeness, independent geometric parameter recovery, and deterministic reconstruction for physical printing).

---

## Requirements & Installation

- **Python**: 3.10 or higher (tested on Python 3.10–3.12; geometric evaluation also works on Python 3.9+)
- **Hardware**: GPU with bfloat16 support for fine-tuning and inference; CPU-only is sufficient for geometric evaluation (`evaluate_gear_geometry.py`) and post-processing.

```bash
pip install -r requirements.txt
```

Optional packages for training acceleration and logging (`liger-kernel`, `wandb`) are listed as commented entries in `requirements.txt`.

---

## Usage Guide

### 1. Model Fine-Tuning

Fine-tune one of the three adapted Code LLM configurations (`Qwen1-G-Coder`, `Qwen2-G-Coder`, or `DeepSeek-G-Coder`):

```bash
python model_training_Qwen1-G-Coder.py
```

### 2. Level I Evaluation (Cross-Entropy Loss & Perplexity)

Evaluate token-level loss and perplexity on the validation and test splits:

```bash
python model_evaluate_Qwen1-G-Coder.py
```

### 3. Model Inference

Generate candidate single-layer contour G-Code on the 294 unseen test designs in `dataset/test/`:

```bash
python model_inference_Qwen1-G-Coder.py
```

### 4. Level II & Level III Evaluation (Completeness & Independent Geometric Verification)

`evaluate_gear_geometry.py` checks object boundary marker completeness (Level II) and independently recovers tooth count (`z`), module (`m`), and bore diameter (`d`) directly from extruded `G1`/`G2`/`G3` wall geometry (Level III).

Default parameters match the manuscript's baseline geometric acceptance criteria:
- Tooth-count tolerance: `|Δz| <= 1` tooth
- Module tolerance: `|Δm| < 0.15 mm` (using MCAD radial clearance `0.20 mm` and `+0.041 mm` reference-calibrated bias compensation)
- Bore-diameter tolerance: `|Δd| < 1.00 mm` (with line-width and `0.075 mm` first-layer elephant-foot compensation)

**Evaluate a single file or directory (e.g., slicer references or generated outputs):**

```bash
python evaluate_gear_geometry.py dataset/gcode_files
python evaluate_gear_geometry.py Qwen1-G-Coder_generate_gcode_files/GPU1-Qwen-module-1.20_teeth_count-19_bore_diameter-6.29.gcode
```

**Reproduce manuscript Table 2 and Table 3 across all three models:**

```bash
python evaluate_gear_geometry.py --benchmark \
    --qwen1 Qwen1-G-Coder_generate_gcode_files \
    --qwen2 Qwen2-G-Coder_generate_gcode_files \
    --deepseek DeepSeek-G-Coder_generate_gcode_files \
    --report evaluation_report.json
```

> **Note:** The `*_generate_gcode_files/` folders bundled in this repository contain 5 representative samples per model (including the shared physical-printing case study `m = 1.20 mm, z = 19, d = 6.29 mm`). To reproduce the full 294-sample test-set numbers in Tables 2 and 3, run `model_inference_*.py` over `dataset/test/` first and pass the resulting output directories to `--qwen1`, `--qwen2`, and `--deepseek`.

### 5. Deterministic Reconstruction for Physical Printing (Level IV)

Run the three post-processing scripts sequentially to convert a geometrically qualified single-layer contour into a multi-layer printable G-Code program:

```bash
# Step 1: Stitch machine header and footer from the reference slicer profile
python G-code-post-processing-complete.py

# Step 2: Generate concentric single-layer infill between outer and bore walls
python G-code-post-processing-single_layer_filled.py

# Step 3: Stack layers and adjust thermal/fan/safety routines for printing (e.g., 20 layers)
python G-code-post-processing-multi_layers_printable.py
```

---

## Dataset & Data Generation Configuration

The `dataset/` directory contains **5,898** parameterized involute spur-gear designs generated with OpenSCAD (`MCAD/involute_gears.scad`) and sliced with **OrcaSlicer 2.3.1** for a **Bambu Lab A1 (0.4 mm nozzle, Bambu PLA Lite)**:

- **Design parameter ranges**: module `m ∈ [0.60, 1.20] mm`, tooth count `z ∈ [14, 19]`, bore diameter `d ∈ [4.00, 10.00] mm` (fixed single-layer face width `0.20 mm`, pressure angle `20°`).
- **Dataset splits**: 5,310 training (`dataset/train/`), 294 validation (`dataset/validation/`), and 294 unseen test (`dataset/test/`) samples.
- **Reproducible generation templates & slicer profiles**: provided in `data_generation_config/`:
  - `gear_template.scad` — OpenSCAD parametric spur-gear template
  - `orcaslicer_process_profile.json` — single-layer contour slicing profile (`wall_loops = 1`, `sparse_infill_density = 0%`, `enable_arc_fitting = 1`, `elefant_foot_compensation = 0.075`)
  - `orcaslicer_filament_profile.json` — Bambu PLA Lite filament profile (`220 °C` nozzle, `65 °C` bed)
  - `dataset_config.json` — machine-readable summary of parameter bounds, slicer CLI flags, and split counts

---

## Directory Structure

```text
.
├── dataset/                                         # Full dataset (5,898 parametric gears)
│   ├── stl_files/                                   # OpenSCAD CAD meshes (.stl)
│   ├── gcode_files/                                 # OrcaSlicer reference programs (.gcode)
│   ├── train/                                       # Training JSONL shards (5,310 samples)
│   ├── validation/                                  # Validation JSONL (294 samples)
│   └── test/                                        # Test JSONL (294 samples)
│
├── data_generation_config/                          # CAD template and OrcaSlicer profiles
│   ├── gear_template.scad                           # OpenSCAD parametric gear template
│   ├── orcaslicer_process_profile.json              # OrcaSlicer single-layer process profile
│   ├── orcaslicer_filament_profile.json             # OrcaSlicer PLA filament profile
│   └── dataset_config.json                          # Dataset bounds, slicer CLI, and split summary
│
├── images/                                          # Training and Level I evaluation plots
├── requirements.txt                                 # Python dependencies
├── LICENSE                                          # MIT License
│
├── model_training_Qwen1-G-Coder.py                  # Fine-tuning: Qwen2.5-Coder-7B + vocab extension
├── model_training_Qwen2-G-Coder.py                  # Fine-tuning: Qwen2.5-Coder-7B (native ChatML)
├── model_training_DeepSeek-G-Coder.py               # Fine-tuning: DeepSeek-Coder-V2-Lite (native ChatML)
│
├── model_evaluate_Qwen1-G-Coder.py                  # Level I evaluation (Loss & PPL)
├── model_evaluate_Qwen2-G-Coder.py                  # Level I evaluation (Loss & PPL)
├── model_evaluate_DeepSeek-G-Coder.py               # Level I evaluation (Loss & PPL)
│
├── model_inference_Qwen1-G-Coder.py                 # Batch test-set G-Code generation
├── model_inference_Qwen2-G-Coder.py                 # Batch test-set G-Code generation
├── model_inference_DeepSeek-G-Coder.py              # Batch test-set G-Code generation
│
├── evaluate_gear_geometry.py                        # Level II & III independent geometric verification
│
├── G-code-post-processing-complete.py               # Post-processing Step 1: Header/footer stitching
├── G-code-post-processing-single_layer_filled.py    # Post-processing Step 2: Concentric infill
├── G-code-post-processing-multi_layers_printable.py # Post-processing Step 3: Multi-layer stacking
│
├── Qwen1-G-Coder_generate_gcode_files/              # Representative raw LLM outputs (Qwen1-G-Coder)
├── Qwen1-G-Coder_generate_gcode_files_printable/    # Representative printable outputs (Qwen1-G-Coder)
├── Qwen2-G-Coder_generate_gcode_files/              # Representative raw LLM outputs (Qwen2-G-Coder)
├── Qwen2-G-Coder_generate_gcode_files_printable/    # Representative printable outputs (Qwen2-G-Coder)
├── DeepSeek-G-Coder_generate_gcode_files/           # Representative raw LLM outputs (DeepSeek-G-Coder)
└── DeepSeek-G-Coder_generate_gcode_files_printable/ # Representative printable outputs (DeepSeek-G-Coder)
```

---

## Summary of Results

### Level II & Level III Benchmark Summary (294 Unseen Test Designs)

| Model | Completeness (`C`) | Teeth (`Pz`) | Module (`Pm`) | Bore (`Pd`) | Joint (`Pf`) | Median `|Δm|` (mm) | Median `|Δd|` (mm) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen1-G-Coder** | 0.90 | 0.78 | 0.89 | 0.74 | **0.56** | **0.021** | **0.505** |
| **Qwen2-G-Coder** | 0.89 | 0.69 | 0.84 | 0.29 | 0.17 | 0.049 | 1.607 |
| **DeepSeek-G-Coder** | 0.72 | 0.45 | 0.73 | 0.30 | 0.14 | 0.067 | 1.513 |

### Training Loss & Level I Perplexity

![Training Loss](images/Training_Loss.png)
*Figure 1: Training loss curves across the three adapted Code LLM configurations.*

![Loss and PPL](images/Model_Evaluation_Metrics.png)
*Figure 2: Validation and test cross-entropy loss and perplexity.*
