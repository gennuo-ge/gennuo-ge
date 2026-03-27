# gennuo-ge

Config files for my GitHub profile.

## Attention Visualization

This repository contains scripts for visualizing Transformer attention matrices.

### Usage

1. Place data files in `data/` directory:
   - `test_all_layers_mean_1d.csv` (required)
   - `test_last_layer_1d.csv` (required)
   - `test_all_layers_mean_matrix.csv` (optional; random demo data used if missing)
2. Run `python visualize_attention.py`
3. Output images will be saved in `output/`

### Output Images

| File | Description |
|------|-------------|
| `output/attention_1d_comparison.png` | 1D attention curves: all-layer mean vs last layer |
| `output/attention_2d_heatmap.png` | 2D attention heatmap (101×101 matrix) |
| `output/attention_query_profiles.png` | Attention profiles for query positions 1, 25, 50, 75, 101 |

### Dependencies

```
pip install matplotlib numpy pandas
```
