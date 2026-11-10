# Recorded environment

This compact record replaces machine-specific hostnames, mount points and
process listings. Hardware figures below describe the historical run, not
minimum system requirements.

| Component | Recorded value |
|---|---|
| OS | Ubuntu 22.04 |
| Python | 3.11.14 |
| JAX | 0.5.3 |
| PyTorch | 2.7.1+cu126 |
| Transformers | 4.53.2 |
| Training GPUs | 2 × NVIDIA A800-SXM4-80GB |
| Global batch | 64 |
| Training steps | 30,000 |
| Wall time, including final save | approximately 28.4 hours |
| openpi commit | `c23745b5ad24e98f66967ea795a07b2588ed6c79` |
| Top-level LIBERO submodule | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |

The historical server also had a separate simulator checkout. Its exact runtime
revision was not captured in the compact result CSVs; a pinned current submodule
alone is not proof of the historical runtime revision. New evaluations record
the imported benchmark path and commit automatically. Installation and portable
path overrides are in [setup.md](setup.md).
