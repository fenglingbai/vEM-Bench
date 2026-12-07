# AxonEM attribution

Source: AxonEM Dataset: 3D Axon Instance Segmentation of Brain Cortical Regions.
DOI: https://doi.org/10.1007/978-3-030-87193-2_17
Official challenge: https://axonem.grand-challenge.org/
Official dataset mirror: https://huggingface.co/datasets/pytc/AxonEM
Dataset revision: af20076475846ffa8a68d964a29fd4ca23eb66c2

The official dataset card declares the MIT license. The two training archives used for this release match the provider's SHA-256 hashes. Prepared assets remove the declared padding from the source arrays. The mouse negative reference is represented by a zero-valued array according to the task definition. These transformations do not relicense the original data.

## Upstream dataset card

```yaml
---
license: mit
task_categories:
- image-segmentation
language:
- en
tags:
- connectomics
pretty_name: AxonEM
size_categories:
- 1B<n<10B
---
```
