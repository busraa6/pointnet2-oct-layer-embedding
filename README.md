# Layer-Embedded 3D PointNet++ for Retinal Disease Classification from OCT Point Clouds

Repository of the paper presented at **UBMK 2026** (11th International Conference on Computer Science and
Engineering), where it was selected as **one of the best papers**.

Büşra Şahin, Yasemin Turkan, F. Boray Tek ·
[Paper on IEEE Xplore](https://doi.org/10.1109/UBMK71847.2026.11745271)

![A retinal volume as a point cloud, the layer embedding, and the PointNet++ classifier](docs/architecture.png)

Optical coherence tomography (OCT) scans the retina in 3D, but most deep learning methods use 2D slices or
projections of it. Point cloud networks keep the 3D shape, yet they see only coordinates and do not know which
retinal layer a point belongs to. This work adds that information: every point carries a small **learned vector for
its retinal layer**, and PointNet++ classifies the volume as normal, age-related macular degeneration (AMD) or
diabetic retinopathy (DR).

**Main results** on the public OCTA-500 dataset, 5-fold cross-validation:

- Test AUC **0.904 ± 0.032** and accuracy 0.813 ± 0.029 with only 1,024 points per eye.
- Adding the layer embedding raises the AUC of the pretrained PointNet++ from 0.795 to 0.904.
- Three embedding dimensions are enough; four or eight do not improve the result.
- Saliency maps show that the network relies most on the outer plexiform layer (OPL) and on the junction of the
  inner and outer photoreceptor segments (ISOS).

This repository explains the method and contains a short, simplified version of the code. It is not the full
experiment code, and it includes no data or trained weights.

## Method

### From an OCT volume to a point cloud

<img src="docs/point_cloud.png" alt="Point cloud of one OCTA-500 volume with six retinal layers" width="480">

OCTA-500 provides the segmented boundaries of six retinal layers. Each boundary is a surface, and its pixels become
3D points that keep the number of their layer:

| Id | Layer | |
|---|---|---|
| 0 | ILM | Inner limiting membrane |
| 1 | IPL | Inner plexiform layer |
| 2 | OPL | Outer plexiform layer |
| 3 | ISOS | Junction of the inner and outer photoreceptor segments |
| 4 | RPE | Retinal pigment epithelium |
| 5 | BM | Bruch's membrane |

The cloud is reduced to 1,024 points and scaled into the unit sphere.

### Layer embedding

The layer id is mapped to a learned vector and joined to the coordinates of the point:

```text
e_i = Embedding(layer_i)          d = 3
f_i = [ p_i || e_i ]              p_i = (x, y, z)
```

The vectors are trained together with the network. Earlier work used a fixed one-hot code of size 8 for the layers.

### Network and training

| Part | Setting |
|---|---|
| Network | PointNet++ with three set abstraction stages (512 centres, 128 centres, global) and a dropout of 0.5 |
| Initial weights | PointNet++ pretrained on 3D object shapes |
| Loss | Focal loss (γ = 2) with label smoothing (0.15), because the classes are unbalanced |
| Optimiser | AdaBelief, constant learning rate 1.5 × 10⁻⁴, 125 epochs |
| Offline augmentation | Rotation up to ±3° and translation up to ±7 units |
| Online augmentation | Gaussian noise (σ = 0.01) and drop-chunk, which removes 15% of the cloud around a random point |
| Evaluation | 5-fold cross-validation; augmentation is applied to the training folds only |

**Data:** 364 volumes of [OCTA-500](https://ieee-dataport.org/open-access/octa-500): 251 normal, 64 DR and 49 AMD.

## Results

### What each choice contributes

![Test AUC for the model variants, optimisers, numbers of points and sampling methods](docs/ablations.png)

- **Layer embedding.** It improves both networks. For PointNet++ it matters more than the pretrained weights.
- **Number of points.** 512 points lose too much detail, and 2,048 points also reduce the AUC.
- **Sampling.** Uniform random sampling and grid sampling are close; sampling around the centre is weaker.
- The intervals of the best settings overlap, so small differences between them are not conclusive.

Size of the embedding, measured with PointNet:

| | d = 3 | d = 4 | d = 8 |
|---|---|---|---|
| Test AUC | **0.751 ± 0.033** | 0.724 ± 0.026 | 0.740 ± 0.049 |

### Best model by class

| | AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **Overall** | 0.904 ± 0.032 | 0.813 ± 0.029 | 0.805 ± 0.044 | 0.675 ± 0.057 | 0.719 ± 0.054 |
| Normal | 0.848 ± 0.064 | 0.813 ± 0.026 | 0.826 ± 0.024 | 0.924 ± 0.024 | 0.872 ± 0.017 |
| AMD | 0.935 ± 0.045 | 0.937 ± 0.014 | 0.921 ± 0.108 | 0.607 ± 0.153 | 0.710 ± 0.107 |
| DR | 0.890 ± 0.037 | 0.871 ± 0.023 | 0.681 ± 0.076 | 0.518 ± 0.094 | 0.583 ± 0.073 |

Recall is lower for AMD and DR, which have few examples. Compared with a 2D model on the same dataset (Nazlı et al.,
2025), the overall AUC is lower (0.904 against 0.937), but the AUC for AMD is higher (0.935 against 0.902).

## What the network looks at

The gradient of the predicted class with respect to each point shows how much that point affects the decision.

**Position on the retina.** Mean saliency of the correctly classified eyes, seen from above, with the ETDRS grid that
ophthalmologists use. For DR the focus stays in the centre of the macula; for AMD it spreads to the outer rings.

![Saliency maps from above for normal, AMD and DR eyes with the ETDRS grid](docs/saliency_regions.png)

**Retinal layers.** Mean saliency per layer and class (left), and one AMD eye with its layers pulled apart (right).
OPL and ISOS have the highest values in most cases.

| Saliency by layer and class | One AMD eye, layer by layer |
|---|---|
| ![Heatmap of mean saliency by retinal layer and class](docs/saliency_layers.png) | ![Exploded view of the six layers with salient points marked](docs/saliency_exploded.png) |

## Code

| File | Content |
|---|---|
| [src/pointcloud.py](src/pointcloud.py) | Layer surfaces to points, the three sampling methods, augmentation |
| [src/model.py](src/model.py) | Layer embedding and PointNet++ in plain PyTorch |
| [src/train.py](src/train.py) | Focal loss, training of one fold, accuracy and AUC |
| [src/saliency.py](src/saliency.py) | Saliency of points, importance of layers, map from above |

The central idea in a few lines:

```python
self.embedding = nn.Embedding(6, 3)                                   # six layers, d = 3
features = torch.cat([xyz, self.embedding(layer_ids)], dim=-1)        # f = [p || e]
```

## Limits

- One public dataset with few AMD and DR eyes; data from other hospitals and devices would test how well the method
  generalises.
- The layer boundaries must be segmented first.
- This is research code and not a diagnostic tool.

## Related work

[Alzheimer-OCT Dataset and Detection of Alzheimer's Disease using Deep Learning](https://doi.org/10.1109/SIU71813.2026.11636401)
(SIU 2026) is our earlier paper on retinal OCT. Its code is in
[deep_learning_project](https://github.com/sudilay/deep_learning_project), and its dataset is on
[Aperta](https://doi.org/10.48623/aperta.287592).

## Citation

```bibtex
@inproceedings{sahin2026layer,
  author    = {Şahin, Büşra and Turkan, Yasemin and Tek, F. Boray},
  title     = {Layer-Embedded 3D PointNet++ for Retinal Disease Classification from OCT Point Clouds},
  booktitle = {2026 11th International Conference on Computer Science and Engineering (UBMK)},
  year      = {2026},
  pages     = {228--233},
  doi       = {10.1109/UBMK71847.2026.11745271}
}
```

## Acknowledgement

This study was supported by the Scientific and Technological Research Council of Türkiye (TÜBİTAK) under grant
number 122E509.

## References

- C. Qi, L. Yi, H. Su, L. Guibas, "PointNet++: Deep hierarchical feature learning on point sets in a metric space",
  NeurIPS, 2017.
- X. Yan, [PointNet/PointNet++ in PyTorch](https://github.com/yanx27/Pointnet_Pointnet2_pytorch), 2019 (pretrained
  weights).
- M. Li et al., "OCTA-500: A retinal dataset for optical coherence tomography angiography study", Medical Image
  Analysis, 2024.
- A. Thiéry et al., "Medical application of geometric deep learning for the diagnosis of glaucoma", Translational
  Vision Science & Technology, 2023 (one-hot layer code).
- M. S. Nazlı, Y. Turkan, F. B. Tek, "Self-supervised learning of 3D structure from 2D OCT slices for retinal disease
  diagnosis on UK Biobank scans", UBMK, 2025 (2D model, tested on OCTA-500).

## License

The code is under the [MIT License](LICENSE). The point cloud and saliency figures are from the paper,
© 2026 IEEE.
