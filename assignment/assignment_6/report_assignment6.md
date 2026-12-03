# Assignment 6

Xuanyu Zhou

## 1. Data and class definitions

The reference labels are from the *Philadelphia Land Cover Raster 2018*. The image is a 4-band NAIP mosaic of Philadelphia. Both rasters use EPSG:2272. The label grid is 2 ft and the NAIP grid is 3.28 ft (1 m). I resampled NAIP bilinearly onto the label grid. The labels were never resampled. 

| Source code (PASDA legend) | Training ID | Class | Pixels | % of labelled |
|---|---|---|---|---|
| 1 Tree Canopy | 0 | Tree Canopy | 185.2 M | 18.7 |
| 2 Grass/Shrub | 1 | Grass/Shrub | 231.9 M | 23.4 |
| 4 Water | 2 | Water | 58.3 M | 5.9 |
| 5 Building | 3 | Building | 174.1 M | 17.6 |
| 6 Road/Railroad + 7 Other Paved | 4 | Paved | 342.2 M | 34.5 |
| 3 Bare Soil | 255 | ignored | 4.2 M | 0.4 |
| 0 (not in legend) | 255 | ignored | 1,249 M | — |

## 2. Spatial split

The study area is cut into 256 × 256 tiles (512 ft). A tile is kept if at least 30% of its pixels are labelled, which gives 15,257 tiles. Tiles are grouped into 8 × 8-tile blocks (about 4,100 ft). Blocks are shuffled and assigned to test, validation and training at 15/15/70% of tiles. A 1-tile buffer then removes any tile that touches a tile in a different split. The final split is **9,188 train / 2,132 validation / 2,241 test** tiles, with 1,696 buffer tiles dropped. All five classes appear in every split, and class shares are similar across them. 

## 3. Model and training

I used the tutorial U-Net with `in_channels = 4` (NIR, R, G, B) and `out_channels = 5`. Its output is raw logits trained with `CrossEntropyLoss`. Each input band is scaled to [0, 1] and then standardized with the mean and standard deviation of 400 training tiles. 

**Class imbalance.** I compared an unweighted loss with median-frequency class weights computed on training pixels (Tree 1.05, Grass 0.82, Water 4.00, Building 1.00, Paved 0.54).

| Validation | Pixel acc. | mIoU | IoU Tree / Grass / Water / Bldg / Paved | Recall Paved |
|---|---|---|---|---|
| Unweighted | **0.779** | **0.666** | 0.626 / 0.519 / 0.854 / 0.652 / 0.680 | 0.809 |
| Weighted | 0.768 | 0.652 | 0.626 / 0.505 / 0.839 / 0.636 / 0.654 | 0.739 |

Weighting raised recall for Tree, Water and Building (by 2 to 3.5 points). It did this by over-predicting them at the expense of Paved, whose recall fell 7 points. IoU dropped or stayed the same for every class. Water is only about 5% of pixels but is already spectrally distinct, so up-weighting it gained little. I selected the **unweighted** model (`unet_unweighted_best.pth`).

## 4. Test results

| Test (2,241 tiles, 144 M valid px) | Tree | Grass | Water | Building | Paved |
|---|---|---|---|---|---|
| IoU | 0.556 | 0.575 | 0.764 | 0.669 | 0.729 |
| Precision | 0.748 | 0.713 | 0.932 | 0.779 | 0.845 |
| Recall | 0.685 | 0.748 | 0.809 | 0.826 | 0.842 |

The model reaches **mIoU 0.659** and **pixel accuracy 0.786** on the test set. mIoU is the unweighted mean over the five classes. Pixel accuracy is dominated by the largest class. A model that always predicts *Paved* already scores 0.356, and one that labels water poorly loses almost nothing because water is only 4.7% of test pixels. mIoU weights every class equally, so it is the main metric.

**Main errors** (see confusion matrix):

- **Tree ↔ Grass** is the largest confusion. 21.6% of tree pixels are predicted as grass, and 11.1% of grass as tree. Both have high NIR. Their difference is texture and height, and the 4-band image only weakly captures height. 
- **Building → Paved (10.4%)** and **Paved → Building (5.8%)**: flat grey roofs, parking decks and large lots look alike. Shadows on row-house roofs make this worse.
- **Water → Grass (10.1%)** occurs on vegetated shorelines and shallow edges. Water IoU is lower on test (0.764) than on validation (0.854). This gap likely reflects how much shoreline each split's blocks happen to contain.
- **Boundaries.** Pixels within 4 ft (2 px) of a class boundary make up 29% of test pixels. Their accuracy is 0.59, against 0.87 in class interiors. At 1 m, NAIP cannot resolve features only one or two pixels wide.

![image-20261021192102812](C:\Users\Tangyuan\AppData\Roaming\Typora\typora-user-images\image-20261021192102812.png)

## 5. Limitations

- **Not land use.** The model sees surface material, not function. 

- **Date mismatch.** The labels (2018 LiDAR plus 2017 NAIP) and this NAIP mosaic may come from different years. Real change, such as new buildings or removed trees, counts as error.

- **Top-of-canopy labels.** Trees overhanging roads or roofs are labelled as tree. The model therefore cannot recover the impervious surface underneath.

- **Resolution.** 1 m NAIP upsampled to 2 ft adds no detail. 

  
