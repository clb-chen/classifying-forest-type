# Classifying Forest Types
## 1. Introduction
This project classifies each forest's forest type using four different classification methods: multinomial logistic regression, classification decision tree, random forest, and K Nearest Neighbors.

This project uses data from:
> Lumbsden-Pinto, J., Green, T., Schwager, K., & Dovčiak, M. (2026). Plot-level understory vegetation and fire-history data from the Long Island Central Pine Barrens [Dataset]. In Environmental Research: Ecology. Zenodo. Drivers of Understory Vegetation Structure in a Fire Supressed Ecosystem, Baltimore, MD, USA. https://doi.org/10.5281/zenodo.20822249

Taken from the study:
> Lumbsden-Pinto, J., Green, T., Schwager, K., & Dovčiak, M. (2026). Drivers of understory vegetation structure in a fire-suppressed ecosystem. _Environmental Research Ecology_, _5_, https://doi.org/10.1088/2752-664X/ae8306.

The authors included the metadata:
> - `Plot` = unique plot identifier.
> - `FT` = forest type.
> - `CO` = canopy openness.
> - `TSLF` = time since last fire (years).
> - `TSLFCat` = categorical time-since-last-fire class.
> - `PBA`, `QBA`, `OtBA` = pine, oak, and other-tree basal area.
> - `Litter`, `Duff`, `OM` = litter depth, duff depth, and organic matter depth.
> - Species abbreviations correspond to understory taxa or species groups used in the vegetation analyses. See supplementary data noted in the main paper for species names and families.
> - `OSR` = overall species richness.
> - `GABA_pct`, `VAPA_pct` = cover of Gaylussacia baccata and Vaccinium pallidum.
> - `NDE_touches`, `NESCO_touches` = point-intercept counts for non-dominant ericaceous shrubs and non-ericaceous/non-scrub oak shrubs.
> - `NDE_pct`, `NESCO_pct` = percent cover for those same shrub groups.

For this project, we will be classifying each forest's Forest Type `FT` using four different classification methods. From the original study (pg. 3), `FT` values can be:
* `OC` - Coastal-Oak
* `OP` - Oak-Pine
* `PO` - Pine-Oak
* `PP` - Pitch-Pine
* `PS` - Pitch Pine-Scrub Oak
* `PD` - Dwarf Pine Plain
This projects uses the four classification methods
1. Multinomial Logistic Regression
2. Classification Decision Tree
3. Random Forest
4. K-Nearest Neighbor Algorithm

and at least two models (default and tuned) for each method. Hyperparameter tuning for each method used grid search.

## 2. Structure
```
├── Notebooks with Comments                        # Explained workflows
├── Plots                                          # Visualizations created by evaluate.py. (DO NOT DOWNLOAD FILES INSIDE) 
│   ├── Comparisons                                # Bar plots ranking the nine models by F1 score, test accuracy, annd training accuracy     
│   ├── Confusion Matrices                         # Confusion Matrix Plots for each of the nine models:
│   ├── EDA                                        # Distribution of Forest Type
├── classification_methods                         # Model-fitting and tuning for each method, (DOWNLOAD REQUIRED)
│   ├── knn.py                                                    
│   ├── multinomial_logistic_regression.py
│   └── trees.py                                   # Common file used for both decision tree and random forest methods
├── util                                           # Importing data, EDA, preprocessing, model-fitting, evaluation                      
└── README.py
```

## 3. Instructions
In the same folder,
1. Download folders `util` and `classification_methods`.
2. Create an empty `Plots` folders with subfolders `Comparisons`, `Confusion Matrices`, and `EDA`. This will be the locations to save visualizations to.
3. Create an empty `data` folder and download the original dataset as `LIPCB_Understory_Dataset_v1.csv`. The dataset is purposefully not reproduced here.
4. Execute the file `evaluate` within the `util` folder.

## 4. Results Summary
EDA demonstrated that the forest type classes were imbalanced as there were only three observations with the type `PD`. This motivated selecting F1 Score as the scoring criteria for grid search hyperparameter tuning. After fitting all models, the  `Decision Tree - Default` model had the highest test F1_score and accuracy at 0.7045 and 0.6190 respectively.

On the other hand, all three multinomial logistic regression models had worst test performance than the trees, forests, and nearest-neighbor methods. This is likely evidence of logistic regression underfitting and not being flexible enough to capture intricate patterns in the data.

Many of the default models had extremely high training accuracies, which suggests extreme overfitting due to training unable to discover conclusive patterns using the small dataset. This was then addressed by hyperparameter tuning.
