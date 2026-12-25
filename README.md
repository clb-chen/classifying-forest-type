# Classifying Forest Types
This project classifies each forest's forest type using four different classification methods: multinomial logistic regression, classification tree, random forests, and K Nearest Neighbors.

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

### Workflow:
1. Preprocessing:
   1. Setup
   2. Exploratory Data Analysis
   3. Train-test and Cross-validation split
   4. Standardization (k different times)

2. Methods:
   1. Logistic Regression Model
   2. Classification Tree
   3. Random Forests
   4. K-nearest Neighbors

3. Workflow for each method:
   1. For each of the k folds, train a new candidate model on each different combination of hyperparameters
   2. Average out the k models' performance for each unique hyperparameter combination
   3. Identify the best hyperparameters, then retrain the entire training set using said hyperparameters to produce a final model for each method
   4. Evaluate final model on the test set
