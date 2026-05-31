# Contrastive Learning Framework for Predictive Biomarker Discovery from Oncology Cell Line Panels

Code and data accompanying the manuscript: *"A Contrastive Learning Framework for Predictive Biomarker Discovery from Oncology Cell Line Panels"*

Authors: Italo Faria do Valle, Matt Malloy and Francis Carpenter

# Overview

* This respository contains the code for processing data and generating predictions for the Contrastive and Baseline models described in the manuscript.



# Installation


```
git clone https://github.com/italodovalle/biomarker_contrastive.git
cd biomarker_contrastive
python setup.py install
```



# Data


## DepMap

* link: https://depmap.org/portal/data_page/?tab=allData
* Version: DepMap Public 24Q4 Files
* Files:
    * CRISPRGeneEffect.csv
    * Model.csv
    * OmicsAbsoluteCNGene.csv
    * OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv
    * OmicsSomaticMutations.csv
    
## GDSC

* https://cmp.cog.sanger.ac.uk/download/GDSC1_fitted_dose_response_27Oct23.xlsx
* https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx


## BeatAML

* https://biodev.github.io/BeatAML2/



## DataProcessing

* `notebooks/01-PrepareData.ipynb`

# Predictions

## Contrastive Model

```
usage: biomarker_contrastive.py [-h] --drug DRUG --control CONTROL [--outdir OUTDIR] --features FEATURES --response RESPONSE [--nepochs EPOCHS] [--oncokb ONCOKBFILE]
                                [--lr LR]

options:
  -h, --help           show this help message and exit
  --drug DRUG          Drug
  --control CONTROL    Control
  --outdir OUTDIR      Outdir
  --features FEATURES  Feature Matrix
  --response RESPONSE  Drug Response Data
  --nepochs EPOCHS     N Epochs
  --oncokb ONCOKBFILE  OncoKB genes
  --lr LR              Learning Rate
```

### Example


```
biomarker_contrastive.py --drug Venetoclax --control Staurosporine --outdir output/ --features data/features_552cells.parquet --response data/response_552cells.csv --oncokb data/oncokb_cancerGeneList_122025.tsv --lr 3.5e-05
```


## Baseline Model


```
usage: biomarker_baseline.py [-h] -d DRUG -c CONTROL --drug DRUG --control CONTROL [--outdir OUTDIR] --features FEATURES --response RESPONSE [--oncokb ONCOKBFILE]

options:
  -h, --help           show this help message and exit
  -d DRUG              Drug
  -c CONTROL           Control
  --drug DRUG          Drug
  --control CONTROL    Control
  --outdir OUTDIR      Outdir
  --features FEATURES  Feature Matrix
  --response RESPONSE  Drug Response Data
  --oncokb ONCOKBFILE  OncoKB genes
```

### Example

```
biomarker_baseline.py --drug Venetoclax --control Staurosporine --outdir output/ --features data/features_552cells.parquet --response data/response_552cells.csv --oncokb data/oncokb_cancerGeneList_122025.tsv
```

# Contact

* Italo do Valle (italodovalle@gmail.com)
* Francis Carpenter (fcarpenter@dewpointx.com)