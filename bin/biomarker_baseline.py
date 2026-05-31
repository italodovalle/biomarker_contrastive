#! /usr/bin/env python

import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns
import os
import sys
import random
sns.set_style('white')

from collections import defaultdict
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import tqdm as tqdm

import matplotlib.colors as mcolors
# List of RGB values (0–255 scale)
rgb_colors = [
    (102, 36, 131), #Dark purple
    (248, 178, 51), #Gold
    (164, 96, 29), #Brown
    (184, 184, 184) #Dark Grey
]

# Normalize RGB values to 0–1
normalized_colors = [(r/255, g/255, b/255) for r, g, b in rgb_colors]

# Create colormap
my_cmap = mcolors.ListedColormap(normalized_colors)


my_palette = sns.set_palette(normalized_colors)

import biomarker_contrastive.data_utils as du
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_squared_error, r2_score
import argparse

seed = 2025
os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)

def subset_cancer_genes(cancer_genes, features):
    new_features = []
    for f in features:
        if f[-4:] == '_CAT':
            new_features.append(f)
        elif f.split('_')[0] in cancer_genes:
            new_features.append(f)
    return (new_features)

def _metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "r2": r2}

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--drug', required=True, dest='drug', action = 'store', type=str, help = 'Drug')
    parser.add_argument('--control', required=True, dest='control', action = 'store', type=str, help = 'Control')
    parser.add_argument('--outdir', dest='outdir', action='store', type=str, help = 'Outdir', default='output')
    parser.add_argument('--features', required=True, dest='features', action = 'store', type = str, help = 'Feature Matrix')
    parser.add_argument('--response', required=True, dest='response', action = 'store', type = str, help = 'Drug Response Data')
    parser.add_argument('--oncokb', dest = 'oncokbfile', action = 'store', type=str, help = 'OncoKB genes')

    if len(sys.argv) <= 1:
        parser.print_help()
        sys.exit(1)
    else:
        args = parser.parse_args()

    
    DRUG = args.drug
    CONTROL_DRUG = args.control
    OUTDIR = os.path.abspath(args.outdir) + '/'
    res_dir = OUTDIR + f'{DRUG}_{CONTROL_DRUG}/'
    
    if not os.path.exists(res_dir):
        print (f'Creating outdir: {res_dir}')
        os.makedirs(res_dir)
    else:
        print (f'Outir exists: {res_dir}')
    
    
    features = args.features
    responses = args.response
    oncokb_file = args.oncokbfile
    MUTPREV = 10
    
    cd = du.CellDrugData()
    
    
    cd.load_features(features)
    cd.feature_preprocessing(mut_prev_tr = MUTPREV)
    cd.load_responses(responses)
    cd.get_response_data(drug = DRUG, ctrl = CONTROL_DRUG)
    cd.split_dataset(train_size = 0.50, tune_size = 0.25, test_size = 0.25)
    cd.mi_feature_selection(excluded_types = ['_CAT'], perc_threshold = 0)


    oncokb = pd.read_csv(oncokb_file,
                     sep = '\t')
    cancer_genes = oncokb['Hugo Symbol'].dropna().to_list()
    new_features = subset_cancer_genes(cancer_genes, cd.selected_features)
    cd.selected_features = new_features

    Xtrain = cd.df_train[cd.selected_features]
    ytrain = cd.resp_drug_train

    Xtune = cd.df_tune[cd.selected_features]
    ytune = cd.resp_drug_tune

    Xtest = cd.df_test[cd.selected_features]
    ytest = cd.resp_drug_test
    
    ### Random Forest
    regr = RandomForestRegressor(random_state=0)
    regr.fit(Xtrain, ytrain)

    param_grid = {
        "max_depth": [3, 5, 10],
        "min_samples_leaf": [1, 2, 4, 5, 10, 20],
    }
    
    best_score = float("inf")
    best_params = None
    best_model = None
    
    records = defaultdict(dict)
    
    i = 0
    for max_depth in param_grid["max_depth"]:
        for min_samples_leaf in param_grid["min_samples_leaf"]:
    
            # DecisionTreeClassifier
            model = RandomForestRegressor(
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs = -2
            )
    
            model.fit(Xtrain, ytrain)
            ypred = model.predict(Xtune)
            mse = mean_squared_error(ypred, ytune)
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(ypred, ytune))
    
            records[i]['max_depth'] = max_depth
            records[i]['min_samples_leaf'] = min_samples_leaf
            records[i]['rmse'] = rmse
            records[i]['r2'] = r2
            i+=1
            print(f"depth={max_depth}, leaf={min_samples_leaf}, RMSE={rmse:.4f}")
            # Track best
            if rmse < best_score:
                best_score = rmse
                best_params = (max_depth, min_samples_leaf)
                best_model = model
    
    dr = pd.DataFrame.from_dict(records, orient='index')
    dr.to_csv(res_dir + 'benchmark_rf_paramgrid.csv', index=None)

    model = best_model
    model.fit(Xtrain, ytrain)

    pred = model.predict(Xtest)
    r2 = r2_score(pred, ytest)

    fig, ax = plt.subplots(1,1)
    ax.plot(pred, ytest, 'o')
    ax.set_title(f'Test - R2 {r2:.4f}')
    ax.set_xlabel('Pred')
    ax.set_ylabel('Obs')
    fig.tight_layout()
    fig.savefig(res_dir + 'benchmark_pred_vs_true.png')

    ## Gaussian Mixture Model
    gm = GaussianMixture(n_components=2, random_state=0).fit(pred.reshape(-1, 1))
    groups = gm.predict(pred.reshape(-1, 1))

    do = pd.concat([cd.resp_drug_test.to_frame('drug'),
                cd.resp_ctrl_test.to_frame('staurosporine')],axis=1)
    do['pred_label'] = groups

    groups_avg = do.groupby('pred_label')['drug'].mean()
    if groups_avg[1] > groups_avg[0]:
        do['B+'] = 1 - do['pred_label']
    else:
        do['B+'] = do['pred_label']

    do.reset_index().to_csv(res_dir + 'benchmark_test_predictions.csv', index=None)


    dm = do.melt(id_vars=['B+', 'pred_label'])
    dm.variable = dm.variable.str.replace('drug', DRUG)
    dm.variable = dm.variable.str.replace('staurosporine', CONTROL_DRUG)

    ### interaction model
    
    fig, ax = plt.subplots(1,1, figsize=(4, 4))

    sns.boxplot(x = 'B+', y = 'value', hue='variable', data = dm,
               boxprops = {'alpha':0.7},
               showfliers=False,
               ax=ax)
    sns.stripplot(x = 'B+', y = 'value', hue='variable', data = dm,
                   palette='dark:gray', dodge=True, legend=False,
                  alpha=0.5,
               ax=ax)
    
    dm['b'] = dm['B+'].astype(bool)
    dm["variable"] = dm["variable"].astype("category")
    dm["variable"] = dm["variable"].cat.reorder_categories(
                                                            [CONTROL_DRUG,DRUG],
                                                            ordered=True
    )
    
    m = smf.ols("value ~ variable + b + variable:b", data=dm).fit()
    label = f'variable[T.{DRUG}]:b[T.True]'
    p_int = m.pvalues[label]

    ### reapeat only for DRUG and get difference between B+ and B-
    dm = dm[dm.variable == DRUG]
    m = smf.ols("value ~ b", data=dm).fit()
    fc = m.params['b[T.True]']
    p = m.pvalues['b[T.True]']
    
    ax.set_title(f'Multi - FC:{fc:.2F} p:{p:.2E}\nInteraction {p_int:.2E}')

    ax.set_xticklabels(['B-', 'B+'])
    ax.set_xlabel('')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res_dir + 'benchmark_interaction_test.png')

    res = {}
    res['test'] = p_int
    res = pd.DataFrame.from_dict(res, orient='index').reset_index()
    res.to_csv(res_dir + 'benchmark_intmodel_pvals.csv', index=None)


    ### feature importance
    coefs = pd.DataFrame(model.feature_importances_, index=Xtrain.columns,
                    columns = ['importance'])
    coefs = coefs.reset_index()
    coefs.columns = ['feature', 'importance']
    coefs.to_csv(res_dir + 'benchmark_feature_importance.csv', index=None)




    ### tumor indications
    cols = [i for i in cd.data_raw.columns if '_CAT' in i]
    dx = cd.data_raw[cols].reset_index().melt(id_vars = 'index')
    dx = dx[dx['value'] == 1]
    dx.columns = ['ModelID', 'Tumor', 'value']
    dx = pd.merge(do, dx, on = 'ModelID')
    dx.to_csv(res_dir + 'benchmark_tumor_indications_predictions.csv', index=None)

    d = pd.crosstab(dx['B+'], dx['Tumor'])
    fig, ax = plt.subplots(1,1, figsize=(4, 4), dpi = 300)
    d.T.plot(kind='barh', stacked=True, ax=ax)
    ax.set_xlabel('N cells')
    fig.tight_layout()
    fig.savefig(res_dir + 'benchmark_tumor_indications_predictions.png')

    
    print ('Finished Successfully')
    