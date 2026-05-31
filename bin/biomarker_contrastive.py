#! /usr/bin/env python

import pandas as pd
import numpy as np
import os
import random
import sys
import itertools
from collections import defaultdict


from scipy import stats
import statsmodels.formula.api as smf

import matplotlib.pylab as plt
import seaborn as sns
sns.set_style('white')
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

from sklearn import preprocessing, model_selection
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_curve, confusion_matrix

import biomarker_contrastive.model as mymodel
import biomarker_contrastive.data_utils as du

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import argparse

seed = 2025
os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Deterministic algorithms (throws if an op is non-deterministic)
torch.use_deterministic_algorithms(True)

# cuDNN & TF32 controls
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def interaction_b_plus_treatment_type(DRUG, CONTROL_DRUG, do_train, do_tune, do_test):
    fig, axs = plt.subplots(1,3, figsize=(8, 4))

    
    hue_order = [DRUG, CONTROL_DRUG]
    palette = {CONTROL_DRUG: my_cmap.colors[1], DRUG:my_cmap.colors[0]}

    res = {}
    i = 0
    for dx, label in zip([do_train, do_tune, do_test],
                         ['train', 'tune', 'test']):
    
        ax = axs[i]
        dx = dx.copy()
        dx.variable = dx.variable.str.replace('drug', DRUG)
        dx.variable = dx.variable.str.replace('staurosporine', CONTROL_DRUG)

        sns.boxplot(x = 'B+', y = 'value', hue='variable', data = dx,
                   boxprops = {'alpha':0.7},
                   showfliers=False,
                   ax=ax, hue_order = hue_order, palette=palette)
        sns.stripplot(x = 'B+', y = 'value', hue='variable', data = dx,
                       palette='dark:gray', hue_order=hue_order,
                      dodge=True, legend=False,
                      alpha=0.5,
                   ax=ax)
    
        dx['b'] = dx['B+'].astype(bool)
        dx["variable"] = dx["variable"].astype("category")
        dx["variable"] = dx["variable"].cat.reorder_categories(
                                                        [CONTROL_DRUG,DRUG],
                                                        ordered=True
        )
        
        m = smf.ols("value ~ variable + b + variable:b", data=dx).fit()
        coef = f'variable[T.{DRUG}]:b[T.True]'
        p_int = m.pvalues[coef]
        res[label] = p_int
        
        ax.set_title(f'{label}\nInteraction B:Treatment: {p_int:.2E}',
                    fontsize=8)
        ax.set_ylabel('LN_IC50')
        i += 1
        ax.legend(fontsize=8)
    fig.suptitle(DRUG)
    fig.tight_layout()


    test_only, ax = plt.subplots(1,1,figsize=(4,4))


    dx = do_test.copy()
    dx['b'] = dx['B+'].astype(bool)
    dx.variable = dx.variable.str.replace('drug', DRUG)
    dx.variable = dx.variable.str.replace('staurosporine', CONTROL_DRUG)
    
    sns.boxplot(x = 'B+', y = 'value', hue='variable', data = dx,
           boxprops = {'alpha':0.7},
           showfliers=False,
           ax=ax, hue_order = hue_order, palette=palette)
    sns.stripplot(x = 'B+', y = 'value', hue='variable', data = dx,
                  dodge=True, legend=False,
                  alpha=0.5, ax=ax, palette='dark:gray', hue_order=hue_order)
    p_int = res['test']

    ### reapeat only for DRUG and get difference between B+ and B-
    dx = dx[dx.variable == DRUG]
    m = smf.ols("value ~ b", data=dx).fit()
    fc = m.params['b[T.True]']
    p = m.pvalues['b[T.True]']
    
    ax.set_title(f'CL - FC:{fc:.2F} p:{p:.2E}\nInteraction {p_int:.2E}')
    ax.set_ylabel('LN_IC50')
    ax.legend(fontsize=8)
    ax.set_xticklabels(['B-', 'B+'])
    ax.set_xlabel('')
    
    test_only.tight_layout()


    
    res = pd.DataFrame.from_dict(res, orient='index').reset_index()

    return (fig, test_only, res)

    
def subset_cancer_genes(cancer_genes, features):
    new_features = []
    for f in features:
        if f[-4:] == '_CAT':
            new_features.append(f)
        elif f.split('_')[0] in cancer_genes:
            new_features.append(f)
    return (new_features)

def fig_to_array(fig):
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[..., :3]  # drop alpha channel

### to redirect print to log file
class StreamToLogger:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level

    def write(self, message):
        message = message.strip()
        if message:
            self.logger.log(self.level, message)

    def flush(self):
        pass



if __name__ == '__main__':


    parser = argparse.ArgumentParser()
    parser.add_argument('--drug', required=True, dest='drug', action = 'store', type=str, help = 'Drug')
    parser.add_argument('--control', required=True, dest='control', action = 'store', type=str, help = 'Control')
    parser.add_argument('--outdir', dest='outdir', action='store', type=str, help = 'Outdir', default='output')
    parser.add_argument('--features', required=True, dest='features', action = 'store', type = str, help = 'Feature Matrix')
    parser.add_argument('--response', required=True, dest='response', action = 'store', type = str, help = 'Drug Response Data')
    parser.add_argument('--nepochs', dest = 'epochs', action = 'store', type=int, help = 'N Epochs', default=500)
    parser.add_argument('--oncokb', dest = 'oncokbfile', action = 'store', type=str, help = 'OncoKB genes')
    parser.add_argument('--lr', dest = 'lr', action = 'store', type = float, help = 'Learning Rate', default=7e-6)
    

    if len(sys.argv) <= 1:
        parser.print_help()
        sys.exit(1)
    else:
        args = parser.parse_args()
                        

    
    DRUG = args.drug
    CONTROL_DRUG = args.control
    LR = args.lr
    NPOCHS = args.epochs
    OUTDIR = os.path.abspath(args.outdir) + '/'
    features = args.features
    responses = args.response
    oncokb_file = args.oncokbfile
    
    

    res_dir = OUTDIR + f'{DRUG}_{CONTROL_DRUG}/'

    if not os.path.exists(res_dir):
        print (f'Creating outdir: {res_dir}')
        os.makedirs(res_dir)
    else:
        print (f'Outir exists: {res_dir}')

    logging.basicConfig(
        filename= res_dir + f"get_predictions.log",   # log file name
        level=logging.INFO,
        filemode = "w",
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    sys.stdout = StreamToLogger(logging.getLogger(), logging.INFO)
    sys.stderr = StreamToLogger(logging.getLogger(), logging.ERROR)
    

    cd = du.CellDrugData()
    
    MUTPREV = 10

    logging.info(f'Drug: {DRUG}\nControl: {CONTROL_DRUG}')
    logging.info(f'LR: {LR:.2E}\nMut Prevalence: {MUTPREV}')

    
    oncokb = pd.read_csv(oncokb_file,
                     sep = '\t')
    
    cd.load_features(features)
    cd.feature_preprocessing(mut_prev_tr = MUTPREV)
    cd.load_responses(responses)
    cd.get_response_data(drug = DRUG, ctrl = CONTROL_DRUG)
    cd.split_dataset(train_size = 0.50, tune_size = 0.25, test_size = 0.25)

    cd.mi_feature_selection(excluded_types = ['_CAT'], perc_threshold = 0)


    trs, tus, tes = cd.df_train.shape[0], cd.df_tune.shape[0], cd.df_test.shape[0]
    logging.info(f'Sizes of Train, Tune, Test: {trs}, {tus}, {tes}')

    n_features = len(cd.selected_features)
    logging.info(f'N Features: {n_features}')

    

    (
        Xtrain, 
        Xtune,
        Xtest,
        resp_dr_train,
        resp_dr_tune,
        resp_dr_test,
        resp_ct_train,
        resp_ct_tune,
        resp_ct_test,
    ) = cd.get_tensor_objs()

    ############################
    # 
    #    Contrastive Learning
    #
    ############################

    ens = mymodel.DeepEnsemble(n_features=Xtrain.shape[1], 
                           n_members=20)

    opts = [
        torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-2)
        for m in ens.members
    ]
    
    train_batch = (Xtrain, resp_dr_train, resp_ct_train)
    test_batch = (Xtest, resp_dr_test, resp_ct_test)
    tune_batch = (Xtune, resp_dr_tune, resp_ct_tune)

    res = mymodel.training_loop(
        ens,
        train_batch,
        opts,
        tune_batch,
        loss_fn = mymodel.contrastive_loss,
        patience = 5,
        min_delta = 0,
        max_epochs = NPOCHS,
        early_stop=True,
        verbose = True,
        max_gap_ratio = None,
        gap_patience = None,
    )

    d = pd.concat(res['delta_values'])
    d.columns = ['model', 'delta_ctrl', 'delta_drug', 'epoch']
    d = d.melt(id_vars = ['model', 'epoch'])
    
    d_train = pd.DataFrame(np.vstack(res['log_values_train']))
    d_eval = pd.DataFrame(np.vstack(res['log_values_tune']))
    d1 = d_train.reset_index().melt(id_vars='index')
    d1['set'] = 'train'
    d2 = d_eval.reset_index().melt(id_vars='index')
    d2['set'] = 'tune'
    
    l = pd.concat([d1,d2])

    tune_losses = res['log_values_tune'][-1]
    k = 5
    n_members = 20
    best_indices = sorted(range(n_members), key=lambda i: tune_losses[i])[:k]
    best_indices_info = ', '.join(list(map(str, best_indices)))
    best_models  = [ens.members[i] for i in best_indices]
    logging.info(f'Best indices: {best_indices_info}')


    fig, ax = plt.subplots(1,1, figsize=(5, 4))
    sns.lineplot(x = 'index', y = 'value', hue='variable', style='set', data = l, ax=ax)
    ax.set_title(f'LR:{LR:.2E}\nBest: {best_indices_info}')
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    
    fig.tight_layout()
    fig.savefig(res_dir + 'loss_curves.png')
    
    loss_curve_figure = fig

    try:
    
        probs_train, y_train, do_train = mymodel.get_predictions(
            Xtrain,
            ens,
            best_indices,
            cd.resp_drug_train,
            cd.resp_ctrl_train)
    
        do_train.to_csv(res_dir + 'cl_train_predictions.csv', index=None)

    except:
        print ('Issue with CL Training!')
        sys.exit()

    
    probs_tune, y_tune, do_tune = mymodel.get_predictions(
        Xtune,
        ens,
        best_indices,
        cd.resp_drug_tune,
        cd.resp_ctrl_tune)

    do_tune.to_csv(res_dir + 'cl_tune_predictions.csv', index=None)

    probs_test, y_test, do_test = mymodel.get_predictions(
        Xtest,
        ens,
        best_indices,
         cd.resp_drug_test,
        cd.resp_ctrl_test)

    do_test.to_csv(res_dir + 'cl_test_predictions.csv', index = None)


    interaction_model_figure, interaction_model_figure_test, res = (
        interaction_b_plus_treatment_type(
            DRUG, 
            CONTROL_DRUG,
            do_train,
            do_tune,
            do_test
        )
    )
    res.to_csv(res_dir + 'cl_intmodel_pvals.csv', index=None)
    interaction_model_figure.savefig(res_dir + 'cl_interaction_allsets.png')
    interaction_model_figure_test.savefig(res_dir + 'cl_interaction_test.png')

    ############################
    # 
    #    Random Forest
    #
    ############################


    ## subset features
    cancer_genes = oncokb['Hugo Symbol'].dropna().to_list()
    new_features = subset_cancer_genes(cancer_genes, cd.selected_features)
    cd.selected_features = new_features


    (
        Xtrain, 
        Xtune,
        Xtest,
        resp_dr_train,
        resp_dr_tune,
        resp_dr_test,
        resp_ct_train,
        resp_ct_tune,
        resp_ct_test,
    ) = cd.get_tensor_objs()
    Xtrain.shape
    

    ### hyperparameter optimization
    param_grid = {
        "criterion": ["entropy"],
        "max_depth": [3, 5, 10],
        "min_samples_leaf": [1, 2, 4, 5, 10, 20],
    }

    best_score = -float("inf")
    best_params = None
    best_model = None
    
    records = defaultdict(dict)
    
    i = 0
    for criterion in param_grid["criterion"]:
        for max_depth in param_grid["max_depth"]:
            for min_samples_leaf in param_grid["min_samples_leaf"]:
    
                # DecisionTreeClassifier
                clf = RandomForestClassifier(
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42
                )
    
                # Train on TRAIN set
                clf.fit(Xtrain, y_train)
    
                # Evaluate on TUNE set
                y_pred = clf.predict(Xtune)
                score = roc_auc_score(y_tune, y_pred)
    
                print(f"{criterion}, depth={max_depth}, leaf={min_samples_leaf}, score={score:.4f}")
    
    
                records[i]['criterion'] = criterion
                records[i]['max_depth'] = max_depth
                records[i]['min_samples_leaf'] = min_samples_leaf
                records[i]['score'] = score
                i+=1
                
                # Track best
                if score > best_score:
                    best_score = score
                    best_params = (criterion, max_depth, min_samples_leaf)
                    best_model = clf
                    
    
    dr = pd.DataFrame.from_dict(records, orient='index')
    dr.to_csv(res_dir + 'cl_rf_paramgrid.csv', index=None)
    
    
    #### feature importance
    clf = best_model
    fis = pd.DataFrame(clf.feature_importances_, index=cd.selected_features,
                  columns = ['importance'])
    fis = fis.sort_values(by = 'importance', ascending=False)
    d = fis.reset_index()
    d.columns = ['feature', 'importance']
    d.to_csv(res_dir + 'cl_feature_importance.csv', index=None)


    #### Classification performance
    y_pred = clf.predict(Xtest)
    score = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_pred)
    logging.info (f'RF - Test set:\nAccuracy: {score:.4f}\nROC AUC:{roc:.4f}')
    
    fig, ax = plt.subplots(figsize=(4, 2))
    ax.axis('off')
    
    text = (
        f"Test set\n"
        f"Accuracy: {score:.4f}\n"
        f"ROC AUC: {roc:.4f}"
    )
    
    ax.text(
        0.5, 0.5,
        text,
        ha='center',
        va='center',
        fontsize=12
    )
    
    fig.tight_layout()
    
    dtc_performance = fig
    dtc_performance.savefig(res_dir + 'cl_rf_performance.png')


    ### top features
    fig, ax = plt.subplots(1,1, figsize=(4, 5))
    fis.head(n=20).plot(kind='barh', legend=False,ax=ax)
    
    ax.set_title('Top 20 Features')
    ax.set_xlabel('Importance')
    fig.tight_layout()
    fig.savefig(res_dir + 'cl_top_features.png')
    
    features_figue = fig

    #### tumor indications
    dt = cd.df_test
    cols = [i for i in dt.columns if '_CAT' in i]
    dt = dt[cols].copy()
    dt['b_plus'] = y_test
    dt = dt.reset_index().melt(id_vars = ['index', 'b_plus'])
    dt = dt[dt.value == 1]
    dt['variable'] = dt['variable'].apply(lambda x:x[:-4])
    dt.to_csv(res_dir + 'cl_tumor_indications_predictions.csv', index=None)

    fig, ax = plt.subplots(1,1, figsize=(4, 4), dpi = 300)
    pd.crosstab(dt.b_plus, dt.variable).T.plot(kind='barh',
                                              stacked=True,
                                              ax=ax)
    ax.set_xlabel('N cells')
    fig.tight_layout()
    fig.savefig(res_dir + 'cl_tumor_indications_predictions.png')
    tumor_indications = fig
    

    
    #### final figure
    fig_list = [loss_curve_figure,
            interaction_model_figure,
            features_figue, tumor_indications]  # your existing figures

    ncols = 2
    nrows = int(np.ceil(len(fig_list) / ncols))
    
    big_fig, axes = plt.subplots(nrows, ncols, figsize=(8*ncols, 6*nrows))
    axes = np.atleast_2d(axes)
    
    for ax, fig in zip(axes.flat, fig_list):
        img = fig_to_array(fig)
        ax.imshow(img)
        ax.axis("off")
    
    # Hide unused axes
    for ax in axes.flat[len(fig_list):]:
        ax.axis("off")
    
    big_fig.suptitle(DRUG, fontsize=20)
    big_fig.tight_layout()
    big_fig.savefig(res_dir + "cl_assembled_figure.png", dpi=300, bbox_inches="tight")



    logging.info('FINISHED SUCCESSFULLY!')