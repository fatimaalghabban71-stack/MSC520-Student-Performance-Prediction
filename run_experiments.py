# AI-assisted code from the executed MSC 520 notebook. See AI_ASSISTANCE.md.
# Run from the repository root: python run_experiments.py
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')


# Dataset loading, target definition and metadata
import pandas as pd
import numpy as np
import sklearn, sys, matplotlib, matplotlib.pyplot as plt
import hashlib, json
from pathlib import Path
from IPython.display import display
SEED = 42
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--data', type=Path, default=Path('data/student-por.csv'))
parser.add_argument('--output', type=Path, default=Path('runs/reproduction'))
args = parser.parse_args()
csv_path = args.data
root = args.output.resolve()
if root == Path('results').resolve() or Path('results').resolve() in root.parents:
    raise ValueError('Use a new run folder, not the archived results directory.')
root.mkdir(parents=True, exist_ok=False)
out = root / 'original_results'; out.mkdir()
df = pd.read_csv(csv_path, sep=None, engine='python')
assert len(df) == 649, f'Expected 649 records, found {len(df)}; verify the file.'
assert df['G3'].between(0, 20).all()
features = ['studytime', 'failures', 'traveltime', 'schoolsup', 'famsup', 'paid', 'activities', 'higher', 'internet']
assert set(features + ['G3', 'sex']).issubset(df.columns)
X = df[features].copy()
y = (df['G3'] < 10).astype(int)
print(df.shape, 'duplicate complete rows:', df.duplicated().sum())
display(X.isna().sum(), y.value_counts().rename(index={0:'not at risk',1:'at risk'}))
meta = {'seed': SEED, 'python':sys.version, 'pandas':pd.__version__, 'numpy':np.__version__, 'scikit-learn':sklearn.__version__, 'matplotlib':matplotlib.__version__, 'sha256':hashlib.sha256(csv_path.read_bytes()).hexdigest(), 'features':features, 'rows':len(df)}
(out/'run_metadata.json').write_text(json.dumps(meta, indent=2))

# Stratified split and preprocessing
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.base import clone
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
num = X.select_dtypes(include='number').columns.tolist()
cat = [c for c in features if c not in num]
pre = ColumnTransformer([('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num), ('category', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat)])
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
print('Development:',len(X_train),'Test:',len(X_test))

# E1: Model selection
specs = {
    'Dummy': (DummyClassifier(strategy='most_frequent'), {}),
    'Random Forest': (RandomForestClassifier(random_state=SEED, n_jobs=1), {'model__n_estimators':[100,200], 'model__max_depth':[4,None], 'model__class_weight':[None,'balanced']}),
    'MLP': (MLPClassifier(random_state=SEED, max_iter=800, early_stopping=True), {'model__hidden_layer_sizes':[(16,),(32,16)], 'model__alpha':[.001,.01]})
}
searches = {}; rows=[]
for name,(model,grid) in specs.items():
    pipe = Pipeline([('prep', clone(pre)), ('model', model)])
    search = GridSearchCV(pipe, grid, cv=cv, scoring='f1', n_jobs=1, refit=True, error_score='raise')
    search.fit(X_train,y_train)
    searches[name]=search
    rows.append({'model':name,'cv_f1':search.best_score_,'cv_f1_sd':search.cv_results_['std_test_score'][search.best_index_], 'best_parameters':str(search.best_params_)})
    pd.DataFrame(search.cv_results_).to_csv(out/(name.replace(' ','_')+'_cv.csv'),index=False)
cv_results=pd.DataFrame(rows)
display(cv_results)
cv_results.to_csv(out/'cv_summary.csv',index=False)

# E1: Independent test evaluation
rng = np.random.default_rng(SEED)
rows=[]; predictions={}
fig, axes=plt.subplots(1,3,figsize=(12,4))
for ax,(name,search) in zip(axes,searches.items()):
    pred=search.predict(X_test); prob=search.predict_proba(X_test)[:,1]
    predictions[name]=pred
    actual=y_test.to_numpy()
    idx=rng.integers(0,len(actual),size=(1000,len(actual)))
    boot=[f1_score(actual[i],pred[i],zero_division=0) for i in idx]
    low,high=np.quantile(boot,[.025,.975])
    rows.append({'model':name,'accuracy':accuracy_score(actual,pred),'precision':precision_score(actual,pred,zero_division=0),'recall':recall_score(actual,pred,zero_division=0),'f1':f1_score(actual,pred,zero_division=0),'auroc':roc_auc_score(actual,prob),'f1_ci_low':low,'f1_ci_high':high})
    ConfusionMatrixDisplay(confusion_matrix(actual,pred,labels=[0,1]),display_labels=['Not at risk','At risk']).plot(ax=ax,colorbar=False)
    ax.set_title(name)
fig.tight_layout(); fig.savefig(out/'confusion_matrices.png',dpi=180); plt.show()
results=pd.DataFrame(rows); display(results.round(3)); results.to_csv(out/'test_metrics.csv',index=False)
ax=results.set_index('model')[['accuracy','precision','recall','f1']].plot.bar(rot=0,ylim=(0,1),figsize=(8,4))
ax.figure.tight_layout(); ax.figure.savefig(out/'model_comparison.png',dpi=180); plt.show()

# E1: Descriptive fairness and error analysis
chosen=max(['Random Forest','MLP'],key=lambda name:searches[name].best_score_)
audit=pd.DataFrame({'actual':y_test,'predicted':predictions[chosen],'sex':df.loc[y_test.index,'sex']})
summary=[]
for group,g in audit.groupby('sex'):
    positive=int(g.actual.sum())
    summary.append({'group':group,'n':len(g),'at_risk_n':positive,'recall':recall_score(g.actual,g.predicted,zero_division=0) if positive else np.nan})
summary=pd.DataFrame(summary); display(summary); summary.to_csv(out/'group_recall.csv',index=False)
print('CV-selected model:',chosen)
print('False negatives:',int(((audit.actual==1)&(audit.predicted==0)).sum()))
print('False positives:',int(((audit.actual==0)&(audit.predicted==1)).sum()))

# Original notebook cell 17

# E2: Supplementary nested cross-validation
# Development data only; original test results preserved.

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

extra = root / 'supplementary_results'
extra.mkdir(exist_ok=True)

extended_specs = dict(specs)

extended_specs['Logistic Regression'] = (
    LogisticRegression(max_iter=2000, random_state=SEED),
    {
        'model__C': [0.01, 0.1, 1, 10],
        'model__class_weight': [None, 'balanced']
    }
)

outer_cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

inner_cv = StratifiedKFold(
    n_splits=3, shuffle=True, random_state=43
)

nested_rows = []

for name, (model, grid) in extended_specs.items():
    for fold, (tr, va) in enumerate(
        outer_cv.split(X_train, y_train), start=1
    ):
        pipe = Pipeline([
            ('prep', clone(pre)),
            ('model', clone(model))
        ])

        search = GridSearchCV(
            pipe, grid, cv=inner_cv,
            scoring='f1', n_jobs=1,
            error_score='raise'
        )

        search.fit(X_train.iloc[tr], y_train.iloc[tr])

        actual = y_train.iloc[va]
        pred = search.predict(X_train.iloc[va])
        prob = search.predict_proba(X_train.iloc[va])[:, 1]

        nested_rows.append({
            'model': name,
            'fold': fold,
            'accuracy': accuracy_score(actual, pred),
            'precision': precision_score(actual, pred, zero_division=0),
            'recall': recall_score(actual, pred, zero_division=0),
            'f1': f1_score(actual, pred, zero_division=0),
            'auroc': roc_auc_score(actual, prob),
            'average_precision': average_precision_score(actual, prob),
            'parameters': str(search.best_params_)
        })

        print(name, '- Fold', fold, 'completed')

nested_results = pd.DataFrame(nested_rows)

metrics = [
    'accuracy', 'precision', 'recall',
    'f1', 'auroc', 'average_precision'
]

nested_summary = nested_results.groupby('model')[metrics].agg(
    ['mean', 'std']
)

display(nested_summary.round(4))

nested_results.to_csv(
    extra / 'nested_cv_folds.csv', index=False
)

nested_summary.to_csv(
    extra / 'nested_cv_summary.csv'
)

print('Complete duplicate rows:', df.duplicated().sum())
print('Supplementary experiment completed.')


# Original notebook cell 18

# E3: Class weighting and decision threshold analysis
# Supplementary development-set analysis only.

threshold_rows = []

rf_model, rf_grid = specs['Random Forest']

for weighting in [None, 'balanced']:

    grid = dict(rf_grid)
    grid['model__class_weight'] = [weighting]

    oof_prob = np.zeros(len(y_train))

    for fold, (tr, va) in enumerate(
        outer_cv.split(X_train, y_train), start=1
    ):
        pipe = Pipeline([
            ('prep', clone(pre)),
            ('model', clone(rf_model))
        ])

        search = GridSearchCV(
            pipe,
            grid,
            cv=inner_cv,
            scoring='f1',
            n_jobs=1,
            error_score='raise'
        )

        search.fit(
            X_train.iloc[tr],
            y_train.iloc[tr]
        )

        oof_prob[va] = search.predict_proba(
            X_train.iloc[va]
        )[:, 1]

        print(weighting, '- Fold', fold, 'completed')

    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:

        pred = (oof_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train, pred, labels=[0, 1]
        ).ravel()

        threshold_rows.append({
            'class_weight': str(weighting),
            'threshold': threshold,
            'accuracy': accuracy_score(y_train, pred),
            'precision': precision_score(
                y_train, pred, zero_division=0
            ),
            'recall': recall_score(
                y_train, pred, zero_division=0
            ),
            'f1': f1_score(
                y_train, pred, zero_division=0
            ),
            'false_negatives': fn,
            'false_positives': fp,
            'true_positives': tp,
            'auroc': roc_auc_score(y_train, oof_prob)
        })

threshold_results = pd.DataFrame(threshold_rows)

display(threshold_results.round(4))

threshold_results.to_csv(
    extra / 'threshold_analysis.csv',
    index=False
)

fig, ax = plt.subplots(figsize=(9, 5))

for weight, group in threshold_results.groupby(
    'class_weight'
):
    ax.plot(
        group['threshold'],
        group['recall'],
        marker='o',
        label=f'Recall: {weight}'
    )
    ax.plot(
        group['threshold'],
        group['precision'],
        marker='s',
        linestyle='--',
        label=f'Precision: {weight}'
    )

ax.set_xlabel('Decision threshold')
ax.set_ylabel('Score')
ax.set_title('Precision-Recall Trade-off')
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    extra / 'threshold_tradeoff.png',
    dpi=300,
    bbox_inches='tight'
)
plt.show()

print('E3 completed successfully.')


# Original notebook cell 19

# E4: Permutation feature importance
# Evaluated on outer validation folds only.
# The original independent test set is not reused.

from sklearn.inspection import permutation_importance

importance_rows = []

rf_model, rf_grid = specs['Random Forest']

for fold, (tr, va) in enumerate(
    outer_cv.split(X_train, y_train), start=1
):
    pipe = Pipeline([
        ('prep', clone(pre)),
        ('model', clone(rf_model))
    ])

    search = GridSearchCV(
        pipe,
        rf_grid,
        cv=inner_cv,
        scoring='f1',
        n_jobs=1,
        error_score='raise'
    )

    search.fit(
        X_train.iloc[tr],
        y_train.iloc[tr]
    )

    importance = permutation_importance(
        search.best_estimator_,
        X_train.iloc[va],
        y_train.iloc[va],
        scoring='average_precision',
        n_repeats=20,
        random_state=SEED + fold,
        n_jobs=1
    )

    for feature, value in zip(
        X_train.columns,
        importance.importances_mean
    ):
        importance_rows.append({
            'fold': fold,
            'feature': feature,
            'importance': value
        })

    print('Feature importance - Fold', fold, 'completed')

importance_folds = pd.DataFrame(importance_rows)

importance_summary = (
    importance_folds
    .groupby('feature')['importance']
    .agg(['mean', 'std'])
    .sort_values('mean', ascending=False)
    .reset_index()
)

display(importance_summary.round(4))

importance_folds.to_csv(
    extra / 'feature_importance_folds.csv',
    index=False
)

importance_summary.to_csv(
    extra / 'feature_importance_summary.csv',
    index=False
)

plot_data = importance_summary.sort_values('mean')

fig, ax = plt.subplots(figsize=(10, 6))

ax.barh(
    plot_data['feature'],
    plot_data['mean'],
    xerr=plot_data['std'],
    color='steelblue',
    capsize=4
)

ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Decrease in average precision')
ax.set_ylabel('Predictor')
ax.set_title(
    'Random Forest: Permutation Feature Importance'
)
ax.grid(axis='x', alpha=0.25)

plt.tight_layout()

plt.savefig(
    extra / 'feature_importance.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print('E4 completed successfully.')


# Original notebook cell 20

# E5: Early versus later academic risk prediction
# Nested cross-validation on development data only.

scenarios = {
    'A - Early prediction': list(features),
    'B - With G1': list(features) + ['G1'],
    'C - With G1 and G2': list(features) + ['G1', 'G2']
}

scenario_rows = []

for scenario, columns in scenarios.items():

    X_scenario = df.loc[X_train.index, columns].copy()

    numeric_cols = X_scenario.select_dtypes(
        include='number'
    ).columns.tolist()

    categorical_cols = [
        c for c in columns if c not in numeric_cols
    ]

    scenario_pre = ColumnTransformer([
        ('numeric', Pipeline([
            ('impute', SimpleImputer(strategy='median')),
            ('scale', StandardScaler())
        ]), numeric_cols),

        ('categorical', Pipeline([
            ('impute', SimpleImputer(
                strategy='most_frequent'
            )),
            ('encode', OneHotEncoder(
                handle_unknown='ignore'
            ))
        ]), categorical_cols)
    ])

    for name in ['Random Forest', 'Logistic Regression']:

        model, grid = extended_specs[name]

        for fold, (tr, va) in enumerate(
            outer_cv.split(X_scenario, y_train),
            start=1
        ):

            pipe = Pipeline([
                ('prep', clone(scenario_pre)),
                ('model', clone(model))
            ])

            search = GridSearchCV(
                pipe,
                grid,
                cv=inner_cv,
                scoring='f1',
                n_jobs=1,
                error_score='raise'
            )

            search.fit(
                X_scenario.iloc[tr],
                y_train.iloc[tr]
            )

            actual = y_train.iloc[va]

            pred = search.predict(
                X_scenario.iloc[va]
            )

            prob = search.predict_proba(
                X_scenario.iloc[va]
            )[:, 1]

            scenario_rows.append({
                'scenario': scenario,
                'model': name,
                'features': len(columns),
                'fold': fold,
                'accuracy': accuracy_score(actual, pred),
                'precision': precision_score(
                    actual, pred, zero_division=0
                ),
                'recall': recall_score(
                    actual, pred, zero_division=0
                ),
                'f1': f1_score(
                    actual, pred, zero_division=0
                ),
                'auroc': roc_auc_score(actual, prob),
                'average_precision':
                    average_precision_score(actual, prob),
                'parameters': str(search.best_params_)
            })

            print(scenario, name, 'Fold', fold, 'completed')

scenario_results = pd.DataFrame(scenario_rows)

scenario_summary = scenario_results.groupby(
    ['scenario', 'model']
)[[
    'accuracy', 'precision', 'recall',
    'f1', 'auroc', 'average_precision'
]].agg(['mean', 'std'])

display(scenario_summary.round(4))

scenario_results.to_csv(
    extra / 'prediction_scenario_folds.csv',
    index=False
)

scenario_summary.to_csv(
    extra / 'prediction_scenario_summary.csv'
)

plot_data = scenario_results.groupby(
    ['scenario', 'model']
)['f1'].mean().unstack()

ax = plot_data.plot(
    kind='bar',
    figsize=(11, 6),
    rot=0
)

ax.set_ylabel('Mean F1-score')
ax.set_xlabel('Prediction scenario')
ax.set_title('Early versus Later Academic Risk Prediction')
ax.set_ylim(0, 1.05)
ax.legend(title='Model')
ax.grid(axis='y', alpha=0.25)

plt.tight_layout()

plt.savefig(
    extra / 'prediction_scenario_comparison.png',
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print('E5 completed successfully.')


# E6: exploratory feature-set sensitivity (development data only)
feature_sets = {
    'A: original nine': list(features),
    'B: wider educational/demographic': list(features) + ['age','school','Medu','Fedu','nursery','reason'],
    'C: all non-grade candidates': [c for c in df.columns if c not in ['G1','G2','G3','absences','sex']]
}
e6_rows = []
for scenario, cols in feature_sets.items():
    xs = df.loc[X_train.index, cols].copy()
    nc = xs.select_dtypes(include='number').columns.tolist()
    cc = [c for c in cols if c not in nc]
    prep = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), nc),
        ('categorical', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cc)
    ])
    for name in ['Random Forest','Logistic Regression']:
        model, grid = extended_specs[name]
        for fold, (tr, va) in enumerate(outer_cv.split(xs,y_train),1):
            search = GridSearchCV(Pipeline([('prep',clone(prep)),('model',clone(model))]),grid,cv=inner_cv,scoring='f1',n_jobs=1,error_score='raise')
            search.fit(xs.iloc[tr],y_train.iloc[tr])
            actual = y_train.iloc[va]; pred = search.predict(xs.iloc[va]); prob = search.predict_proba(xs.iloc[va])[:,1]
            e6_rows.append(dict(scenario=scenario,model=name,features=len(cols),fold=fold,accuracy=accuracy_score(actual,pred),precision=precision_score(actual,pred,zero_division=0),recall=recall_score(actual,pred,zero_division=0),f1=f1_score(actual,pred,zero_division=0),auroc=roc_auc_score(actual,prob),average_precision=average_precision_score(actual,prob),parameters=str(search.best_params_)))
            print('E6',scenario,name,fold,flush=True)
e6=pd.DataFrame(e6_rows)
e6.to_csv(extra/'feature_set_folds.csv',index=False)
e6summary=e6.groupby(['scenario','model'])[metrics].agg(['mean','std'])
e6summary.to_csv(extra/'feature_set_summary.csv')
(extra/'feature_sets.json').write_text(json.dumps(feature_sets,indent=2))
print(e6summary.round(4).to_string())
ax=e6.groupby(['scenario','model'])['f1'].mean().unstack().plot.bar(figsize=(10,5),rot=0,ylim=(0,1),color=['#497e9e','#cc9253'])
ax.set_ylabel('Mean outer-fold F1'); ax.set_xlabel('Feature set'); ax.set_title('E6: Feature-set sensitivity (development only)'); ax.figure.tight_layout(); ax.figure.savefig(extra/'feature_set_comparison.png',dpi=220); plt.close('all')
print('E6 completed successfully.')
