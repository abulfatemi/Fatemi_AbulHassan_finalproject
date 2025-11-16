
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline
import seaborn as sns

from sklearn.model_selection import GridSearchCV,StratifiedKFold,train_test_split
from sklearn.metrics import confusion_matrix,roc_auc_score,roc_curve,brier_score_loss,auc
from sklearn.metrics import roc_auc_score,roc_curve
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from keras.models import Sequential
from keras.layers import Dense,LSTM,Dropout
from keras.optimizers import Adam

from sklearn.metrics import roc_auc_score

"""#Loading and Preprocessing data"""

import pandas as pd
data=pd.read_csv('Credit_card.csv')
labels=pd.read_csv('Credit_card_label.csv')
final_data=pd.merge(left=data,right=labels, on='Ind_ID')
#print(final_data.head())
#print('\n')
#print(f'The shape of data is {final_data.shape}')
#print('\n')
#print(final_data.info())

"""## Dropping Unnecessary columns"""

final_data.drop(['Ind_ID','GENDER','Mobile_phone','Phone','Work_Phone','EMAIL_ID','Type_Occupation'],axis=1,inplace=True)

#print(final_data.isnull().sum())

final_data.dropna(axis=0,inplace=True)

final_data['Age'] = (abs(final_data['Birthday_count'] / 365)).astype(int)
final_data.drop(['Birthday_count'],axis=1,inplace=True)

for col in final_data.columns:
    if final_data[col].dtypes==object:
        #print(col)
        #print(final_data[col].unique())
        #print(final_data[col].nunique())
        pass

"""# Using Numpy and One Hot Encoder to convert Categorical features into Numerical"""

# I used numpy to convert binary cat features into numerical

final_data['Marital_status']=np.where(final_data['Marital_status'].astype(str).isin( ['Married','Civil marriage']),1,0)
final_data['Car_Owner'] = np.where(final_data['Car_Owner'].astype(str) == 'Y', 1, 0)
final_data['Propert_Owner'] = np.where(final_data['Propert_Owner'].astype(str) == 'Y', 1, 0)

cat_features=[col for col in final_data.columns if final_data[col].dtype=='object']
num_features=[col for col in final_data.columns if col not in cat_features and col!='label']


encod = ColumnTransformer(
    [('cat_encoder', OneHotEncoder(drop='first', sparse_output=False), cat_features)],
    remainder='passthrough'
)

x=final_data.drop('label',axis=1)
y=final_data['label']
X_final1=encod.fit_transform(x)
new_cat_features = []
if cat_features:
    for i, col in enumerate(cat_features):

        vals = encod.named_transformers_['cat_encoder'].categories_[i][1:]
        for v in vals:
            new_cat_features.append(f"{col}_{v}")
final_feature_names = new_cat_features + num_features


X_final = pd.DataFrame(X_final1, columns=final_feature_names, index=x.index)

#print("Final encoded shape:", X_final.shape)
X_final.head()

"""#Data Visualisation

## Bar Plot for Imbalanced Dataset
"""

u=y.value_counts()

plt.figure(figsize=(5,5))
bars=plt.bar(u.index,u.values)

for bar, count in zip(bars, u.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{count}', ha='center', va='bottom', fontsize=12)
plt.xlabel('Target Variable')
plt.ylabel('Frequency')
plt.xticks([0, 1], ['0', '1'])
plt.title('Distribution of Target Variable')
plt.ylim(0,1600)
plt.show()
#print(u)

"""## Correlation Matrix to compare features

"""

corr_matrix=X_final.corr()
fig, axis = plt.subplots(figsize=(10, 10))

#sns.heatmap(corr_matrix, annot=True, linewidths=.6, fmt='.1f', ax=axis)
#plt.show()

"""### Removing features that are highly correlated"""

# I dropped them because they were highly corelated more than 0.9
X_final.drop(['CHILDREN','Type_Income_Pensioner'],axis=1,inplace=True, errors='ignore')

"""# Running Grid search to get best parameters of models

## For SVM
"""

my_cv=StratifiedKFold(n_splits=5,random_state=42,shuffle=True)

support_model = Pipeline([
    ('scaler', StandardScaler()),
    ('support', SVC(class_weight='balanced'))

])


support_hyper_parameters = {
    'support__C': [0.1, 1, 15],
    'support__kernel': ['linear', 'rbf'],
    'support__gamma': ['scale', 'auto']

}


grid_support = GridSearchCV(
    support_model,

    support_hyper_parameters,
    cv=my_cv,
    scoring='f1',
    n_jobs=-1)
grid_support.fit(X_final, y)



print("Best SVM params:", grid_support.best_params_)

"""## For Logistic Regression"""

logistic_model = Pipeline([
    ('scaler', StandardScaler()),
    ('logistic', LogisticRegression(class_weight='balanced', max_iter=1000))
])


logistic_hyper_parameters = {
    'logistic__C': [0.1, 0.6, 12],
    'logistic__penalty': ['l2','l1'],
    'logistic__solver': ['lbfgs']

}


grid_logistic=GridSearchCV(
    logistic_model,
    logistic_hyper_parameters,
    cv=my_cv,

    scoring='f1',
    n_jobs=-1)


grid_logistic.fit(X_final, y)


print("Best Logistic Regression params:", grid_logistic.best_params_)

"""## For Random Forest"""

rf = RandomForestClassifier(class_weight="balanced", random_state=42)

rf_params = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5]
}

grid_rf = GridSearchCV(
    rf,
    rf_params,
    scoring="f1",
    cv=my_cv,
    n_jobs=-1
)

grid_rf.fit(X_final, y)

print("Best Random Forest parameters:", grid_rf.best_params_)

"""# Function to calculate all metrics required"""

def all_metrics(cm_matrix,y_pred,y_prob,y):
        tn=cm_matrix[0,0]
        fp=cm_matrix[0,1]
        fn=cm_matrix[1,0]
        tp = cm_matrix[1,1]
        y_prob_mean=np.mean(y_prob)
        squared_errors=(y_prob-y_pred)**2
        squared_mean_error=(y_prob-y_prob_mean)**2

        accuracy=round((tp+tn)/(tp+tn+fp+fn),2)
        precision=round(tp/(tp+fp+1e-8),2)
        recall=round(tp/(tp+fn+1e-8),2)
        f1=round(((2*precision*recall)/(precision+recall+1e-8)),2)
        error_rate= round((fp+fn)/(fp+tp+fn+tn),2)
        balanced_accuracy=round((0.5*((tp/(tp+fn)) + (tn/(tn+fp)))),2)
        true_skill_statistics= round(((tp/(tp+fn))-(fp/(fp+tn))),2)
        heidke_skill_score=round(((2*((tp*tn)-(fp*fn)))/(((tp+fn)*(fn+tn))+((tp+fp)*(fp+tn)))),2)
        brier_score=round(np.mean(squared_errors),2)
        brier_skill_score=round((brier_score)/(np.mean(squared_mean_error)),2)
        true_positive_rate=round((tp/(tp+fn+1e-8)),2)
        true_negative_rate=round((tn/(tn+fp)),2)
        false_positive_rate=round((fp/(tn+fp)),2)
        false_negative_rate=round((fn/(tp+fn+1e-8)),2)
        auc_score=roc_auc_score(y,y_prob)

        return {
        'TP': tp,
        'FP': fp,
        'TN': tn, 'FN': fn,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
        'ErrorRate': error_rate,
        'BalancedAcc': balanced_accuracy,
        'TSS': true_skill_statistics,
        'HSS': heidke_skill_score,
        'Brier': brier_score,
        'BrierSkill': brier_skill_score,
        'TPR': true_positive_rate,
        'TNR': true_negative_rate,
        'FPR': false_positive_rate,
        'FNR': false_negative_rate,
        'AUC':auc_score
    }

"""# Using 10-FOLD stratified cross validation to compare different models"""

best_support=SVC(C=15,gamma='auto',kernel='rbf',class_weight='balanced',probability=True)
best_logistic=LogisticRegression(class_weight='balanced',C=0.1,penalty='l2',solver='lbfgs')



best_random_forest=RandomForestClassifier(class_weight='balanced', random_state=42,max_depth=None,min_samples_split=2,n_estimators=100)


models = {
    'SVM': best_support,
    'Logistic Regression': best_logistic,
    'Random Forest': best_random_forest,


}



fold_dataframes = {}
all_fold_results = []

roc_data = {
    'SVM': {'y_true_all': [], 'y_prob_all': [],'y_pred_all':[]},
    'Logistic Regression': {'y_true_all': [], 'y_prob_all': [],'y_pred_all':[]},
    'Random Forest': {'y_true_all': [], 'y_prob_all': [],'y_pred_all':[]},
    'LSTM': {'y_true_all': [], 'y_prob_all': [],'y_pred_all':[]}
}






my_cv2=StratifiedKFold(n_splits=10,shuffle=True, random_state=42)


for fold, (train_index, test_index) in enumerate(my_cv2.split(X_final, y)):
    fold_results = []
    X_train, X_test = X_final.iloc[train_index], X_final.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    for name,model in models.items():
      model.fit(X_train_s,y_train)
      y_pred=model.predict(X_test_s)
      y_prob=model.predict_proba(X_test_s)
      y_prob=y_prob[:,1]
      cm=confusion_matrix(y_test,y_pred)
      all_metrics_dict= all_metrics(cm,y_pred,y_prob,y_test)
      all_metrics_dict['Model']=name
      all_metrics_dict['Fold']=fold


      fold_results.append(all_metrics_dict)
      all_fold_results.append(all_metrics_dict)

      roc_data[name]['y_true_all'].extend(y_test)
      roc_data[name]['y_prob_all'].extend(y_prob)

      roc_data[name]['y_pred_all'].extend(y_pred)


      print(f'Fold {fold} done for {name}')




    X_train_3 = np.expand_dims(X_train_s, axis=2)
    X_test_3 = np.expand_dims(X_test_s, axis=2)



    input_shape = (X_train_3.shape[1], X_train_3.shape[2])
    model_lstm = Sequential([
        LSTM(64, input_shape=input_shape, return_sequences=False),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    mask=y_train
    model_lstm.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

    j=np.array(y_train)
    weights=np.where(j==1,4,1)

    model_lstm.fit(X_train_3, y_train, epochs=15, batch_size=32, verbose=0,sample_weight=weights)
    y_prob = model_lstm.predict(X_test_3).ravel()
    y_pred = (y_prob > 0.5).astype(int)



    cm = confusion_matrix(y_test, y_pred)
    lstm_metrics = all_metrics(cm, y_pred, y_prob, y_test)
    lstm_metrics['Model'] = 'LSTM'
    lstm_metrics['Fold'] = fold

    fold_results.append(lstm_metrics)
    all_fold_results.append(lstm_metrics)
    roc_data['LSTM']['y_prob_all'].extend(y_prob)

    roc_data['LSTM']['y_true_all'].extend(y_test)
    roc_data['LSTM']['y_pred_all'].extend(y_pred)


    print(f'Fold {fold} done for LSTM model')



    df_fold = pd.DataFrame(fold_results)

    fold_dataframes[f"Fold_{fold}"] = df_fold


    print(f"\nDataFrame for Fold {fold}:")
    df_fold.set_index('Model', inplace=True)
    print(df_fold)

"""# Average Result for all Models"""

last_df = pd.DataFrame(all_fold_results)
avg_df = last_df.groupby('Model').mean(numeric_only=True).reset_index()
avg_df.set_index('Model',inplace=True)
avg_df.drop('Fold',axis=1,inplace=True)
print('Average Result for all metrics for all models')
print('\n')
print(avg_df)

"""# Plotting ROC Curve"""

for name, data in roc_data.items():
    y_true = np.array(data['y_true_all'])
    y_prob = np.array(data['y_prob_all'])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(10,10))
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0,1], color='orange', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{name} ROC Curve')
    plt.legend(loc='lower right')
    plt.show()

"""# Plotting Confusion Matrix"""

for i in roc_data.keys():
    y_true = np.array(roc_data[i]['y_true_all'])
    y_pred = np.array(roc_data[i]['y_pred_all'])
    cm=confusion_matrix(y_true,y_pred)
    sns.heatmap(cm,annot=True,fmt='d')
    plt.title(f'Confusion Matrix for {i}')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()