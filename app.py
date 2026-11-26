import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import numpy as np
st.set_page_config(page_title='MedData IQ',page_icon='🧬',layout='wide')
st.title('🧬 MedData IQ')
st.caption('Healthcare data quality • Research readiness • Explainable anomaly screening')
st.info('Research prototype only. Use synthetic or de-identified data. Anomalies are not diagnoses.')
source=st.sidebar.radio('Dataset',['Synthetic demo','Upload CSV'])
if source=='Synthetic demo':
    df=pd.read_csv('sample.csv')
else:
    f=st.sidebar.file_uploader('Upload CSV',type=['csv'])
    if not f: st.stop()
    try: df=pd.read_csv(f)
    except Exception as e: st.error(str(e)); st.stop()
if df.empty: st.warning('Dataset is empty.'); st.stop()
keys=st.sidebar.multiselect('Unique record key',df.columns.tolist(),default=['sample_id'] if 'sample_id' in df else [])
missing=df.isna() | df.astype(str).apply(lambda x:x.str.strip().eq(''))
dup=df.duplicated(subset=keys or None,keep=False)
invalid=pd.Series(False,index=df.index)
if 'age' in df:
    age=pd.to_numeric(df.age,errors='coerce'); invalid=invalid | (age.isna() & ~missing.age) | age.lt(0) | age.gt(120)
flag=missing.any(axis=1)|dup|invalid
score=100*(1-flag.mean())
a,b,c,d=st.columns(4)
a.metric('Records',len(df)); b.metric('Rule-based quality',f'{score:.1f}%'); c.metric('Flagged rows',int(flag.sum())); d.metric('Duplicate group rows',int(dup.sum()))
quality,ml,export=st.tabs(['Quality audit','ML anomaly screening','Review & export'])
with quality:
    st.subheader('Data quality findings')
    st.bar_chart(pd.Series({'Missing rows':int(missing.any(axis=1).sum()),'Duplicate group rows':int(dup.sum()),'Invalid age rows':int(invalid.sum())}))
    st.caption('Issue categories may overlap. Quality score counts each flagged row once.')
    st.dataframe(pd.DataFrame({'column':df.columns,'missing':missing.sum().values,'dtype':df.dtypes.astype(str).values}),use_container_width=True)
    st.dataframe(df.loc[flag],use_container_width=True)
with ml:
    st.subheader('Unsupervised anomaly detection')
    numeric=df.select_dtypes(include='number').columns.tolist()
    features=st.multiselect('Numeric features (exclude identifiers)',numeric,default=[x for x in numeric if x.lower() not in ['id','sample_id','patient_id']])
    rate=st.slider('Expected anomaly fraction',0.01,0.20,0.05)
    if features:
        x=df.loc[~flag,features].replace([np.inf,-np.inf],np.nan).dropna()
        if len(x)>=10:
            model=IsolationForest(contamination=rate,random_state=42)
            pred=model.fit_predict(x)
            result=df.loc[x.index].copy(); result['anomaly_score']=-model.decision_function(x); result['flagged']=pred==-1
            st.metric('Statistical anomalies',int((pred==-1).sum()))
            st.dataframe(result.sort_values('anomaly_score',ascending=False),use_container_width=True)
            st.download_button('Download anomaly review',result.to_csv(index=False),'anomaly_review.csv')
            st.caption('Isolation Forest isolates unusual combinations of numeric values. Scores are relative, not medical risk probabilities. The selected fraction influences how many rows are flagged.')
        else: st.warning('At least 10 complete, rule-passing rows are needed.')
    else: st.warning('Select numeric features.')
with export:
    st.subheader('Research data handoff')
    audit=df.copy(); audit['qc_missing']=missing.any(axis=1); audit['qc_duplicate']=dup; audit['qc_invalid_age']=invalid
    st.write('Rule-passing rows are exported separately; suspicious records are retained for human review. No values are silently imputed.')
    st.download_button('Download rule-passing CSV',df.loc[~flag].to_csv(index=False),'rule_passing.csv')
    st.download_button('Download quarantined CSV',audit.loc[flag].to_csv(index=False),'quarantine.csv')
    st.download_button('Download full audit',audit.to_csv(index=False),'audit.csv')
