# MedData IQ
A healthcare research data quality prototype using Python, Streamlit and unsupervised machine learning. Built with AI coding assistance.

## Run locally
```sh
pip install -r requirements.txt
streamlit run app.py
```
## Workflow
CSV ingestion → missing/duplicate/age validity checks → quarantine and rule-passing export → optional Isolation Forest screening of complete rule-passing rows → human review.

The bundled dataset is synthetic. The quality score is 100 × (1 − fraction of rows flagged by deterministic rules). Duplicate groups are quarantined in full rather than arbitrarily choosing a record. Isolation Forest flags unusual numeric combinations, not medical conditions. It does not automatically remove records. No clinical validation or production security is claimed. Only use synthetic or de-identified data. The app does not call an external AI API. Uploaded data is processed on the Streamlit host.

## Deploy
Upload the files to a public GitHub repository. On Streamlit Community Cloud, choose the repository, main branch and `app.py` as entry point.

## Live Application

Try MedData IQ directly in your browser:

[Launch MedData IQ](https://meddata-iq.streamlit.app)

Select **Synthetic demo** in the sidebar to explore the application without uploading a dataset. No installation is required.
