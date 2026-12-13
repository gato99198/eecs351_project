# MRI viewer

Run from this folder:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app_clinical.py
```

Choose **Load RHUH-GBM Cohort Patient Sample** for the included RHUH-0001, 0006 and 0012 T1ce scans. Each patient has three visits and expert masks. The upload option accepts additional 3D NIfTI scans and masks.

The app aligns an earlier scan to recurrence using a 3D rigid transform and mutual information. It displays slices, Gaussian smoothing, FFT spectra, differences and mask volumes. Choose **Technical view** for the measurements or **Simple view** for a shorter explanation.

The app uses different preprocessing and NCC regions from the batch analysis. Its values may vary between fresh runs because registration sampling is not seeded. Prior mask volumes are measured after resampling, so field-of-view clipping can affect them. The cohort volume tables use the original masks.

The thresholds are project-specific checks. The app does not segment tumors or make clinical assessments.

Online app: https://eecs351project.streamlit.app/

Source: https://github.com/gato99198/eecs351_project

Data: RHUH-GBM, TCIA, Cepeda et al. (2023), DOI 10.7937/4545-c905, CC BY 4.0.
https://www.cancerimagingarchive.net/collection/rhuh-gbm/
