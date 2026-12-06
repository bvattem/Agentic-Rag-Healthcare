# Data

The data files are **not committed** (they're large and gitignored). Download them, place
them as shown below, then run the build steps in the main [README](../README.md#setup).

## Expected layout

```
data/
├── dataset.csv                 # symptom -> disease training data
├── Symptom-severity.csv        # symptom -> severity weight
├── symptom_Description.csv     # disease descriptions
├── symptom_precaution.csv      # disease precautions
└── encyclopedias/
    └── encyclopedia-of-medicine-vol-1-5-3rd-edition.pdf   # source for the encyclopedia vector store
```

File names must match exactly; the training scripts read these paths.

## Sources

- **The four CSVs:** the *Disease Symptom Prediction* dataset on Kaggle
  (https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset).
  It covers 41 diseases and is curated/synthetic, not real patient data.
- **Encyclopedia PDF:** *The Gale Encyclopedia of Medicine, 3rd ed.* This is a copyrighted
  book, so it isn't distributed here. Use a copy you have access to. To use a different
  medical PDF, change `PDF_PATH` in `backend/training/build_vectorstore_pdf.py`.

Without the PDF, the symptom path still works, but medical questions return an error
telling you to build the encyclopedia store.
