Activity as the task, subject identity as the adversarial nuisance (bundle_B_hhar_motionsense).

1. Upload this folder as a new private Kaggle Dataset (Datasets > New Dataset > upload the folder or its zip).
2. Create a new Notebook, Settings > Accelerator: GPU (T4 x1 or P100), add this dataset as input.
3. Run one cell:
       !python /kaggle/input/<dataset-slug>/run_bundle.py
   (if the dataset was uploaded as a zip, the files may sit one folder deeper; use that path)
4. Prefer "Save Version > Save & Run All (Commit)" so it runs unattended; the run is checkpointed after every lambda.
5. When progress.txt ends with BUNDLE DONE, download swap_results_bundle_B_hhar_motionsense.zip from the Output tab.

Jobs: hhar_all, motionsense_all
Each job: 7 lambdas x 5 seeds, 25 epochs, held-out + matched discriminator, linear/MLP/k-NN probes.
