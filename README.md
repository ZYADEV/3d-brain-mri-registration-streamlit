# 3D Brain MRI Registration & Clinical Analysis Prototype (Streamlit)

Interactive Streamlit web application developed for my Master's thesis (*"Integration of Deep Learning in 3D Brain Image Registration to Enhance Accuracy in Tumor Diagnosis"*, Faculty of Sciences, Moulay Ismaïl University, defended September 2024).

The application provides an end-to-end clinical prototype for longitudinal 3D glioblastoma MRI registration (pre- vs. post-treatment scans from BraTS-Reg) using VoxelMorph with 3D U-Net and 3D V-Net backbones, paired with multi-planar deformation diagnostics and Firebase-backed patient record management.

- **Full App Walkthrough & Video Demo:** [Watch on LinkedIn](https://www.linkedin.com/posts/youness-zyadi_healthtech-ai-braintumor-activity-7244048398511669251-AB1y)
- **Refactored PyTorch Training & Verification Codebase:** [3D Brain MRI Registration (PyTorch)](https://github.com/ZYADEV/3d-brain-mri-registration-pytorch)

---

## Key Features

- **3D Longitudinal MRI Registration (`modelcode.py`):** Loads NIfTI volumes (`.nii` / `.nii.gz`) and runs deformable 3D registration using pre-trained VoxelMorph U-Net (`unet_voxel_model`) and V-Net (`vnet_voxel_model`) models.
- **Multi-Planar Visual Diagnostics:** Generates synchronized orthogonal slice comparisons (Fixed, Moving, Warped, Deformation Field), deformation magnitude heatmaps, directional streamline plots, deformation grids, and interactive 3D Plotly deformation-magnitude surfaces.
- **Clinical Dashboard & Patient Management (`appai.py`):** Provides user authentication, patient CRUD workflows, tumor distribution overview charts, and persistent analysis history stored in Firebase.

---

## Sample Registration Outputs

The examples below illustrate longitudinal alignment of a high-grade glioma case with substantial post-treatment lesion change.

### 1. Longitudinal Registration & Displacement Vector Field
![Longitudinal Registration and Deformation Field](assets/warped_overview.png)

### 2. Deformation Magnitude Heatmap
![Deformation Magnitude Heatmap](assets/deformation_magnitude.png)

### 3. Displacement Streamlines
![Displacement Streamlines](assets/streamlines.png)

### 4. Deformation Grid (Topological Folding Diagnostic)
![Deformation Grid Diagnostic](assets/deformation_grid.png)

### 5. 3D Deformable Surface
![3D Deformable Surface](assets/surface_3d.png)

*Notes on visual diagnostics:*
- *Orthogonal views are rendered directly along raw NIfTI array axes `(X, Y, Z)`.*
- *The deformation grid plot is used as a visual sanity check to surface non-diffeomorphic folding and boundary distortion around large post-treatment lesion shifts—motivating automated Jacobian-based verification in future agentic workflows.*

---

## Repository Structure

```text
├── appai.py                  # Main Streamlit web application (UI, auth, dashboard, Firebase integration)
├── modelcode.py              # VoxelMorph (U-Net / V-Net) model definitions, preprocessing, and plotting
├── unet_voxel_model          # Pre-trained 3D U-Net VoxelMorph weights
├── vnet_voxel_model          # Pre-trained 3D V-Net VoxelMorph weights
├── requirements.txt          # Python dependencies
├── Instructions.txt          # Quick local run notes
├── assets/                   # Sample visual outputs for documentation
└── .gitignore                # Excludes Firebase credentials, virtual env, and runtime outputs

```

---

## Local Setup & Execution

1. **Clone the repository and create a virtual environment:**
```bash
git clone [https://github.com/ZYADEV/](https://github.com/ZYADEV/)<YOUR-STREAMLIT-REPO>.git
cd <YOUR-STREAMLIT-REPO>
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

```


2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Add Firebase credentials (excluded from Git for security):**
* Generate a Firebase Admin SDK private key JSON file from your Firebase project console.
* Place it in the project root as `serviceAccountKey.json` (this file is ignored by `.gitignore` and never committed).


4. **Launch the application:**
```bash
streamlit run appai.py

```

---

## Tech Stack

* **Deep Learning & Volumetric Imaging:** PyTorch, Nibabel, NumPy, SciPy
* **Visualization & Frontend:** Streamlit, Matplotlib, Plotly
* **Backend & Storage:** Firebase Admin SDK / Firestore