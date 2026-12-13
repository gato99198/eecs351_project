import copy
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from scipy.signal import convolve2d
import matplotlib.pyplot as plt
import streamlit as st

# how to run the app:
# & C:\Users\cat\anaconda3\python.exe -m streamlit run "C:\Users\cat\Desktop\PKG - RHUH-GBM-nii-v1\RHUH-GBM_nii_v1\app_clinical.py"

st.set_page_config(page_title="NeuroMRI Follow-Up & DSP Assistant", layout="wide")

DEFAULT_DIR = Path(r"C:\Users\cat\Desktop\PKG - RHUH-GBM-nii-v1\RHUH-GBM_nii_v1")
DATA_DIR = DEFAULT_DIR if DEFAULT_DIR.exists() else Path(__file__).resolve().parent

def save_upload_cached(uploaded_file):
    data = uploaded_file.getvalue()
    h = hashlib.md5(data).hexdigest()[:12]
    suffix = ".nii.gz" if uploaded_file.name.endswith(".nii.gz") else ".nii"
    p = Path(tempfile.gettempdir()) / f"neurodsp_{h}{suffix}"
    if not p.exists():
        p.write_bytes(data)
    return str(p)

def to_ras(img):
    try:
        return sitk.DICOMOrient(img, "RAS")
    except Exception:
        return img

def clean_bg_to_zero_arr(sitk_img):
    arr = sitk.GetArrayFromImage(sitk_img).astype(np.float32)
    bg = float(np.median(arr))
    tol = max(1e-5, 1e-4 * float(arr.max() - bg))
    return np.where(arr > (bg + tol), arr - bg, 0.0).astype(np.float32)

def compute_dice(m1, m2):
    d = m1.sum() + m2.sum()
    return float(2.0 * np.sum(m1 & m2) / d) if d > 0 else np.nan

def compute_ncc(a, b, mask):
    if mask.sum() < 50:
        return np.nan
    va = a[mask] - a[mask].mean()
    vb = b[mask] - b[mask].mean()
    den = np.sqrt(np.sum(va**2) * np.sum(vb**2))
    return float(np.sum(va * vb) / den) if den > 1e-12 else np.nan

def hf_energy_share(sl):
    x = sl - sl.mean()
    F = np.fft.fftshift(np.fft.fft2(x))
    E = np.abs(F) ** 2
    H, W = sl.shape
    fy = np.fft.fftshift(np.fft.fftfreq(H, d=1.0))
    fx = np.fft.fftshift(np.fft.fftfreq(W, d=1.0))
    FX, FY = np.meshgrid(fx, fy)
    R = np.sqrt(FX**2 + FY**2)
    return float(E[R >= 0.20].sum() / (E.sum() + 1e-12))

def make_gaussian_kernel(sigma, size):
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return k / k.sum()

def mask_volumes_cm3(seg_arr, spacing):
    vox_cm3 = float(np.prod(spacing)) / 1000.0
    v1 = int((seg_arr == 1).sum()) * vox_cm3
    v2 = int((seg_arr == 2).sum()) * vox_cm3
    v3 = int(((seg_arr == 3) | (seg_arr == 4)).sum()) * vox_cm3
    return v1, v2, v3, v1 + v2 + v3

def robust_diff_map(cur_sl, pri_sl, cur_seg_sl=None):
    """Compute Current - Prior ONLY inside overlapping brain using Median/MAD normalization."""
    common = (cur_sl > 0) & (pri_sl > 0)
    if common.sum() < 50:
        return np.ma.masked_all_like(cur_sl)
    if cur_seg_sl is not None and (common & (cur_seg_sl == 0)).sum() > 50:
        ref = common & (cur_seg_sl == 0)
    else:
        ref = common

    cur_med = float(np.median(cur_sl[ref]))
    cur_mad = 1.4826 * float(np.median(np.abs(cur_sl[ref] - cur_med))) + 1e-6
    pri_med = float(np.median(pri_sl[ref]))
    pri_mad = 1.4826 * float(np.median(np.abs(pri_sl[ref] - pri_med))) + 1e-6

    diff = np.zeros_like(cur_sl, dtype=np.float32)
    diff[common] = ((cur_sl[common] - cur_med) / cur_mad) - ((pri_sl[common] - pri_med) / pri_mad)
    return np.ma.masked_where(~common, diff)

@st.cache_data
def process_pair(followup_path, baseline_path=None, followup_seg_path=None, baseline_seg_path=None):
    fix_raw = to_ras(sitk.ReadImage(followup_path, sitk.sitkFloat32))
    if fix_raw.GetDimension() != 3:
        raise ValueError("Follow-up scan must be a 3D NIfTI volume.")
    fix_arr = clean_bg_to_zero_arr(fix_raw)
    fix_img = sitk.GetImageFromArray(fix_arr); fix_img.CopyInformation(fix_raw)
    spacing = tuple(fix_raw.GetSpacing())

    fix_seg = None
    if followup_seg_path:
        s_raw = to_ras(sitk.ReadImage(followup_seg_path))
        if s_raw.GetSize() != fix_img.GetSize():
            s_raw = sitk.Resample(s_raw, fix_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
        fix_seg = np.rint(sitk.GetArrayFromImage(s_raw)).astype(int)

    mov_pre = mov_post = mov_seg_reg = None
    metrics = {}

    if baseline_path:
        mov_raw = to_ras(sitk.ReadImage(baseline_path, sitk.sitkFloat32))
        if mov_raw.GetDimension() != 3:
            raise ValueError("Baseline scan must be a 3D NIfTI volume.")
        mov_arr = clean_bg_to_zero_arr(mov_raw)
        mov_img = sitk.GetImageFromArray(mov_arr); mov_img.CopyInformation(mov_raw)

        mov_pre = sitk.GetArrayFromImage(
            sitk.Resample(mov_img, fix_img, sitk.Transform(), sitk.sitkLinear, 0.0)
        )

        init_tx = sitk.CenteredTransformInitializer(
            sitk.Cast(fix_img > 0, sitk.sitkFloat32),
            sitk.Cast(mov_img > 0, sitk.sitkFloat32),
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.MOMENTS,
        )
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        reg.SetMetricSamplingStrategy(reg.REGULAR)
        reg.SetMetricSamplingPercentage(0.15)
        reg.SetInterpolator(sitk.sitkLinear)
        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=2.0, minStep=1e-4, numberOfIterations=200,
            relaxationFactor=0.8, gradientMagnitudeTolerance=1e-6,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetShrinkFactorsPerLevel([4, 2, 1])
        reg.SetSmoothingSigmasPerLevel([2, 1, 0])
        reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        reg.SetInitialTransform(init_tx, inPlace=False)
        tx = reg.Execute(fix_img, mov_img)

        mov_post = sitk.GetArrayFromImage(
            sitk.Resample(mov_img, fix_img, tx, sitk.sitkLinear, 0.0)
        )

        fix_mask = fix_arr > 0
        pre_mask = mov_pre > 0
        post_mask = mov_post > 0
        lesion = (fix_seg > 0) if fix_seg is not None else np.zeros_like(fix_mask)

        metrics["dice_before"] = compute_dice(fix_mask, pre_mask)
        metrics["dice_after"] = compute_dice(fix_mask, post_mask)
        metrics["ncc_before"] = compute_ncc(fix_arr, mov_pre, fix_mask | pre_mask)
        metrics["ncc_after"] = compute_ncc(fix_arr, mov_post, fix_mask | post_mask)
        metrics["nonlesion_after"] = compute_ncc(fix_arr, mov_post, (fix_mask | post_mask) & (~lesion))

        if baseline_seg_path:
            bs_raw = to_ras(sitk.ReadImage(baseline_seg_path))
            bs_reg = sitk.Resample(bs_raw, fix_img, tx, sitk.sitkNearestNeighbor, 0)
            mov_seg_reg = np.rint(sitk.GetArrayFromImage(bs_reg)).astype(int)

    return fix_arr, mov_pre, mov_post, fix_seg, mov_seg_reg, spacing, metrics


#full_shot = st.checkbox("Unlock Full-Page Screenshot Mode", value=False)


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.title("NeuroMRI Follow-Up & Signal Explorer")
st.warning(
    "⚠️ **Educational & Signal-Processing Prototype Only — Not a Medical Device.** "
    "Brightness differences can reflect contrast timing, postoperative fluid/swelling, or tissue change. "
    "Always consult your radiologist or neuro-oncologist for scan interpretation."
)

with st.sidebar:
    st.header("1. View Mode")
    audience = st.radio("Who is viewing?", ["Clinician / Technical View", "Patient-Friendly Summary"])

    st.header("2. Choose Data Source")
    source_mode = st.radio("Input Source", ["Upload Your MRI (.nii / .nii.gz)","Load RHUH-GBM Cohort Patient Sample" ])

    fix_path = mov_path = fix_seg_path = mov_seg_path = None
    patient_label = "Uploaded Case"
    prior_label = "Prior Scan"
    current_label = "Current Scan"

    if source_mode == "Upload Your MRI (.nii / .nii.gz)":
        up_fix = st.file_uploader("Current / Follow-up MRI (.nii.gz) *", type=["nii", "gz"])
        up_mov = st.file_uploader("Prior / Baseline MRI (.nii.gz, optional)", type=["nii", "gz"])
        up_fseg = st.file_uploader("Current Mask (.nii.gz, optional)", type=["nii", "gz"])
        up_mseg = st.file_uploader("Prior Mask (.nii.gz, optional)", type=["nii", "gz"])
        if up_fix:
            fix_path = save_upload_cached(up_fix)
            patient_label = up_fix.name
        if up_mov:
            mov_path = save_upload_cached(up_mov)
        if up_fseg:
            fix_seg_path = save_upload_cached(up_fseg)
        if up_mseg:
            mov_seg_path = save_upload_cached(up_mseg)
    else:
        patients = sorted([p.name for p in DATA_DIR.glob("RHUH-*") if p.is_dir()])
        if patients:
            sel_p = st.selectbox("Patient ID", patients)
            patient_label = sel_p
            mod = st.selectbox("Scan Modality", ["t1ce", "flair", "t1", "t2", "adc"])
            prior_choice = st.selectbox("Prior Scan to Compare", ["1 (Postop)", "0 (Preop)"])
            prior_v = prior_choice[0]
            prior_label = f"Postop (Visit 1, {mod.upper()})" if prior_v == "1" else f"Preop (Visit 0, {mod.upper()})"
            current_label = f"Recurrence (Visit 2, {mod.upper()})"

            f_list = list((DATA_DIR / sel_p / "2").glob(f"*_{mod}.nii.gz"))
            m_list = list((DATA_DIR / sel_p / prior_v).glob(f"*_{mod}.nii.gz"))
            fs_list = list((DATA_DIR / sel_p / "2").glob("*_segmentations.nii.gz"))
            ms_list = list((DATA_DIR / sel_p / prior_v).glob("*_segmentations.nii.gz"))
            fix_path = str(f_list[0]) if f_list else None
            mov_path = str(m_list[0]) if m_list else None
            fix_seg_path = str(fs_list[0]) if fs_list else None
            mov_seg_path = str(ms_list[0]) if ms_list else None

    st.header("3. Display Controls")
    sigma = st.slider("Gentle Smoothing (Gaussian filtering) (σ px)", 0.0, 2.5, 0.0, step=0.5)
    show_overlay = st.checkbox("Show Region Outlines on Scans", value=True)

    # if full_shot:
    #     st.markdown(
    #         """
    #         <style>
    #         html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main {
    #             position: relative !important;
    #             height: auto !important;
    #             overflow: visible !important;
    #         }
    #         </style>
    #         """,
    #         unsafe_allow_html=True,
    #     )



if not fix_path:
    st.info("Upload a **Current 3D MRI (.nii / .nii.gz)** in the left sidebar (or pick a cohort patient) to begin.")
    st.stop()

try:
    with st.spinner("Aligning and analyzing 3D MRI volumes..."):
        fix_arr, mov_pre, mov_post, fix_seg, mov_seg, spacing, metrics = process_pair(
            fix_path, mov_path, fix_seg_path, mov_seg_path
        )
except Exception as e:
    st.error(f"Could not read scan: {e}")
    st.stop()


# slider and sl_fix_disp calculation
default_z = int(np.argmax((fix_seg > 0).sum(axis=(1, 2)))) if (fix_seg is not None and (fix_seg > 0).any()) else min(80, fix_arr.shape[0] - 1)
z = st.slider("Scroll Through Brain Slices (Bottom → Top)", 0, fix_arr.shape[0] - 1, default_z)

sl_fix = fix_arr[z]
if sigma > 0:
    ksize = int(6 * np.ceil(sigma) + 1)
    ksize = ksize + 1 if ksize % 2 == 0 else ksize
    sl_fix_disp = convolve2d(sl_fix, make_gaussian_kernel(sigma, ksize), mode="same", boundary="symm")
else:
    sl_fix_disp = sl_fix

hf_val = hf_energy_share(sl_fix_disp)

# ---------------------------------------------------------
# Automated Status Flags
# ---------------------------------------------------------
st.subheader(f"Automated Quality & Change Flags — {patient_label}")
f1, f2, f3 = st.columns(3)

if metrics:
    dice_a = metrics["dice_after"]
    nl_a = metrics["nonlesion_after"]
    if dice_a >= 0.90 and nl_a >= 0.35:
        f1.success(f"**Alignment: HIGH CONFIDENCE**\n\nBrain overlap {100*dice_a:.1f}% | Healthy-tissue match {nl_a:.2f}")
    elif dice_a >= 0.85 and nl_a >= 0.30:
        f1.warning(f"**Alignment: MODERATE (Inspect Cavity)**\n\nBrain overlap {100*dice_a:.1f}% | Healthy-tissue match {nl_a:.2f}")
    else:
        f1.error(f"**Alignment: MANUAL REVIEW FLAGGED**\n\nBrain overlap {100*dice_a:.1f}% | Non-lesion match {nl_a:.2f}")
else:
    f1.info("**Single-Scan Mode**\n\nUpload a prior scan to check alignment and changes over time.")

if fix_seg is not None:
    fn, fe, f_enh, ftot = mask_volumes_cm3(fix_seg, spacing)
    if mov_seg is not None:
        bn, be, b_enh, btot = mask_volumes_cm3(mov_seg, spacing)
        pct = ((ftot - btot) / max(btot, 1e-6)) * 100.0
        if pct > 15.0 or (f_enh - b_enh) > 1.0:
            f2.warning(f"**Mask Volume Changed ({pct:+.1f}%)**\n\nPrior {btot:.1f} cm³ → Current {ftot:.1f} cm³ (Enhancing: {b_enh:.1f} → {f_enh:.1f} cm³)")
        elif pct < -15.0:
            f2.success(f"**Mask Volume Reduced ({pct:+.1f}%)**\n\nPrior {btot:.1f} cm³ → Current {ftot:.1f} cm³")
        else:
            f2.info(f"**Mask Volume Stable ({pct:+.1f}%)**\n\nPrior {btot:.1f} cm³ → Current {ftot:.1f} cm³")
    else:
        f2.info(f"**Measured Region Volume**\n\nTotal: {ftot:.1f} cm³ (Enhancing: {f_enh:.1f} cm³)")
else:
    f2.info("**No Mask Uploaded**\n\nUpload a segmentation mask to measure sub-region volumes.")

if hf_val > 0.08:
    f3.warning(f"**Scan Sharpness: HIGH EDGE/NOISE ENERGY**\n\nHigh-freq share = {100*hf_val:.1f}% (Try σ = 1.0)")
else:
    f3.success(f"**Scan Sharpness: NORMAL RANGE**\n\nHigh-freq share = {100*hf_val:.2f}%")

# Prepare clean masked difference colormap
diff_cmap = copy.copy(plt.get_cmap("bwr"))
diff_cmap.set_bad("#0f172a")

def draw_seg_contours(ax, seg_sl):
    if seg_sl is not None and (seg_sl > 0).any():
        if (seg_sl == 2).any():
            ax.contour(seg_sl == 2, levels=[0.5], colors="yellow", linewidths=0.9, origin="lower")
        if ((seg_sl == 3) | (seg_sl == 4)).any():
            ax.contour((seg_sl == 3) | (seg_sl == 4), levels=[0.5], colors="cyan", linewidths=0.9, origin="lower")
        if (seg_sl == 1).any():
            ax.contour(seg_sl == 1, levels=[0.5], colors="red", linewidths=0.9, origin="lower")


# ---------------------------------------------------------
# Views
# ---------------------------------------------------------
if audience == "Patient-Friendly Summary":
    st.markdown("### Side-by-Side Comparison")
    if fix_seg is not None:
        st.write(
            f"- **Highlighted Regions:** **Red** = central core (`{fn:.1f} cm³`), "
            f"**Yellow** = surrounding fluid/swelling (`{fe:.1f} cm³`), "
            f"**Cyan** = contrast-enhancing area (`{f_enh:.1f} cm³`)."
        )

    if mov_post is not None:
        st.write(
            "- **How to read the Visual Difference Map:** Both scans are lined up to the exact same slice. "
            "**Warm/Red** means the **Current** scan is brighter there; **Blue** means the **Prior** scan was brighter there; "
            "**White** means unchanged."
        )
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        axes[0].imshow(mov_post[z], cmap="gray", origin="lower")
        axes[0].set_title(f"Prior: {prior_label}")
        if show_overlay and mov_seg is not None:
            draw_seg_contours(axes[0], mov_seg[z])

        axes[1].imshow(sl_fix_disp, cmap="gray", origin="lower")
        axes[1].set_title(f"Current: {current_label}")
        if show_overlay and fix_seg is not None:
            draw_seg_contours(axes[1], fix_seg[z])

        diff_ma = robust_diff_map(sl_fix_disp, mov_post[z], fix_seg[z] if fix_seg is not None else None)
        im = axes[2].imshow(diff_ma, cmap=diff_cmap, vmin=-2.5, vmax=2.5, origin="lower")
        axes[2].set_title("Brightness Change (Current − Prior)")
        cbar = plt.colorbar(im, ax=axes[2], fraction=0.046)
        cbar.set_ticks([-2.5, 0, 2.5])
        cbar.set_ticklabels(["Prior Brighter", "Same", "Current Brighter"])
    else:
        fig, ax = plt.subplots(1, 1, figsize=(5, 5))
        axes = [ax]
        ax.imshow(sl_fix_disp, cmap="gray", origin="lower")
        ax.set_title(current_label)
        if show_overlay and fix_seg is not None:
            draw_seg_contours(ax, fix_seg[z])

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

else:
    st.markdown("### Clinician & DSP Technical View")
    if mov_post is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Dice (Before → After)", f"{metrics['dice_after']:.3f}", f"{metrics['dice_after']-metrics['dice_before']:+.3f}")
        c2.metric("Whole-Brain NCC", f"{metrics['ncc_after']:.3f}", f"{metrics['ncc_after']-metrics['ncc_before']:+.3f}")
        c3.metric("Non-Lesion NCC", f"{metrics['nonlesion_after']:.3f}")
        c4.metric("HF Energy Share (≥0.20)", f"{100*hf_val:.2f}%")

        # Row 1: Actual Prior Scan | Current Scan | Robust Normalized Difference
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        axes[0].imshow(mov_post[z], cmap="gray", origin="lower")
        axes[0].set_title(f"Aligned Prior: {prior_label}")
        if show_overlay and mov_seg is not None:
            draw_seg_contours(axes[0], mov_seg[z])

        axes[1].imshow(sl_fix_disp, cmap="gray", origin="lower")
        axes[1].set_title(f"Current: {current_label}")
        if show_overlay and fix_seg is not None:
            draw_seg_contours(axes[1], fix_seg[z])

        diff_ma = robust_diff_map(sl_fix_disp, mov_post[z], fix_seg[z] if fix_seg is not None else None)
        im = axes[2].imshow(diff_ma, cmap=diff_cmap, vmin=-2.5, vmax=2.5, origin="lower")
        axes[2].set_title("Normalized Diff (Current − Prior)")
        cbar = plt.colorbar(im, ax=axes[2], fraction=0.046)
        cbar.set_ticks([-2.5, 0, 2.5])
        cbar.set_ticklabels(["-2.5 (Prior > Cur)", "0", "+2.5 (Cur > Prior)"])
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# Row 2: DSP Alignment & Fourier Verification (Previous scan in gray, Current edges as target)
        with st.expander("DSP Alignment Verification & 2D Spectrum", expanded=True):
            fig2, ax2 = plt.subplots(1, 3, figsize=(13, 4))

            # Target edges from Current scan (fix_arr[z])
            has_cur = (fix_arr[z] > 0).any()
            if has_cur:
                gx, gy = np.gradient(fix_arr[z])
                cur_grad = np.hypot(gx, gy)
                cur_thr = np.percentile(cur_grad[fix_arr[z] > 0], 88)

            ax2[0].imshow(mov_pre[z], cmap="gray", origin="lower")
            if has_cur:
                ax2[0].contour(cur_grad, levels=[cur_thr], colors="red", linewidths=0.7, origin="lower")
            ax2[0].set_title(f"Before Reg: Unaligned Prior (Dice={metrics['dice_before']:.3f})")

            ax2[1].imshow(mov_post[z], cmap="gray", origin="lower")
            if has_cur:
                ax2[1].contour(cur_grad, levels=[cur_thr], colors="lime", linewidths=0.7, origin="lower")
            ax2[1].set_title(f"After 3D Rigid: Aligned Prior (Dice={metrics['dice_after']:.3f})")

            F_pri = np.fft.fftshift(np.fft.fft2(mov_post[z] - mov_post[z].mean()))
            hf_pri = hf_energy_share(mov_post[z])
            ax2[2].imshow(np.log1p(np.abs(F_pri)), cmap="viridis", origin="lower")
            ax2[2].set_title(f"Prior 2D Log-FFT (HF={100*hf_pri:.2f}%)")

            for ax in ax2:
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
        axes[0].imshow(sl_fix_disp, cmap="gray", origin="lower")
        axes[0].set_title(f"{current_label} (Slice {z}, σ={sigma})")
        if show_overlay and fix_seg is not None:
            draw_seg_contours(axes[0], fix_seg[z])
        F_sl = np.fft.fftshift(np.fft.fft2(sl_fix_disp - sl_fix_disp.mean()))
        axes[1].imshow(np.log1p(np.abs(F_sl)), cmap="viridis", origin="lower")
        axes[1].set_title(f"2D Log-FFT (HF={100*hf_val:.2f}%)")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
