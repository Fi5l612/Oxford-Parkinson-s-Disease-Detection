# Multi-Modal Parkinson's Disease Screening Platform
### منصة الفحص الذكي متعدد الوسائط لمرض باركنسون

A client-side, bilingual (**Arabic RTL / English LTR**) web application for preliminary Parkinson's disease screening. It combines interactive motor and acoustic digital biomarkers with an in-browser machine learning pipeline trained on the **Oxford Parkinson's Disease Detection Dataset**.

---

## Key Features

1. **Live Microphone Voice Biomarker Analysis (`Web Audio API`)**
   - Real-time oscilloscope and audio level monitoring.
   - Noise-gated signal processing with parabolic sub-sample autocorrelation to extract Fundamental Frequency ($F_0$), Jitter, Shimmer, and Harmonics-to-Noise Ratio (HNR).

2. **Spiral & Wave Motor Drawing Test (`HTML5 Canvas`)**
   - Interactive Archimedes spiral and sine wave tracing via mouse or touch input.
   - Measures geometric path deviation, kinetic tremor index (`4–7 Hz`), drawing velocity, and trajectory smoothness.

3. **Rhythmic Finger Tapping & Keystroke Dynamics**
   - Alternating `[F]` / `[J]` keyboard test or on-screen touch pads.
   - Evaluates tapping frequency (`Hz`), rhythm variability (`CV%`), key dwell time (rigidity indicator), and progressive motor fatigue (sequence effect).

4. **22 Acoustic Biomarkers & Batch CSV/DATA Screening**
   - Manual input across 5 clinical feature groups (`Fo`, `Jitter`, `Shimmer`, `NHR/HNR`, and nonlinear dynamical complexity metrics `RPDE`, `DFA`, `PPE`).
   - Smart text & raw CSV row parser, plus drag-and-drop batch evaluation with ground-truth comparison and CSV report export.

5. **In-Browser Balanced ML Training**
   - Client-side `StandardScaler` + L2-regularized Logistic Regression with balanced class weighting (`class_weight='balanced'`) to mitigate class imbalance (`~75.4%` PD vs `~24.6%` Healthy).
   - Interactive probability gauge, adjustable decision threshold slider, and top contributing biomarkers chart.

---

## Project Structure

```text
parkinsons-multimodal-screening/
├── index.html      # GitHub Pages entry point
├── parkinsons_screening.html # Complete standalone application
└── README.md       # Project documentation
