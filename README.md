# 🚀 Speed Estimation using Computer Vision

> **A Computer Vision project that estimates real-world speeds from video footage — covering free-fall physics experiments and vehicle tracking.**

---

## 📊 Project Presentation (PPT)

> **⭐ Start here! The full project story, methodology, results, and demo videos are all inside the PowerPoint.**

### 📁 `Speed_Detection.pptx`

The presentation covers:
- **Problem Statement** — Why speed estimation from video?
- **Methodology** — Background subtraction, contour detection, pixel-to-real-world calibration
- **Experiment 1** — Free-fall ball drop with gravity estimation
- **Experiment 2** — Vehicle (bike/cycle/van) speed measurement
- **Results** — Accuracy metrics, estimated g-values, speed outputs
- **Demo Videos** — 🎥 **Click the video thumbnails inside the PPT to play the demo videos directly!**

> 💡 **Tip:** Open the PPT in **Microsoft PowerPoint** (not browser preview) to enable the clickable embedded video demos.

---

## 📂 Project Structure

```
Speed estimation/
│
├── Speed_Detection.pptx          ← 📊 Main presentation (with clickable videos!)
│
├── 1.free_fall_and_ball_speed_exp/
│   ├── free_fall_g.py            ← Gravity estimation via ball-drop video
│   ├── ball_tracking_mog2.py     ← Ball tracking using MOG2 background subtraction
│   └── ball_exp.ipynb            ← Jupyter notebook for ball experiment
│
├── 2.vehicle_exp/
│   └── bike_speed.py             ← Vehicle speed estimation (user-defined reference lines)
│
├── data_set/
│   ├── BALL_FALL.mp4             ← Ball free-fall footage
│   ├── bike.mp4                  ← Bike speed test video
│   ├── cycle.mp4                 ← Cycle speed test video
│   ├── van.mp4                   ← Van speed test video
│   └── videoplayback.mp4         ← Additional test footage
│
└── results/
    ├── free_fall_output.mp4      ← Annotated free-fall output
    ├── output_slow_with_g.mp4    ← Slow-motion gravity estimation output
    ├── bike_tracking_output.mp4  ← Bike tracking with bounding box & speed overlay
    └── bike_fg_mask_output.mp4   ← Foreground mask output for bike experiment
```

---

## 🧪 Experiments

### Experiment 1 — Free-Fall & Gravity Estimation

**File:** `1.free_fall_and_ball_speed_exp/free_fall_g.py`

Uses a video of a falling ball to estimate the gravitational constant **g ≈ 9.81 m/s²**.

**How it works:**
1. Applies a brightness threshold to detect the white ball on a dark background
2. Tracks the ball's vertical position across frames
3. Fits a **quadratic polynomial** to position vs. time data
4. Derives `g` from the second-order coefficient (`g = 2 × a`)
5. Uses a moving average to smooth estimates over time
6. Overlays the estimated `g`, error %, and frame count on the video

**Output:** Annotated slow-motion video with real-time `g` estimation.

---

### Experiment 2 — Vehicle Speed Estimation

**File:** `2.vehicle_exp/bike_speed.py`

Measures vehicle speed by timing how long it takes to travel a known real-world distance.

**How it works:**
1. User clicks **two vertical reference lines** on the first frame
2. Enters the **known real-world distance** between those lines (in meters)
3. **MOG2 Background Subtraction** detects the moving vehicle
4. Morphological operations clean up the foreground mask
5. Largest contour = tracked vehicle; centroid computed each frame
6. Time between crossing Line 1 → Line 2 gives `speed = distance / time`
7. Speed displayed in **m/s** and **km/h**

**Output:** Tracking video with bounding box, reference lines, and speed overlay.

---

## ⚙️ Requirements

```bash
pip install opencv-python numpy
```

| Library | Version |
|---------|---------|
| Python  | 3.8+    |
| OpenCV  | 4.x     |
| NumPy   | 1.x+    |

---

## ▶️ How to Run

### Free-Fall Gravity Estimation
```bash
cd "1.free_fall_and_ball_speed_exp"
python free_fall_g.py
```
> Ensure `BALL_FALL.mp4` is in the `data_set/` folder and update the path in the script.

### Vehicle Speed Estimation
```bash
cd "2.vehicle_exp"
python bike_speed.py
```
> A window will open showing the first frame. **Click two points** to define the reference lines, then enter the real-world distance when prompted.

---

## 📈 Results Summary

| Experiment | Input | Key Output |
|------------|-------|-----------|
| Free-Fall  | `BALL_FALL.mp4` | Estimated g ≈ 9.8x m/s² (~1-3% error) |
| Bike Speed | `bike.mp4`      | Speed in km/h with bounding-box overlay |
| Cycle/Van  | `cycle.mp4`, `van.mp4` | Comparative speed measurements |

---

## 🎥 Demo Videos

All input videos are in `data_set/` and all annotated output videos are in `results/`.

> 💡 **The PowerPoint (`Speed_Detection.pptx`) contains embedded clickable demo videos — open it in Microsoft PowerPoint to watch them in context!**

---

## 👤 Author

Computer Vision Speed Estimation Project
Built with OpenCV + NumPy
