# Public Video Example — Wikimedia Commons Squat (`.mp4`, CC BY 3.0)

> **Exploratory and educational use only.** These outputs illustrate measurement extraction and descriptive summaries on publicly available datasets. They are not clinical validations, medical assessments, or diagnostic tools.

## Dataset Source & License

- **File:** [`File:Squat - exercise demonstration video.webm`](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm) on Wikimedia Commons
- **Author:** FitnessScape
- **License:** [Creative Commons Attribution 3.0 Unported (CC BY 3.0)](https://creativecommons.org/licenses/by/3.0)
- **Video properties:** 1280 × 720 px, 30.0 fps, 213 frames (7.1 s)

## How to Use with `angular_app`

1. Launch `python "realtime_pose_kivy 4.py"`.
2. Select your `.tflite` pose model (e.g. MoveNet SinglePose) and `examples/public-wikimedia-squat/wikimedia_squat.mp4`.
3. Choose **Prawe kolano** / **Lewe kolano** / **Prawy łokieć** / **Lewy łokieć** and click **Analizuj**.

## Reference 2D Angles

The included reference CSV (`wikimedia_squat_angles_wide.csv`) and plot were computed on the same video using MediaPipe Pose landmarks and the same 2D 3-point angle formula (`get_angle`) for comparison against on-device TFLite inference:

- **Frames:** 213 (30.0 fps, 7.1 s)
- **Right knee:** 46.60° min (frame 70, 2.333 s) → 179.99° max
- **Left knee:** 71.99° min → 177.29° max

![Knee & Elbow 2D Angles Reference](wikimedia_squat_knee_elbow_angles.png)
