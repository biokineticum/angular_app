# Public Side-View Squat Example — Wikimedia Commons (.mp4, CC BY-SA 4.0)

> **Exploratory and educational use only.** These outputs illustrate 2D joint-angle extraction on a publicly available side-view video. They are not clinical validations, medical assessments, or diagnostic tools.

## Dataset Source & License

- **File:** [File:Squat and Frontal Raise.webm](https://commons.wikimedia.org/wiki/File:Squat_and_Frontal_Raise.webm) on Wikimedia Commons
- **Direct source:** https://upload.wikimedia.org/wikipedia/commons/7/7f/Squat_and_Frontal_Raise.webm
- **Author:** Taco fleur (Cavemantraining)
- **License:** [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/)
- **View:** side view (sagittal plane). The person faces left, so the camera-facing side is the person's **left** side. The far (right) side is mostly occluded.
- **Excerpt used here:** the source clip is 28.2 s and also contains an earlier kettlebell hinge/swing. This example uses the later side-view squat segment, from **11.0 s to the end** (17.2 s, 516 frames, 640x480, 30 fps). The excerpt was re-encoded only to keep the file small; the movement itself is unchanged.


## How to Use with angular_app

1. Launch python "realtime_pose_kivy 4.py".
2. Select your .tflite pose model and examples/public-side-view-squat/side_view_squat.mp4.
3. Choose **Lewe kolano** (camera-facing knee) and click **Analizuj**.

## Reference 2D Angles

The reference CSV and plots were computed on this same excerpt with the free video_angles.py MediaPipe Pose script, not by running the Kivy/TFLite app. They are a side-view reference for comparison with on-device TFLite inference.

- **Frames:** 516 (30 fps, 17.2 s)
- **Deepest squat, camera-facing left knee:** frame 438 (14.60 s), **38.48°**; left hip **49.16°**
- **Left knee range:** 38.48° to 172.71°
- **Left hip range:** 47.11° to 179.88°

![Knee, hip and elbow 2D angles](side_view_squat_knee_hip_elbow_angles.png)

![Annotated deepest side-view squat frame](side_view_squat_deepest_frame.png)
