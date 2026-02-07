"""
Simple Gaze Detection Test
==========================
Run this first to verify your camera and gaze tracking works.
Shows a window with gaze detection status.

Controls:
- 'q' to quit
- 'c' to calibrate
"""

import cv2 as cv
import numpy as np
import mediapipe as mp
from collections import deque

# MediaPipe landmark indices
POSE_INDICES = [1, 33, 61, 199, 263, 291]
LEFT_EYE_IRIS = [474, 475, 476, 477]
RIGHT_EYE_IRIS = [469, 470, 471, 472]
LEFT_EYE_OUTER = [33]
RIGHT_EYE_OUTER = [362]

# Thresholds
HEAD_YAW_THRESHOLD = 15
HEAD_PITCH_THRESHOLD = 12

def main():
    print("Initializing camera and MediaPipe...")

    # Initialize MediaPipe
    mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.8,
    )

    # Initialize camera
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open camera!")
        return

    print("Camera opened successfully!")
    print("Press 'q' to quit, 'c' to calibrate")

    angle_buffer = deque(maxlen=5)
    cal_pitch, cal_yaw = 0, 0
    calibrated = False

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error reading frame")
            break

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        results = mp_face_mesh.process(rgb)

        looking_away = False
        status = "LOOKING AT SCREEN"

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # Get 2D points
            mesh_2d = np.array([
                np.multiply([p.x, p.y], [w, h]).astype(int)
                for p in landmarks
            ])

            # Get 3D points for head pose
            mesh_3d = np.array([[p.x, p.y, p.z] for p in landmarks])
            points_3d = np.multiply(mesh_3d[POSE_INDICES], [w, h, 1]).astype(np.float64)
            points_2d = np.delete(points_3d, 2, axis=1).astype(np.float64)

            # Camera matrix
            cam_matrix = np.array([
                [w, 0, h/2],
                [0, w, w/2],
                [0, 0, 1]
            ])
            dist = np.zeros((4, 1))

            # Solve head pose
            _, rot_vec, _ = cv.solvePnP(points_3d, points_2d, cam_matrix, dist)
            rot_mat, _ = cv.Rodrigues(rot_vec)
            angles, _, _, _, _, _ = cv.RQDecomp3x3(rot_mat)

            pitch = angles[0] * 360
            yaw = angles[1] * 360

            angle_buffer.append([pitch, yaw])
            if len(angle_buffer) >= 2:
                avg = np.mean(list(angle_buffer), axis=0)
                pitch, yaw = avg

            # Apply calibration
            if calibrated:
                pitch -= cal_pitch
                yaw -= cal_yaw

            # Check thresholds
            if abs(yaw) > HEAD_YAW_THRESHOLD:
                looking_away = True
                status = f"LOOKING AWAY (yaw: {yaw:.1f})"
            elif abs(pitch) > HEAD_PITCH_THRESHOLD:
                looking_away = True
                status = f"LOOKING AWAY (pitch: {pitch:.1f})"

            # Draw iris
            for iris in [LEFT_EYE_IRIS, RIGHT_EYE_IRIS]:
                center, radius = cv.minEnclosingCircle(mesh_2d[iris])
                cv.circle(frame, (int(center[0]), int(center[1])), int(radius), (255, 0, 255), 2)

            # Draw info
            color = (0, 0, 255) if looking_away else (0, 255, 0)
            cv.putText(frame, status, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv.putText(frame, f"Pitch: {pitch:.1f}", (10, 60), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv.putText(frame, f"Yaw: {yaw:.1f}", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            cv.putText(frame, f"Calibrated: {calibrated}", (10, 100), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        else:
            cv.putText(frame, "NO FACE DETECTED", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            looking_away = True

        cv.imshow("Gaze Test - Press Q to quit, C to calibrate", frame)

        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c') and angle_buffer:
            avg = np.mean(list(angle_buffer), axis=0)
            cal_pitch, cal_yaw = avg
            calibrated = True
            print(f"Calibrated! pitch={cal_pitch:.1f}, yaw={cal_yaw:.1f}")

    cap.release()
    cv.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    main()
