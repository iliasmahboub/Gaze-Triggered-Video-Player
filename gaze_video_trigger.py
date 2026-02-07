# Gaze-triggered video player. Look away → video plays. Look back → stops.
# Requires VLC. Run: python gaze_video_trigger.py --video your_video.mp4

import cv2 as cv
import numpy as np
import mediapipe as mp
import vlc
import time
import sys
import os
from collections import deque
from threading import Thread

# ============================================================================
# TUNABLE THRESHOLDS - Adjust these to your preference
# ============================================================================

class GazeThresholds:
    """Tunable thresholds for gaze detection"""

    # Head pose thresholds (degrees)
    # If head rotation exceeds these, considered "looking away"
    HEAD_YAW_THRESHOLD = 15      # Left/Right head turn
    HEAD_PITCH_THRESHOLD = 12   # Up/Down head tilt

    # Iris position thresholds (pixels from center)
    # These are relative positions of iris within eye
    IRIS_X_THRESHOLD = 25       # Horizontal iris offset (looking left/right)
    IRIS_Y_THRESHOLD = 20       # Vertical iris offset (looking up/down)

    # Face detection
    FACE_LOST_FRAMES = 3        # Frames without face before triggering video

    # Debounce settings (prevent flickering)
    LOOK_AWAY_FRAMES = 2        # Consecutive "away" frames before video starts
    LOOK_BACK_FRAMES = 2        # Consecutive "looking" frames before video stops

    # Smoothing
    ANGLE_BUFFER_SIZE = 5       # Frames to average for angle smoothing


# ============================================================================
# VIDEO PLAYER (VLC-based for instant start/stop)
# ============================================================================

class VideoPlayer:
    """Full-screen video player with instant start/stop"""

    def __init__(self, video_path: str):
        self.video_path = os.path.abspath(video_path)
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        # Create VLC instance with minimal buffering for fast start
        self.instance = vlc.Instance([
            '--no-video-title-show',  # Hide title
            '--fullscreen',           # Start fullscreen
            '--loop',                 # Loop video
            '--no-osd',               # No on-screen display
            '--network-caching=0',    # Minimal caching
            '--file-caching=0',
            '--live-caching=0',
        ])

        self.player = self.instance.media_player_new()
        self.media = self.instance.media_new(self.video_path)
        self.player.set_media(self.media)
        self.player.set_fullscreen(True)

        self.is_playing = False
        self._preload()

    def _preload(self):
        """Preload video for instant start"""
        # Play then immediately pause to load first frames
        self.player.play()
        time.sleep(0.1)  # Let it buffer briefly
        self.player.pause()
        self.player.set_position(0)

    def play(self):
        """Start playing video instantly"""
        if not self.is_playing:
            self.player.play()
            self.player.set_fullscreen(True)
            self.is_playing = True

    def stop(self):
        """Stop video instantly"""
        if self.is_playing:
            self.player.pause()
            self.player.set_position(0)  # Reset to beginning
            self.is_playing = False

    def cleanup(self):
        """Clean up resources"""
        self.player.stop()
        self.player.release()


# ============================================================================
# GAZE DETECTOR (adapted from main.py)
# ============================================================================

class GazeDetector:
    """Real-time gaze and head pose detection"""

    # MediaPipe landmark indices
    LEFT_EYE_IRIS = [474, 475, 476, 477]
    RIGHT_EYE_IRIS = [469, 470, 471, 472]
    LEFT_EYE_OUTER_CORNER = [33]
    LEFT_EYE_INNER_CORNER = [133]
    RIGHT_EYE_OUTER_CORNER = [362]
    RIGHT_EYE_INNER_CORNER = [263]

    # Indices for head pose estimation
    POSE_INDICES = [1, 33, 61, 199, 263, 291]

    def __init__(self, camera_id: int = 0, thresholds: GazeThresholds = None):
        self.thresholds = thresholds or GazeThresholds()

        # Initialize MediaPipe
        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )

        # Initialize camera
        self.cap = cv.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")

        # Angle smoothing buffer
        self.angle_buffer = deque(maxlen=self.thresholds.ANGLE_BUFFER_SIZE)

        # Debounce counters
        self.away_counter = 0
        self.looking_counter = 0
        self.face_lost_counter = 0

        # Current state
        self.is_looking_at_screen = True
        self.debug_info = {}

        # Calibration
        self.calibrated = False
        self.cal_pitch = 0
        self.cal_yaw = 0
        self.cal_roll = 0

    def calibrate(self):
        """Set current head position as the zero reference"""
        if self.angle_buffer:
            avg = np.mean(list(self.angle_buffer), axis=0)
            self.cal_pitch, self.cal_yaw, self.cal_roll = avg
            self.calibrated = True
            print(f"Calibrated: pitch={self.cal_pitch:.1f}, yaw={self.cal_yaw:.1f}")

    def _get_head_pose(self, landmarks_3d, img_w, img_h):
        """Calculate head pose angles (pitch, yaw, roll)"""
        points_3d = np.multiply(landmarks_3d[self.POSE_INDICES], [img_w, img_h, 1])
        points_2d = np.delete(points_3d, 2, axis=1).astype(np.float64)
        points_3d = points_3d.astype(np.float64)

        focal_length = img_w
        cam_matrix = np.array([
            [focal_length, 0, img_h / 2],
            [0, focal_length, img_w / 2],
            [0, 0, 1]
        ])
        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        success, rot_vec, trans_vec = cv.solvePnP(
            points_3d, points_2d, cam_matrix, dist_matrix
        )

        rotation_matrix, _ = cv.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv.RQDecomp3x3(rotation_matrix)

        pitch = angles[0] * 360
        yaw = angles[1] * 360
        roll = angles[2] * 360

        return pitch, yaw, roll

    def _get_iris_position(self, mesh_points):
        """Get iris positions relative to eye corners"""
        # Left eye
        (l_cx, l_cy), _ = cv.minEnclosingCircle(mesh_points[self.LEFT_EYE_IRIS])
        l_outer = mesh_points[self.LEFT_EYE_OUTER_CORNER][0]
        l_dx = l_cx - l_outer[0]
        l_dy = l_cy - l_outer[1]

        # Right eye
        (r_cx, r_cy), _ = cv.minEnclosingCircle(mesh_points[self.RIGHT_EYE_IRIS])
        r_outer = mesh_points[self.RIGHT_EYE_OUTER_CORNER][0]
        r_dx = r_cx - r_outer[0]
        r_dy = r_cy - r_outer[1]

        return (l_dx, l_dy), (r_dx, r_dy)

    def process_frame(self):
        """
        Process one frame and return gaze state.
        Returns: (is_looking_at_screen, frame_with_debug)
        """
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img_h, img_w = frame.shape[:2]
        results = self.mp_face_mesh.process(rgb_frame)

        # Default: assume looking at screen
        looking_away = False
        reason = "OK"

        if results.multi_face_landmarks:
            self.face_lost_counter = 0

            # Get mesh points
            mesh_points = np.array([
                np.multiply([p.x, p.y], [img_w, img_h]).astype(int)
                for p in results.multi_face_landmarks[0].landmark
            ])
            mesh_points_3d = np.array([
                [n.x, n.y, n.z] for n in results.multi_face_landmarks[0].landmark
            ])

            # Get head pose
            pitch, yaw, roll = self._get_head_pose(mesh_points_3d, img_w, img_h)
            self.angle_buffer.append([pitch, yaw, roll])

            if len(self.angle_buffer) >= 2:
                avg = np.mean(list(self.angle_buffer), axis=0)
                pitch, yaw, roll = avg

            # Apply calibration
            if self.calibrated:
                pitch -= self.cal_pitch
                yaw -= self.cal_yaw
                roll -= self.cal_roll

            # Get iris positions
            left_iris, right_iris = self._get_iris_position(mesh_points)

            # Store debug info
            self.debug_info = {
                'pitch': pitch,
                'yaw': yaw,
                'roll': roll,
                'left_iris': left_iris,
                'right_iris': right_iris,
                'face_detected': True
            }

            # Check if looking away based on HEAD POSE
            if abs(yaw) > self.thresholds.HEAD_YAW_THRESHOLD:
                looking_away = True
                reason = f"HEAD YAW: {yaw:.1f}°"
            elif abs(pitch) > self.thresholds.HEAD_PITCH_THRESHOLD:
                looking_away = True
                reason = f"HEAD PITCH: {pitch:.1f}°"

            # Check IRIS position (average of both eyes)
            avg_iris_x = (left_iris[0] + right_iris[0]) / 2
            avg_iris_y = (left_iris[1] + right_iris[1]) / 2

            # Note: For iris, we check if looking too far to the side
            # Positive values typically mean looking right/down
            # Adjust thresholds if needed based on your setup

            # Draw debug visualization
            self._draw_debug(frame, mesh_points, pitch, yaw, roll, reason, looking_away)

        else:
            # No face detected
            self.face_lost_counter += 1
            self.debug_info = {'face_detected': False}

            if self.face_lost_counter >= self.thresholds.FACE_LOST_FRAMES:
                looking_away = True
                reason = "NO FACE"

            cv.putText(frame, "NO FACE DETECTED", (50, 50),
                      cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Debounce logic to prevent flickering
        if looking_away:
            self.away_counter += 1
            self.looking_counter = 0
            if self.away_counter >= self.thresholds.LOOK_AWAY_FRAMES:
                self.is_looking_at_screen = False
        else:
            self.looking_counter += 1
            self.away_counter = 0
            if self.looking_counter >= self.thresholds.LOOK_BACK_FRAMES:
                self.is_looking_at_screen = True

        return self.is_looking_at_screen, frame

    def _draw_debug(self, frame, mesh_points, pitch, yaw, roll, reason, looking_away):
        """Draw debug information on frame"""
        h, w = frame.shape[:2]

        # Status indicator
        status_color = (0, 255, 0) if not looking_away else (0, 0, 255)
        status_text = "LOOKING AT SCREEN" if not looking_away else f"LOOKING AWAY: {reason}"
        cv.putText(frame, status_text, (10, 30),
                  cv.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        # Head pose angles
        cv.putText(frame, f"Pitch: {pitch:.1f}", (10, 60),
                  cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv.putText(frame, f"Yaw: {yaw:.1f}", (10, 80),
                  cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv.putText(frame, f"Roll: {roll:.1f}", (10, 100),
                  cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Thresholds
        cv.putText(frame, f"Thresholds - Yaw: {self.thresholds.HEAD_YAW_THRESHOLD}, Pitch: {self.thresholds.HEAD_PITCH_THRESHOLD}",
                  (10, h - 20), cv.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Draw iris circles
        for iris_indices in [self.LEFT_EYE_IRIS, self.RIGHT_EYE_IRIS]:
            center, radius = cv.minEnclosingCircle(mesh_points[iris_indices])
            cv.circle(frame, (int(center[0]), int(center[1])), int(radius), (255, 0, 255), 2)

        # Draw eye corners
        for corner in [self.LEFT_EYE_OUTER_CORNER, self.LEFT_EYE_INNER_CORNER,
                       self.RIGHT_EYE_OUTER_CORNER, self.RIGHT_EYE_INNER_CORNER]:
            cv.circle(frame, tuple(mesh_points[corner][0]), 3, (0, 255, 255), -1)

    def adjust_threshold(self, delta: float):
        """Adjust sensitivity (yaw and pitch thresholds)"""
        self.thresholds.HEAD_YAW_THRESHOLD = max(5, self.thresholds.HEAD_YAW_THRESHOLD + delta)
        self.thresholds.HEAD_PITCH_THRESHOLD = max(5, self.thresholds.HEAD_PITCH_THRESHOLD + delta)
        print(f"Thresholds: Yaw={self.thresholds.HEAD_YAW_THRESHOLD}, Pitch={self.thresholds.HEAD_PITCH_THRESHOLD}")

    def cleanup(self):
        """Release resources"""
        self.cap.release()


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", "-v", default="./video.mp4", help="Video file path")
    parser.add_argument("--camera", "-c", type=int, default=0, help="Camera ID")
    parser.add_argument("--no-preview", action="store_true", help="Hide camera preview")
    args = parser.parse_args()

    VIDEO_PATH = args.video
    CAMERA_ID = args.camera
    SHOW_DEBUG_WINDOW = not args.no_preview

    print("=" * 60)
    print("Gaze-triggered video player")
    print("=" * 60)
    print(f"Video: {VIDEO_PATH}")
    print(f"Camera: {CAMERA_ID}")
    print()
    print("Controls:")
    print("  'q' - Quit")
    print("  'c' - Calibrate (set current position as 'looking at screen')")
    print("  '+' - Decrease sensitivity (larger threshold)")
    print("  '-' - Increase sensitivity (smaller threshold)")
    print("=" * 60)

    # Check video file exists
    if not os.path.exists(VIDEO_PATH):
        print(f"\nERROR: Video file not found: {VIDEO_PATH}")
        print("Please place your video file at the specified path or update VIDEO_PATH")
        print("\nTo test, you can download a sample video:")
        print("  - Or change VIDEO_PATH to point to any .mp4 file you have")
        sys.exit(1)

    # Initialize components
    print("\nInitializing gaze detector...")
    thresholds = GazeThresholds()
    detector = GazeDetector(camera_id=CAMERA_ID, thresholds=thresholds)

    print("Initializing video player...")
    player = VideoPlayer(VIDEO_PATH)

    print("\nStarting... Look at the camera to calibrate.")
    print("Press 'c' when looking straight at the screen to calibrate.\n")

    video_is_playing = False

    try:
        while True:
            # Process gaze
            is_looking, frame = detector.process_frame()

            if frame is None:
                print("Camera error - no frame received")
                break

            # Trigger video based on gaze
            if is_looking:
                if video_is_playing:
                    player.stop()
                    video_is_playing = False
                    print("[STOP] Looking at screen - video stopped")
            else:
                if not video_is_playing:
                    player.play()
                    video_is_playing = True
                    print("[PLAY] Looking away - video playing!")

            # Show debug window
            if SHOW_DEBUG_WINDOW:
                # Add play state indicator
                state_text = "VIDEO: PLAYING" if video_is_playing else "VIDEO: STOPPED"
                state_color = (0, 0, 255) if video_is_playing else (0, 255, 0)
                cv.putText(frame, state_text, (frame.shape[1] - 200, 30),
                          cv.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)

                cv.imshow("Gaze Monitor (Press Q to quit)", frame)

            # Handle keyboard input
            key = cv.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('c'):
                detector.calibrate()
            elif key == ord('+') or key == ord('='):
                detector.adjust_threshold(2)
            elif key == ord('-'):
                detector.adjust_threshold(-2)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        print("Cleaning up...")
        player.cleanup()
        detector.cleanup()
        cv.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
