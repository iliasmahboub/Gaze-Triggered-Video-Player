# Gaze-triggered video player (Pygame version, no VLC required)
# python gaze_video_pygame.py --video your_video.mp4

import cv2 as cv
import numpy as np
import mediapipe as mp
import pygame
import time
import sys
import os
from collections import deque
from threading import Thread, Lock
import queue

# ============================================================================
# TUNABLE THRESHOLDS
# ============================================================================

class GazeThresholds:
    HEAD_YAW_THRESHOLD = 15      # Left/Right head turn
    HEAD_PITCH_THRESHOLD = 12   # Up/Down head tilt
    FACE_LOST_FRAMES = 3        # Frames without face before triggering
    LOOK_AWAY_FRAMES = 2        # Debounce: consecutive away frames
    LOOK_BACK_FRAMES = 2        # Debounce: consecutive looking frames
    ANGLE_BUFFER_SIZE = 5       # Smoothing


# ============================================================================
# VIDEO PLAYER (Pygame-based)
# ============================================================================

class PygameVideoPlayer:
    """Full-screen video player using Pygame + OpenCV"""

    def __init__(self, video_path: str):
        self.video_path = os.path.abspath(video_path)
        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        # Initialize pygame
        pygame.init()
        pygame.display.set_caption("Gaze Video")

        # Get screen size for fullscreen
        info = pygame.display.Info()
        self.screen_w, self.screen_h = info.current_w, info.current_h

        # Create fullscreen window (hidden initially)
        self.screen = None
        self.is_playing = False
        self.should_stop = False

        # Video capture
        self.video_cap = cv.VideoCapture(self.video_path)
        self.fps = self.video_cap.get(cv.CAP_PROP_FPS) or 30
        self.frame_time = 1.0 / self.fps

        # Preload first frame
        ret, self.first_frame = self.video_cap.read()
        if ret:
            self.first_frame = cv.cvtColor(self.first_frame, cv.COLOR_BGR2RGB)
            self.first_frame = cv.resize(self.first_frame, (self.screen_w, self.screen_h))
        self.video_cap.set(cv.CAP_PROP_POS_FRAMES, 0)

        # Thread for video playback
        self.play_thread = None
        self.lock = Lock()

    def _play_loop(self):
        """Video playback loop (runs in separate thread)"""
        # Create fullscreen window
        self.screen = pygame.display.set_mode(
            (self.screen_w, self.screen_h),
            pygame.FULLSCREEN | pygame.HWSURFACE | pygame.DOUBLEBUF
        )

        clock = pygame.time.Clock()

        while not self.should_stop:
            ret, frame = self.video_cap.read()

            if not ret:
                # Loop video
                self.video_cap.set(cv.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.video_cap.read()
                if not ret:
                    break

            # Convert frame for pygame
            frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            frame = cv.resize(frame, (self.screen_w, self.screen_h))
            frame = np.rot90(frame)  # Rotate for pygame
            frame = pygame.surfarray.make_surface(frame)

            # Draw frame
            self.screen.blit(frame, (0, 0))
            pygame.display.flip()

            # Process pygame events (allows window to close properly)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.should_stop = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.should_stop = True

            # Maintain frame rate
            clock.tick(self.fps)

        # Close fullscreen window
        pygame.display.quit()

    def play(self):
        """Start playing video in fullscreen"""
        if not self.is_playing:
            self.should_stop = False
            self.video_cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            self.play_thread = Thread(target=self._play_loop, daemon=True)
            self.play_thread.start()
            self.is_playing = True

    def stop(self):
        """Stop video playback"""
        if self.is_playing:
            self.should_stop = True
            if self.play_thread:
                self.play_thread.join(timeout=1.0)
            self.is_playing = False
            # Reset video position
            self.video_cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            # Re-initialize pygame display
            pygame.display.init()

    def cleanup(self):
        """Clean up resources"""
        self.should_stop = True
        if self.play_thread and self.play_thread.is_alive():
            self.play_thread.join(timeout=1.0)
        self.video_cap.release()
        pygame.quit()


# ============================================================================
# GAZE DETECTOR
# ============================================================================

class GazeDetector:
    """Real-time gaze and head pose detection"""

    POSE_INDICES = [1, 33, 61, 199, 263, 291]
    LEFT_EYE_IRIS = [474, 475, 476, 477]
    RIGHT_EYE_IRIS = [469, 470, 471, 472]
    LEFT_EYE_OUTER = [33]
    RIGHT_EYE_OUTER = [362]

    def __init__(self, camera_id: int = 0, thresholds: GazeThresholds = None):
        self.thresholds = thresholds or GazeThresholds()

        self.mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.8,
        )

        self.cap = cv.VideoCapture(camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")

        self.angle_buffer = deque(maxlen=self.thresholds.ANGLE_BUFFER_SIZE)

        # Counters for debouncing
        self.away_counter = 0
        self.looking_counter = 0
        self.face_lost_counter = 0

        self.is_looking_at_screen = True

        # Calibration
        self.calibrated = False
        self.cal_pitch = 0
        self.cal_yaw = 0

    def calibrate(self):
        """Set current position as looking at screen"""
        if self.angle_buffer:
            avg = np.mean(list(self.angle_buffer), axis=0)
            self.cal_pitch, self.cal_yaw = avg[0], avg[1]
            self.calibrated = True
            print(f"Calibrated: pitch={self.cal_pitch:.1f}, yaw={self.cal_yaw:.1f}")

    def process_frame(self):
        """Process one frame, return (is_looking_at_screen, frame)"""
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        results = self.mp_face_mesh.process(rgb)

        looking_away = False
        reason = "OK"

        if results.multi_face_landmarks:
            self.face_lost_counter = 0
            landmarks = results.multi_face_landmarks[0].landmark

            # Get points
            mesh_2d = np.array([np.multiply([p.x, p.y], [w, h]).astype(int) for p in landmarks])
            mesh_3d = np.array([[p.x, p.y, p.z] for p in landmarks])

            # Head pose
            pts_3d = np.multiply(mesh_3d[self.POSE_INDICES], [w, h, 1]).astype(np.float64)
            pts_2d = np.delete(pts_3d, 2, axis=1).astype(np.float64)

            cam = np.array([[w, 0, h/2], [0, w, w/2], [0, 0, 1]])
            _, rot_vec, _ = cv.solvePnP(pts_3d, pts_2d, cam, np.zeros((4,1)))
            rot_mat, _ = cv.Rodrigues(rot_vec)
            angles, _, _, _, _, _ = cv.RQDecomp3x3(rot_mat)

            pitch, yaw = angles[0] * 360, angles[1] * 360
            self.angle_buffer.append([pitch, yaw])

            if len(self.angle_buffer) >= 2:
                avg = np.mean(list(self.angle_buffer), axis=0)
                pitch, yaw = avg

            if self.calibrated:
                pitch -= self.cal_pitch
                yaw -= self.cal_yaw

            # Check thresholds
            if abs(yaw) > self.thresholds.HEAD_YAW_THRESHOLD:
                looking_away = True
                reason = f"YAW: {yaw:.1f}"
            elif abs(pitch) > self.thresholds.HEAD_PITCH_THRESHOLD:
                looking_away = True
                reason = f"PITCH: {pitch:.1f}"

            # Draw debug
            self._draw_debug(frame, mesh_2d, pitch, yaw, looking_away, reason)
        else:
            self.face_lost_counter += 1
            if self.face_lost_counter >= self.thresholds.FACE_LOST_FRAMES:
                looking_away = True
                reason = "NO FACE"
            cv.putText(frame, "NO FACE", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # Debounce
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

    def _draw_debug(self, frame, mesh_2d, pitch, yaw, looking_away, reason):
        color = (0, 0, 255) if looking_away else (0, 255, 0)
        status = f"AWAY: {reason}" if looking_away else "LOOKING AT SCREEN"
        cv.putText(frame, status, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv.putText(frame, f"P:{pitch:.0f} Y:{yaw:.0f}", (10, 55), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # Draw iris
        for iris in [self.LEFT_EYE_IRIS, self.RIGHT_EYE_IRIS]:
            c, r = cv.minEnclosingCircle(mesh_2d[iris])
            cv.circle(frame, (int(c[0]), int(c[1])), int(r), (255, 0, 255), 2)

    def adjust_threshold(self, delta):
        self.thresholds.HEAD_YAW_THRESHOLD = max(5, self.thresholds.HEAD_YAW_THRESHOLD + delta)
        self.thresholds.HEAD_PITCH_THRESHOLD = max(5, self.thresholds.HEAD_PITCH_THRESHOLD + delta)
        print(f"Thresholds: Y={self.thresholds.HEAD_YAW_THRESHOLD}, P={self.thresholds.HEAD_PITCH_THRESHOLD}")

    def cleanup(self):
        self.cap.release()


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", "-v", default="./video.mp4", help="Video file path")
    parser.add_argument("--camera", "-c", type=int, default=0, help="Camera ID")
    args = parser.parse_args()

    VIDEO_PATH = args.video
    CAMERA_ID = args.camera

    print("=" * 50)
    print("Gaze-triggered video (Pygame)")
    print("=" * 50)
    print(f"Video: {VIDEO_PATH}")
    print("Controls: q=quit, c=calibrate, +/-=sensitivity")
    print("=" * 50)

    if not os.path.exists(VIDEO_PATH):
        print(f"\nERROR: Video not found: {VIDEO_PATH}")
        print("Place your video file there or update VIDEO_PATH")
        sys.exit(1)

    print("\nInitializing...")
    detector = GazeDetector(camera_id=CAMERA_ID)
    player = PygameVideoPlayer(VIDEO_PATH)

    print("Ready! Press 'c' when looking at screen to calibrate.\n")

    video_playing = False

    try:
        while True:
            is_looking, frame = detector.process_frame()

            if frame is None:
                break

            # Control video
            if is_looking:
                if video_playing:
                    player.stop()
                    video_playing = False
                    print("[STOP] Looking at screen")
            else:
                if not video_playing:
                    player.play()
                    video_playing = True
                    print("[PLAY] Looking away!")

            # Show gaze monitor
            state = "PLAYING" if video_playing else "STOPPED"
            cv.putText(frame, f"Video: {state}", (frame.shape[1]-150, 30),
                      cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
            cv.imshow("Gaze Monitor (q=quit)", frame)

            key = cv.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                detector.calibrate()
            elif key in [ord('+'), ord('=')]:
                detector.adjust_threshold(2)
            elif key == ord('-'):
                detector.adjust_threshold(-2)

    except KeyboardInterrupt:
        pass
    finally:
        print("\nCleaning up...")
        player.cleanup()
        detector.cleanup()
        cv.destroyAllWindows()
        print("Done!")


if __name__ == "__main__":
    main()
