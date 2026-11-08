import cv2
import mediapipe as mp
import socket
import time
import math
import pyttsx3
import threading
import queue
import json
import sounddevice as sd
import numpy as np
from collections import deque
from vosk import Model, KaldiRecognizer


speech_queue = queue.Queue()

def speech_worker():
    engine = pyttsx3.init()

    
    engine.setProperty('rate', 155)
    while True:
        text = speech_queue.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except:
            pass
        speech_queue.task_done()

threading.Thread(target=speech_worker, daemon=True).start()

def speak(text):
    speech_queue.put(text)

# ================= 2. TELEMATICS RECORDER =================
telematics_logs = []

def log_event(event_text):
    timestamp = time.strftime('%H:%M:%S')
    log_line = f"[{timestamp}] {event_text}"
    telematics_logs.append(log_line)
    print(f">> LOG: {log_line}")

# ================= 3. GEOMETRY =================
def distance(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def get_ear(landmarks):
    v1 = distance(landmarks[1], landmarks[5])
    v2 = distance(landmarks[2], landmarks[4])
    h = distance(landmarks[0], landmarks[3])
    return (v1 + v2) / (2.0 * h) if h > 0 else 0.0

def get_mar(landmarks):
    v = distance(landmarks[1], landmarks[7])
    h = distance(landmarks[0], landmarks[4])
    return v / h if h > 0 else 0.0

# ================= 4. NETWORK (ESP32) =================
ESP_IP = '192.168.209.205'
ESP_PORT = 80
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.settimeout(2.0)
connected = False

try:
    print(f"Connecting to ESP32 at {ESP_IP}...")
    client_socket.connect((ESP_IP, ESP_PORT))
    client_socket.setblocking(False)
    connected = True
    print("STATUS: Connected to ESP32 successfully!")
    log_event("Connected to ESP32.")
except Exception as e:
    print(f"STATUS: Offline Mode ({e})")

last_sent_cmd = ''

def send_to_esp(cmd, force=False):
    global connected, last_sent_cmd
    if not connected:
        return
    if not force and cmd == last_sent_cmd and cmd != 'S':
        return
    try:
        client_socket.sendall((cmd + '\n').encode('utf-8'))
        last_sent_cmd = cmd
        print(f"Sent to ESP32: {cmd}")
    except Exception as e:
        print(f"Socket send failed: {e}")
        connected = False

# ================= 5. MEDIAPIPE (FACE + HANDS) =================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# === NEW: HAND TRACKING ===
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 81, 13, 311, 291, 402, 14, 178]

cap = cv2.VideoCapture(0)

# ================= 6. TIMERS & STATES =================
sleep_start = 0
obstacle_detected = False
alertness = 100.0
emergency_locked = False
driver_missing = False
no_driver_start = 0
last_driver_voice_warn = 0

current_motion = 'S'
motion_end_time = 0
hand_command = None 

# === CV ADDITIONS INIT ===
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
ear_history = deque(maxlen=100)
green_buffer = deque(maxlen=120)
time_buffer = deque(maxlen=120)
bpm = 0
night_vision_active = False

# ================= 7. VOSK LOCAL VOICE =================
FORWARD_TRIGGERS = ["forward", "front", "go", "ahead", "for word", "ford", "move"]
BACK_TRIGGERS = ["back", "reverse", "backward", "behind"]
RIGHT_TRIGGERS = ["right", "write"]
LEFT_TRIGGERS = ["left", "lift"]
STOP_TRIGGERS = ["stop", "halt", "pause", "wait"]

def run_vosk():
    global current_motion, motion_end_time, obstacle_detected, alertness, emergency_locked, driver_missing
    try:
        model = Model("model")
        rec = KaldiRecognizer(model, 16000)
        
        def audio_callback(indata, frames, time_info, status):
            global current_motion, motion_end_time, obstacle_detected, alertness, emergency_locked, driver_missing
            if rec.AcceptWaveform(bytes(indata)):
                res = json.loads(rec.Result())
                word = res.get("text", "").lower()
                if not word:
                    return
                
                print(f"Local Voice Heard: '{word}'")

                if driver_missing:
                    speak("Driver missing! Controls locked.")
                    return

                if alertness <= 5.0:
                    speak("Critical danger! Emergency brake engaged. Controls locked.")
                    return

                if any(k in word for k in FORWARD_TRIGGERS):
                    if obstacle_detected:
                        speak("Obstacle ahead!")
                    else:
                        current_motion = 'F'
                        motion_end_time = time.time() + 2.0
                        send_to_esp('F')
                        speak("Moving forward")
                elif any(k in word for k in BACK_TRIGGERS):
                    current_motion = 'B'
                    motion_end_time = time.time() + 1.8
                    send_to_esp('B')
                    speak("Reversing")
                elif any(k in word for k in RIGHT_TRIGGERS):
                    current_motion = 'R'
                    motion_end_time = time.time() + 0.46
                    send_to_esp('R')
                    speak("Turning right")
                elif any(k in word for k in LEFT_TRIGGERS):
                    current_motion = 'L'
                    motion_end_time = time.time() + 0.46
                    send_to_esp('L')
                    speak("Turning left")
                elif any(k in word for k in STOP_TRIGGERS):
                    current_motion = 'S'
                    motion_end_time = 0
                    send_to_esp('S')
                    speak("Stopping")

        with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16', channels=1, callback=audio_callback):
            while True:
                time.sleep(0.1)
    except Exception as e:
        print(f"Vosk error: {e}")

threading.Thread(target=run_vosk, daemon=True).start()

# ================= 8. MAIN PROCESSING LOOP =================
last_heartbeat_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)

    # === NEW: AUTO NIGHT-VISION (CLAHE) ===
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.mean(gray_frame) < 70:  # If image is very dark
        night_vision_active = True
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_clahe = clahe.apply(l)
        lab_merged = cv2.merge((l_clahe, a, b))
        frame = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)
    else:
        night_vision_active = False

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process both Face and Hands
    results = face_mesh.process(rgb)
    hand_results = hands.process(rgb)

    if connected:
        try:
            msg = client_socket.recv(1024).decode('utf-8', errors='ignore')
            if 'W' in msg:
                obstacle_detected = True
                if current_motion == 'F':
                    current_motion = 'S'
                    send_to_esp('S')
            elif 'F' in msg:
                obstacle_detected = False
        except (BlockingIOError, socket.timeout):
            pass
        except Exception:
            connected = False

    eye_state = 'O'
    is_yawn = False
    ear_val = 0.0
    now = time.time()
    hand_command = None 

    # === NEW: HAND GESTURE LOGIC ===
    if hand_results.multi_hand_landmarks and not driver_missing and alertness > 5.0:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            index_open = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y < lm[mp_hands.HandLandmark.INDEX_FINGER_PIP].y
            middle_open = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y < lm[mp_hands.HandLandmark.MIDDLE_FINGER_PIP].y
            ring_open = lm[mp_hands.HandLandmark.RING_FINGER_TIP].y < lm[mp_hands.HandLandmark.RING_FINGER_PIP].y
            pinky_open = lm[mp_hands.HandLandmark.PINKY_TIP].y < lm[mp_hands.HandLandmark.PINKY_PIP].y

            if not index_open and not middle_open and not ring_open and not pinky_open:
                hand_command = 'S'
            elif index_open and middle_open and ring_open and pinky_open:
                hand_command = 'F'
            elif index_open and middle_open and ring_open and not pinky_open:
                hand_command = 'B'
            elif index_open and middle_open and not ring_open and not pinky_open:
                hand_command = 'L'
            elif index_open and not middle_open and not ring_open and not pinky_open:
                hand_command = 'R'

            mp.solutions.drawing_utils.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    if hand_command:
        if hand_command == 'S' and current_motion != 'S':
            current_motion = 'S'
            motion_end_time = 0
            send_to_esp('S')
            log_event("Hand Gesture: Stop (Fist)")
        elif hand_command == 'F' and current_motion != 'F':
            if obstacle_detected:
                speak("Obstacle ahead!")
            else:
                current_motion = 'F'
                motion_end_time = time.time() + 2.0
                send_to_esp('F')
                log_event("Hand Gesture: Forward (Open Palm)")
        elif hand_command == 'B' and current_motion != 'B':
            current_motion = 'B'
            motion_end_time = time.time() + 1.8
            send_to_esp('B')
            log_event("Hand Gesture: Backward (3 Fingers)")
        elif hand_command == 'R' and current_motion != 'R':
            current_motion = 'R'
            motion_end_time = time.time() + 0.46
            send_to_esp('R')
            log_event("Hand Gesture: Right (1 Finger)")
        elif hand_command == 'L' and current_motion != 'L':
             current_motion = 'L'
             motion_end_time = time.time() + 0.46
             send_to_esp('L')
             log_event("Hand Gesture: Left (2 Fingers)")

    # رصد وجود السائق
    if results.multi_face_landmarks:
        no_driver_start = 0
        driver_missing = False
        for fl in results.multi_face_landmarks:
            rh = [fl.landmark[i] for i in RIGHT_EYE]
            lh = [fl.landmark[i] for i in LEFT_EYE]
            m_pts = [fl.landmark[i] for i in MOUTH]

            ear_val = (get_ear(rh) + get_ear(lh)) / 2.0
            mar_val = get_mar(m_pts)
            ear_history.append(ear_val) # حفظ القيمة للرسم البياني

            # === NEW: rPPG HEART RATE MEASUREMENT ===
            h, w, _ = frame.shape
            fx, fy = int(fl.landmark[10].x * w), int(fl.landmark[10].y * h) # نقطة الجبهة
            if fy > 15 and fy < h-15 and fx > 15 and fx < w-15:
                roi = frame[fy-10:fy+10, fx-10:fx+10] # اقتطاع مربع من الجبهة
                g_mean = np.mean(roi[:, :, 1]) # استخراج اللون الأخضر
                green_buffer.append(g_mean)
                time_buffer.append(now)
                cv2.rectangle(frame, (fx-10, fy-10), (fx+10, fy+10), (0, 255, 0), 1)
            
            # حساب النبض إذا امتلأ المؤقت
            if len(green_buffer) == 120:
                g_arr = np.array(green_buffer)
                g_arr = g_arr - np.mean(g_arr) # تنقية الإشارة (Detrending)
                zero_crossings = np.where(np.diff(np.sign(g_arr)) > 0)[0]
                if len(zero_crossings) > 1:
                    time_diff = time_buffer[-1] - time_buffer[0]
                    calc_bpm = int((len(zero_crossings) / time_diff) * 60)
                    # تصفية القيم المنطقية لقلب الإنسان الطبيعي
                    if 50 < calc_bpm < 140:
                        bpm = calc_bpm

            if ear_val < 0.24:
                eye_state = 'C'
            elif ear_val < 0.28:
                eye_state = 'H'

            if mar_val > 0.55:
                is_yawn = True
    else:
        ear_history.append(0.0)
        if no_driver_start == 0:
            no_driver_start = now
        elif (now - no_driver_start) > 1.0:
            driver_missing = True
            if current_motion != 'S':
                current_motion = 'S'
                motion_end_time = 0
                send_to_esp('S', force=True)
            if now - last_driver_voice_warn > 4.0:
                speak("No driver detected! Please return to seat.")
                last_driver_voice_warn = now

  # حساب النسبة (Alertness Logic)
    if not driver_missing:
        # 1. تأثير إغلاق العين (النعاس الشديد)
        if eye_state == 'C':
            if sleep_start == 0:
                sleep_start = now
            if (now - sleep_start) > 0.4:
                alertness = max(0.0, alertness - 1.0) # خصم متزن ومنطقي (ليس سريعاً جداً)
        else:
            sleep_start = 0

        # 2. تأثير التثاؤب (الإرهاق)
        if is_yawn:
            alertness = max(0.0, alertness - 0.5)

        # 3. تأثير نبض القلب (ميزة بصرية مبهرة للجنة - لا توقف السيارة)
        if bpm > 0:
            if bpm < 60: 
                cv2.putText(frame, "WARNING: LOW HEART RATE!", (225, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            elif bpm > 120: 
                cv2.putText(frame, "WARNING: HIGH HEART RATE!", (225, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # 4. الاستشفاء السريع (العودة للوضع الطبيعي بمجرد فتح العين)
        if eye_state == 'O' and not is_yawn:
            alertness = min(100.0, alertness + 1.5) # ترتفع النسبة بسرعة لتعود السيارة للعمل
    # فرامل الطوارئ والتوقف الحتمي
    if alertness <= 5.0:
        if not emergency_locked:
            emergency_locked = True
            log_event(f"CRITICAL: Emergency Brake Activated at {int(alertness)}%! Vehicle Stopped.")
            speak("Emergency stop! Critical fatigue! Vehicle stopped!")
            if current_motion != 'S':
                current_motion = 'S'
                motion_end_time = 0
                send_to_esp('S', force=True)
    elif alertness >= 20.0:
        if emergency_locked:
            emergency_locked = False
            log_event("System recovered: Driver alert. Controls restored.")
            speak("Driver alert. Controls restored.")

    if current_motion != 'S' and now > motion_end_time:
        current_motion = 'S'
        send_to_esp('S')

    if now - last_heartbeat_time > 0.25:
        if driver_missing:
            state_cmd = 'N'
        elif alertness <= 5.0:
            state_cmd = 'C'  
        elif alertness <= 20.0:
            state_cmd = 'D'  
        elif alertness <= 50.0:
            state_cmd = 'H'  
        else:
            state_cmd = 'O'  

        send_to_esp(state_cmd, force=True)
        last_heartbeat_time = now

    # ================= 9. HUD DISPLAY =================
    cv2.rectangle(frame, (10, 10), (460, 130), (25, 25, 25), -1)
    
    conn_str = "CONNECTED" if connected else "OFFLINE"
    conn_col = (0, 255, 0) if connected else (0, 0, 255)
    cv2.putText(frame, f"ESP: {conn_str}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, conn_col, 2)
    cv2.putText(frame, f"EAR: {ear_val:.2f} | Eye: {eye_state}", (200, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    if driver_missing:
        theme_color = (0, 0, 255)  
        msg_text = "NO DRIVER DETECTED! RETURN TO SEAT"
    elif alertness <= 5.0:
        theme_color = (0, 0, 255)  
        msg_text = "EMERGENCY BRAKE: CRITICAL STOP (<=5%)"
    elif alertness <= 20.0:
        theme_color = (0, 0, 255)  
        msg_text = "CRITICAL WARNING: HIGH DANGER (<20%)"
    elif alertness <= 50.0:
        theme_color = (0, 255, 255)  
        msg_text = "WARNING: DROWSINESS DETECTED (20-50%)"
    else:
        theme_color = (0, 255, 0)  
        gesture_msg = f" | Hand: {hand_command}" if hand_command else ""
        msg_text = f"CMD: {current_motion} | OBS: {obstacle_detected}{gesture_msg}"

    cv2.putText(frame, msg_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, theme_color, 2)

    bar_width = int((alertness / 100.0) * 190)
    cv2.rectangle(frame, (20, 80), (210, 100), (70, 70, 70), 1)
    cv2.rectangle(frame, (20, 80), (20 + bar_width, 100), theme_color, -1)
    cv2.putText(frame, f"Alertness: {int(alertness)}%", (225, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.55, theme_color, 2)

    # === NEW: HUD FOR ADVANCED CV FEATURES ===
    # 1. Night Vision Indicator
    if night_vision_active:
        cv2.putText(frame, "NIGHT-VISION ACTIVE", (470, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    
    # 2. rPPG Heart Rate Display
    cv2.putText(frame, f"Heart Rate: {bpm} BPM", (470, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # 3. Live EAR Plot (Oscilloscope)
    cv2.rectangle(frame, (470, 80), (630, 130), (40, 40, 40), -1)
    plot_pts = []
    for i, val in enumerate(ear_history):
      
        y = int(130 - ((val - 0.15) / 0.2) * 50)
        y = max(80, min(130, y))
        plot_pts.append([470 + int(i * 1.6), y])
    
    if len(plot_pts) > 1:
        cv2.polylines(frame, [np.array(plot_pts, dtype=np.int32)], False, (0, 255, 0), 1)
    cv2.putText(frame, "Live Eye Plot", (475, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    cv2.imshow("Driver Telematics & ADAS Control", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

with open("telematics_log.txt", "w", encoding="utf-8") as f:
    for item in telematics_logs:
        f.write(item + "\n")

if connected:
    try:
        client_socket.close()
    except:
        pass