import cv2
import numpy as np
import mediapipe as mp
import pyautogui
import math
import time

# --- CẤU HÌNH ---
wCam, hCam = 640, 480
wScr, hScr = pyautogui.size()
frameR = 100 # Giảm vùng biên để thao tác dễ hơn
smoothening = 5 # Độ mượt

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Biến trạng thái
plocX, plocY = 0, 0
clocX, clocY = 0, 0
drag_active = False  # Trạng thái đang kéo thả
last_right_click = 0

def calculate_distance(p1, p2):
    # Tính khoảng cách theo Pixel
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

print("🖱️ DRAG & DROP MODE ACTIVATED")
print("👉 Chỉ ngón trỏ: Di chuyển")
print("✊ Kẹp chặt (Cái + Trỏ): Nắm & Kéo (Drag)")
print("🖐️ Thả tay: Drop / Click")
print("🤘 Cái + Giữa: Chuột phải")

try:
    while True:
        success, img = cap.read()
        img = cv2.flip(img, 1)
        h, w, c = img.shape
        
        # Vẽ khung vùng hoạt động
        cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR), (255, 0, 255), 2)
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                lmList = hand_landmarks.landmark
                
                # 1. Tọa độ các đầu ngón tay
                # Ngón trỏ (8)
                x1, y1 = int(lmList[8].x * w), int(lmList[8].y * h)
                # Ngón giữa (12)
                x2, y2 = int(lmList[12].x * w), int(lmList[12].y * h)
                # Ngón cái (4)
                # Chúng ta dùng tọa độ pixel để tính khoảng cách cho chính xác
                
                # 2. Logic Di chuyển Chuột (Luôn chạy để chuột mượt)
                # Chuyển đổi tọa độ
                x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
                y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))
                
                # Làm mượt (Smoothing)
                clocX = plocX + (x3 - plocX) / smoothening
                clocY = plocY + (y3 - plocY) / smoothening
                
                # Di chuyển chuột
                # Nếu đang Drag, chuột vẫn phải di chuyển theo tay
                pyautogui.moveTo(clocX, clocY)
                plocX, plocY = clocX, clocY

                # 3. Tính khoảng cách cho các hành động
                # Khoảng cách Cái - Trỏ (Dùng Pixel thực tế để chuẩn hơn)
                # lmList[n].x là tỉ lệ 0-1, nhân với w/h để ra pixel
                thumb_x, thumb_y = int(lmList[4].x * w), int(lmList[4].y * h)
                index_x, index_y = int(lmList[8].x * w), int(lmList[8].y * h)
                middle_x, middle_y = int(lmList[12].x * w), int(lmList[12].y * h)

                dist_grab = math.hypot(index_x - thumb_x, index_y - thumb_y)
                dist_right = math.hypot(middle_x - thumb_x, middle_y - thumb_y)

                # --- XỬ LÝ DRAG & DROP (KÉO THẢ) ---
                # Ngưỡng kẹp (Pixel): < 40 là chạm nhau
                if dist_grab < 40:
                    cv2.circle(img, (thumb_x, thumb_y), 15, (0, 255, 0), cv2.FILLED) # Xanh lá: Đang nắm
                    
                    if not drag_active:
                        pyautogui.mouseDown() # Nhấn giữ chuột trái
                        drag_active = True
                        print("✊ Holding...")
                else:
                    # Nếu khoảng cách xa ra và đang nắm -> Thả
                    if drag_active:
                        pyautogui.mouseUp() # Thả chuột trái
                        drag_active = False
                        print("🖐️ Released/Clicked")
                    
                    # Vẽ màu đỏ khi thả (chế độ di chuyển)
                    cv2.circle(img, (index_x, index_y), 10, (0, 0, 255), cv2.FILLED)

                # --- XỬ LÝ RIGHT CLICK (CHUỘT PHẢI) ---
                if dist_right < 40:
                    cv2.circle(img, (middle_x, middle_y), 15, (255, 255, 0), cv2.FILLED)
                    if time.time() - last_right_click > 0.5: # Debounce
                        pyautogui.rightClick()
                        last_right_click = time.time()
                        print("Right Click")

        cv2.imshow("AI Mouse - Drag Mode", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass
finally:
    if drag_active: pyautogui.mouseUp() # Đảm bảo thả chuột khi tắt
    cap.release()
    cv2.destroyAllWindows()