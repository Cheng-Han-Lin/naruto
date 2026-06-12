import cv2
import numpy as np
import os
import joblib

# --- ML 模型初始化 ---
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "hog_svm_rps.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

# HOG 參數 (需與訓練時一致)
hog = cv2.HOGDescriptor(
    _winSize=(64, 64),
    _blockSize=(16, 16),
    _blockStride=(8, 8),
    _cellSize=(8, 8),
    _nbins=9
)

# 類別映射 (英文避免亂碼)
LABEL_MAP = {0: "Rock", 1: "Scissors", 2: "Paper"}

def classify_hand_fast(roi_bytes, multi_hand_data):
    """
    雙手辨識版本：接收所有偵測到的手部關鍵點
    multi_hand_data: 是一個 List (Hands)，每個元素代表一隻手的 21 個關鍵點
    """
    try:
        num_hands = len(multi_hand_data)
        if num_hands == 0:
            return "No Hand", 0

        hand_info = []
        for h_idx in range(num_hands):
            pts = []
            raw_pts = multi_hand_data[h_idx]
            for i in range(len(raw_pts)):
                p = raw_pts[i]
                pts.append((float(p[0]), float(p[1])))

            tips = [4, 8, 12, 16, 20]
            fingers = []
            p0 = np.array(pts[0])
            
            # 拇指
            dist_4_9 = np.linalg.norm(np.array(pts[4]) - np.array(pts[9]))
            dist_2_9 = np.linalg.norm(np.array(pts[2]) - np.array(pts[9]))
            fingers.append(1 if dist_4_9 > dist_2_9 else 0)
            
            # 其他四指
            for i in range(1, 5):
                tip_dist = np.linalg.norm(np.array(pts[tips[i]]) - p0)
                joint_dist = np.linalg.norm(np.array(pts[tips[i]-2]) - p0)
                fingers.append(1 if tip_dist > joint_dist else 0)
            
            hand_info.append({
                "pts": pts,
                "fingers": fingers,
                "count": fingers.count(1)
            })

        # --- 綜合判定邏輯 ---
        total_fingers = sum(h["count"] for h in hand_info)
        final_label = f"Total Fingers: {total_fingers}"

        # 雙手結印特徵
        if num_hands >= 2:
            h1, h2 = hand_info[0], hand_info[1]
            dist_index_tips = np.linalg.norm(np.array(h1["pts"][8]) - np.array(h2["pts"][8]))
            
            # 寅 (Tiger): 雙手中心靠近，且食指尖端靠近
            if h1["count"] >= 2 and h2["count"] >= 2 and dist_index_tips < 0.15:
                final_label = "Tiger (寅)"
            # 巳 (Snake): 兩手手指收起且掌心極近
            elif total_fingers <= 2:
                dist_palms = np.linalg.norm(np.array(h1["pts"][0]) - np.array(h2["pts"][0]))
                if dist_palms < 0.2: final_label = "Snake (巳)"
            else:
                final_label = f"Dual Hands: {total_fingers}"
        else:
            # 單手邏輯
            h = hand_info[0]
            if h["count"] == 0: final_label = "Rock"
            elif h["count"] == 2: final_label = "Scissors"
            elif h["count"] == 5: final_label = "Paper"
            else: final_label = f"Fingers: {h['count']}"

        return final_label, total_fingers

    except Exception as e:
        return f"Error: {str(e)}", 0

def process_image_with_landmarks(image_bytes, rotation_degrees, landmarks_data):
    try:
        data = np.frombuffer(bytes(image_bytes), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return None, "Decode Error", 0

        h, w, _ = img.shape
        result_text = "Waiting..."
        display_finger_count = 0
        status_color = (0, 0, 255) 
        num_landmarks = 0

        if landmarks_data is not None:
            try:
                num_landmarks = landmarks_data.size()
            except AttributeError:
                num_landmarks = len(landmarks_data)

            if num_landmarks >= 21:
                status_color = (0, 255, 0)
                
                # 提取點座標
                pts = []
                for i in range(num_landmarks):
                    lm = landmarks_data.get(i)
                    px = int(float(lm.get(0)) * w)
                    py = int(float(lm.get(1)) * h)
                    pts.append((px, py))
                
                # 繪製關鍵點
                for pt in pts:
                    cv2.circle(img, pt, 3, (0, 255, 0), -1)

                # --- 1. 計算物理手指數量 (更魯棒的演算法) ---
                # 使用座標點之間的相對距離來判斷手指是否張開，這比單純比較 Y 座標更精準
                tips = [4, 8, 12, 16, 20]
                fingers = []
                
                # 取得手掌基準點 (Point 0)
                p0 = np.array(pts[0])
                
                # 拇指 (Thumb): 判斷點 4 與點 9 的距離是否大於點 2 與點 9 的距離
                # 這可以部分解決左手/右手的方向問題
                dist_4_9 = np.linalg.norm(np.array(pts[4]) - np.array(pts[9]))
                dist_2_9 = np.linalg.norm(np.array(pts[2]) - np.array(pts[9]))
                if dist_4_9 > dist_2_9: fingers.append(1)
                else: fingers.append(0)

                # 其他四指 (Index, Middle, Ring, Pinky)
                # 判斷指尖到手掌中心 (點 0) 的距離是否大於手指第二關節到點 0 的距離
                for i in range(1, 5):
                    tip_dist = np.linalg.norm(np.array(pts[tips[i]]) - p0)
                    joint_dist = np.linalg.norm(np.array(pts[tips[i]-2]) - p0)
                    if tip_dist > joint_dist: fingers.append(1)
                    else: fingers.append(0)
                
                physical_fingers = fingers.count(1)

                # --- 2. ML 推論 ---
                if model is not None:
                    x_coords = [p[0] for p in pts]
                    y_coords = [p[1] for p in pts]
                    min_x, max_x = min(x_coords), max(x_coords)
                    min_y, max_y = min(y_coords), max(y_coords)
                    bw, bh = max_x - min_x, max_y - min_y
                    cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
                    side = int(max(bw, bh) * 1.3)
                    
                    x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
                    x2, y2 = min(w, cx + side // 2), min(h, cy + side // 2)
                    
                    hand_roi = img[y1:y2, x1:x2]
                    if hand_roi.size > 0:
                        gray = cv2.cvtColor(hand_roi, cv2.COLOR_BGR2GRAY)
                        resized = cv2.resize(gray, (64, 64))
                        norm = cv2.equalizeHist(resized)
                        features = hog.compute(norm).flatten()
                        
                        prediction = model.predict([features])[0]
                        
                        # --- 3. 改進後的混合邏輯 (Hybrid Logic) ---
                        # A. 定義明確的猜拳特徵 (更加嚴謹)
                        # 石頭：所有手指都收起來 (0 根)
                        is_rock_rule = (physical_fingers == 0)
                        # 剪刀：只有食指跟中指張開 (2 根)，且拇指可能收起
                        is_scissors_rule = (physical_fingers == 2 and fingers[1] == 1 and fingers[2] == 1)
                        # 布：所有手指都張開 (5 根)
                        is_paper_rule = (physical_fingers == 5)

                        # B. 結合 ML 預測與規則判定
                        if is_rock_rule:
                            final_label = "Rock"
                            display_finger_count = 0
                        elif is_scissors_rule:
                            final_label = "Scissors"
                            display_finger_count = 2
                        elif is_paper_rule:
                            final_label = "Paper"
                            display_finger_count = 5
                        else:
                            # 如果規則不符合，參考 ML 預測，但需輔助檢查
                            if prediction == 0 and physical_fingers <= 1:
                                final_label = "Rock (ML)"
                            elif prediction == 1 and 1 <= physical_fingers <= 3:
                                final_label = "Scissors (ML)"
                            elif prediction == 2 and physical_fingers >= 4:
                                final_label = "Paper (ML)"
                            else:
                                final_label = f"Fingers: {physical_fingers}"
                            display_finger_count = physical_fingers

                        result_text = final_label
                        
                        # 繪製診斷 ROI
                        debug_v = cv2.resize(cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR), (128, 128))
                        img[0:128, w-128:w] = debug_v
                        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
                else:
                    result_text = f"Fingers: {physical_fingers}"
                    display_finger_count = physical_fingers

        # 診斷資訊繪製
        cv2.rectangle(img, (0, 0), (300, 65), (0, 0, 0), -1)
        cv2.putText(img, "HYBRID SYSTEM", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(img, f"DETECT: {result_text}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return buf.tobytes(), result_text, display_finger_count

    except Exception as e:
        return None, f"Error: {str(e)}", 0
