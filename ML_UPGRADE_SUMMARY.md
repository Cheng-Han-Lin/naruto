# HelloAndroid-Chaquopy ML 升級總結報告 (2026-06-10)

本文件摘要紀錄了本次針對手勢辨識系統進行的機器學習模型更換與邏輯優化過程。

## 1. 核心技術變動
*   **模型更換**：從原有的規則式判定升級為使用者訓練的 **HOG-SVM 機器學習模型** (`hog_svm_rps.pkl`)。
*   **特徵提取**：採用 **HOG (Histogram of Oriented Gradients)** 描述符，將手部影像轉化為 1764 維的特徵向量。
*   **環境適應**：引入了灰階化 (Grayscale) 與直方圖等化 (Histogram Equalization) 技術，提升在不同光影環境下的穩定性。

## 2. 混合動力辨識系統 (Hybrid System)
為了解決單一 ML 模型可能產生的誤判（如「剪刀」辨識困難或「布」誤判為「石頭」），開發了混合邏輯架構：

| 手勢 | 判定規則 | 顯示標籤 | 手指數量回傳 |
| :--- | :--- | :--- | :--- |
| **石頭** | 物理手指 0 根 | `Rock (ML)` 或 `Rock (Rule)` | 0 |
| **剪刀** | 物理手指 2 根 (限食指與中指) | `Scissors (ML)` 或 `Scissors (Hybrid)` | 2 |
| **布** | 物理手指 5 根 | `Paper (ML)` 或 `Paper (Hybrid)` | 5 |
| **其他** | 不符合上述特定形狀 | `Fingers: X` (實測數量) | X |

## 3. 主要優化項目
*   **正方形 ROI 擷取**：自動計算手部中心並擷取 1.3 倍邊長的正方形區域，避免縮放時影像形變導致特徵失真。
*   **診斷小視窗**：在畫面右上角即時顯示「AI 看到的影像」，方便觀察預處理效果。
*   **亂碼修正**：全面改用英文標籤 (Rock, Scissors, Paper) 傳遞，解決 Android 端顯示 `????` 的編碼問題。
*   **防呆機制**：非猜拳手勢不再亂歸類，改為直接顯示手指數量。

## 4. 檔案變動
*   `app/src/main/python/hog_svm_rps.pkl`: 新增的機器學習模型。
*   `app/src/main/python/opencv_process.py`: 核心處理邏輯更新。
*   `app/build.gradle`: 新增 `scikit-learn` 與 `joblib` 依賴。

---
*文件狀態：已完成部署與測試優化*
