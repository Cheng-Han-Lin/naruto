# HelloAndroid-Chaquopy 專案開發紀錄：ML 手勢辨識升級篇

本文件紀錄了專案從「傳統規則式 OpenCV 演算法」升級為「機器學習 (ML) 驅動架構」的完整過程。

## 1. 初始狀態分析
*   **技術棧**：Android CameraX + Chaquopy (Python 3.10) + OpenCV。
*   **原辨識邏輯**：基於膚色偵測與凸缺陷 (Convexity Defects) 計算指縫數量。
*   **優點**：架構簡單，無須額外模型。
*   **缺點**：極易受背景雜訊、光線、手掌角度影響。

## 2. ML 技術概念導入
為符合教學要求，我們引入了以下深度學習概念：
*   **ML (Machine Learning)**：讓程式透過數據特徵自動判定手勢。
*   **CNN (卷積神經網路)**：專用於影像特徵提取的核心技術。
*   **MobileNet**：針對行動裝置優化的輕量化模型架構。

## 3. 升級歷程與技術轉折

### 階段一：嘗試 MediaPipe Python 版 (失敗)
*   **行動**：嘗試在 `build.gradle` 的 `pip` 中安裝 `mediapipe`。
*   **結果**：失敗。報錯 `No matching distribution found for mediapipe`。
*   **分析**：Chaquopy 暫不支持 Android 版的 MediaPipe Python 輪子。

### 階段二：改採 Hybrid ML (混合式) 架構 (成功)
*   **新架構**：
    1.  **Java 端 (ML 引擎)**：集成 Google 官方 **MediaPipe Android SDK**，直接運行 `hand_landmarker.task` 模型。
    2.  **模型文件**：下載 `hand_landmarker.task` 並置於 `assets` 資料夾。
    3.  **Python 端 (邏輯判定)**：接收 Java 傳來的 21 個關鍵點座標，進行手勢分類。

### 階段三：重大問題修復 (排錯紀錄)
*   **ArrayList 報錯**：解決 Python 無法使用 `len()` 讀取 Java `ArrayList` 的問題，改用 `.size()`。
*   **全綠畫面 (Green Screen)**：
    *   **原因**：影像傳輸過程中格式不相容或 AI 處理失敗回傳空數據。
    *   **對策**：統一使用高品質 PNG/JPEG 格式，並在 Java 端加入「若未偵測到手則顯示原圖」的防護機制。
*   **影像旋轉問題**：修正相機感測器與 AI 模型座標系不一致，加入 Java 端預旋轉邏輯。

## 4. 最終版本功能特點
*   **21 點即時追蹤**：畫面上顯示綠色 AI 偵測點與骨架連線。
*   **高穩定辨識**：
    *   **石頭**：0 根手指張開。
    *   **剪刀**：食指與中指張開。
    *   **布**：5 根手指張開。
*   **效能優化**：採用高品質 JPEG 80 傳輸，在維持辨識率的前提下提升 FPS。

## 5. 技術總結：推論 (Inference) vs 訓練 (Training)
本專案目前運作於 **「推論階段」**。我們使用的是 Google 預訓練好的 MobileNetV2 變體模型，在手機端進行即時運算。系統具備強大的泛化能力，無須在手機上重新訓練即可達成高精準度的手勢辨識。

## 6. 自定義模型升級 (2026-06-10)
*   **技術變更**：從「基於 MediaPipe 關鍵點的規則判定」升級為「HOG + SVM 機器學習分類器」。
*   **模型檔案**：使用使用者訓練的 `hog_svm_rps.pkl`。
*   **特徵提取**：
    *   利用 MediaPipe 偵測手部關鍵點並計算 Bounding Box。
    *   擷取手部 ROI 並縮放至 64x64。
    *   提取 1764 維 HOG 特徵。
*   **分類器**：LinearSVC (Scikit-learn)。
*   **依賴新增**：`scikit-learn`, `joblib`。

---
*紀錄生成日期：2026-06-10*
*狀態：已更換為自定義 HOG-SVM 模型，辨識邏輯已更新*
