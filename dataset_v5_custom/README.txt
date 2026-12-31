垃圾分類機械臂 — V5 自建 YOLO 資料集

來源：使用者提供的 pic.rar（2026-12-22 影像檔名）
本資料集未加入先前的公開／通用垃圾資料集。

分類編號：0 paper、1 plastic、2 metal
切分結果（每張圖目前包含一個標註物件）：
類別       train   valid   test   合計
paper        209      42     42    293
plastic      135      33     34    202
metal        116      28     29    173
總計         460     103    105    668

切分原則：
- 依類別、拍攝時間與目視檢查的姿態／拍攝區段，將連續照片成段分配；同類同來源同秒的照片不跨組。
- 61 張 IMG 開頭的手機照片（依檔名與影像尺寸推定）全放訓練集，另有 399 張 WIN 開頭的 1280×720 Webcam 照片進入訓練集。
- valid（103 張）和 test（105 張）完全使用 WIN 開頭的 1280×720 Webcam 照片，以接近部署場景。
- 原始 669 張圖片各有 1 份標籤；已檢查圖片解碼、檔名配對、類別 ID、標籤數值與框座標範圍。
- 完全相同的 IMG20261222173349.jpg 和 IMG20261222173349 (1).jpg 標註框座標略異。保留無 (1) 的原檔與其對應原始標籤，另一份排除，故剩 668 張。其餘影像及標籤皆未改動。
- 仍可能有同一實體垃圾、相近姿態及背景出現在不同組。此資料集不能代表全新物件的獨立泛化測試。建議日後新增獨立拍攝、未參與訓練的物件與空背景照片。
- 尚未逐張人工複核框選是否緊密、所有垃圾是否實際可夾取，也未執行模型訓練或測試。

使用方法（Windows Anaconda Prompt）：
1. 解壓縮至 C:\Users\user\Desktop\garbage
   最終位置應為 C:\Users\user\Desktop\garbage\dataset_v5_custom\data.yaml
   如果解壓縮到其他位置，修改 data.yaml 的 path。
2. conda activate garbage_yolo
3. cd /d C:\Users\user\Desktop\garbage
4. 使用通用預訓練 YOLO11n 權重（若本機尚未有 yolo11n.pt，需先取得）：
   yolo detect train model=yolo11n.pt data=dataset_v5_custom/data.yaml epochs=50 imgsz=512 batch=16 device=0 workers=0 name=garbage_v5_custom patience=20
5. 另可使用既有 V2 權重遷移學習（僅使用這份自建資料集重新訓練）：
   yolo detect train model="runs/detect/garbage_v2/weights/best.pt" data=dataset_v5_custom/data.yaml epochs=50 imgsz=512 batch=16 device=0 workers=0 name=garbage_v5_transfer patience=20
6. 訓練完成後使用同一份 test 進行評估（依實際訓練輸出目錄修改 model 路徑）：
   yolo detect val model="runs/detect/garbage_v5_custom/weights/best.pt" data=dataset_v5_custom/data.yaml split=test imgsz=512 device=0 workers=0 plots=True name=garbage_v5_test

split_manifest.csv 記錄每一張原圖的分類、拍攝來源推定、時間、切分、原始 SHA-256 與排除原因，供追溯。
