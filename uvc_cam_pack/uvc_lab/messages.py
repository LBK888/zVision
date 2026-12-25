"""Explains the errors of cameras, files, settings and analysis in the language of the user.

These errors come from other processes and threads as English text, so they are recognised here, where
they are shown. The original always stays in the log and behind "Show details"."""
from __future__ import annotations

import re

from .i18n import TEXT, tr

# The names of settings as the pages show them.
NAMES = {"width": "width", "height": "height", "fps": "fps", "warmup_s": "warmup", "interval_s": "interval", "duration_s": "duration",
         "min_free_gb": "reserve", "video_fps": "video_fps", "segment_s": "segment", "video_bitrate_mbps": "bitrate", "image_format": "image_format",
         "video_container": "container", "consensus": "consensus", "consensus_iou": "vote_iou", "iou_threshold": "iou", "imgsz": "imgsz",
         "max_age": "max_age", "min_hits": "min_hits", "gating_px": "gating", "confidence": "confidence", "settle_s": "settle", "timeout_s": "timeout",
         "exposure": "exposure", "focus": "focus", "gain": "gain", "single_diameter_px": "single_size", "single_min_area_px2": "single_min",
         "single_max_area_px2": "single_max", "single_difference": "single_difference", "single_samples": "single_samples"}

# (what the program says, 繁體中文, English or None for the original, 日本語); {1} is the first part in brackets
MESSAGES = [(re.compile(pattern), words) for pattern, *words in [
    # ---- camera and recording
    (r"(\S+): camera read failed", "相機 {1} 讀不到影像。請檢查連接線，或換一個 USB 埠。", "Camera {1} gives no images. Check the cable or use another USB port.", "カメラ {1} から画像を取得できません。ケーブルを確認するか、別の USB ポートを使ってください。"),
    (r"(\S+): unexpected frame dimensions \((\d+), (\d+).*", "相機 {1} 給的影像是 {3}×{2}，與設定的解析度不同。請在 01 重新選擇解析度。", "Camera {1} gives images of {3}×{2}, not the resolution that was set. Choose the resolution again in step 01.", "カメラ {1} の画像は {3}×{2} で、設定した解像度と異なります。01 で解像度を選び直してください。"),
    (r"(\S+): no fresh frame", "相機 {1} 太久沒有送出新影像。請檢查連接，或降低解析度與 FPS。", "Camera {1} sent no new image for too long. Check the connection, or lower the resolution or FPS.", "カメラ {1} から新しい画像が届きません。接続を確認するか、解像度や FPS を下げてください。"),
    (r"Capture stopped|Capture cancelled during startup", "拍攝已停止。", "The recording was stopped.", "撮影を停止しました。"),
    (r"Low disk space reserve reached", "磁碟剩餘空間已到保留下限，拍攝已停止。已經存好的檔案不受影響。", "The disk is down to the space to keep free, so the recording was stopped. Files already saved are safe.", "ディスクの空きが確保する容量に達したため、撮影を停止しました。保存済みのファイルに影響はありません。"),
    (r"Estimated storage exceeds free space after reserve", "預估的檔案大小超過可用空間。請換一個資料夾、縮短時間，或減少儲存的檔案種類。", "The recording would need more space than is free. Choose another folder, a shorter time or fewer kinds of files.", "予想サイズが空き容量を超えます。別のフォルダを選ぶか、時間を短くするか、保存する種類を減らしてください。"),
    (r"Camera startup timed out", "相機沒有在時間內啟動。請重新連接相機後再試。", "The camera did not start in time. Reconnect it and try again.", "カメラが時間内に起動しませんでした。接続し直してからもう一度お試しください。"),
    (r"Writer queue full.*", "磁碟來不及寫入，為避免漏失影像，拍攝已停止。請降低 FPS 或解析度，或改存到較快的磁碟。", "The disk could not keep up, so the recording was stopped before images were lost. Lower the FPS or resolution, or use a faster disk.", "書き込みが間に合わないため、画像の欠落を避けて撮影を停止しました。FPS や解像度を下げるか、より速いディスクを使ってください。"),
    (r"Writer did not stop; output is marked incomplete for recovery", "儲存程序沒有正常結束，這次紀錄標記為未完成。請重新啟動程式後再拍攝。", "Saving did not end properly, so this recording is marked as incomplete. Restart the program before recording again.", "保存処理が正常に終了せず、この記録は未完了とされました。プログラムを再起動してから撮影してください。"),
    (r"Cannot open camera (\S+)|Cannot open (\S+): .*", "無法開啟相機 {1}。它可能正被其他程式使用，或已經拔除。", "Camera {1} cannot be opened. Another program may be using it, or it was unplugged.", "カメラ {1} を開けません。他のプログラムが使用中か、取り外されている可能性があります。"),
    (r"Saved physical device unavailable or ambiguous: (\S+)", "找不到上次設定的相機 {1}。請在 01 重新選擇相機。", "The camera {1} of the saved settings was not found. Choose the camera again in step 01.", "保存した設定のカメラ {1} が見つかりません。01 でカメラを選び直してください。"),
    (r"(\S+): driver substituted resolution (\S+)", "相機 {1} 不支援設定的解析度，改用了 {2}。請在 01 選擇清單中的解析度。", "Camera {1} does not support this resolution and used {2} instead. Choose one from the list in step 01.", "カメラ {1} は設定した解像度に対応せず、{2} が使われました。01 の一覧から選んでください。"),
    (r"Unverified camera settings: (.*)", "相機沒有接受這些設定：{1}", "The camera did not accept these settings: {1}", "カメラが次の設定を受け付けませんでした：{1}"),
    (r"Frame dimensions disagree with selected resolution", "影像大小與選擇的解析度不同。請重新選擇解析度。", None, "画像の大きさが選択した解像度と異なります。解像度を選び直してください。"),
    (r"Repeated camera read failure|Insufficient frames for benchmark", "測試時相機給的影像太少，無法計算 FPS。請檢查連接後再試。", "The camera gave too few images to measure the FPS. Check the connection and try again.", "画像が少なすぎて FPS を測定できません。接続を確認してもう一度お試しください。"),
    (r"Driver blocked.*", "相機驅動程式沒有回應。請拔除相機並重新啟動程式。", "The camera driver does not respond. Unplug the camera and restart the program.", "カメラのドライバが応答しません。カメラを取り外し、プログラムを再起動してください。"),
    (r"Camera helper (?:failed with exit code|produced no result \(exit) (-?\w+)\)?", "讀取相機資訊的程序意外結束（代碼 {1}）。請重新連接相機後再試。", "The program that reads the camera ended unexpectedly (code {1}). Reconnect the camera and try again.", "カメラ情報を読む処理が予期せず終了しました（コード {1}）。カメラを接続し直してください。"),
    (r"Camera stalled >10s.*", "相機超過 10 秒沒有影像，影片已停止，避免產生不真實的空白片段。", "The camera gave no image for more than 10 seconds, so the video was ended instead of inventing a gap.", "カメラの画像が 10 秒以上途切れたため、不正確な空白を作らないよう動画を終了しました。"),
    (r"Video frame size changed", "錄影途中影像大小改變，影片已停止。", "The size of the images changed during the recording, so the video was ended.", "録画中に画像の大きさが変わったため、動画を終了しました。"),
    (r"FFmpeg is required for high-quality MP4/AVI recording", "找不到 FFmpeg，無法錄製 MP4/AVI。請重新安裝程式。", "FFmpeg was not found, so MP4/AVI cannot be recorded. Install the program again.", "FFmpeg が見つからず、MP4/AVI を録画できません。プログラムを再インストールしてください。"),
    (r"FFmpeg encoder failed \((-?\w+)\); see (.*)", "影片編碼失敗（代碼 {1}），紀錄在 {2}", "Encoding the video failed (code {1}); see {2}", "動画のエンコードに失敗しました（コード {1}）。記録：{2}"),
    (r"Image encoder failed: (\S+)", "無法把影像存成 {1}。", "The image could not be saved as {1}.", "画像を {1} として保存できません。"),
    # ---- files
    (r"Cannot decode image: (.*)", "無法讀取影像 {1}，檔案可能不完整。", "The image {1} cannot be read; the file may be incomplete.", "画像 {1} を読み込めません。ファイルが不完全な可能性があります。"),
    (r"Cannot open video: (.*)|Cannot read video (.*?): .*", "無法開啟影片 {1}，檔案可能不完整或格式不支援。", "The video {1} cannot be opened; it may be incomplete or of an unknown format.", "動画 {1} を開けません。不完全か、未対応の形式の可能性があります。"),
    (r"Cannot (?:read|decode) frame (\d+) (?:of|in) (.*)|Cannot seek to frame (\d+) in (.*)", "無法讀取 {2} 的第 {1} 格，影片可能不完整。", "Frame {1} of {2} cannot be read; the video may be incomplete.", "{2} のフレーム {1} を読み込めません。動画が不完全な可能性があります。"),
    (r"Video frame (\d+) has an invalid presentation timestamp", "影片第 {1} 格的時間不正確，無法計算速度。請用其他軟體重新轉檔後再試。", "The time of video frame {1} is wrong, so speeds cannot be calculated. Convert the video again and retry.", "動画のフレーム {1} の時刻が正しくないため、速度を計算できません。動画を変換し直してください。"),
    (r"No video frames found in (.*)", "影片 {1} 沒有任何影像。", "The video {1} has no images.", "動画 {1} に画像がありません。"),
    (r"No video or photos: (.*)", "{1} 沒有影片或相片。", "There are no videos or photos in {1}.", "{1} に動画や写真がありません。"),
    (r"No saved images in (.*)", "{1} 沒有儲存影像。", "No images were saved in {1}.", "{1} に保存された画像がありません。"),
    (r"The image of this frame was not saved", "這一格沒有儲存影像。", None, "このフレームの画像は保存されていません。"),
    (r"Original raw image is unavailable for this run", "這份紀錄沒有原始影像，無法重新繪製。", "This record has no original images, so it cannot be drawn again.", "この記録には元の画像がないため、描き直せません。"),
    (r"No readable image sequences found", "這個資料夾沒有可以分析的影像。", "This folder has no images that can be analyzed.", "このフォルダに解析できる画像がありません。"),
    (r"No existing parent for output path", "找不到儲存位置。請在 03 重新選擇資料夾。", "The place to save to does not exist. Choose the folder again in step 03.", "保存先が見つかりません。03 でフォルダを選び直してください。"),
    (r"\[Errno 28\].*|\[WinError 112\].*", "磁碟空間不足。", "The disk is full.", "ディスクの空き容量がありません。"),
    (r"(?:\[Errno 13\]|\[WinError 5\]|\[WinError 32\]|\[Errno 1\])[^'\"]*(?:['\"](.*?)['\"])?.*", "無法使用這個檔案或資料夾：{1}\n它可能正被其他程式開啟，或沒有寫入權限。", "This file or folder cannot be used: {1}\nAnother program may have it open, or you may not be allowed to write there.", "このファイルまたはフォルダを使用できません：{1}\n他のプログラムが開いているか、書き込み権限がない可能性があります。"),
    (r"(?:\[Errno 2\]|\[WinError [23]\])[^'\"]*(?:['\"](.*?)['\"])?.*", "找不到檔案或資料夾：{1}", "File or folder not found: {1}", "ファイルまたはフォルダが見つかりません：{1}"),
    (r"<urlopen error .*|HTTP Error (\d+).*|.*(?:timed out|getaddrinfo failed|Remote end closed).*", "無法連線到網站。請檢查網路後再試。{1}", "The website cannot be reached. Check the network and try again. {1}", "サイトに接続できません。ネットワークを確認してもう一度お試しください。{1}"),
    # ---- areas
    (r"ROI names must be unique and nonempty", "每個範圍都要有名稱，而且不能重複。", "Every area needs a name of its own.", "範囲にはそれぞれ異なる名前が必要です。"),
    (r"Invalid ROI name or rectangle", "範圍名稱只能用英文字母、數字、_ 和 -。", "Names of areas may only have letters, digits, _ and -.", "範囲の名前には英数字、_、- のみ使えます。"),
    (r"ROI must fit within normalized image coordinates", "範圍超出影像。", "The area reaches outside the image.", "範囲が画像の外に出ています。"),
    (r"Grid rows/columns must be integers in 1\.\.128", "列數與欄數必須是 1 到 128。", "Rows and columns must be 1 to 128.", "行数と列数は 1〜128 にしてください。"),
    (r"ROI grid has more cells than available pixels", "分割的格數比影像的像素還多。", "There are more cells than pixels in the image.", "分割数が画像の画素数を超えています。"),
    (r"Invalid ROI shape", "範圍的形狀不正確。", "The shape of the area is not known.", "範囲の形が正しくありません。"),
    (r"Invalid stabilization parameters", "防晃動的設定不正確。", "The settings against shaking are not valid.", "揺れ補正の設定が正しくありません。"),
    (r"output_size requires .*", "輸出大小必須是兩個 2 以上的整數。", "The output size needs two whole numbers of at least 2.", "出力サイズは 2 以上の整数 2 つで指定してください。"),
    (r"Perspective requires four normalized points", "透視校正需要影像內的四個點。", "Correcting the perspective needs four points inside the image.", "遠近補正には画像内の 4 点が必要です。"),
    (r"Perspective points must form .*", "透視校正的四個點順序不對。請依序點選左上、右上、右下、左下。", "The four points are in the wrong order. Click top left, top right, bottom right, bottom left.", "4 点の順番が正しくありません。左上、右上、右下、左下の順にクリックしてください。"),
    # ---- models and analysis
    (r"Damaged model: (.*)", *TEXT["model_damaged"]),
    (r"Model task mismatch: (.*): configured (\w+), actual (\w+)", "模型 {1} 的種類是 {3}，與設定的 {2} 不同。請把模型種類改為自動。", "The model {1} is of the kind {3}, not {2} as set. Set the kind of model to automatic.", "モデル {1} の種類は {3} で、設定の {2} と異なります。種類を自動にしてください。"),
    (r"(.*): expected (\d+) keypoint labels, found (\d+)", "模型 {1} 有 {2} 個關鍵點，但填了 {3} 個名稱。", "The model {1} has {2} keypoints, but {3} names were given.", "モデル {1} のキーポイントは {2} 個ですが、名前が {3} 個あります。"),
    (r"At least one model is required|Empty model path", "請先選擇模型。", "Choose a model first.", "先にモデルを選んでください。"),
    (r"No output ROI frames were produced.*", "沒有產生任何可分析的影像。請檢查影片與範圍設定。", "There was nothing to analyze. Check the video and the areas.", "解析できる画像がありませんでした。動画と範囲を確認してください。"),
    (r"Tracking timestamps must be strictly increasing within a stream", "影像的時間沒有依序遞增，無法追蹤。", "The times of the images are not in order, so they cannot be tracked.", "画像の時刻が順番になっていないため、追跡できません。"),
    (r"Tracker '(\w+)' needs the number of animals per ROI", "這種追蹤方法需要先填寫每格的動物數量。", "This way of tracking needs the number of animals per area.", "この追跡方法では、区画ごとの個体数を入力する必要があります。"),
    (r"Animals per ROI must be whole numbers >= 0", "每格的動物數量必須是 0 以上的整數。", "The number of animals per area must be a whole number.", "区画ごとの個体数は 0 以上の整数にしてください。"),
    (r"('.*')  →  3, r01_c02=5, r02_c03=0", "看不懂 {1}。請填一個數字，或像這樣指定個別的格子：3, r01_c02=5, r02_c03=0", "{1} is not clear. Enter a number, or name single areas like this: 3, r01_c02=5, r02_c03=0", "{1} を解釈できません。数字を入力するか、次のように区画を指定してください：3, r01_c02=5, r02_c03=0"),
    (r"At least 3 images are needed to find the background", "至少需要 3 張影像才能計算背景。", None, "背景の計算には 3 枚以上の画像が必要です。"),
    (r"The area is smaller than 24 × 24 px", "範圍小於 24 × 24 px，無法追蹤。", None, "範囲が 24 × 24 px より小さいため追跡できません。"),
    (r"The starting point must be inside the area", "起始位置必須在範圍內。", None, "開始位置は範囲内にしてください。"),
    (r"The size of the animal does not fit the area", "物體大小與範圍不符。", None, "物体の大きさが範囲に合いません。"),
    (r"Smallest difference 1–180, background images 3–101", "與背景的最小差值必須是 1–180，背景張數必須是 3–101。", None, "背景との差の下限は 1〜180、背景の枚数は 3〜101 にしてください。"),
    (r"The smallest area must be below the largest area", "最小面積必須小於最大面積。", None, "最小面積は最大面積より小さくしてください。"),
    (r"Object matching IoU thresholds must be greater than zero", "配對的重疊比例必須大於 0。", "The overlap for matching must be greater than zero.", "対応付けの重なりは 0 より大きくしてください。"),
    (r"ByteTrack low threshold must be below high threshold", "ByteTrack 的低門檻必須小於高門檻。", None, "ByteTrack の低いしきい値は高いしきい値より小さくしてください。"),
    (r".*CUDA out of memory.*", "顯示卡記憶體不足。請關閉其他使用 GPU 的程式，或降低模型輸入尺寸。", "The graphics card is out of memory. Close other programs that use it, or lower the model input size.", "GPU のメモリが不足しています。GPU を使う他のプログラムを閉じるか、モデル入力サイズを下げてください。"),
    (r"The analysis process did not start", "分析程序無法啟動。", "The analysis could not start.", "解析処理を開始できませんでした。"),
    (r"The analysis process ended unexpectedly \(code (-?\w+)\)", "分析程序意外結束（代碼 {1}）。", None, "解析処理が予期せず終了しました（コード {1}）。"),
    # ---- components and downloads
    (r"The training ended with code (-?\w+)", "訓練意外結束（代碼 {1}）。", None, "訓練が予期せず終了しました（コード {1}）。"),
    (r"Expected ultralytics (\S+), found (\S+)", "應該是 ultralytics {1}，實際是 {2}，因此沒有採用。", "This should be ultralytics {1} but is {2}, so it is not used.", "ultralytics {1} のはずが {2} だったため、使用しません。"),
    (r"The list of base models is empty", "網站沒有提供模型清單，請稍後再試。", "The website gave no list of models. Try again later.", "モデルの一覧を取得できませんでした。後でもう一度お試しください。"),
    (r"(\w+) ended with code (-?\w+)", "{1} 沒有成功（代碼 {2}）。", None, "{1} が失敗しました（コード {2}）。"),
    (r"Install uv first: (.*)", "請先安裝 uv：{1}", None, "先に uv をインストールしてください：{1}"),
    (r"The uv download does not match its checksum", "下載的 uv 與官方的檢查碼不符，沒有採用。請再試一次。", "The download of uv does not match its checksum and is not used. Try again.", "ダウンロードした uv がチェックサムと一致しないため、使用しません。もう一度お試しください。"),
    (r"12 GB of free space is needed, only (\S+) GB is available in (.*)", "需要 12 GB 可用空間，{2} 只剩 {1} GB。", None, "12 GB の空き容量が必要ですが、{2} には {1} GB しかありません。"),
    (r"(.*): the repository gives no checksum", "{1}：網站沒有提供檢查碼，因此沒有下載。", "{1}: the website gives no checksum, so it was not downloaded.", "{1}：チェックサムが提供されていないため、ダウンロードしませんでした。"),
    (r"(.*): the download does not match its checksum", "{1}：下載的內容與檢查碼不符，沒有採用。請再試一次。", "{1}: the download does not match its checksum and is not used. Try again.", "{1}：チェックサムと一致しないため、使用しません。もう一度お試しください。"),
    (r"This release has no verifiable Windows program: (.*)", "這個版本沒有可以核對的 Windows 程式：{1}", None, "この版には検証できる Windows プログラムがありません：{1}"),
    (r"No detections to calibrate idtracker\.ai with", "沒有辨識到物體，無法設定 idtracker.ai。", "Nothing was detected, so idtracker.ai cannot be set up.", "物体が検出されず、idtracker.ai を設定できません。"),
    (r"The animals do not stand out from the background", "動物與背景的亮度太接近，idtracker.ai 無法分辨。", "The animals are too similar to the background for idtracker.ai.", "動物と背景の明るさが近く、idtracker.ai では区別できません。"),
    (r"idtracker\.ai is not installed", "尚未安裝 idtracker.ai。", None, "idtracker.ai がインストールされていません。"),
    (r"idtracker\.ai gave no trajectories", "idtracker.ai 沒有產生軌跡。", None, "idtracker.ai は軌跡を出力しませんでした。"),
    # ---- moving camera
    (r"Hardware handshake stopped|Stopped while waiting for .*", "已停止等待外部裝置。", "Stopped waiting for the external device.", "外部機器の待機を停止しました。"),
    (r"Motion controller arrival timed out", "移動裝置沒有在時間內到達位置。", "The motion controller did not arrive in time.", "移動装置が時間内に到達しませんでした。"),
    (r"Controller did not acknowledge capture completion", "移動裝置沒有確認拍攝完成。", "The motion controller did not confirm that the picture was taken.", "移動装置から撮影完了の確認がありませんでした。"),
    (r"Moving-camera handshake requires one camera in timelapse mode", "移動相機只能搭配一台相機與間隔拍攝。", "A moving camera needs a single camera and pictures at intervals.", "移動カメラは 1 台のカメラとインターバル撮影でのみ使えます。"),
    (r"API port invalid or token shorter than 16 characters", "連接埠不正確，或金鑰少於 16 個字元。", "The port is not valid, or the token has fewer than 16 characters.", "ポートが正しくないか、トークンが 16 文字未満です。"),
    (r"Target names must be nonempty and unique", "位置需要名稱，而且不能重複。", "Every position needs a name of its own.", "位置にはそれぞれ異なる名前が必要です。"),
    (r"Target names must contain only letters, digits, _ or -", "位置名稱只能用英文字母、數字、_ 和 -。", None, "位置の名前には英数字、_、- のみ使えます。"),
    (r"Invalid serial baud rate", "序列埠的鮑率不正確。", "The baud rate is not valid.", "シリアルのボーレートが正しくありません。"),
    # ---- settings
    (r"Camera IDs must be nonempty and unique", "每台相機都要有名稱，而且不能重複。", "Every camera needs a name of its own.", "カメラにはそれぞれ異なる名前が必要です。"),
    (r"Each physical camera can only be added once", "同一台相機只能加入一次。", None, "同じカメラは 1 回だけ追加できます。"),
    (r"Camera ID must contain only letters, digits, _ or -", "相機名稱只能用英文字母、數字、_ 和 -。", "Names of cameras may only have letters, digits, _ and -.", "カメラの名前には英数字、_、- のみ使えます。"),
    (r"Resolution must be integer pixels", "解析度必須是整數。", "The resolution must be whole numbers.", "解像度は整数にしてください。"),
    (r"fourcc must have four characters", "像素格式必須是四個字元，例如 MJPG。", "The pixel format needs four characters, such as MJPG.", "ピクセル形式は MJPG のような 4 文字にしてください。"),
    (r"Select at least one image or video output", "請至少選擇一種要儲存的影像或影片。", "Choose at least one kind of image or video to save.", "保存する画像または動画を 1 つ以上選んでください。"),
    (r"Invalid image/video quality", "影像或影片品質的設定不正確。", "The quality of images or video is not valid.", "画像または動画の品質が正しくありません。"),
    (r"Unknown (\w+) fields: (.*)|Unsupported configuration schema", "這個設定檔來自不同的版本，無法使用。{2}", "These settings are from another version and cannot be used. {2}", "この設定は別の版のもので、使用できません。{2}"),
    (r"(\w+): expected a finite positive number", "「{1}」必須大於 0。", "“{1}” must be greater than 0.", "「{1}」は 0 より大きくしてください。"),
    (r"(\w+): expected one of \[(.*)\]", "「{1}」必須是其中之一：{2}", "“{1}” must be one of: {2}", "「{1}」は次のいずれかにしてください：{2}"),
    (r"(\w+): expected 0\.\.1", "「{1}」必須在 0 到 1 之間。", "“{1}” must be between 0 and 1.", "「{1}」は 0〜1 にしてください。"),
    (r"(\w+): expected a whole number from (\S+) to (\S+)", "「{1}」必須是 {2} 到 {3} 的整數。", "“{1}” must be a whole number from {2} to {3}.", "「{1}」は {2}〜{3} の整数にしてください。"),
    (r"(\w+) must be (?:an integer(?: >= 1)?|finite)", "「{1}」必須是整數。", "“{1}” must be a whole number.", "「{1}」は整数にしてください。"),
]]

RAISED = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Z]\w*(?:Error|Exception|Problem|Expired|Interrupt): (?=.)")


def explain(text: str, language: str) -> str:
    """The same text with every line that is known in the given language."""
    return "\n".join(line_in(line, language) for line in str(text).splitlines())


def line_in(line: str, language: str) -> str:
    plain = RAISED.sub("", line.strip())
    for pattern, (chinese, english, japanese) in MESSAGES:
        found = pattern.fullmatch(plain)
        if found:
            words = {"zh_TW": chinese, "ja": japanese}.get(language, english)
            parts = [p for p in found.groups() if p is not None]         # of the alternative that applies
            if words is None:
                return plain
            if parts and parts[0] in NAMES:
                parts[0] = tr(NAMES[parts[0]], language)
            values = dict(enumerate(parts, 1))
            return re.sub(r"\{(\w+)\}", lambda m: str(values.get(int(m[1]) if m[1].isdigit() else 1, "")), words).rstrip()
    return line
