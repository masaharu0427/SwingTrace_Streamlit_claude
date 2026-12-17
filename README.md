---
title: SwingTrace クラブヘッド追跡
emoji: ⛳
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
---

# SwingTrace クラブヘッド追跡 試験版

学習済みの SwingTrace（YOLO11m）を使い、1本の動画からクラブヘッドの2D軌道を作る Webアプリです（NiceGUI 製）。動画を選んで「自動追跡する」を押すだけで解析が始まります。P1〜P10の指定や最初の位置合わせは不要です。

## Hugging Face Spaces で動かす

1. [Hugging Face](https://huggingface.co/new-space) で新しい Space を作成し、SDK に **Docker**（Blank）、ハードウェアに無料の **CPU basic** を選びます。
2. このリポジトリの中身（`app.py`、`tracking.py`、`trajectory.py`、`video_io.py`、`requirements.txt`、`Dockerfile`、`README.md` など）を Space のリポジトリへそのまま入れます。GitHub から同期する場合も、フォルダー構成は変えないでください。
3. Space が `Dockerfile` からイメージをビルドし、ポート 7860 でアプリを起動します。この README 先頭の設定（`sdk: docker`、`app_port: 7860`）が Space の設定として読み込まれます。Secrets や API キーの登録は不要です。
4. ビルド時に約40 MBの学習済み重みを公開GitHubから取得します。取得できなかった場合は、初回の自動追跡時に取得します。

## 使い方

1. MP4・MOV・M4Vを選択して「自動追跡する」を押します。屋内外ともカメラを固定し、クラブ全体が入るように撮影した短い動画でお試しください。
2. 「前の要確認」「次の要確認」で低信頼の検出、推定、補間、未検出のコマに移動できます。最初に近い候補を開くには、コマ1で「次の要確認」を押してください。コマ1自体が候補の場合は状態欄に表示されます。スライダーですべてのコマに移動できます。
3. ずれたコマの画像上で、実際のクラブヘッドの中心をクリックします。水色の印が修正後の位置です。前後の短い欠損は修正点も使って再計算されます。ヘッドが画面外にあるコマは「このコマを除外」、やり直すときは「このコマの修正を戻す」を使います。
4. 「軌道付きMP4を作成」を押し、プレビューを確認して「軌道付きMP4を保存」を押します。作成後に修正した場合は、MP4を作り直してください。
5. 解析中・MP4作成中は「中止」ボタンで止められます。
6. 編集中の状態はサーバーに24時間保存され、ページを再読み込みしても同じURLなら復元されます（サーバーが再起動した場合は消えます）。
7. iPhoneでは「軌道付きMP4を保存」でファイルアプリにMP4で保存されます。「写真アプリに保存（共有メニュー）」から「ビデオを保存」を選ぶと写真アプリに入ります。

## パソコンで起動する場合

Python 3.12（64ビット）を入れ、展開したフォルダーでターミナル（WindowsはPowerShell）を開きます。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

macOS・Linux では `python3.12 -m venv .venv`、`.venv/bin/python -m pip install -r requirements.txt`、`.venv/bin/python app.py` の順に実行します。ブラウザーで `http://localhost:7860` を開いてください。Docker が使える場合は `docker build -t swingtrace .` と `docker run -p 7860:7860 swingtrace` でも起動できます。FFmpegはPython依存関係から利用します。初回の重みの自動取得に失敗した場合は、[公開重み best.pt](https://raw.githubusercontent.com/nishsm/golf-club-detection-swingtrace/609af10e19bae6741e016c41caa966c6e6124faf/weights/best.pt) をダウンロードし、`app.py` と同じ階層に `weights` フォルダーを作って `weights/best.pt` として配置してください。

## 動画と軌道について

- 動画は100 MB、30秒、1,800コマまでです。240 fpsなら約7.5秒分です。CPUでコマごとに推論するため、最初は短いクリップでお試しください。追跡モードは「標準」と「高速」の2つで、高速モードはAIの入力画像を小さくします。
- 動画は回転情報を反映して読み込み、長辺が1,920 pxを超える場合は縮小します。可変フレームレートの動画は固定フレームレートに変換して、確認画面と保存動画のコマ番号をそろえます。
- ヘッドの直接検出を優先し、短い欠損はシャフト検出や前後の位置で補います。位置を埋められない区間は線が途切れます。要確認の印がないコマも、画像で位置を確認して修正できます。
- 保存形式はH.264のMP4です。元動画の最初の音声トラックがあればAACで保持します。クラウド版（Hugging Face Spaces）では推論と書き出しをSpaceのサーバー内で実行します。無料CPUのため、長い動画は時間がかかります。ローカル版ではPC内で処理します。

## 出典とライセンス

- 学習済みモデルは Nishanth Madthila の [SwingTrace](https://github.com/nishsm/golf-club-detection-swingtrace/tree/609af10e19bae6741e016c41caa966c6e6124faf) の公開重みです。この試験版は元の重みを使い、軌道の補間・修正画面・MP4出力を実装しています。
- 元のモデルは [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) を [golf-club-tracking データセット](https://universe.roboflow.com/club-head-tracking/golf-club-tracking)（CC BY 4.0）で追加学習したものです。
- 本試験版とモデルのライセンスは AGPL-3.0 です。ライセンス本文は `LICENSE` を参照してください。

## 色の切り替え位置（Android 1.0.40 と同じ判定）

- 後方撮影では、ヘッドが最高点に達したあと、頭の後ろへゆっくり下がり、尖った先端で折り返してからダウンスイングに入ることがあります（2273.mp4では最高点から約1.5秒）。これまでは最高点のあとの高さの小さな山で切り替えていたため、この区間がダウンスイングの色になることがありました。最高点からの距離で先端を探し、そこで色を切り替えます。最高点ですぐ下りに入るスイングは、従来どおり最高点で切り替えます。
- 「軌道の色と描画範囲」の切り替えコマの横に、最高点のコマ番号を表示します。
- 「軌道データをダウンロード（確認用）」で、各コマのヘッド位置をCSVで保存できます。切り替え位置がおかしい動画の確認に使います。
- テスト: `python tests/test_timing.py`（Android版で記録した2273.mp4の軌道データ `tests/data/2273.csv` を使用）

## 動画の取り込み方法の並び

- 「動画の取り込み方法」を「通常（PCなど）」「Android向け（分割送信）」「縮小して送信」の順にし、初期値を「通常（PCなど）」にしました。
